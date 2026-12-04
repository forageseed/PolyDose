"""Verified, atomic VCF fragments for an interruptible cohort call."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import BinaryIO, Iterable, Iterator, Mapping, Sequence, TextIO

from .log import get_logger
from .panel import Sites
from .sv import SvSite

_SCHEMA = 1
_DIGEST = re.compile(r"[0-9a-f]{64}")
_BLOCK_SIZE = 1024 * 1024


def _json_bytes(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(_BLOCK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def _temporary_file(directory: Path, prefix: str) -> Iterator[Path]:
    fd, name = tempfile.mkstemp(dir=directory, prefix=prefix, suffix=".tmp")
    os.close(fd)
    path = Path(name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def _publish(source: Path, destination: Path) -> None:
    os.replace(source, destination)
    if os.name != "nt":
        fd = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _lock_file(stream: BinaryIO) -> None:
    if os.name == "nt":
        import msvcrt

        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)


@contextmanager
def _vcf_output(path: Path, compressed: bool, threads: int, bgzip: str | None) -> Iterator[BinaryIO]:
    with path.open("wb") as raw:
        if bgzip:
            with subprocess.Popen([bgzip, "-@", str(threads), "-c"], stdin=subprocess.PIPE, stdout=raw) as proc:
                assert proc.stdin is not None
                with proc.stdin as sink:
                    yield sink
                if proc.wait() != 0:
                    raise RuntimeError(f"bgzip failed with exit code {proc.returncode}")
        elif compressed:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as sink:
                yield sink
        else:
            yield raw
        raw.flush()
        os.fsync(raw.fileno())


class CallCheckpointStore:
    """Persist one ordered plan of nonoverlapping SNP cores under work_dir/call_ckpt.

    Open the store with a context manager in the coordinator. Pass every
    result-affecting option as JSON-native data in parameters, and file paths
    under stable logical names in input_paths to bind their byte contents.
    Pass the SVs assigned to each core by the caller in sv_sites_by_chunk.
    A session holds an exclusive OS lock. Use its methods serially from the
    coordinator, before dispatch and after collecting each worker result.
    """

    def __init__(
        self,
        work_dir: str | Path,
        *,
        parameters: Mapping[str, object],
        sample_names: Sequence[str],
        sites: Sites,
        chunks: Iterable[tuple[int, int]],
        sv_sites_by_chunk: Mapping[int, Sequence[SvSite]] | None = None,
        input_paths: Mapping[str, str | Path] | None = None,
    ) -> None:
        self.path = Path(work_dir) / "call_ckpt"
        self._manifest_path = self.path / "manifest.json"
        self._parameters = dict(parameters)
        self._samples = tuple(sample_names)
        self._sites = sites
        self._chroms = tuple(chrom.encode("utf-8") for chrom in sites.chroms)
        self._chrom_indices = {chrom: i for i, chrom in enumerate(self._chroms)}
        self._chunks = tuple((int(start), int(stop)) for start, stop in chunks)
        sv_sites_by_chunk = sv_sites_by_chunk or {}
        if any(not 0 <= index < len(self._chunks) for index in sv_sites_by_chunk):
            raise ValueError("Invalid chunk index for a structural variant")
        self._sv_sites = {
            str(index): [asdict(site) for site in variants]
            for index, variants in sv_sites_by_chunk.items() if variants
        }
        self._sv_records = {
            index: {
                (
                    site.chrom.encode("utf-8"), site.pos, site.id.encode("utf-8"),
                    site.ref.encode("utf-8"), f"<{site.svtype}>".encode("utf-8"),
                )
                for site in variants
            }
            for index, variants in sv_sites_by_chunk.items()
        }
        sv_ids = [site.id for variants in sv_sites_by_chunk.values() for site in variants]
        if len(set(sv_ids)) != len(sv_ids):
            raise ValueError("A structural variant must have one unique ID and one chunk")
        self._input_paths = dict(input_paths or {})
        self._lock: BinaryIO | None = None
        self._logger = get_logger("polydose.checkpoint")
        end = 0
        for start, stop in self._chunks:
            if start != end or not start < stop <= len(sites):
                raise ValueError("Checkpoint SNP cores must cover the sites contiguously")
            if sites.chrom_idx[start] != sites.chrom_idx[stop - 1]:
                raise ValueError("A checkpoint SNP core cannot cross a chromosome boundary")
            end = stop
        if end != len(sites) or not self._chunks:
            raise ValueError("Checkpoint plan must cover all SNP sites")

    def _snp(self, index: int) -> tuple[bytes, int, bytes, bytes, bytes]:
        sites = self._sites
        return (
            self._chroms[sites.chrom_idx[index]], int(sites.pos[index]), sites.ids[index].encode("utf-8"),
            sites.ref[index].encode("utf-8"), sites.alt[index].encode("utf-8"),
        )

    def _manifest(self) -> dict:
        snps = hashlib.sha256()
        for index in range(len(self._sites)):
            chrom, pos, sid, ref, alt = self._snp(index)
            snps.update(b"\t".join((chrom, str(pos).encode("ascii"), sid, ref, alt)) + b"\n")
        fields = {
            "schema": _SCHEMA, "parameters": self._parameters, "samples": self._samples,
            "snp_sha256": snps.hexdigest(), "sv_sites": self._sv_sites, "chunks": self._chunks,
            "input_sha256": {name: _file_sha256(Path(path)) for name, path in self._input_paths.items()},
        }
        fingerprint = hashlib.sha256(_json_bytes(fields)).hexdigest()
        return {"fingerprint": fingerprint, **fields}

    def __enter__(self) -> CallCheckpointStore:
        if self._lock is not None:
            raise RuntimeError("Checkpoint store is already open")
        self.path.mkdir(parents=True, exist_ok=True)
        lock = (self.path / "session.lock").open("a+b")
        try:
            try:
                _lock_file(lock)
            except OSError as exc:
                raise RuntimeError(f"Checkpoint already in use: {self.path}") from exc
            manifest = _json_bytes(self._manifest())
            if self._manifest_path.is_file():
                try:
                    previous = _json_bytes(json.loads(self._manifest_path.read_bytes()))
                except ValueError as exc:
                    raise ValueError(f"Invalid checkpoint manifest: {self._manifest_path}") from exc
                if previous != manifest:
                    raise ValueError(f"Checkpoint fingerprint does not match this call: {self.path}")
            else:
                if next(self.path.glob("chunk-*.vcfbody"), None) is not None:
                    raise ValueError("Checkpoint contains fragments without a manifest")
                with _temporary_file(self.path, "manifest.") as stage:
                    with stage.open("wb") as stream:
                        stream.write(manifest + b"\n")
                        stream.flush()
                        os.fsync(stream.fileno())
                    _publish(stage, self._manifest_path)
            self._lock = lock
            return self
        except BaseException:
            lock.close()
            raise

    def __exit__(self, exc_type, exc, tb) -> None:
        assert self._lock is not None
        self._lock.close()
        self._lock = None

    def _fragment_key(self, index: int) -> str:
        if self._lock is None:
            raise RuntimeError("Use the checkpoint store as a context manager")
        if not 0 <= index < len(self._chunks):
            raise IndexError(f"Checkpoint chunk index out of range: {index}")
        return f"chunk-{index:08d}"

    def _candidate(self, index: int) -> tuple[Path, str] | None:
        key = self._fragment_key(index)
        paths = list(self.path.glob(f"{key}.*.vcfbody"))
        if len(paths) != 1:
            return None
        path = paths[0]
        digest = path.name.split(".")[1]
        if path.name == f"{key}.{digest}.vcfbody" and _DIGEST.fullmatch(digest):
            return path, digest
        return None

    def has_chunk(self, index: int) -> bool:
        """Check a committed fragment's bytes before skipping its HMM work."""
        candidate = self._candidate(index)
        if candidate is None:
            return False
        path, expected = candidate
        if _file_sha256(path) == expected:
            return True
        self._logger.warning("[checkpoint] ignoring corrupt chunk %d", index)
        return False

    def _inspect(
        self, path: Path, index: int, output: BinaryIO | None = None,
    ) -> tuple[str, tuple[int, int], tuple[int, int]]:
        start, stop = self._chunks[index]
        core_chrom = self._snp(start)[0]
        next_snp = start
        first = last = None
        digest = hashlib.sha256()
        tabs = 8 + len(self._samples)
        expected_sv = self._sv_records.get(index, set())
        seen_sv = set()
        with path.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n") or line.count(b"\t") != tabs or line.startswith(b"#"):
                    raise ValueError(f"Malformed VCF body record in chunk {index}")
                chrom, pos_text, sid, ref, alt, _ = line.split(b"\t", 5)
                if chrom != core_chrom:
                    raise ValueError(f"Unexpected chromosome in chunk {index}")
                pos = int(pos_text)
                key = (self._chrom_indices[chrom], pos)
                if pos < 1 or (last is not None and key < last):
                    raise ValueError(f"VCF records are out of order in chunk {index}")
                if first is None:
                    first = key
                last = key
                record = chrom, pos, sid, ref, alt
                if alt.startswith(b"<") and alt.endswith(b">"):
                    if record not in expected_sv or record in seen_sv:
                        raise ValueError(f"Unexpected or duplicate SV record in chunk {index}")
                    seen_sv.add(record)
                else:
                    if next_snp == stop or record != self._snp(next_snp):
                        raise ValueError(f"Unexpected SNP record in chunk {index}")
                    next_snp += 1
                digest.update(line)
                if output is not None:
                    output.write(line)
        if next_snp != stop or first is None or last is None:
            raise ValueError(f"Missing SNP records in chunk {index}")
        if seen_sv != expected_sv:
            raise ValueError(f"Missing SV records in chunk {index}")
        return digest.hexdigest(), first, last

    @contextmanager
    def chunk_writer(self, index: int) -> Iterator[TextIO]:
        """Write LF-terminated VCF body rows. Publish only after validation."""
        key = self._fragment_key(index)
        if self.has_chunk(index):
            raise FileExistsError(f"Checkpoint chunk {index} is already complete")
        with _temporary_file(self.path, key + ".") as stage:
            with stage.open("w", encoding="utf-8", newline="\n") as stream:
                yield stream
                stream.flush()
                os.fsync(stream.fileno())
            digest, _, _ = self._inspect(stage, index)
            for bad in self.path.glob(f"{key}.*.vcfbody"):
                bad.unlink()
            _publish(stage, self.path / f"{key}.{digest}.vcfbody")
        self._logger.debug("[checkpoint] saved chunk %d", index)

    def assemble(
        self, out_path: str | Path, header: str, *, cleanup: bool = False, threads: int = 1,
        index: bool = False,
    ) -> Path:
        """Validate and atomically publish a VCF, optionally refreshing its tabix index."""
        self._fragment_key(0)
        expected_header = [
            "#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT", *self._samples,
        ]
        lines = header.splitlines()
        if (
            not lines or not lines[0].startswith("##fileformat=VCF")
            or any(not line.startswith("##") for line in lines[:-1])
            or lines[-1].split("\t") != expected_header
        ):
            raise ValueError("VCF header does not match checkpoint samples")
        if threads < 1:
            raise ValueError("VCF compression threads must be positive")
        destination = Path(out_path)
        if destination.resolve().is_relative_to(self.path.resolve()):
            raise ValueError("VCF output must be outside the checkpoint directory")
        destination.parent.mkdir(parents=True, exist_ok=True)
        compressed = destination.suffix == ".gz"
        bgzip = shutil.which("bgzip") if compressed else None
        tabix = shutil.which("tabix") if index and bgzip else None
        committed = []
        previous = None
        with _temporary_file(destination.parent, destination.name + ".") as stage:
            with _vcf_output(stage, compressed, threads, bgzip) as output:
                output.write(("\n".join(lines) + "\n").encode("utf-8"))
                for index in range(len(self._chunks)):
                    candidate = self._candidate(index)
                    if candidate is None:
                        raise ValueError(f"Missing checkpoint chunk {index}")
                    fragment, expected = candidate
                    actual, first, last = self._inspect(fragment, index, output)
                    if actual != expected:
                        raise ValueError(f"SHA-256 mismatch in checkpoint chunk {index}")
                    if previous is not None and first < previous:
                        raise ValueError(f"VCF fragments are out of order at chunk {index}")
                    previous = last
                    committed.append(fragment)
            staged_index = Path(f"{stage}.tbi")
            try:
                if tabix:
                    # Validate the index before replacing an existing data file and index.
                    subprocess.run([tabix, "-f", "-p", "vcf", str(stage)], check=True)
                    if not staged_index.is_file():
                        raise RuntimeError("tabix did not create an index for the staged VCF")
                _publish(stage, destination)
                if index and compressed:
                    final_index = Path(f"{destination}.tbi")
                    try:
                        Path(f"{destination}.csi").unlink(missing_ok=True)
                        if tabix:
                            _publish(staged_index, final_index)
                        else:
                            final_index.unlink(missing_ok=True)
                    except OSError:
                        final_index.unlink(missing_ok=True)
                        raise
            finally:
                staged_index.unlink(missing_ok=True)
        if cleanup:
            for fragment in committed:
                fragment.unlink()
        self._logger.info("[checkpoint] assembled %d chunks into %s", len(committed), destination)
        return destination

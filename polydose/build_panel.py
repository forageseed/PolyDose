"""Build a SNP and DEL/INS panel from phased assemblies or their minimap2 PAFs."""
from __future__ import annotations

from array import array
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
import gzip
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

import numpy as np

from .log import format_duration, format_rss, get_logger

logger = get_logger("polydose.build_panel")

_CS = re.compile(rb":[0-9]+|=[ACGTN]+|\*[ACGTN]{2}|[+-][ACGTN]+|~[ACGTN]{2}[0-9]+[ACGTN]{2}", re.I)
_BASES = frozenset(b"ACGT")
_FASTA_BASES = bytes(base if base in _BASES else ord("N") for base in range(256))
_MISSING = ord("N")
_FLANK = 15
_HAP_SUFFIX = re.compile(r"\.(?:fa|fasta|fna)(?:\.gz)?$", re.I)


def parse_cs_tag(cs: str | bytes) -> Iterator[tuple[str, int | bytes]]:
    """Yield each minimap2 cs operation and its uppercase bases or consumed length."""
    if isinstance(cs, str):
        cs = cs.encode("ascii")
    offset = 0
    for token in _CS.finditer(cs):
        if token.start() != offset:
            raise ValueError(f"Invalid cs tag at byte {offset}")
        offset = token.end()
        op = chr(cs[token.start()])
        data = token[0][1:]
        if op in (":", "~"):
            length = int(data if op == ":" else data[2:-2])
            if length == 0:
                raise ValueError(f"Zero-length {op} operation in cs tag")
            yield op, length
        else:
            yield op, data.upper()
    if offset == 0 or offset != len(cs):
        raise ValueError(f"Invalid cs tag at byte {offset}")


@dataclass(frozen=True)
class _Gap:
    start: int
    end: int
    op: str
    sequence: bytes = b""


@dataclass
class _Alignment:
    start: int
    end: int
    snp_positions: np.ndarray
    snp_bases: np.ndarray
    unsupported_spans: np.ndarray
    gaps: list[_Gap]
    gap_starts: list[int]
    gap_ends: list[int]


def _read_paf_fields(line: bytes) -> list[bytes]:
    fields = line.rstrip(b"\r\n").split(b"\t")
    if len(fields) < 12:
        raise ValueError("PAF record has fewer than 12 columns")
    return fields


def _decode_alignment(fields: list[bytes], reference: bytes, keep_sv: bool) -> _Alignment:
    name = fields[0].decode("utf-8")
    qlen, qstart, qend = map(int, fields[1:4])
    tlen, tstart, tend = map(int, fields[6:9])
    if tlen != len(reference) or not 0 <= tstart < tend <= tlen:
        raise ValueError(f"PAF target coordinates disagree with reference for {name!r}")
    if fields[4] not in (b"+", b"-") or not 0 <= qstart < qend <= qlen:
        raise ValueError(f"Invalid PAF query coordinates or strand for {name!r}")
    cs = next((tag[5:] for tag in fields[12:] if tag.startswith(b"cs:Z:")), None)
    if cs is None:
        raise ValueError(f"PAF alignment for {name!r} lacks the cs:Z tag. Run minimap2 with -c --cs.")

    pos = tstart
    qconsumed = 0
    positions = array("q")
    alleles = bytearray()
    gaps: list[_Gap] = []
    unsupported = array("q")
    # In PAF, cs walks the forward target for both query strands.
    for op, data in parse_cs_tag(cs):
        if op == ":":
            pos += data
            qconsumed += data
        elif op == "*":
            ref, alt = data
            if pos >= tend or ref != reference[pos]:
                raise ValueError(f"cs substitution disagrees with reference at target offset {pos}")
            if alt != ref or alt == _MISSING:
                positions.append(pos)
                alleles.append(alt)
            pos += 1
            qconsumed += 1
        elif op == "=":
            end = pos + len(data)
            if data != reference[pos:end]:
                raise ValueError(f"cs match disagrees with reference at target offset {pos}")
            pos = end
            qconsumed += len(data)
        elif op == "+":
            if keep_sv:
                gaps.append(_Gap(pos, pos, op, data))
            qconsumed += len(data)
        else:
            end = pos + (len(data) if op == "-" else data)
            if op == "-" and data != reference[pos:end]:
                raise ValueError(f"cs deletion disagrees with reference at target offset {pos}")
            if keep_sv:
                gaps.append(_Gap(pos, end, op))
            unsupported.extend((pos, end))
            pos = end
    if pos != tend or qconsumed != qend - qstart:
        raise ValueError(f"cs consumption disagrees with PAF alignment bounds for {name!r}")
    return _Alignment(
        tstart, tend, np.asarray(positions), np.frombuffer(alleles, dtype=np.uint8),
        np.asarray(unsupported).reshape(-1, 2), gaps,
        [g.start for g in gaps], [max(g.end, g.start + 1) for g in gaps],
    )


def _fasta_contigs(path: Path, chrom: str | None) -> Iterator[tuple[str, bytes]]:
    open_fasta = gzip.open if path.name.lower().endswith(".gz") else open
    name = None
    seq = bytearray()
    seen: set[str] = set()
    with open_fasta(path, "rb") as fh:
        for line in fh:
            if line.startswith(b">"):
                if name is not None and (chrom is None or name == chrom):
                    if not seq:
                        raise ValueError(f"Empty reference contig {name!r} in {path}")
                    yield name, bytes(seq)
                parts = line[1:].split()
                if not parts:
                    raise ValueError(f"Empty reference contig name in {path}")
                name = parts[0].decode("utf-8")
                if name in seen or any(c in ",<>" for c in name):
                    raise ValueError(f"Invalid or duplicate reference contig {name!r} in {path}")
                seen.add(name)
                seq = bytearray()
            elif name is not None and (chrom is None or name == chrom):
                seq.extend(b"".join(line.split()).upper().translate(_FASTA_BASES))
    if name is not None and (chrom is None or name == chrom):
        if not seq:
            raise ValueError(f"Empty reference contig {name!r} in {path}")
        yield name, bytes(seq)


def _region_bounds(region: str | None) -> tuple[str | None, int, int | None]:
    if region is None:
        return None, 0, None
    chrom, colon, bounds = region.partition(":")
    if not chrom:
        raise ValueError("Region must be CHROM or CHROM:START-END")
    if not colon:
        return chrom, 0, None
    try:
        start, end = map(int, bounds.replace(",", "").split("-"))
    except ValueError as exc:
        raise ValueError("Region must be CHROM or CHROM:START-END") from exc
    if not 1 <= start <= end:
        raise ValueError("Region start/end must be 1-based inclusive with start <= end")
    return chrom, start - 1, end


def _named_paths(paths: Mapping[str, str | Path] | Sequence[str | Path]) -> dict[str, Path]:
    if isinstance(paths, (str, Path)):
        raise TypeError("Provide a sequence or name-to-path mapping for haplotypes")
    pairs = (paths.items() if isinstance(paths, Mapping) else
             ((_HAP_SUFFIX.sub("", Path(p).name), p) for p in paths))
    named: dict[str, Path] = {}
    for name, path in pairs:
        if not name or any(c.isspace() for c in name) or name in named:
            raise ValueError(f"Invalid or duplicate haplotype name {name!r}. Provide unique names.")
        named[name] = Path(path)
    if not named:
        raise ValueError("Provide at least one haplotype")
    return named


def _paf_offsets(fh, chrom: str | None, min_mapq: int, min_aln_len: int) -> dict[str, list[int]]:
    offsets = defaultdict(list)
    while True:
        offset = fh.tell()
        line = fh.readline()
        if not line:
            return offsets
        if not line.strip() or line.startswith(b"#"):
            continue
        fields = _read_paf_fields(line)
        name = fields[5].decode("utf-8")
        if name == "*" or (chrom is not None and name != chrom):
            continue
        block_len, mapq = int(fields[10]), int(fields[11])
        if not min_mapq <= mapq < 255 or block_len < min_aln_len:
            continue
        tp = next((tag[5:] for tag in fields[12:] if tag.startswith(b"tp:A:")), b"P")
        if tp == b"P":
            offsets[name].append(offset)


def _contig_alignments(fh, offsets: Iterable[int], reference: bytes, keep_sv: bool) -> list[_Alignment]:
    alignments = []
    for offset in offsets:
        fh.seek(offset)
        alignments.append(_decode_alignment(_read_paf_fields(fh.readline()), reference, keep_sv))
    return alignments


def _snp_calls(reference: bytes, start: int, end: int, alignments: list[list[_Alignment]]):
    """Project sparse cs edits onto the union of candidate SNP positions."""
    ref = np.frombuffer(reference, dtype=np.uint8)
    mask = np.zeros(end - start, dtype=np.bool_)
    for hap in alignments:
        for aln in hap:
            ps, alts = aln.snp_positions, aln.snp_bases
            valid = (ps >= start) & (ps < end) & (alts != _MISSING) & (ref[ps] != _MISSING)
            mask[ps[valid] - start] = True
    positions = np.flatnonzero(mask) + start
    refs = ref[positions]
    calls = np.zeros((len(positions), len(alignments)), dtype=np.uint8)
    for j, hap in enumerate(alignments):
        for aln in hap:
            lo, hi = positions.searchsorted((aln.start, aln.end))
            if lo == hi:
                continue
            region = positions[lo:hi]
            observed = refs[lo:hi].copy()
            indices = region.searchsorted(aln.snp_positions)
            fits = indices < len(region)
            fits[fits] = region[indices[fits]] == aln.snp_positions[fits]
            observed[indices[fits]] = aln.snp_bases[fits]
            bounds = region.searchsorted(aln.unsupported_spans)
            for left, right in bounds[bounds[:, 0] < bounds[:, 1]]:
                observed[left:right] = _MISSING
            previous = calls[lo:hi, j]
            agree = (previous == 0) | (previous == observed)
            previous[:] = np.where(agree, observed, _MISSING)
    alt_mask = (calls != 0) & (calls != _MISSING) & (calls != refs[:, None])
    largest_alt = np.where(alt_mask, calls, 0).max(axis=1)
    smallest_alt = np.where(alt_mask, calls, 255).min(axis=1)
    biallelic = largest_alt == smallest_alt
    carriers = np.where(calls == refs[:, None], 0, np.where(calls == largest_alt[:, None], 1, 2))
    return (positions[biallelic], refs[biallelic], largest_alt[biallelic], carriers[biallelic],
            int(np.count_nonzero((largest_alt > 0) & ~biallelic)))


def _sv_rows(chrom: str, reference: bytes, start: int, end: int, alignments: list[list[_Alignment]],
             min_sv_len: int, max_sv_len: int):
    candidates: set[_Gap] = set()
    for hap in alignments:
        for aln in hap:
            for gap in aln.gaps:
                size = len(gap.sequence) if gap.op == "+" else gap.end - gap.start
                if start <= gap.start - 1 < end and gap.end <= end and gap.op in ("+", "-"):
                    if min_sv_len <= size <= max_sv_len:
                        candidates.add(gap)
    for gap in sorted(candidates, key=lambda g: (g.start, g.end, g.sequence)):
        pos, end_pos = gap.start, gap.end
        left, right = pos - _FLANK, end_pos + _FLANK
        if left < 0 or right > len(reference):
            continue
        left_ref = reference[left:pos + _FLANK]
        right_ref = reference[end_pos - _FLANK:right]
        alt_right = (gap.sequence + reference[end_pos:right])[:_FLANK]
        alt = reference[left:pos] + alt_right
        if any(set(w) - _BASES for w in (left_ref, right_ref, alt)) or alt in (left_ref, right_ref):
            continue
        row = []
        for hap in alignments:
            observed = set()
            for aln in hap:
                if left < aln.start or aln.end < right:
                    continue
                first = bisect_right(aln.gap_ends, left)
                last = bisect_left(aln.gap_starts, right, lo=first)
                if first == last:
                    observed.add(0)
                elif last == first + 1 and aln.gaps[first] == gap:
                    observed.add(1)
                else:
                    observed.add(2)
            row.append(observed.pop() if len(observed) == 1 else 2)
        if 1 not in row:
            continue
        svtype = "INS" if gap.op == "+" else "DEL"
        svlen = len(gap.sequence) if gap.op == "+" else pos - end_pos
        name = f"{chrom}_{pos}_{svtype}_{end_pos}"
        if gap.op == "+":
            name += "_" + hashlib.sha256(gap.sequence).hexdigest()[:16]
        definition = (name, chrom, pos, end_pos, svtype, svlen, chr(reference[pos - 1]),
                      left_ref.decode("ascii"), right_ref.decode("ascii"), alt.decode("ascii"))
        yield definition, row


def build_panel_from_pafs(
    ref_fa: str | Path,
    haplotype_pafs: Mapping[str, str | Path],
    out_prefix: str | Path,
    *,
    region: str | None = None,
    min_mapq: int = 20,
    min_aln_len: int = 10000,
    include_sv: bool = True,
    min_sv_len: int = 50,
    max_sv_len: int = 100000,
) -> dict[str, object]:
    """Build tables from existing uncompressed PAFs with short or long cs tags.

    SNPs are biallelic among consensus-mapped haplotypes. Conflicting maps,
    gaps and uncovered cells are NA. SVs identify exact gap alleles and use
    reference-defined 15+15 bp windows. Nearby incompatible gaps are treated
    as unknown. Empty or disabled SV sets produce no SV files. If the
    output prefix already has SV tables, use a new prefix for those runs.
    """
    if not 0 <= min_mapq < 255 or min_aln_len < 1 or not 1 <= min_sv_len <= max_sv_len:
        raise ValueError("Invalid alignment or SV length thresholds")
    t0 = time.perf_counter()
    named = _named_paths(haplotype_pafs)
    chrom, region_start, region_end = _region_bounds(region)
    prefix = Path(out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    paths = {kind: Path(f"{prefix}.{kind}.tsv") for kind in ("sites", "panel", "sv_sites", "sv_panel")}
    stats = dict(haplotypes=len(named), hap_names=list(named), alignments_kept=0,
                 sites_written=0, sv_sites_written=0, snp_multiallelic_dropped=0,
                 snp_na_cells=0, sv_na_cells=0)
    coding = ("0", "1", "NA")
    with tempfile.TemporaryDirectory(prefix=".build-panel-", dir=prefix.parent) as stage, ExitStack() as stack:
        files = [stack.enter_context(path.open("rb")) for path in named.values()]
        offsets = [_paf_offsets(fh, chrom, min_mapq, min_aln_len) for fh in files]
        draft = {kind: Path(stage) / path.name for kind, path in paths.items()}
        with ExitStack() as tables:
            def table(kind: str):
                return tables.enter_context(draft[kind].open("w", encoding="utf-8", newline="\n"))

            sites_out, panel_out = table("sites"), table("panel")
            col_header = "\t".join(named)
            panel_out.write(f"snp\t{col_header}\n")
            if include_sv:
                sv_out, sv_panel = table("sv_sites"), table("sv_panel")
                sv_out.write("id\tchrom\tpos\tend\tsvtype\tsvlen\tref\tref_left\tref_right\talt_junction\n")
                sv_panel.write(f"id\t{col_header}\n")
            found = False
            for name, ref in _fasta_contigs(Path(ref_fa), chrom):
                found = True
                end = len(ref) if region_end is None else region_end
                if not region_start < end <= len(ref):
                    raise ValueError(f"Region is outside reference contig {name!r}")
                alns = [_contig_alignments(fh, idx.pop(name, ()), ref, include_sv) for fh, idx in zip(files, offsets)]
                stats["alignments_kept"] += sum(map(len, alns))
                if not any(alns):
                    continue
                pos, refs, alts, calls, dropped = _snp_calls(ref, region_start, end, alns)
                stats["snp_multiallelic_dropped"] += dropped
                stats["snp_na_cells"] += int(np.count_nonzero(calls == 2))
                stats["sites_written"] += len(pos)
                for p, base, alt, carriers in zip(pos, refs, alts, calls):
                    pos1 = p + 1
                    sites_out.write(f"{name}\t{pos1}\t{chr(base)}\t{chr(alt)}\n")
                    panel_out.write(f"{name}_{pos1}\t" + "\t".join(coding[c] for c in carriers) + "\n")
                if include_sv and len(pos):
                    for definition, carriers in _sv_rows(name, ref, region_start, end, alns, min_sv_len, max_sv_len):
                        sv_out.write("\t".join(map(str, definition)) + "\n")
                        sv_panel.write(f"{definition[0]}\t" + "\t".join(coding[c] for c in carriers) + "\n")
                        stats["sv_sites_written"] += 1
                        stats["sv_na_cells"] += carriers.count(2)
                logger.info("[build-panel] %s: %d SNPs after %d mapped intervals", name, len(pos), sum(map(len, alns)))
            if not found:
                raise ValueError(f"Region {region!r} has no matching contig in {ref_fa}")
            absent = set().union(*(idx.keys() for idx in offsets))
            if absent:
                raise ValueError(f"PAF targets absent from reference: {', '.join(sorted(absent))}")
            if not stats["sites_written"]:
                raise ValueError("No usable biallelic SNPs were found in the selected reference region")
        if not stats["sv_sites_written"] and any(
            paths[kind].exists() or paths[kind].is_symlink() for kind in ("sv_sites", "sv_panel")
        ):
            raise FileExistsError(
                f"Output prefix {prefix} already has SV tables, but this run will not publish SV rows. "
                "Use a new output prefix."
            )
        for kind, path in paths.items():
            written = kind in ("sites", "panel") or stats["sv_sites_written"] > 0
            stats[kind + "_path"] = str(path) if written else None
            if written:
                draft[kind].replace(path)
    stats["elapsed_seconds"] = time.perf_counter() - t0
    logger.info("[build-panel] haplotypes=%d SNPs=%d SVs=%d elapsed=%s %s",
                stats["haplotypes"], stats["sites_written"], stats["sv_sites_written"],
                format_duration(stats["elapsed_seconds"]), format_rss(show_peak=True))
    return stats


def _run_minimap2(command: list[str], output: Path | None, error_log: Path) -> None:
    logger.debug("[build-panel] minimap2 command: %r", command)
    with ExitStack() as stack:
        err = stack.enter_context(error_log.open("wb"))
        out = stack.enter_context(output.open("wb")) if output else subprocess.DEVNULL
        try:
            subprocess.run(command, check=True, stdout=out, stderr=err)
        except subprocess.CalledProcessError as exc:
            err.flush()
            details = error_log.read_text(encoding="utf-8", errors="replace").splitlines()[-6:]
            raise RuntimeError("minimap2 failed: " + "\n".join(details)) from exc


def build_panel_from_assemblies(
    ref_fa: str | Path,
    haplotype_fastas: Mapping[str, str | Path] | Sequence[str | Path],
    out_prefix: str | Path,
    *,
    region: str | None = None,
    min_mapq: int = 20,
    min_aln_len: int = 10000,
    include_sv: bool = True,
    min_sv_len: int = 50,
    max_sv_len: int = 100000,
    threads: int = 4,
    minimap2_bin: str | Path | None = None,
    work_dir: str | Path | None = None,
) -> dict[str, object]:
    """Align one assembly per phased haplotype and build SNP/SV caller inputs.

    A mapping preserves user-provided haplotype names. A sequence of paths
    derives them from FASTA filenames. Region coordinates are 1-based and
    inclusive. Alignment uses the entire supplied reference to preserve
    competition between targets outside the output region.
    """
    start = time.perf_counter()
    named = _named_paths(haplotype_fastas)
    if not isinstance(threads, int) or threads < 1:
        raise ValueError("threads must be a positive integer")
    minimap2 = shutil.which(str(minimap2_bin) if minimap2_bin is not None else "minimap2")
    if not minimap2:
        raise FileNotFoundError(f"minimap2 executable not found: {minimap2_bin or 'minimap2'}")
    ref = Path(ref_fa).resolve(strict=True)
    if work_dir is not None:
        Path(work_dir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="build-panel-", dir=work_dir) as tmp:
        work = Path(tmp)
        index = work / "reference.mmi"
        _run_minimap2([minimap2, "-x", "asm20", "-t", str(threads), "-d", str(index), str(ref)],
                      None, work / "reference.log")
        pafs = {}
        for i, (name, fasta) in enumerate(named.items(), 1):
            pafs[name] = work / f"hap-{i}.paf"
            logger.info("[build-panel] Aligning haplotype %d/%d %s", i, len(named), name)
            _run_minimap2([minimap2, "-x", "asm20", "-c", "--cs=short", "--secondary=no", "-t", str(threads),
                           str(index), str(fasta.resolve(strict=True))], pafs[name], work / f"hap-{i}.log")
        stats = build_panel_from_pafs(
            ref, pafs, out_prefix, region=region, min_mapq=min_mapq, min_aln_len=min_aln_len,
            include_sv=include_sv, min_sv_len=min_sv_len, max_sv_len=max_sv_len,
        )
    stats["total_seconds"] = time.perf_counter() - start
    return stats

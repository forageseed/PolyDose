"""DEL/INS breakpoint counts and nearest-SNP carrier inference."""

from __future__ import annotations

import csv
import dataclasses
import gzip
import hashlib
import os
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Sequence

import numpy as np

from .kwin_runner import _stream_fastqs_to_stdin, find_kwin_binary
from .log import format_duration, get_logger

logger = get_logger("polydose.sv")


_SV_COLUMNS = ("chrom", "pos", "end", "svtype", "svlen", "ref_left", "ref_right", "alt_junction")
_UINT32_MAX = np.iinfo(np.uint32).max
_CACHE_FORMAT = "polydose-sv-1"
StatePrior = tuple[np.ndarray, np.ndarray]


@dataclasses.dataclass(frozen=True)
class SvSite:
    """VCF-anchored breakpoint definition with three forward-strand 30 bp windows."""

    chrom: str
    pos: int
    end: int
    svtype: str
    svlen: int
    id: str
    ref: str
    ref_left: str
    ref_right: str
    alt_junction: str


def _open_text(path: str | Path):
    op = gzip.open if str(path).endswith(".gz") else open
    return op(path, "rt", encoding="utf-8-sig", newline="")


def _table_lines(fh):
    return (line for line in fh if line.strip() and not line.lstrip().startswith("#"))


def _fasta_ref_bases(ref_fa: str | Path, sites: Sequence[SvSite]) -> list[str]:
    targets: dict[str, list[tuple[int, int]]] = {}
    for i, site in enumerate(sites):
        targets.setdefault(site.chrom, []).append((site.pos, i))
    for group in targets.values():
        group.sort()

    bases = [""] * len(sites)
    visited: set[str] = set()
    group: list[tuple[int, int]] = []
    chrom, offset, row = "", 0, 0

    def check_contig_bounds() -> None:
        if group and (row < len(group) or any(sites[i].end > offset for _, i in group)):
            raise ValueError(f"SV coordinate outside reference contig {chrom!r} in {ref_fa}")

    with _open_text(ref_fa) as fh:
        for line in fh:
            if line.startswith(">"):
                check_contig_bounds()
                header = line[1:].split()
                if not header:
                    raise ValueError(f"Empty contig name in {ref_fa}")
                chrom = header[0]
                group = targets.get(chrom, [])
                if group and chrom in visited:
                    raise ValueError(f"Duplicate reference contig {chrom!r} in {ref_fa}")
                if group:
                    visited.add(chrom)
                offset, row = 0, 0
            elif group:
                seq = "".join(line.split()).upper()
                while row < len(group) and group[row][0] <= offset + len(seq):
                    pos, i = group[row]
                    bases[i] = seq[pos - offset - 1]
                    row += 1
                offset += len(seq)

    check_contig_bounds()
    missing = targets.keys() - visited
    if missing:
        raise ValueError(f"SV contigs absent from {ref_fa}: {', '.join(sorted(missing))}")
    return bases


def load_sv_sites(path: str | Path, ref_fa: str | Path | None) -> list[SvSite]:
    """Load explicit breakpoint TSV windows. FASTA or a REF base at each POS is required."""
    sites: list[SvSite] = []
    ids: set[str] = set()
    with _open_text(path) as fh:
        reader = csv.DictReader(_table_lines(fh), delimiter="\t")
        fields = reader.fieldnames or []
        missing = set(_SV_COLUMNS) - set(fields)
        if missing or len(set(fields)) != len(fields):
            raise ValueError(f"Expected unique SV columns {', '.join(_SV_COLUMNS)} in {path}")
        for record in reader:
            where = f"{path}, table row {reader.line_num}"
            if None in record or any(record[key] is None for key in _SV_COLUMNS):
                raise ValueError(f"Invalid SV column count at {where}")
            try:
                chrom = record["chrom"].strip()
                pos = int(record["pos"])
                end = int(record["end"])
                svtype = record["svtype"].strip().upper()
                svlen = int(record["svlen"])
            except ValueError as exc:
                raise ValueError(f"Invalid SV coordinates at {where}") from exc
            if not chrom or any(c.isspace() or c in ",<>" for c in chrom):
                raise ValueError(f"Invalid chromosome name at {where}")
            deletion = svtype == "DEL" and pos < end and svlen == pos - end
            insertion = svtype == "INS" and pos == end and svlen > 0
            if pos < 1 or not (deletion or insertion):
                raise ValueError(f"Expected 1-based left-anchor DEL/INS coordinates and signed SVLEN at {where}")
            name = (record.get("id") or "").strip()
            if name in ("", "."):
                name = f"{chrom}_{pos}_{svtype}_{end}"
            if name in ids or any(c.isspace() or c == ";" for c in name):
                raise ValueError(f"Invalid or duplicate SV ID {name!r} at {where}")
            ids.add(name)
            windows = [record[key].strip().upper() for key in _SV_COLUMNS[-3:]]
            if any(len(w) != 30 or set(w) - set("ACGT") for w in windows):
                raise ValueError(f"Breakpoint windows must contain exactly 30 A/C/G/T bases at {where}")
            ref = (record.get("ref") or "").strip().upper()
            if ref and ref not in {"A", "C", "G", "T", "N"}:
                raise ValueError(f"Invalid REF base at {where}")
            sites.append(SvSite(chrom, pos, end, svtype, svlen, name, ref, *windows))

    if not sites:
        raise ValueError(f"No SV sites loaded from {path}")
    if ref_fa is None:
        if any(not site.ref for site in sites):
            raise ValueError("Provide --ref or a REF base in the 'ref' column for each SV")
        return sites
    refs = _fasta_ref_bases(ref_fa, sites)
    for site, ref in zip(sites, refs):
        if ref not in {"A", "C", "G", "T", "N"}:
            raise ValueError(f"Invalid REF base for {site.id} in {ref_fa}")
        if site.ref and site.ref != ref:
            raise ValueError(f"REF for {site.id} disagrees with {ref_fa}")
    return [dataclasses.replace(site, ref=ref) for site, ref in zip(sites, refs)]


def load_sv_panel(
    path: str | Path,
    sv_sites: Sequence[SvSite],
    hap_names: Sequence[str],
) -> np.ndarray:
    """Align a TSV of carrier probabilities to SV IDs and the SNP panel's haplotype names."""
    row_index = {site.id: i for i, site in enumerate(sv_sites)}
    carrier = np.full((len(sv_sites), len(hap_names)), np.nan, dtype=np.float32)
    seen: set[str] = set()
    with _open_text(path) as fh:
        reader = csv.reader(_table_lines(fh), delimiter="\t")
        head = next(reader, [])
        if len(head) < 2 or len(set(head[1:])) != len(head) - 1 or any(not name for name in head[1:]):
            raise ValueError(f"Expected unique haplotype names in the header of {path}")
        if len(set(hap_names)) != len(hap_names):
            raise ValueError("SNP panel haplotype names must be unique for SV calling")
        column_index = {hap: i for i, hap in enumerate(head[1:], 1)}
        matched_columns = [(i, column_index[hap]) for i, hap in enumerate(hap_names) if hap in column_index]
        if not matched_columns:
            raise ValueError(f"No SNP haplotype names match the SV panel {path}")
        for row in reader:
            if row[0] not in row_index:
                continue
            if len(row) != len(head) or row[0] in seen:
                raise ValueError(f"Invalid or duplicate row {row[0]!r} in {path}")
            seen.add(row[0])
            for dest, src in matched_columns:
                value = row[src].strip()
                if value.lower() in ("na", "nan", ".", ""):
                    continue
                probability = float(value)
                if not 0.0 <= probability <= 1.0:
                    raise ValueError(f"Invalid carrier probability for {row[0]} / {head[src]} in {path}")
                carrier[row_index[row[0]], dest] = probability
    if not seen:
        raise ValueError(f"No SV IDs match the panel {path}")
    return carrier


def sv_vcf_info(site: SvSite) -> str:
    """Return the SV-specific INFO fields for a symbolic DEL or INS."""
    return f"SVTYPE={site.svtype};END={site.end};SVLEN={site.svlen}"


def _signature(sv_sites: Sequence[SvSite]) -> str:
    digest = hashlib.sha256()
    for site in sv_sites:
        row = (site.id, *(str(getattr(site, c)) for c in _SV_COLUMNS))
        digest.update(("\t".join(row) + "\n").encode("utf-8"))
    return digest.hexdigest()


def _validate_counts(values: np.ndarray, size: int, field: str) -> np.ndarray:
    if (
        values.shape != (size,)
        or not np.issubdtype(values.dtype, np.integer)
        or np.any(values < 0)
        or np.any(values > _UINT32_MAX)
    ):
        raise ValueError(f"Invalid SV count array {field!r}")
    return values.astype(np.uint32, copy=False)


def load_sv_counts(
    path: str | Path,
    sv_sites: Sequence[SvSite],
    *,
    effective: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Load integer REF/ALT for VCF, or unrounded DEL REF support for inference."""
    with np.load(path, allow_pickle=False) as counts:
        if not np.array_equal(counts["ids"], [site.id for site in sv_sites]):
            raise ValueError(f"SV count IDs/order differ from the requested sites in {path}")
        if "signature" in counts and counts["signature"].item() != _signature(sv_sites):
            raise ValueError(f"SV breakpoint definitions differ from those used for {path}")
        ref = _validate_counts(counts["ref"], len(sv_sites), "ref")
        alt = _validate_counts(counts["alt"], len(sv_sites), "alt")
        if effective and "left" in counts and "right" in counts:
            left = _validate_counts(counts["left"], len(sv_sites), "left")
            right = _validate_counts(counts["right"], len(sv_sites), "right")
            is_del = np.fromiter((site.svtype == "DEL" for site in sv_sites), dtype=bool, count=len(sv_sites))
            ref = np.where(is_del, (left.astype(np.float64) + right) / 2.0, ref)
    return ref, alt


def _fastq_signature(paths: Sequence[Path], minq: int) -> str:
    files = []
    for path in paths:
        stat = path.stat()
        files.append((str(path.resolve()), stat.st_size, stat.st_mtime_ns))
    identity = (minq, files)
    return hashlib.sha256(repr(identity).encode("utf-8")).hexdigest()


def scan_sv_sample(
    sample: str,
    fq_paths: Sequence[str | Path],
    sv_sites: Sequence[SvSite],
    cache_dir: str | Path,
    *,
    kwin_bin: str | Path | None = None,
    kwin_threads: int = 1,
    minq: int = 20,
    force: bool = False,
) -> Path:
    """Run kwin's SV subcommand and atomically store counts in canonical SV table order."""
    if not sample or "/" in sample or "\\" in sample or sample in (".", ".."):
        raise ValueError(f"Invalid sample name {sample!r} for an SV count cache")
    if not sv_sites:
        raise ValueError("At least one SV is required for breakpoint counting")
    if not 0 <= minq <= 93 or not 1 <= kwin_threads <= 256:
        raise ValueError("SV counting needs minq in 0..93 and kwin_threads in 1..256")
    paths = [Path(p) for p in fq_paths]
    current_fastq_sig = _fastq_signature(paths, minq) if paths else None
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    out = cdir / f"{sample}.sv.counts.npz"
    if out.is_file() and (not force or not paths):
        try:
            load_sv_counts(out, sv_sites)
            if not paths:
                return out
            with np.load(out, allow_pickle=False) as cache:
                if (
                    "cache_format" in cache
                    and cache["cache_format"].item() == _CACHE_FORMAT
                    and "fastq_signature" in cache
                    and cache["fastq_signature"].item() == current_fastq_sig
                ):
                    return out
        except (KeyError, ValueError, OSError, zipfile.BadZipFile) as exc:
            if not paths:
                raise ValueError(f"Cannot reuse SV counts for {sample}: {exc}") from exc
    if not paths:
        raise FileNotFoundError(f"No FASTQs or cached SV counts for {sample} at {out}")
    bin_path = find_kwin_binary(kwin_bin)
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="polydose_sv_", dir=cdir) as tmp:
        root = Path(tmp)
        table = root / "sv.tsv"
        with table.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
            writer.writerow(("id", *_SV_COLUMNS))
            for site in sv_sites:
                writer.writerow((site.id, *(getattr(site, c) for c in _SV_COLUMNS)))
        cmd = [
            str(bin_path), "sv", "--sv-sites", str(table),
            "--minq", str(minq), "--threads", str(kwin_threads),
        ]
        with (
            tempfile.TemporaryFile(mode="w+b", dir=root) as stdout,
            tempfile.TemporaryFile(mode="w+b", dir=root) as stderr,
            subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr) as proc,
        ):
            assert proc.stdin is not None
            try:
                _stream_fastqs_to_stdin(paths, proc.stdin)
            except BrokenPipeError as exc:
                proc.wait()
                stderr.seek(0)
                raise RuntimeError(f"kwin SV input failed for {sample}: {stderr.read().decode(errors='replace')}") from exc
            if proc.wait() != 0:
                stderr.seek(0)
                raise RuntimeError(f"kwin SV failed for {sample}: {stderr.read().decode(errors='replace')}")
            stderr.seek(0)
            sv_stderr = stderr.read().decode(errors="replace").strip()
            if sv_stderr:
                logger.debug("[sv] kwin sv stderr (%s):\n%s", sample, sv_stderr)
            stdout.seek(0)
            header = stdout.readline().decode("utf-8").rstrip("\r\n")
            if header != "id\tref\talt\tleft\tright":
                raise RuntimeError(f"Unexpected kwin SV output header for {sample}: {header!r}")
            data = np.empty((len(sv_sites), 4), dtype=np.uint32)
            for i, site in enumerate(sv_sites):
                row = stdout.readline().decode("utf-8").rstrip("\r\n").split("\t")
                if len(row) != 5 or row[0] != site.id:
                    raise RuntimeError(f"kwin SV row {i + 1} differs from requested ID {site.id!r}")
                counts = [int(value) for value in row[1:]]
                if any(not 0 <= count <= _UINT32_MAX for count in counts):
                    raise OverflowError(f"kwin SV count exceeds uint32 for {site.id}")
                data[i] = counts
            if stdout.readline():
                raise RuntimeError(f"kwin SV returned additional site rows for {sample}")

        result = root / "counts.npz"
        np.savez_compressed(
            result, ref=data[:, 0], alt=data[:, 1], left=data[:, 2], right=data[:, 3],
            ids=np.asarray([site.id for site in sv_sites]), signature=_signature(sv_sites),
            cache_format=_CACHE_FORMAT, fastq_signature=current_fastq_sig,
        )
        os.replace(result, out)
        logger.info(
            "[sv] counted sample=%s sv_sites=%d elapsed=%s",
            sample,
            len(sv_sites),
            format_duration(time.perf_counter() - t0),
        )
    return out


def _initial_carriers(carrier: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    raw = np.asarray(carrier, dtype=np.float64)
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError("Expected a 1-D vector of SV carrier probabilities")
    known = ~np.isnan(raw)
    if np.any((raw[known] < 0) | (raw[known] > 1)):
        raise ValueError("SV carrier probabilities must be in [0, 1] or missing")
    mean = raw[known].mean() if known.any() else 0.5
    return np.where(known, raw, mean), known


def _prepare_state_priors(state_priors: Sequence[StatePrior], haps: int) -> tuple[list[StatePrior], int]:
    ploidy = 0
    priors: list[StatePrior] = []
    for states, weights in state_priors:
        states = np.asarray(states)
        weights = np.asarray(weights, dtype=np.float64)
        if states.ndim != 2 or not np.issubdtype(states.dtype, np.integer) or states.shape[1] == 0:
            raise ValueError("SV state prior must contain integer [states, ploidy] haplotype indices")
        if np.any(states < 0) or np.any(states >= haps):
            raise ValueError("SV state contains a haplotype outside the global SNP panel")
        if ploidy and states.shape[1] != ploidy:
            raise ValueError("All SV state priors must have the same ploidy")
        ploidy = states.shape[1]
        if weights.shape != (len(states),) or np.any(weights < 0) or not np.all(np.isfinite(weights)):
            raise ValueError("SV state weights must be finite nonnegative probabilities")
        total = weights.sum()
        if not np.isfinite(total) or not total > 0:
            raise ValueError("SV state prior must have positive finite total probability")
        if np.all(weights > 0):
            priors.append((states, weights / total))
        else:
            positive = weights > 0
            priors.append((states[positive], weights[positive] / total))
    if not priors:
        raise ValueError("At least one sample state prior is required")
    return priors, ploidy


def _log_dosage_likelihoods(ref: np.ndarray, alt: np.ndarray, n: int, ploidy: int, seq_err: float) -> np.ndarray:
    ref = np.asarray(ref, dtype=np.float64)
    alt = np.asarray(alt, dtype=np.float64)
    if ref.shape != (n,) or alt.shape != (n,):
        raise ValueError("SV REF/ALT count vectors must match the sample state priors")
    if np.any(ref < 0) or np.any(alt < 0) or not np.isfinite(ref).all() or not np.isfinite(alt).all():
        raise ValueError("SV REF/ALT counts must be finite and nonnegative")
    if not 0 < seq_err < 0.5:
        raise ValueError("SV sequencing error must be in (0, 0.5)")
    freq = seq_err + (1.0 - 2.0 * seq_err) * np.arange(ploidy + 1, dtype=np.float64) / ploidy
    return alt[:, None] * np.log(freq) + ref[:, None] * np.log1p(-freq)


def _dosage_prefixes(copy_prob: np.ndarray) -> list[np.ndarray]:
    """Poisson-binomial distributions after adding each copy, including the empty prefix."""
    n_states, ploidy = copy_prob.shape
    prefixes = [np.ones((n_states, 1), dtype=np.float64)]
    for j in range(ploidy):
        p = copy_prob[:, j : j + 1]
        prev = prefixes[-1]
        new = np.empty((n_states, j + 2), dtype=np.float64)
        new[:, :-1] = prev * (1.0 - p)
        new[:, -1] = 0.0
        new[:, 1:] += prev * p
        prefixes.append(new)
    return prefixes


def infer_sv_dosage(
    state_priors: Sequence[StatePrior],
    carrier: np.ndarray,
    ref: np.ndarray,
    alt: np.ndarray,
    *,
    seq_err: float = 0.01,
    use_reads: bool = True,
) -> np.ndarray:
    """Integrate the anchor's SNP state posterior and the SV breakpoint count likelihood."""
    probabilities, _ = _initial_carriers(carrier)
    priors, ploidy = _prepare_state_priors(state_priors, len(probabilities))
    ll = _log_dosage_likelihoods(ref, alt, len(priors), ploidy, seq_err) if use_reads else None
    post = np.zeros((len(priors), ploidy + 1), dtype=np.float32)
    for i, (states, weights) in enumerate(priors):
        conditional = _dosage_prefixes(probabilities[states])[-1]
        dosage_prior = np.sum(conditional * weights[:, None], axis=0)
        if ll is None:
            post[i] = dosage_prior / dosage_prior.sum()
        else:
            keep = dosage_prior > 0.0
            log_weights = np.log(dosage_prior[keep]) + ll[i, keep]
            scaled = np.exp(log_weights - log_weights.max())
            post[i, keep] = scaled / scaled.sum()
    return post


def _carrier_expectation(
    states: np.ndarray,
    weights: np.ndarray,
    carrier: np.ndarray,
    log_lik: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Expected ALT and total copies per haplotype conditional on this sample's breakpoint counts."""
    copy_prob = carrier[states]
    n_states, ploidy = states.shape
    prefixes = _dosage_prefixes(copy_prob)
    supported = np.any(prefixes[-1] > 0.0, axis=0)
    lik = np.zeros(ploidy + 1, dtype=np.float64)
    lik[supported] = np.exp(log_lik[supported] - log_lik[supported].max())
    tail = np.broadcast_to(lik, (n_states, ploidy + 1))
    expected = np.empty_like(copy_prob)
    for j in range(ploidy - 1, -1, -1):
        p = copy_prob[:, j : j + 1]
        alt_tail = tail[:, 1:]
        expected[:, j] = np.sum(prefixes[j] * alt_tail, axis=1) * p[:, 0]
        tail = tail[:, :-1] * (1.0 - p) + alt_tail * p

    state_joint = tail[:, 0] * weights
    evidence = state_joint.sum()
    labels = states.astype(np.intp, copy=False).ravel()
    den = np.bincount(labels, weights=np.repeat(state_joint / evidence, ploidy), minlength=len(carrier))
    num = np.bincount(labels, weights=(expected * (weights / evidence)[:, None]).ravel(), minlength=len(carrier))
    return num, den


def fit_sv_carriers(
    state_priors: Sequence[StatePrior],
    carrier: np.ndarray,
    ref: np.ndarray,
    alt: np.ndarray,
    *,
    mode: str = "all",
    iters: int = 20,
    seq_err: float = 0.01,
) -> np.ndarray:
    """Update SV carrier probabilities with an exact conditional E step and a copy-count M step."""
    initial, known = _initial_carriers(carrier)
    if mode not in ("none", "unknown", "all") or iters < 0:
        raise ValueError("SV EM needs mode none/unknown/all and a nonnegative iteration count")
    update = ~known if mode == "unknown" else np.ones_like(known)
    if mode == "none" or iters == 0 or not update.any():
        return initial.astype(np.float32)
    priors, ploidy = _prepare_state_priors(state_priors, len(initial))
    ll = _log_dosage_likelihoods(ref, alt, len(priors), ploidy, seq_err)
    covered = np.flatnonzero((np.asarray(ref) > 0) | (np.asarray(alt) > 0))
    if covered.size == 0:
        return initial.astype(np.float32)

    # Move free entries off 0 and 1 so a noisy panel cannot trap EM at a boundary.
    q = np.where(update, np.clip(initial, 0.1, 0.9), initial)
    observed = np.zeros_like(update)
    for _ in range(iters):
        num = np.zeros_like(q)
        den = np.zeros_like(q)
        for i in covered:
            states, weights = priors[i]
            n, d = _carrier_expectation(states, weights, q, ll[i])
            num += n
            den += d
        supported = update & (den > 1e-15)
        observed |= supported
        q_next = q.copy()
        q_next[supported] = np.clip(num[supported] / den[supported], 1e-6, 1.0 - 1e-6)
        if np.max(np.abs(q_next - q)) < 1e-6:
            q = q_next
            break
        q = q_next
    return np.where(observed, q, initial).astype(np.float32)

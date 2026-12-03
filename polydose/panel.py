"""Reference panel I/O, site loading, and phased VCF conversion."""
from __future__ import annotations

import dataclasses
import gzip
import os
import sys
from pathlib import Path
import time
from typing import Iterable, Sequence

import numpy as np

from .log import format_duration, get_logger

logger = get_logger("polydose.panel")


@dataclasses.dataclass
class Sites:
    """Sorted biallelic SNP sites across one or more chromosomes."""

    chroms: list[str]
    chrom_idx: np.ndarray
    pos: np.ndarray
    ref: list[str]
    alt: list[str]
    ids: list[str]
    chrom_slices: list[tuple[str, int, int]]

    def __len__(self) -> int:
        return len(self.pos)


def load_sites(path: str | Path) -> Sites:
    """Load `chrom pos ref alt` TSV (optional header), preserving chromosome order and sorting by pos/alt."""
    chrom_order: list[str] = []
    chrom_map: dict[str, int] = {}
    records: list[tuple[int, int, str, str]] = []

    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) < 4:
                continue
            try:
                pos1 = int(parts[1])
            except ValueError:
                if lineno == 0:
                    continue
                raise ValueError(f"Invalid position at line {lineno + 1} of {path}: {parts[1]}") from None
            chrom = parts[0]
            ci = chrom_map.get(chrom)
            if ci is None:
                ci = len(chrom_order)
                chrom_order.append(chrom)
                chrom_map[chrom] = ci
            records.append((ci, pos1, parts[2].upper(), parts[3].upper()))

    if not records:
        raise ValueError(f"No valid sites loaded from {path}")

    records.sort(key=lambda r: (r[0], r[1], r[3]))

    n = len(records)
    chrom_idx = np.empty(n, dtype=np.int32)
    pos = np.empty(n, dtype=np.int64)
    ref: list[str] = []
    alt: list[str] = []
    ids: list[str] = []
    seen_ids: set[str] = set()
    chrom_slices: list[tuple[str, int, int]] = []

    cur_ci = -1
    slice_start = 0
    for i, (ci, p1, r_base, a_base) in enumerate(records):
        chrom_idx[i] = ci
        pos[i] = p1
        ref.append(r_base)
        alt.append(a_base)
        cname = chrom_order[ci]
        sid = f"{cname}_{p1}"
        if sid in seen_ids:
            sid = f"{sid}_{a_base}"
        seen_ids.add(sid)
        ids.append(sid)
        if ci != cur_ci:
            if cur_ci >= 0:
                chrom_slices.append((chrom_order[cur_ci], slice_start, i))
            cur_ci = ci
            slice_start = i
    if cur_ci >= 0:
        chrom_slices.append((chrom_order[cur_ci], slice_start, n))

    return Sites(
        chroms=chrom_order,
        chrom_idx=chrom_idx,
        pos=pos,
        ref=ref,
        alt=alt,
        ids=ids,
        chrom_slices=chrom_slices,
    )


def write_sites_tsv(path: str | Path, sites: Sites) -> None:
    """Write a canonical headerless 4-column sites.tsv matching `Sites` ordering."""
    p = Path(path)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        for i in range(len(sites)):
            cname = sites.chroms[int(sites.chrom_idx[i])]
            fh.write(f"{cname}\t{int(sites.pos[i])}\t{sites.ref[i]}\t{sites.alt[i]}\n")
    os.replace(tmp, p)


def load_panel_matrix(path: str | Path, sites: Sites) -> tuple[np.ndarray, list[str]]:
    """Load a SNP x haplotype TSV (`0/1/NA` or continuous `q`) aligned to `sites.ids`."""
    id_to_row = {sid: i for i, sid in enumerate(sites.ids)}
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as fh:
        header_line = fh.readline()
        if not header_line:
            raise ValueError(f"Empty panel matrix file: {path}")
        hdr = header_line.rstrip("\r\n").split("\t")
        if len(hdr) < 2:
            raise ValueError(f"Expected >= 2 tab-separated columns in {path}")
        hap_names = hdr[1:]
        k = len(hap_names)
        mat = np.full((len(sites), k), np.nan, dtype=np.float32)
        matched = 0
        for line in fh:
            if not line.strip():
                continue
            parts = line.rstrip("\r\n").split("\t")
            row_idx = id_to_row.get(parts[0])
            if row_idx is None:
                continue
            if len(parts) - 1 != k:
                raise ValueError(f"Column count mismatch at {parts[0]} in {path}: expected {k}, got {len(parts) - 1}")
            matched += 1
            for j in range(k):
                val = parts[j + 1]
                if val in ("NA", "na", ".", ""):
                    continue
                mat[row_idx, j] = float(val)
    if matched == 0:
        raise ValueError(f"No site IDs from {path} matched {len(sites)} target sites")
    return mat, hap_names


def save_q_matrix(
    path: str | Path,
    q: np.ndarray,
    sites: Sites,
    hap_names: Sequence[str] | None = None,
) -> None:
    """Atomically write a continuous haplotype allele-probability matrix `q` to TSV."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    k = q.shape[1]
    cols = list(hap_names) if hap_names is not None else [f"h{j}" for j in range(k)]
    if len(cols) != k:
        raise ValueError(f"Expected {k} haplotype names, got {len(cols)}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("snp\t" + "\t".join(cols) + "\n")
        for i, sid in enumerate(sites.ids):
            vals = "\t".join(f"{float(v):.4f}" for v in q[i])
            fh.write(f"{sid}\t{vals}\n")
    os.replace(tmp, p)


def gt_alleles(gt: str) -> list[int | None]:
    """Parse one VCF GT entry as allele indices or None; unphased het genotypes become all None."""
    g = gt.split(":", 1)[0]
    phased = "/" not in g
    al = [None if x in (".", "") else int(x) for x in g.replace("/", "|").split("|")]
    if not phased and len(set(al)) > 1:
        return [None] * len(al)
    return al


def vcf_to_panel(
    vcf_path: str | Path,
    out_prefix: str | Path,
    region: str | None = None,
    samples: str | Sequence[str] | None = None,
    sites_filter: str | Path | None = None,
    keep_nested: bool = False,
    keep_monomorphic: bool = False,
) -> dict[str, object]:
    """Convert a phased VCF (e.g. PGGB / Minigraph-Cactus) to `<out>.panel.tsv` and `<out>.sites.tsv`."""
    t0 = time.perf_counter()
    chrom = start = end = None
    if region:
        chrom = region.split(":")[0]
        if ":" in region:
            s, e = region.split(":")[1].replace(",", "").split("-")
            start, end = int(s), int(e)

    keep_sites = None
    if sites_filter:
        keep_sites = set()
        with open(sites_filter, "r", encoding="utf-8") as fh:
            for line in fh:
                t = line.split()
                if len(t) >= 4:
                    keep_sites.add((t[0], int(t[1]), t[2].upper(), t[3].upper()))

    want_samples: list[str] | None = None
    if isinstance(samples, str):
        want_samples = [s for s in samples.split(",") if s]
    elif samples is not None:
        want_samples = list(samples)

    op = gzip.open if str(vcf_path).endswith(".gz") else open
    cols: list[tuple[str, int]] | None = None
    ploidy: dict[str, int] = {}
    rows: dict[tuple[str, int, str, str], list[int | None]] = {}
    order: list[tuple[str, int, str, str]] = []
    counts = dict(records=0, nested=0, not_snp=0, conflict=0)

    with op(vcf_path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.startswith("##"):
                continue
            t = line.rstrip("\r\n").split("\t")
            if line.startswith("#"):
                names = t[9:]
                want = want_samples if want_samples is not None else names
                missing = [s for s in want if s not in names]
                if missing:
                    raise SystemExit("samples not in the VCF: " + ",".join(missing))
                cols = [(s, 9 + names.index(s)) for s in want]
                continue
            if chrom is not None and (t[0] != chrom or (start is not None and not start <= int(t[1]) <= end)):
                continue
            counts["records"] += 1
            if not keep_nested and any(x.startswith("LV=") and x != "LV=0" for x in t[7].split(";")):
                counts["nested"] += 1
                continue
            ref = t[3].upper()
            alts = t[4].upper().split(",")
            if t[8].split(":")[0] != "GT":
                raise SystemExit("GT must be the first FORMAT field: " + line[:80])
            assert cols is not None
            gts = [gt_alleles(t[i]) for _, i in cols]
            for (s, _), g in zip(cols, gts):
                if ploidy.setdefault(s, len(g)) != len(g):
                    raise SystemExit(f"ploidy of {s} changes at {t[0]}:{t[1]}")
            for ai, alt in enumerate(alts, 1):
                if len(ref) != 1 or len(alt) != 1 or alt not in "ACGT" or ref not in "ACGT":
                    counts["not_snp"] += 1
                    continue
                key = (t[0], int(t[1]), ref, alt)
                if keep_sites is not None and key not in keep_sites:
                    continue
                row: list[int | None] = [
                    None if x is None else (1 if x == ai else (0 if x == 0 else None))
                    for g in gts
                    for x in g
                ]
                if key in rows:
                    old = rows[key]
                    for j, (p, q) in enumerate(zip(old, row)):
                        if p is None:
                            old[j] = q
                        elif q is not None and q != p:
                            old[j] = -1
                            counts["conflict"] += 1
                else:
                    rows[key] = row
                    order.append(key)

    if cols is None:
        raise SystemExit("no #CHROM header line")

    hap = [f"{s}_h{i}" for s, _ in cols for i in range(1, ploidy.get(s, 1) + 1)]
    order.sort(key=lambda k: (k[0], k[1], k[3]))
    kept = mono = 0
    seen: set[str] = set()
    out_str = str(out_prefix)
    Path(out_str).parent.mkdir(parents=True, exist_ok=True)
    with open(out_str + ".panel.tsv", "w", encoding="utf-8", newline="\n") as fp, open(
        out_str + ".sites.tsv", "w", encoding="utf-8", newline="\n"
    ) as fs:
        fp.write("snp\t" + "\t".join(hap) + "\n")
        for key in order:
            row = [None if x == -1 else x for x in rows[key]]
            if not keep_monomorphic and not any(x == 1 for x in row):
                mono += 1
                continue
            sid = f"{key[0]}_{key[1]}"
            if sid in seen:
                sid += "_" + key[3]
            seen.add(sid)
            kept += 1
            fp.write(sid + "\t" + "\t".join("NA" if x is None else f"{x:.1f}" for x in row) + "\n")
            fs.write(f"{key[0]}\t{key[1]}\t{key[2]}\t{key[3]}\n")

    stats = {
        **counts,
        "monomorphic_dropped": mono,
        "sites_written": kept,
        "haplotypes": len(hap),
        "samples": [(s, ploidy.get(s, 1)) for s, _ in cols],
        "panel_path": out_str + ".panel.tsv",
        "sites_path": out_str + ".sites.tsv",
    }
    logger.info(
        "[panel] records_read=%d nested_skipped=%d non_snp_skipped=%d conflicts=%d "
        "monomorphic_dropped=%d sites_written=%d haplotypes=%d (%s) elapsed=%s",
        counts["records"],
        counts["nested"],
        counts["not_snp"],
        counts["conflict"],
        mono,
        kept,
        len(hap),
        ", ".join(f"{s}:{p}" for s, p in stats["samples"]),
        format_duration(time.perf_counter() - t0),
    )
    return stats

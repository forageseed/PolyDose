"""Phase-block-aware reference panels from single-sample long-read polyploid phasing.

`polydose.panel.vcf_to_panel` assumes chromosome-scale phasing (PGGB, Minigraph-Cactus,
haplotype-resolved assemblies).  Read-based phasers such as ``whatshap polyphase`` and
``flopp`` phase only inside blocks: the haplotype order ``h1..hP`` of one block has no
relation to the order of the next block.  This module converts their output into a
PolyDose panel without inventing phase:

* phased genotypes inside a retained phase set keep exact per-copy alleles;
* unphased homozygous genotypes are kept (every copy carries the same allele);
* unphased heterozygous genotypes and heterozygous sites of short blocks become ``NA``;
* phase block boundaries are written to ``<out>.phase_blocks.{tsv,json}`` so the HMM
  can relax its switching rate where the copy labels of a sample are re-drawn
  (`apply_phase_block_breaks_to_rho`).
"""
from __future__ import annotations

import gzip
import json
import time
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from .log import format_duration, get_logger
from .panel import Sites

logger = get_logger("polydose.longread_panel")

PHASE_BLOCKS_VERSION = 1
DEFAULT_MIN_BLOCK_SITES = 5
DEFAULT_MIN_BLOCK_BP = 1000
DEFAULT_BREAK_RHO = 0.25
MAX_BREAK_RHO = 0.95

Key = tuple[str, int, str, str]
Copies = tuple[int | None, ...]


def _open_text(path: str | Path):
    return gzip.open(path, "rt", encoding="utf-8") if str(path).endswith(".gz") else open(path, "r", encoding="utf-8")


def _parse_region(region: str | None) -> tuple[str | None, int | None, int | None]:
    if not region:
        return None, None, None
    chrom, _, span = region.partition(":")
    if not span:
        return chrom, None, None
    start, end = span.replace(",", "").split("-")
    return chrom, int(start), int(end)


def parse_phased_gt(gt: str) -> tuple[list[int | None], bool]:
    """Split one GT string into allele indices and whether every separator is ``|``."""
    alleles = [None if x in (".", "") else int(x) for x in gt.replace("/", "|").split("|")]
    return alleles, "/" not in gt and len(alleles) > 1


# --------------------------------------------------------------------------- flopp


def read_flopp_haplotypes(path: str | Path) -> dict[str, list[list[tuple[int, list[int | None]]]]]:
    """Read flopp's haplotype block output as ``{contig: [block, ...]}``.

    A block is a list of ``(pos, alleles)``.  flopp writes ``**contig**`` before each
    block, one line ``<index>:<pos> a1 .. aP [support ...]`` per variant, and ``*****``
    after the block.  ``-1`` marks a copy with no read support.
    """
    out: dict[str, list[list[tuple[int, list[int | None]]]]] = {}
    block: list[tuple[int, list[int | None]]] | None = None
    with _open_text(path) as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if set(line) == {"*"}:
                block = None
                continue
            if line.startswith("**") and line.endswith("**"):
                block = []
                out.setdefault(line.strip("*").strip(), []).append(block)
                continue
            if block is None:
                raise ValueError(f"flopp variant line outside a **contig** block in {path}: {line[:60]}")
            tokens = line.split()
            pos = int(tokens[0].rsplit(":", 1)[-1])
            alleles: list[int | None] = []
            for tok in tokens[1:]:
                if ":" in tok or "|" in tok or tok == "NA":   # per-copy support columns follow
                    break
                value = int(tok)
                alleles.append(None if value < 0 else value)
            if not alleles:
                raise ValueError(f"flopp variant line without alleles in {path}: {line[:60]}")
            block.append((pos, alleles))
    return {contig: [b for b in blocks if b] for contig, blocks in out.items()}


def _flopp_calls(path: str | Path, max_gap_bp: int | None) -> dict[tuple[str, int], tuple[list[int | None], int]]:
    """Map ``(contig, pos)`` to ``(alleles, phase set)``; the phase set is the block's first position.

    flopp 0.2 writes one block per contig even where no read spans a gap, so `max_gap_bp`
    (longer than any read) splits a block between heterozygous variants that cannot be
    linked.  Homozygous variants carry no linkage and never open or extend a block.
    """
    calls: dict[tuple[str, int], tuple[list[int | None], int]] = {}
    for contig, blocks in read_flopp_haplotypes(path).items():
        for block in blocks:
            ps = prev = None
            for pos, alleles in block:
                if len({a for a in alleles if a is not None}) > 1:
                    if ps is None or (max_gap_bp is not None and prev is not None and pos - prev > max_gap_bp):
                        ps = pos
                    prev = pos
                calls[(contig, pos)] = (alleles, ps if ps is not None else pos)
    return calls


def flopp_to_phased_vcf(
    flopp_path: str | Path,
    vcf_path: str | Path,
    out_vcf: str | Path,
    sample: str | None = None,
    max_gap_bp: int | None = None,
) -> dict[str, int]:
    """Rewrite the VCF given to flopp as a phased VCF with ``GT`` and ``PS`` from flopp's blocks.

    Variants flopp did not phase completely keep their original (unphased) genotype.
    """
    calls = _flopp_calls(flopp_path, max_gap_bp)
    stats = dict(records=0, phased=0, incomplete=0)
    out_vcf = Path(out_vcf)
    out_vcf.parent.mkdir(parents=True, exist_ok=True)
    wrote_ps = False
    col = 9
    with _open_text(vcf_path) as fin, open(out_vcf, "w", encoding="utf-8", newline="\n") as fout:
        for line in fin:
            if line.startswith("##"):
                wrote_ps = wrote_ps or line.startswith("##FORMAT=<ID=PS,")
                fout.write(line)
                continue
            t = line.rstrip("\r\n").split("\t")
            if line.startswith("#"):
                if not wrote_ps:
                    fout.write('##FORMAT=<ID=PS,Number=1,Type=Integer,Description="Phase set identifier">\n')
                names = t[9:]
                if sample is not None:
                    if sample not in names:
                        raise SystemExit(f"sample {sample} is not in {vcf_path}")
                    col = 9 + names.index(sample)
                fout.write("\t".join(t[:9] + [t[col]]) + "\n")
                continue
            stats["records"] += 1
            fields = t[8].split(":")
            values = t[col].split(":")
            call = calls.get((t[0], int(t[1])))
            gt = values[fields.index("GT")]
            ps = "."
            if call is not None:
                alleles, block = call
                if all(a is not None for a in alleles):
                    gt, ps = "|".join(str(a) for a in alleles), str(block)
                    stats["phased"] += 1
                else:
                    stats["incomplete"] += 1
            fout.write("\t".join(t[:8] + ["GT:PS", f"{gt}:{ps}"]) + "\n")
    return stats


# ------------------------------------------------------------------ VCF -> panel


def _n50(lengths: Iterable[int]) -> int:
    ordered = sorted((int(x) for x in lengths), reverse=True)
    half = sum(ordered) / 2.0
    run = 0
    for length in ordered:
        run += length
        if run >= half:
            return length
    return 0


def phased_vcf_to_panel(
    vcf_path: str | Path,
    out_prefix: str | Path,
    region: str | None = None,
    samples: str | Sequence[str] | None = None,
    sites_filter: str | Path | None = None,
    min_block_sites: int = DEFAULT_MIN_BLOCK_SITES,
    min_block_bp: int = DEFAULT_MIN_BLOCK_BP,
    missing_ps: str = "mask",
    keep_monomorphic: bool = False,
    flopp_haplotypes: Mapping[str, str | Path] | None = None,
    flopp_max_gap_bp: int | None = None,
) -> dict[str, object]:
    """Convert a block-phased polyploid VCF into a PolyDose panel plus phase block metadata.

    The VCF may hold one or several samples of any ploidy (``whatshap polyphase`` output,
    several of them merged with ``bcftools merge``, or any VCF with ``GT`` and ``FORMAT/PS``).
    `flopp_haplotypes` maps a sample name to flopp's haplotype output; that sample then
    takes its phase from flopp and only REF/ALT and unphased genotypes from the VCF.

    `missing_ps` decides what a ``|`` heterozygous genotype without a ``PS`` value means:
    ``"mask"`` (default) treats it as unphased, ``"chrom"`` trusts it as one
    chromosome-wide block (assembly-derived VCFs).
    """
    if missing_ps not in {"mask", "chrom"}:
        raise ValueError("missing_ps must be 'mask' or 'chrom'")
    if min_block_sites < 1 or min_block_bp < 0:
        raise ValueError("min_block_sites must be >= 1 and min_block_bp >= 0")
    t0 = time.perf_counter()
    chrom_want, start, end = _parse_region(region)

    keep_sites: set[Key] | None = None
    if sites_filter:
        keep_sites = set()
        with open(sites_filter, "r", encoding="utf-8") as fh:
            for line in fh:
                p = line.split()
                if len(p) >= 4 and p[1].isdigit():
                    keep_sites.add((p[0], int(p[1]), p[2].upper(), p[3].upper()))

    want_samples: list[str] | None = None
    if isinstance(samples, str):
        want_samples = [s for s in samples.split(",") if s]
    elif samples is not None:
        want_samples = list(samples)

    flopp: dict[str, dict[tuple[str, int], tuple[list[int | None], int]]] = {
        name: _flopp_calls(path, flopp_max_gap_bp) for name, path in (flopp_haplotypes or {}).items()
    }

    cols: list[tuple[str, int]] | None = None
    ploidy: dict[str, int] = {}
    chrom_order: dict[str, int] = {}
    rows: dict[Key, list[Copies | None]] = {}
    # (sample index, chrom, phase set) -> positions and panel keys of its phased het records
    blocks: dict[tuple[int, str, str], dict[str, list]] = {}
    het_block: dict[Key, dict[int, str]] = {}
    counts = dict(records=0, not_snp=0, duplicate_records=0)
    per_sample: list[dict[str, int]] = []

    with _open_text(vcf_path) as fh:
        for line in fh:
            if line.startswith("##"):
                continue
            t = line.rstrip("\r\n").split("\t")
            if line.startswith("#"):
                names = t[9:]
                want = want_samples if want_samples is not None else names
                missing = [s for s in list(want) + list(flopp) if s not in names]
                if missing:
                    raise SystemExit("samples not in the VCF: " + ",".join(missing))
                cols = [(s, 9 + names.index(s)) for s in want]
                per_sample = [
                    dict(het_sites=0, phased_het=0, unphased_het_masked=0, phased_without_ps_masked=0,
                         missing_gt=0, flopp_genotype_mismatch=0)
                    for _ in cols
                ]
                continue
            if cols is None:
                raise SystemExit("no #CHROM header line")
            pos = int(t[1])
            if chrom_want is not None and (t[0] != chrom_want or (start is not None and not start <= pos <= end)):
                continue
            counts["records"] += 1
            ref = t[3].upper()
            alts = t[4].upper().split(",")
            snp_alts = [
                (ai, alt) for ai, alt in enumerate(alts, 1)
                if len(ref) == 1 and len(alt) == 1 and ref in "ACGT" and alt in "ACGT"
            ]
            counts["not_snp"] += len(alts) - len(snp_alts)
            keys = [(t[0], pos, ref, alt) for _, alt in snp_alts]
            if keep_sites is not None:
                kept = [(sa, k) for sa, k in zip(snp_alts, keys) if k in keep_sites]
                snp_alts, keys = [sa for sa, _ in kept], [k for _, k in kept]
            if not keys:
                continue
            chrom_order.setdefault(t[0], len(chrom_order))
            fmt = t[8].split(":")
            if "GT" not in fmt:
                raise SystemExit("FORMAT has no GT field: " + line[:80])
            gt_i = fmt.index("GT")
            ps_i = fmt.index("PS") if "PS" in fmt else None

            calls: list[tuple[list[int | None], str | None]] = []
            for si, (name, ci) in enumerate(cols):
                st = per_sample[si]
                values = t[ci].split(":")
                alleles, bar = parse_phased_gt(values[gt_i])
                ps = values[ps_i] if ps_i is not None and ps_i < len(values) and values[ps_i] not in (".", "") else None
                override = flopp.get(name, {}).get((t[0], pos))
                if override is not None:
                    # Only complete calls on both sides can disagree; flopp's -1 copies are just unsupported.
                    if None not in alleles and None not in override[0] and sorted(alleles) != sorted(override[0]):
                        st["flopp_genotype_mismatch"] += 1
                    alleles, bar, ps = list(override[0]), True, str(override[1])
                elif name in flopp:
                    bar, ps = False, None
                if any(a is None for a in alleles) and override is None:
                    st["missing_gt"] += 1
                    calls.append(([], None))
                    continue
                if ploidy.setdefault(name, len(alleles)) != len(alleles):
                    raise SystemExit(f"ploidy of {name} changes at {t[0]}:{pos}")
                known = {a for a in alleles if a is not None}
                if len(known) <= 1 and (override is None or None not in alleles):
                    calls.append((alleles, None))  # homozygous: every copy is known without phase
                    continue
                st["het_sites"] += 1
                if not bar:
                    st["unphased_het_masked"] += 1
                    calls.append(([], None))
                elif ps is None and missing_ps == "mask":
                    st["phased_without_ps_masked"] += 1
                    calls.append(([], None))
                else:
                    calls.append((alleles, ps if ps is not None else "chrom"))

            for (ai, _), key in zip(snp_alts, keys):
                row: list[Copies | None] = [
                    tuple(None if a is None else (1 if a == ai else (0 if a == 0 else None)) for a in alleles)
                    if alleles else None
                    for alleles, _ in calls
                ]
                if key in rows:
                    counts["duplicate_records"] += 1
                    rows[key] = [a if a == b else None for a, b in zip(rows[key], row)]
                    continue
                rows[key] = row
                for si, (alleles, ps) in enumerate(calls):
                    if ps is not None:
                        het_block.setdefault(key, {})[si] = ps
            for si, (alleles, ps) in enumerate(calls):
                if ps is not None:
                    block = blocks.setdefault((si, t[0], ps), {"pos": [], "keys": []})
                    block["pos"].append(pos)
                    block["keys"].extend(keys)

    if cols is None:
        raise SystemExit("no #CHROM header line")

    # Short blocks carry too little linkage to be worth a column of their own labels.
    kept_block: dict[tuple[int, str, str], bool] = {}
    short_masked = [0] * len(cols)
    for bid, block in blocks.items():
        n_sites = len(block["pos"])
        span = max(block["pos"]) - min(block["pos"]) + 1
        ok = n_sites >= min_block_sites and span >= min_block_bp
        kept_block[bid] = ok
        block["reason"] = "PASS" if ok else ("few_sites" if n_sites < min_block_sites else "short_span")
        if not ok:
            short_masked[bid[0]] += n_sites
            for key in block["keys"]:
                rows[key][bid[0]] = None

    names = [s for s, _ in cols]
    hap = [f"{s}_h{i}" for s in names for i in range(1, ploidy.get(s, 1) + 1)]
    order = sorted(rows, key=lambda k: (chrom_order[k[0]], k[1], k[3]))
    out_str = str(out_prefix)
    Path(out_str).parent.mkdir(parents=True, exist_ok=True)

    written = mono = 0
    seen: set[str] = set()
    known_sites = [0] * len(cols)
    block_sites: dict[tuple[int, str, str], list[int]] = {}
    last_block: dict[tuple[int, str], tuple[str, int, int]] = {}
    breaks: list[dict[str, object]] = []
    with open(out_str + ".panel.tsv", "w", encoding="utf-8", newline="\n") as fp, open(
        out_str + ".sites.tsv", "w", encoding="utf-8", newline="\n"
    ) as fs:
        fp.write("snp\t" + "\t".join(hap) + "\n")
        for key in order:
            flat: list[int | None] = []
            for name, entry in zip(names, rows[key]):
                flat.extend(entry if entry is not None else (None,) * ploidy.get(name, 1))
            if not keep_monomorphic and not any(x == 1 for x in flat):
                mono += 1
                continue
            sid = f"{key[0]}_{key[1]}"
            if sid in seen:
                sid += "_" + key[3]
            seen.add(sid)
            for si, entry in enumerate(rows[key]):
                known_sites[si] += entry is not None and any(x is not None for x in entry)
            for si, ps in het_block.get(key, {}).items():
                bid = (si, key[0], ps)
                if not kept_block[bid] or rows[key][si] is None:
                    continue
                span = block_sites.setdefault(bid, [written, written])
                span[1] = written
                prev = last_block.get((si, key[0]))
                if prev is not None and prev[0] != ps and prev[1] != written:
                    breaks.append({
                        "sample": names[si], "chrom": key[0], "pos": key[1], "site_index": written,
                        "site_id": sid, "prev_ps": prev[0], "ps": ps,
                        "prev_site_index": prev[1], "prev_pos": prev[2],
                    })
                last_block[(si, key[0])] = (ps, written, key[1])
            fp.write(sid + "\t" + "\t".join("NA" if x is None else f"{x:.1f}" for x in flat) + "\n")
            fs.write(f"{key[0]}\t{key[1]}\t{key[2]}\t{key[3]}\n")
            written += 1

    block_rows: list[dict[str, object]] = []
    for (si, chrom, ps), block in sorted(blocks.items(), key=lambda kv: (kv[0][0], chrom_order[kv[0][1]], min(kv[1]["pos"]))):
        first, last = block_sites.get((si, chrom, ps), (-1, -1))
        block_rows.append({
            "sample": names[si], "chrom": chrom, "ps": ps,
            "start_bp": min(block["pos"]), "end_bp": max(block["pos"]),
            "span_bp": max(block["pos"]) - min(block["pos"]) + 1, "n_het_sites": len(block["pos"]),
            "first_site_index": first, "last_site_index": last,
            "kept": int(kept_block[(si, chrom, ps)]), "filter": block["reason"],
        })
    columns = ["sample", "chrom", "ps", "start_bp", "end_bp", "span_bp", "n_het_sites",
               "first_site_index", "last_site_index", "kept", "filter"]
    with open(out_str + ".phase_blocks.tsv", "w", encoding="utf-8", newline="\n") as fb:
        fb.write("\t".join(columns) + "\n")
        for row in block_rows:
            fb.write("\t".join(str(row[c]) for c in columns) + "\n")

    sample_meta: dict[str, dict[str, object]] = {}
    for si, name in enumerate(names):
        mine = [b for b in block_rows if b["sample"] == name]
        kept = [b for b in mine if b["kept"]]
        st = per_sample[si]
        phased = sum(int(b["n_het_sites"]) for b in kept)
        sample_meta[name] = {
            "ploidy": ploidy.get(name, 1),
            "blocks_total": len(mine),
            "blocks_kept": len(kept),
            "block_n50_bp": _n50(int(b["span_bp"]) for b in kept),
            "block_n50_sites": _n50(int(b["n_het_sites"]) for b in kept),
            "het_sites": st["het_sites"],
            "phased_het_sites_kept": phased,
            "phased_het_fraction": round(phased / st["het_sites"], 6) if st["het_sites"] else 0.0,
            "unphased_het_masked": st["unphased_het_masked"],
            "phased_without_ps_masked": st["phased_without_ps_masked"],
            "short_block_het_masked": short_masked[si],
            "missing_gt": st["missing_gt"],
            "flopp_genotype_mismatch": st["flopp_genotype_mismatch"],
            "panel_known_sites": known_sites[si],
            "panel_known_fraction": round(known_sites[si] / written, 6) if written else 0.0,
            "breaks": sum(1 for b in breaks if b["sample"] == name),
        }

    meta: dict[str, object] = {
        "version": PHASE_BLOCKS_VERSION,
        "source_vcf": str(vcf_path),
        "params": {
            "region": region, "min_block_sites": min_block_sites, "min_block_bp": min_block_bp,
            "missing_ps": missing_ps, "keep_monomorphic": keep_monomorphic,
            "flopp_samples": sorted(flopp), "flopp_max_gap_bp": flopp_max_gap_bp,
        },
        "sites_written": written,
        "haplotypes": hap,
        "samples": sample_meta,
        "blocks": block_rows,
        "breaks": breaks,
    }
    with open(out_str + ".phase_blocks.json", "w", encoding="utf-8", newline="\n") as fj:
        json.dump(meta, fj, indent=1)
        fj.write("\n")

    stats: dict[str, object] = {
        **counts,
        "monomorphic_dropped": mono,
        "sites_written": written,
        "haplotypes": len(hap),
        "samples": [(s, ploidy.get(s, 1)) for s in names],
        "panel_path": out_str + ".panel.tsv",
        "sites_path": out_str + ".sites.tsv",
        "phase_blocks_tsv": out_str + ".phase_blocks.tsv",
        "phase_blocks_json": out_str + ".phase_blocks.json",
        "phase_blocks": meta,
    }
    logger.info(
        "[longread-panel] records=%d non_snp_skipped=%d sites_written=%d haplotypes=%d breaks=%d %s elapsed=%s",
        counts["records"], counts["not_snp"], written, len(hap), len(breaks),
        " ".join(
            f"{s}:blocks={m['blocks_kept']}/{m['blocks_total']},N50={m['block_n50_bp']},"
            f"phased_het={m['phased_het_fraction']:.3f},unphased_masked={m['unphased_het_masked']}"
            for s, m in sample_meta.items()
        ),
        format_duration(time.perf_counter() - t0),
    )
    return stats


# ------------------------------------------------------- phase breaks -> switching


def load_phase_blocks(path: str | Path) -> dict[str, object]:
    """Load ``<out>.phase_blocks.json``."""
    with open(path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    if meta.get("version") != PHASE_BLOCKS_VERSION:
        raise ValueError(f"Unsupported phase block metadata version in {path}: {meta.get('version')}")
    return meta


def phase_break_counts(sites: Sites, phase_blocks_meta: Mapping[str, object] | str | Path) -> np.ndarray:
    """Count, per site of `sites`, the panel samples whose copy labels are re-drawn on entering it.

    Breaks are located by chromosome and position, so `sites` may be any subset or
    superset of the panel's own sites: a break lands on the first site at or after the
    first heterozygous site of the new block.
    """
    meta = load_phase_blocks(phase_blocks_meta) if isinstance(phase_blocks_meta, (str, Path)) else phase_blocks_meta
    slices = {name: (s, e) for name, s, e in sites.chrom_slices}
    hit: set[tuple[int, str]] = set()
    for br in meta.get("breaks", []):  # type: ignore[union-attr]
        span = slices.get(str(br["chrom"]))
        if span is None:
            continue
        s, e = span
        i = s + int(np.searchsorted(sites.pos[s:e], int(br["pos"]), side="left"))
        if s < i < e:
            hit.add((i, str(br["sample"])))
    counts = np.zeros(len(sites), dtype=np.int32)
    for i, _ in hit:
        counts[i] += 1
    return counts


def _break_weight(n_breaking: np.ndarray, n_samples: int) -> np.ndarray:
    """Scale `break_rho` at each site by how much of the panel changes labels there (0..1).

    Uses concave scaling ``1 - (1 - f)^2`` where ``f = n_breaking / n_samples`` is the
    fraction of panel samples starting a new phase block.  This equals 0 when no sample
    breaks, 1 when every sample breaks, and gives a single breaking donor enough switching
    mass for multi-copy polyploid targets without destabilizing intact donors.
    """
    frac = np.clip(np.asarray(n_breaking, dtype=np.float64) / float(max(1, n_samples)), 0.0, 1.0)
    return 1.0 - (1.0 - frac) ** 2


def apply_phase_block_breaks_to_rho(
    sites: Sites,
    base_rho: np.ndarray,
    phase_blocks_meta: Mapping[str, object] | str | Path,
    break_rho: float = DEFAULT_BREAK_RHO,
) -> np.ndarray:
    """Raise the incoming switching probability at sites where panel phase blocks end.

    Entering a new phase block permutes the columns of that sample, so a copy that keeps
    following the same true haplotype has to change column there.  The boost is combined
    with the genetic rate as independent events, ``1 - (1 - rho) * (1 - break_rho * w)``,
    where ``w`` is `_break_weight`.  Sites that start a chromosome are left unchanged.
    """
    if not 0.0 <= break_rho <= 1.0:
        raise ValueError("break_rho must be in [0, 1]")
    rho = np.asarray(base_rho, dtype=np.float64)
    if rho.shape != (len(sites),):
        raise ValueError("base_rho must hold one switching probability per site")
    meta = load_phase_blocks(phase_blocks_meta) if isinstance(phase_blocks_meta, (str, Path)) else phase_blocks_meta
    counts = phase_break_counts(sites, meta)
    out = rho.copy()
    idx = np.flatnonzero(counts)
    if len(idx) and break_rho > 0.0:
        n_samples = max(1, len(meta.get("samples", {})))  # type: ignore[arg-type]
        w = np.clip(_break_weight(counts[idx], n_samples), 0.0, 1.0)
        out[idx] = np.minimum(1.0 - (1.0 - rho[idx]) * (1.0 - break_rho * w), np.maximum(rho[idx], MAX_BREAK_RHO))
    return out.astype(np.float32)

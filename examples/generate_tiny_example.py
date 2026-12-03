"""Generate a lightweight synthetic tetraploid cohort under examples/tiny_tetraploid/."""
from __future__ import annotations

import gzip
import io
from pathlib import Path

import numpy as np

_COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def _revcomp(seq: str) -> str:
    return seq.translate(_COMP)[::-1]


def _alt_base(ref: str) -> str:
    return {"A": "G", "C": "T", "G": "A", "T": "C"}[ref]


def _write_gzip_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding="utf-8", newline="\n") as fh:
                fh.write(text)


def generate_dataset(out_dir: Path, seed: int = 42) -> None:
    """Create a deterministic 2-chromosome, 100-SNP, 4-sample ~5x tetraploid dataset."""
    rng = np.random.default_rng(seed)
    bases = np.array(["A", "C", "G", "T"])
    chroms = ["chr1", "chr2"]
    chrom_len = 10_000
    n_snps_per_chr = 50
    n_haps = 4
    n_samples = 4
    ploidy = 4

    out_dir.mkdir(parents=True, exist_ok=True)
    fq_dir = out_dir / "fastq"
    fq_dir.mkdir(parents=True, exist_ok=True)

    ref_seqs = {c: "".join(bases[rng.integers(0, 4, size=chrom_len)]) for c in chroms}
    with open(out_dir / "ref.fa", "w", encoding="utf-8", newline="\n") as fh:
        for c in chroms:
            fh.write(f">{c}\n{ref_seqs[c]}\n")

    sites: list[tuple[str, int, str, str]] = []
    for c in chroms:
        positions = np.linspace(400, chrom_len - 400, n_snps_per_chr, dtype=int)
        for p in positions:
            r = ref_seqs[c][int(p) - 1]
            sites.append((c, int(p), r, _alt_base(r)))

    with open(out_dir / "sites.tsv", "w", encoding="utf-8", newline="\n") as fh:
        for c, p, r, a in sites:
            fh.write(f"{c}\t{p}\t{r}\t{a}\n")

    s_total = len(sites)
    founders = rng.integers(0, 2, size=(s_total, n_haps), dtype=np.int8)
    for i in range(s_total):
        if founders[i].sum() == 0:
            founders[i, int(rng.integers(0, n_haps))] = 1
        elif founders[i].sum() == n_haps:
            founders[i, int(rng.integers(0, n_haps))] = 0

    panel_lines = ["snp\t" + "\t".join(f"h{k + 1}" for k in range(n_haps))]
    for i, (c, p, _, _) in enumerate(sites):
        vals = [f"{founders[i, k]:.1f}" for k in range(n_haps)]
        panel_lines.append(f"{c}_{p}\t" + "\t".join(vals))
    with open(out_dir / "panel.tsv", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(panel_lines) + "\n")

    chr_offsets = {"chr1": (0, n_snps_per_chr), "chr2": (n_snps_per_chr, s_total)}
    founder_dna: dict[tuple[str, int], str] = {}
    for k in range(n_haps):
        for c in chroms:
            arr = list(ref_seqs[c])
            lo, hi = chr_offsets[c]
            for i in range(lo, hi):
                if founders[i, k] == 1:
                    _, p, _, a = sites[i]
                    arr[p - 1] = a
            founder_dna[(c, k)] = "".join(arr)

    sample_names = [f"sample_{j + 1:02d}" for j in range(n_samples)]
    true_dosages = np.zeros((s_total, n_samples), dtype=np.int32)
    manifest_rows = ["sample\tfq1\tfq2"]

    # ~5x paired-end coverage: 230 pairs * 220 bp / 10,000 bp ~= 5.06x per chromosome
    n_pairs_per_chr = 230
    q_str = "I" * 110
    for j, sname in enumerate(sample_names):
        copies_per_chr: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for c in chroms:
            lo, hi = chr_offsets[c]
            mid = (lo + hi) // 2
            c_left = rng.integers(0, n_haps, size=ploidy)
            c_right = c_left.copy()
            sw_copy = int(rng.integers(0, ploidy))
            other_haps = [h for h in range(n_haps) if h != int(c_left[sw_copy])]
            c_right[sw_copy] = int(rng.choice(other_haps))
            copies_per_chr[c] = (c_left, c_right)
            true_dosages[lo:mid, j] = founders[lo:mid, c_left].sum(1)
            true_dosages[mid:hi, j] = founders[mid:hi, c_right].sum(1)

        r1_lines: list[str] = []
        r2_lines: list[str] = []
        rid = 0
        for c in chroms:
            c_left, c_right = copies_per_chr[c]
            half_bp = chrom_len // 2
            for _ in range(n_pairs_per_chr):
                pos0 = int(rng.integers(100, chrom_len - 360))
                copy_idx = int(rng.integers(0, ploidy))
                hap_id = int(c_left[copy_idx] if (pos0 + 120) < half_bp else c_right[copy_idx])
                dna = founder_dna[(c, hap_id)]
                r1_seq = dna[pos0 : pos0 + 110]
                r2_seq = _revcomp(dna[pos0 + 130 : pos0 + 240])
                rid += 1
                rname = f"{sname}_r{rid}"
                r1_lines.append(f"@{rname}/1\n{r1_seq}\n+\n{q_str}\n")
                r2_lines.append(f"@{rname}/2\n{r2_seq}\n+\n{q_str}\n")

        _write_gzip_text(fq_dir / f"{sname}_R1.fq.gz", "".join(r1_lines))
        _write_gzip_text(fq_dir / f"{sname}_R2.fq.gz", "".join(r2_lines))
        manifest_rows.append(f"{sname}\tfastq/{sname}_R1.fq.gz\tfastq/{sname}_R2.fq.gz")

    with open(out_dir / "samples.tsv", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(manifest_rows) + "\n")

    truth_lines = ["chrom\tpos\t" + "\t".join(sample_names)]
    for i, (c, p, _, _) in enumerate(sites):
        truth_lines.append(f"{c}\t{p}\t" + "\t".join(str(int(x)) for x in true_dosages[i]))
    with open(out_dir / "truth_dosages.tsv", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(truth_lines) + "\n")


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "tiny_tetraploid"
    generate_dataset(out_dir)


if __name__ == "__main__":
    main()

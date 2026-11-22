"""End-to-end integration tests: FASTQ cohort -> kwin -> chunked EM -> multi-sample VCF."""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np

from polydose.cli import main as cli_main
from polydose.kwin_runner import find_kwin_binary

_COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def _revcomp(seq: str) -> str:
    return seq.translate(_COMP)[::-1]


def _alt_base(ref: str) -> str:
    return {"A": "G", "C": "T", "G": "A", "T": "C"}[ref]


def _simulate_cohort(tmp_path: Path, n_samples: int = 24, ploidy: int = 4) -> dict[str, object]:
    rng = np.random.default_rng(2026)
    bases = np.array(["A", "C", "G", "T"])
    chrom_len = 16000
    n_snps_per_chr = 60
    chroms = ["chr1", "chr2"]

    ref_seqs = {c: "".join(bases[rng.integers(0, 4, size=chrom_len)]) for c in chroms}
    ref_fa = tmp_path / "ref.fa"
    ref_fa.write_text("".join(f">{c}\n{ref_seqs[c]}\n" for c in chroms), encoding="utf-8")

    sites: list[tuple[str, int, str, str]] = []
    for c in chroms:
        positions = np.linspace(400, chrom_len - 400, n_snps_per_chr, dtype=int)
        for p in positions:
            r = ref_seqs[c][int(p) - 1]
            sites.append((c, int(p), r, _alt_base(r)))

    sites_tsv = tmp_path / "sites.tsv"
    sites_tsv.write_text("".join(f"{c}\t{p}\t{r}\t{a}\n" for c, p, r, a in sites), encoding="utf-8")

    # 5 founder haplotypes: panel knows H0..H3 (with 10% missing NA), H4 is unrepresented in panel
    s_total = len(sites)
    founders = rng.integers(0, 2, size=(s_total, 5)).astype(np.int8)
    for i in range(s_total):
        if founders[i].sum() == 0:
            founders[i, int(rng.integers(0, 5))] = 1
        elif founders[i].sum() == 5:
            founders[i, int(rng.integers(0, 5))] = 0

    panel_tsv = tmp_path / "panel.tsv"
    panel_lines = ["snp\t" + "\t".join(f"h{k + 1}" for k in range(4))]
    for i, (c, p, _, _) in enumerate(sites):
        vals = []
        for k in range(4):
            if rng.random() < 0.10:
                vals.append("NA")
            else:
                vals.append(f"{founders[i, k]:.1f}")
        panel_lines.append(f"{c}_{p}\t" + "\t".join(vals))
    panel_tsv.write_text("\n".join(panel_lines) + "\n", encoding="utf-8")

    # Pre-construct the 5 founder chromosome DNA strings for read sampling
    founder_dna: dict[tuple[str, int], str] = {}
    chr_offsets = {"chr1": (0, n_snps_per_chr), "chr2": (n_snps_per_chr, s_total)}
    for k in range(5):
        for c in chroms:
            arr = list(ref_seqs[c])
            lo, hi = chr_offsets[c]
            for i in range(lo, hi):
                if founders[i, k] == 1:
                    _, p, _, a = sites[i]
                    arr[p - 1] = a
            founder_dna[(c, k)] = "".join(arr)

    fq_dir = tmp_path / "fastq"
    fq_dir.mkdir()
    true_dosages = np.zeros((s_total, n_samples), dtype=np.int32)
    manifest_rows = ["sample\tfq1\tfq2"]

    # ~5x paired-end coverage across the two chromosomes (110 bp mates, ~240 bp insert)
    n_pairs_per_chr = 380
    for j in range(n_samples):
        sname = f"samp_{j:02d}"
        fq1 = fq_dir / f"{sname}_R1.fq.gz"
        fq2 = fq_dir / f"{sname}_R2.fq.gz"
        copies_per_chr = {}
        for c in chroms:
            lo, hi = chr_offsets[c]
            mid = (lo + hi) // 2
            c_left = rng.integers(0, 5, size=ploidy)
            c_right = rng.integers(0, 5, size=ploidy)
            copies_per_chr[c] = (c_left, c_right)
            true_dosages[lo:mid, j] = founders[lo:mid, c_left].sum(1)
            true_dosages[mid:hi, j] = founders[mid:hi, c_right].sum(1)

        with gzip.open(fq1, "wt", encoding="utf-8", newline="\n") as f1, gzip.open(
            fq2, "wt", encoding="utf-8", newline="\n"
        ) as f2:
            q_str = "I" * 110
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
                    f1.write(f"@{rname}/1\n{r1_seq}\n+\n{q_str}\n")
                    f2.write(f"@{rname}/2\n{r2_seq}\n+\n{q_str}\n")
        manifest_rows.append(f"{sname}\t{fq1}\t{fq2}")

    manifest = tmp_path / "samples.tsv"
    manifest.write_text("\n".join(manifest_rows) + "\n", encoding="utf-8")

    return {
        "ref_fa": ref_fa,
        "sites_tsv": sites_tsv,
        "panel_tsv": panel_tsv,
        "manifest": manifest,
        "true_dosages": true_dosages,
        "sample_names": [f"samp_{j:02d}" for j in range(n_samples)],
        "n_sites": s_total,
    }


def _parse_and_validate_vcf(vcf_path: Path, expected_samples: list[str], ploidy: int) -> tuple[np.ndarray, np.ndarray]:
    op = gzip.open if str(vcf_path).endswith(".gz") else open
    headers: list[str] = []
    cols: list[str] = []
    called_gt: list[list[int]] = []
    ds_mat: list[list[float]] = []

    with op(vcf_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("##"):
                headers.append(line.strip())
                continue
            if line.startswith("#CHROM"):
                cols = line.rstrip("\r\n").split("\t")[9:]
                continue
            parts = line.rstrip("\r\n").split("\t")
            assert len(parts) == 9 + len(expected_samples)
            assert parts[6] == "PASS"
            assert parts[8] == "GT:DS:GP:MP:AD:DP"
            info = dict(kv.split("=", 1) for kv in parts[7].split(";"))
            assert int(info["AN"]) == len(expected_samples) * ploidy
            af = float(info["AF"])
            dr2 = float(info["DR2"])
            assert 0.0 <= af <= 1.0
            assert 0.0 <= dr2 <= 1.0

            row_gt: list[int] = []
            row_ds: list[float] = []
            total_dp = 0
            total_ac = 0
            ns = 0
            for cell in parts[9:]:
                gt_s, ds_s, gp_s, mp_s, ad_s, dp_s = cell.split(":")
                alleles = [int(x) for x in gt_s.split("/")]
                assert len(alleles) == ploidy
                d_call = sum(alleles)
                gp = [float(x) for x in gp_s.split(",")]
                assert len(gp) == ploidy + 1
                assert abs(sum(gp) - 1.0) < 1e-2
                assert abs(gp[d_call] - max(gp)) <= 2e-4
                assert abs(float(mp_s) - max(gp)) < 1e-3
                exp_ds = sum(d * p for d, p in enumerate(gp))
                assert abs(float(ds_s) - exp_ds) < 1e-2
                ad_r, ad_a = (int(x) for x in ad_s.split(","))
                dp_v = int(dp_s)
                assert dp_v == ad_r + ad_a
                total_dp += dp_v
                total_ac += d_call
                if dp_v > 0:
                    ns += 1
                row_gt.append(d_call)
                row_ds.append(float(ds_s))
            assert int(info["DP"]) == total_dp
            assert int(info["AC"]) == total_ac
            assert int(info["NS"]) == ns
            called_gt.append(row_gt)
            ds_mat.append(row_ds)

    assert any(h.startswith("##fileformat=VCFv4.2") for h in headers)
    assert any(h.startswith("##contig=<ID=chr1,length=16000>") for h in headers)
    assert any(h.startswith("##contig=<ID=chr2,length=16000>") for h in headers)
    assert cols == expected_samples
    return np.asarray(called_gt, dtype=np.int32), np.asarray(ds_mat, dtype=np.float32)


def test_end_to_end_cohort_run_augment_and_denovo(tmp_path: Path) -> None:
    find_kwin_binary()
    sim = _simulate_cohort(tmp_path, n_samples=24, ploidy=4)
    work_dir = tmp_path / "work"
    vcf_aug = tmp_path / "cohort_augment.vcf.gz"

    # 1) End-to-end FASTQ -> kwin -> chunked EM augment (4 panel + 1 learned) -> joint VCF.gz
    #    Use chunk-size=35, overlap=15 and threads=2 to exercise chunk boundaries + Windows multiprocessing
    cli_main(
        [
            "run",
            "--ref",
            str(sim["ref_fa"]),
            "--sites",
            str(sim["sites_tsv"]),
            "--panel",
            str(sim["panel_tsv"]),
            "--samplesheet",
            str(sim["manifest"]),
            "--work-dir",
            str(work_dir),
            "--out",
            str(vcf_aug),
            "--ploidy",
            "4",
            "--em-mode",
            "augment",
            "--k-new",
            "1",
            "--em-iters",
            "6",
            "--chunk-size",
            "35",
            "--overlap",
            "15",
            "--batch-size",
            "4",
            "--threads",
            "2",
            "--jobs",
            "2",
            "--kwin-threads",
            "2",
        ]
    )

    assert vcf_aug.is_file()
    assert (work_dir / "panel_learned.q.tsv").is_file()
    gt_aug, ds_aug = _parse_and_validate_vcf(vcf_aug, sim["sample_names"], ploidy=4)
    assert gt_aug.shape == sim["true_dosages"].shape
    acc_aug = float((gt_aug == sim["true_dosages"]).mean())
    assert acc_aug > 0.85, f"Expected >0.85 dosage accuracy on cohort, got {acc_aug:.3f}"

    # 2) Resume EM + re-call from cached counts with sample-only manifest -> plain .vcf
    sample_only = tmp_path / "samples_only.tsv"
    sample_only.write_text("\n".join(sim["sample_names"]) + "\n", encoding="utf-8")
    q_resumed = tmp_path / "work" / "panel_learned.q.tsv"
    cli_main(
        [
            "learn",
            "--sites",
            str(sim["sites_tsv"]),
            "--samplesheet",
            str(sample_only),
            "--cache-dir",
            str(work_dir / "cache"),
            "--panel",
            str(sim["panel_tsv"]),
            "--mode",
            "augment",
            "--k-new",
            "1",
            "--iters",
            "2",
            "--em-max-samples",
            "16",
            "--resume",
            "--out",
            str(q_resumed),
            "--threads",
            "1",
        ]
    )
    vcf_plain = tmp_path / "cohort_recall.vcf"
    cli_main(
        [
            "call",
            "--ref",
            str(sim["ref_fa"]),
            "--sites",
            str(sim["sites_tsv"]),
            "--samplesheet",
            str(sample_only),
            "--cache-dir",
            str(work_dir / "cache"),
            "--panel",
            str(sim["panel_tsv"]),
            "--q",
            str(q_resumed),
            "--out",
            str(vcf_plain),
            "--chunk-size",
            "40",
            "--overlap",
            "15",
            "--threads",
            "1",
        ]
    )
    gt_recall, _ = _parse_and_validate_vcf(vcf_plain, sim["sample_names"], ploidy=4)
    assert float((gt_recall == sim["true_dosages"]).mean()) > 0.85

    # 3) Assembly-free denovo EM (no reference panel!) reusing cache
    q_denovo = tmp_path / "denovo.q.tsv"
    cli_main(
        [
            "learn",
            "--sites",
            str(sim["sites_tsv"]),
            "--samplesheet",
            str(sample_only),
            "--cache-dir",
            str(work_dir / "cache"),
            "--mode",
            "denovo",
            "--k-founders",
            "5",
            "--iters",
            "12",
            "--out",
            str(q_denovo),
            "--threads",
            "2",
        ]
    )
    vcf_denovo = tmp_path / "cohort_denovo.vcf.gz"
    cli_main(
        [
            "call",
            "--ref",
            str(sim["ref_fa"]),
            "--sites",
            str(sim["sites_tsv"]),
            "--samplesheet",
            str(sample_only),
            "--cache-dir",
            str(work_dir / "cache"),
            "--q",
            str(q_denovo),
            "--out",
            str(vcf_denovo),
            "--threads",
            "2",
        ]
    )
    gt_dn, _ = _parse_and_validate_vcf(vcf_denovo, sim["sample_names"], ploidy=4)
    acc_dn = float((gt_dn == sim["true_dosages"]).mean())

    # Compare against naive per-site read-ratio baseline on the exact same cached counts
    rr_calls = np.zeros_like(gt_dn)
    for j, sname in enumerate(sim["sample_names"]):
        with np.load(work_dir / "cache" / f"{sname}.counts.npz") as cd:
            rc = cd["ref"].astype(np.float64)
            ac = cd["alt"].astype(np.float64)
        dp = rc + ac
        ratio = np.where(dp > 0, 4.0 * ac / np.maximum(dp, 1.0), 0.0)
        rr_calls[:, j] = np.clip(np.rint(ratio), 0, 4).astype(np.int32)
    acc_rr = float((rr_calls == sim["true_dosages"]).mean())
    assert acc_dn > acc_rr + 0.10, f"Expected denovo ({acc_dn:.3f}) to beat read-ratio ({acc_rr:.3f}) by >0.10"
    assert acc_dn > 0.65, f"Expected >0.65 accuracy in denovo mode, got {acc_dn:.3f}"

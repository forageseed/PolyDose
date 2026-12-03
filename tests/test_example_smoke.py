"""Smoke test against the bundled examples/tiny_tetraploid dataset."""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np

from polydose.cli import main as cli_main

EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "examples" / "tiny_tetraploid"


def test_tiny_tetraploid_example_smoke(tmp_path: Path) -> None:
    out_vcf = tmp_path / "cohort.vcf.gz"
    work_dir = tmp_path / "work"

    cli_main(
        [
            "run",
            "--ref",
            str(EXAMPLE_DIR / "ref.fa"),
            "--sites",
            str(EXAMPLE_DIR / "sites.tsv"),
            "--panel",
            str(EXAMPLE_DIR / "panel.tsv"),
            "--samplesheet",
            str(EXAMPLE_DIR / "samples.tsv"),
            "--work-dir",
            str(work_dir),
            "--out",
            str(out_vcf),
            "--ploidy",
            "4",
            "--em-mode",
            "fixed",
            "--threads",
            "2",
            "--jobs",
            "1",
            "--kwin-threads",
            "2",
        ]
    )

    assert out_vcf.is_file() and out_vcf.stat().st_size > 0

    expected_samples = ["sample_01", "sample_02", "sample_03", "sample_04"]
    for sample in expected_samples:
        with np.load(work_dir / "cache" / f"{sample}.obs.npz") as obs:
            _, per_fragment = np.unique(obs["frag"], return_counts=True)
            assert np.any(per_fragment > 1), f"{sample} has no multi-SNP fragments"
    truth_rows: list[list[int]] = []
    with open(EXAMPLE_DIR / "truth_dosages.tsv", "r", encoding="utf-8") as fh:
        header = fh.readline().rstrip("\r\n").split("\t")
        assert header[2:] == expected_samples
        for line in fh:
            parts = line.rstrip("\r\n").split("\t")
            truth_rows.append([int(x) for x in parts[2:]])
    truth = np.asarray(truth_rows, dtype=np.int32)
    assert truth.shape == (100, 4)

    cols: list[str] = []
    called: list[list[int]] = []
    with gzip.open(out_vcf, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                cols = line.rstrip("\r\n").split("\t")[9:]
                continue
            parts = line.rstrip("\r\n").split("\t")
            assert len(parts) == 9 + len(expected_samples)
            assert parts[8] == "GT:DS:GP:MP:AD:DP"
            row_calls: list[int] = []
            for cell in parts[9:]:
                gt_s, _ds_s, gp_s, _mp_s, _ad_s, _dp_s = cell.split(":")
                alleles = [int(x) for x in gt_s.split("/")]
                assert len(alleles) == 4
                gp = [float(x) for x in gp_s.split(",")]
                assert len(gp) == 5
                assert abs(sum(gp) - 1.0) < 1e-2
                row_calls.append(sum(alleles))
            called.append(row_calls)

    assert cols == expected_samples
    called_arr = np.asarray(called, dtype=np.int32)
    assert called_arr.shape == (100, 4)

    acc = float((called_arr == truth).mean())
    assert acc >= 0.85, f"Tiny example hard-call accuracy too low: {acc:.3f}"

"""Tests for structured timestamped logging, CLI log flags, and summary TXT/JSON output."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from polydose.cli import main as cli_main
from polydose.cohort import joint_call_cohort
from polydose.log import configure_logging, get_logger
from polydose.panel import Sites

_TS_INFO_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \[INFO\] ", re.MULTILINE)
_TS_DEBUG_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \[DEBUG\] ", re.MULTILINE)


def _make_tiny_cohort(tmp_path: Path, n_sites: int = 80, n_samples: int = 3) -> dict[str, object]:
    rng = np.random.default_rng(77)
    chrom = "chr1"
    positions = np.arange(100, 100 + n_sites * 100, 100, dtype=np.int64)
    refs = ["A"] * n_sites
    alts = ["G"] * n_sites
    ids = [f"{chrom}_{p}" for p in positions]
    sites = Sites(
        chroms=[chrom],
        chrom_idx=np.zeros(n_sites, dtype=np.int32),
        pos=positions,
        ref=refs,
        alt=alts,
        ids=ids,
        chrom_slices=[(chrom, 0, n_sites)],
    )

    sites_tsv = tmp_path / "sites.tsv"
    sites_tsv.write_text(
        "".join(f"{chrom}\t{p}\tA\tG\n" for p in positions),
        encoding="utf-8",
    )

    k = 6
    panel = rng.integers(0, 2, size=(n_sites, k)).astype(np.float32)
    panel_tsv = tmp_path / "panel.tsv"
    lines = ["snp\t" + "\t".join(f"h{i + 1}" for i in range(k))]
    for i, sid in enumerate(ids):
        lines.append(sid + "\t" + "\t".join(f"{panel[i, j]:.1f}" for j in range(k)))
    panel_tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_map: dict[str, tuple[Path, Path | None]] = {}
    sample_names: list[str] = []
    sheet_rows = ["sample\tcounts"]
    for j in range(n_samples):
        name = f"s{j + 1}"
        sample_names.append(name)
        ref_cnt = rng.integers(1, 5, size=n_sites, dtype=np.uint32)
        alt_cnt = rng.integers(0, 4, size=n_sites, dtype=np.uint32)
        cpath = cache_dir / f"{name}.counts.npz"
        np.savez_compressed(cpath, ref=ref_cnt, alt=alt_cnt)
        (cache_dir / f"{name}.done").write_text(f"sites={n_sites}\n", encoding="utf-8")
        cache_map[name] = (cpath, None)
        sheet_rows.append(f"{name}\t{cpath}")

    samplesheet = tmp_path / "samples.tsv"
    samplesheet.write_text("\n".join(sheet_rows) + "\n", encoding="utf-8")
    return {
        "sites": sites,
        "sites_tsv": sites_tsv,
        "panel": panel,
        "panel_tsv": panel_tsv,
        "cache_dir": cache_dir,
        "cache_map": cache_map,
        "sample_names": sample_names,
        "samplesheet": samplesheet,
    }


def test_direct_library_call_emits_timestamped_logs_and_summaries(tmp_path: Path, capsys) -> None:
    configure_logging(level="INFO")
    data = _make_tiny_cohort(tmp_path, n_sites=80, n_samples=2)
    out_vcf = tmp_path / "direct.vcf"
    summary_json_path = tmp_path / "summary" / "direct_summary.json"
    summary_txt_path = tmp_path / "summary" / "direct_summary.txt"

    joint_call_cohort(
        sites=data["sites"],
        sample_names=data["sample_names"],
        cache_map=data["cache_map"],
        out_vcf_path=out_vcf,
        ploidy=4,
        panel_mat=data["panel"],
        chunk_size=40,
        overlap=10,
        nproc=1,
        batch_size=2,
        summary_json=summary_json_path,
        summary_txt=summary_txt_path,
    )

    out = capsys.readouterr().out
    assert _TS_INFO_RE.search(out)
    assert "[call] chr1  chunk 1/2" in out
    assert "[call] chr1  chunk 2/2" in out
    assert "sites/s" in out and "ETA " in out
    assert "prep " in out and "hmm " in out and "sv " in out and "write " in out
    assert "mean depth " in out and "covered " in out

    summary = json.loads(summary_json_path.read_text(encoding="utf-8"))
    assert summary["command"] == "call"
    assert summary["samples"] == 2
    assert summary["sites"] == 80
    assert set(summary["timings_s"]) == {"prep", "hmm", "sv", "write", "total"}
    assert set(summary["qc"]) == {"mean_depth", "covered_pct"}
    assert summary["backend"] in {"rust", "python"}

    txt_report = summary_txt_path.read_text(encoding="utf-8")
    assert "PolyDose Run Summary" in txt_report
    assert "[Cohort & Panel]" in txt_report
    assert "[Parameters]" in txt_report
    assert "[Data Quality]" in txt_report
    assert "[Runtime & Memory]" in txt_report
    assert "{" not in txt_report


def test_cli_log_txt_and_summary_txt_before_and_after_subcommand(tmp_path: Path, capsys) -> None:
    data = _make_tiny_cohort(tmp_path, n_sites=40, n_samples=2)
    log_before = tmp_path / "logs" / "before_log.txt"
    out_before = tmp_path / "before.vcf"
    summary_json_before = tmp_path / "before.summary.json"
    summary_txt_before = tmp_path / "before_summary.txt"

    cli_main([
        "--log-file", str(log_before),
        "call",
        "--sites", str(data["sites_tsv"]),
        "--samplesheet", str(data["samplesheet"]),
        "--cache-dir", str(data["cache_dir"]),
        "--panel", str(data["panel_tsv"]),
        "--out", str(out_before),
        "--chunk-size", "20",
        "--overlap", "5",
        "--threads", "1",
        "--summary-json", str(summary_json_before),
        "--summary-txt", str(summary_txt_before),
    ])
    stdout_before = capsys.readouterr().out
    assert _TS_INFO_RE.search(stdout_before)
    assert "[polydose] PolyDose " in stdout_before
    log_text_before = log_before.read_text(encoding="utf-8")
    assert _TS_INFO_RE.search(log_text_before)
    assert "[call] finished " in log_text_before
    assert json.loads(summary_json_before.read_text(encoding="utf-8"))["sites"] == 40
    txt_before = summary_txt_before.read_text(encoding="utf-8")
    assert "PolyDose Run Summary" in txt_before
    assert "SNP Sites" in txt_before and "40 (1 chrom)" in txt_before
    assert "{" not in txt_before

    log_after = tmp_path / "logs" / "after_log.txt"
    out_after = tmp_path / "after.vcf"
    cli_main([
        "call",
        "--sites", str(data["sites_tsv"]),
        "--samplesheet", str(data["samplesheet"]),
        "--cache-dir", str(data["cache_dir"]),
        "--panel", str(data["panel_tsv"]),
        "--out", str(out_after),
        "--chunk-size", "20",
        "--overlap", "5",
        "--threads", "1",
        "--log-file", str(log_after),
    ])
    capsys.readouterr()
    log_text_after = log_after.read_text(encoding="utf-8")
    assert _TS_INFO_RE.search(log_text_after)
    assert "[call] chr1  chunk 2/2" in log_text_after


def test_cli_quiet_and_verbose_levels(tmp_path: Path, capsys) -> None:
    data = _make_tiny_cohort(tmp_path, n_sites=30, n_samples=2)
    out_quiet = tmp_path / "quiet.vcf"
    cli_main([
        "call",
        "-q",
        "--sites", str(data["sites_tsv"]),
        "--samplesheet", str(data["samplesheet"]),
        "--cache-dir", str(data["cache_dir"]),
        "--panel", str(data["panel_tsv"]),
        "--out", str(out_quiet),
        "--threads", "1",
    ])
    quiet_out = capsys.readouterr().out
    assert "[INFO]" not in quiet_out

    log_dbg = tmp_path / "debug_log.txt"
    configure_logging(verbose=True, log_file=log_dbg)
    dbg_logger = get_logger("polydose.test")
    dbg_logger.debug("verbose probe message")
    configure_logging(level="INFO")
    dbg_out = capsys.readouterr().out
    assert _TS_DEBUG_RE.search(dbg_out)
    assert "verbose probe message" in log_dbg.read_text(encoding="utf-8")

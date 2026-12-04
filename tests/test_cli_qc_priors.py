"""Cohort QC and optional HMM priors through the production CLI."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from polydose import cohort
from polydose._hmm_rust import rust_priors_available
from polydose._inference import ChunkInference
from polydose.cli import main
from polydose.model_priors import load_genetic_map_rho
from polydose.panel import load_sites


def _vcf_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return [line.rstrip("\n").split("\t") for line in stream if not line.startswith("#")]


@pytest.fixture
def cohort_inputs(tmp_path):
    sites = tmp_path / "sites.tsv"
    panel = tmp_path / "panel.tsv"
    sheet = tmp_path / "samples.tsv"
    reference = tmp_path / "ref.fa"
    cache = tmp_path / "cache"
    cache.mkdir()
    positions = np.arange(100, 2500, 100)
    sites.write_text("".join(f"chr1\t{p}\tA\tG\n" for p in positions), encoding="ascii")
    matrix = np.array([[0, 1, i % 2, (i // 3) % 2] for i in range(len(positions))])
    panel.write_text(
        "snp\th1\th2\th3\th4\n" + "".join(
            f"chr1_{p}\t" + "\t".join(map(str, row)) + "\n" for p, row in zip(positions, matrix)
        ), encoding="ascii",
    )
    sheet.write_text("sample\ns1\ns2\n", encoding="ascii")
    reference.write_text(">chr1\n" + "A" * 2600 + "\n", encoding="ascii")
    for name, copy in (("s1", 0), ("s2", 2)):
        alt = np.full(len(positions), copy, dtype=np.uint32)
        ref = 4 - alt
        ref[8], alt[8] = 48, 32
        np.savez(cache / f"{name}.counts.npz", ref=ref, alt=alt)
        (cache / f"{name}.done").write_text(f"sites={len(positions)}\n", encoding="ascii")
    np.savez(
        cache / "s1.obs.npz", frag=[11, 11, 11, 21, 21], site=[7, 8, 9, 0, 1],
        allele=[0, 1, 0, 0, 0], qual=[35, 14, 40, 30, 25],
    )
    map_path = tmp_path / "map.tsv"
    map_path.write_text("chrom\tpos\tcM\nchr1\t100\t0\nchr1\t1000\t0.2\nchr1\t2400\t8\n", encoding="ascii")
    call = [
        "call", "--sites", str(sites), "--samplesheet", str(sheet), "--cache-dir", str(cache),
        "--panel", str(panel), "--threads", "1", "--hmm-engine", "python",
    ]
    return call, sites, panel, sheet, reference, cache, map_path


def test_qc_cli_logs_and_uses_custom_dr2(tmp_path, cohort_inputs):
    call, *_ = cohort_inputs
    raw, out = tmp_path / "raw.vcf", tmp_path / "qc.vcf.gz"
    main([*call, "--out", str(raw)])
    summary_dir, log = tmp_path / "qc-summaries", tmp_path / "qc.log"
    main([
        "qc", "--vcf", str(raw), "--out", str(out), "--ploidy", "4",
        "--min-dr2", "1", "--summary-dir", str(summary_dir), "--log-file", str(log),
    ])
    original, annotated = _vcf_rows(raw), _vcf_rows(out)
    assert len(original) == len(annotated) == 24
    assert [row[8:] for row in original] == [row[8:] for row in annotated]
    assert any("LowDR2" in row[6] for row in annotated)
    assert "NORM_DP=" in annotated[8][7]
    assert "CollapsedRepeat" in annotated[8][6]
    assert (summary_dir / "qc_summary.tsv").is_file()
    assert "PolyDose cohort QC" in (summary_dir / "qc_summary.txt").read_text()
    assert "[qc]" in log.read_text(encoding="utf-8")


def test_soft_depth_keeps_raw_counts_and_reuses_qc_call(tmp_path, cohort_inputs, monkeypatch):
    call, *_, cache, _ = cohort_inputs
    individual, count_batch = [], []
    sample_call, site_call = ChunkInference.call_sample, ChunkInference.call_sites

    def record_sample(self, alt, depth, xr, xs, rho, **kwargs):
        individual.append((alt.copy(), depth.copy(), kwargs["obs"], kwargs["qual"]))
        return sample_call(self, alt, depth, xr, xs, rho, **kwargs)

    def record_batch(self, alt, depth, panel, rho, **kwargs):
        count_batch.append(depth.copy())
        return site_call(self, alt, depth, panel, rho, **kwargs)

    monkeypatch.setattr(ChunkInference, "call_sample", record_sample)
    monkeypatch.setattr(ChunkInference, "call_sites", record_batch)
    out, summary, qc_dir = tmp_path / "soft.vcf.gz", tmp_path / "summary.json", tmp_path / "qc"
    tbi, csi = (Path(f"{out}.{suffix}") for suffix in ("tbi", "csi"))
    for index in (tbi, csi):
        index.write_text("stale", encoding="ascii")
    args = [*call, "--out", str(out), "--soft-depth", "--resume", "--cohort-qc",
            "--qc-summary-dir", str(qc_dir), "--summary-json", str(summary)]
    main([*args, "--collapsed-weight", "0"])

    assert len(individual) == len(count_batch) == 1
    alt, dp, obs, qual = individual[0]
    assert alt[8] == dp[8] == count_batch[0][8, 0] == 0
    assert dp[7] == dp[9] == count_batch[0][7, 0] == 4
    np.testing.assert_array_equal(obs[1], [7, 9, 0, 1])
    np.testing.assert_array_equal(qual, [35, 40, 30, 25])
    rows = _vcf_rows(out)
    assert [sample.split(":")[-2:] for sample in rows[8][9:]] == [["48,32", "80"]] * 2
    assert "CollapsedRepeat" in rows[8][6]
    assert (qc_dir / "qc_summary.txt").is_file()
    assert not csi.exists()
    if shutil.which("bgzip") and (tabix := shutil.which("tabix")):
        queried = subprocess.check_output([tabix, str(out), "chr1:900-900"], text=True)
        assert queried.splitlines() == ["\t".join(rows[8])]
        assert tbi.is_file()
    else:
        assert not tbi.exists()
    result = json.loads(summary.read_text())
    assert result["output"] == str(out)
    assert result["params"]["base_quality_samples"] == 1

    monkeypatch.setattr(cohort, "_run_call_batch", lambda _: pytest.fail("A verified chunk was rerun"))
    shard_hashes = {path.name: path.read_bytes() for path in (cache / "call_ckpt").glob("*.vcfbody")}
    main([*args, "--collapsed-weight", "0"])
    assert _vcf_rows(out) == rows
    assert json.loads(summary.read_text())["checkpoint"]["new_chunks"] == 0
    with pytest.raises(ValueError, match="fingerprint"):
        main([*args, "--collapsed-weight", "0.5"])
    assert {path.name: path.read_bytes() for path in (cache / "call_ckpt").glob("*.vcfbody")} == shard_hashes
    assert _vcf_rows(out) == rows


@pytest.mark.parametrize("model", ["local_lam", "genetic_map"])
def test_recombination_profiles_reach_call_and_bind_resume(tmp_path, cohort_inputs, monkeypatch, model):
    call, sites, _, _, _, cache, map_path = cohort_inputs
    observed = []
    site_call = ChunkInference.call_sites

    def record(self, alt, depth, panel, rho, **kwargs):
        observed.append(rho.copy())
        return site_call(self, alt, depth, panel, rho, **kwargs)

    monkeypatch.setattr(ChunkInference, "call_sites", record)
    if model == "local_lam":
        rates = np.linspace(0.0001, 0.0004, 24)
        monkeypatch.setattr(cohort, "estimate_local_lam_from_panel", lambda *_, **__: rates)
        expected = np.r_[0., -np.expm1(-100 * rates[1:])].astype(np.float32)
        options = ["--local-lam"]
    else:
        expected = load_genetic_map_rho(load_sites(sites), map_path)
        options = ["--genetic-map", str(map_path)]
    args = [*call, "--resume", "--out", str(tmp_path / "calls.vcf"), "--site-only"]
    main([*args, *options])
    np.testing.assert_allclose(observed[0], expected, atol=1e-8, rtol=0)
    manifest = (cache / "call_ckpt" / "manifest.json").read_bytes()
    if model == "genetic_map":
        map_path.write_text("chr1\t100\t0\nchr1\t2400\t20\n", encoding="ascii")
        retry = options
    else:
        retry = []
    with pytest.raises(ValueError, match="fingerprint"):
        main([*args, *retry])
    assert (cache / "call_ckpt" / "manifest.json").read_bytes() == manifest


def test_alpha_estimates_are_per_sample_and_used_by_learn(tmp_path, cohort_inputs, monkeypatch):
    call, sites, panel, sheet, _, cache, _ = cohort_inputs
    summary = tmp_path / "params.json"
    main([*call, "--estimate-alpha-ibd", "--summary-json", str(summary), "--out", str(tmp_path / "calls.vcf")])
    alphas = json.loads(summary.read_text())["params"]["alpha_ibd"]
    assert 0 <= alphas["s2"] < alphas["s1"] < 1

    trained = []
    em = ChunkInference.em

    def record(self, alt, depth, panel, rho, **kwargs):
        trained.append((kwargs.get("alpha_ibd"), kwargs.get("observations")))
        return em(self, alt, depth, panel, rho, **kwargs)

    monkeypatch.setattr(ChunkInference, "em", record)
    main([
        "learn", "--sites", str(sites), "--samplesheet", str(sheet), "--cache-dir", str(cache),
        "--panel", str(panel), "--out", str(tmp_path / "learned.tsv"), "--k-new", "1", "--iters", "1",
        "--local-lam", "--estimate-alpha-ibd", "--threads", "1", "--hmm-engine", "python",
    ])
    assert len(trained) == 2 and trained[0][0] > trained[1][0] >= 0
    assert len(trained[0][1][0]) == 4
    assert trained[1][1] == [None]


def test_run_configures_fixed_prior_and_qc(tmp_path, cohort_inputs):
    _, sites, panel, _, reference, cache, map_path = cohort_inputs
    out, summary = tmp_path / "run.vcf", tmp_path / "run.json"
    main([
        "run", "--ref", str(reference), "--sites", str(sites), "--panel", str(panel),
        "--counts", str(cache / "s1.counts.npz"), "--obs", str(cache / "s1.obs.npz"), "--sample", "s1",
        "--work-dir", str(tmp_path / "work"), "--out", str(out), "--summary-json", str(summary),
        "--genetic-map", str(map_path), "--alpha-ibd", "0.3", "--cohort-qc", "--soft-depth",
        "--em-mode", "augment", "--k-new", "1", "--em-iters", "1", "--threads", "1",
    ])
    result = json.loads(summary.read_text())
    if rust_priors_available():
        assert result["backend"] == "rust"
    assert result["params"]["recombination"] == "genetic_map"
    assert result["params"]["alpha_ibd"] == 0.3
    assert result["params"]["base_quality_samples"] == 1
    assert result["params"]["soft_depth"] is True
    assert "NORM_DP=" in _vcf_rows(out)[0][7]


def test_copy_prior_and_phred_contents_invalidate_call_checkpoint(tmp_path, cohort_inputs, monkeypatch):
    call, *_, cache, _ = cohort_inputs
    args = [*call, "--resume", "--out", str(tmp_path / "calls.vcf")]
    main([*args, "--alpha-ibd", "0.3"])
    manifest_path = cache / "call_ckpt" / "manifest.json"
    manifest = manifest_path.read_bytes()
    monkeypatch.setattr(cohort, "_run_call_batch", lambda _: pytest.fail("Accepted a changed checkpoint fingerprint"))
    with pytest.raises(ValueError, match="fingerprint"):
        main([*args, "--alpha-ibd", "0.5"])

    path = cache / "s1.obs.npz"
    with np.load(path) as version:
        arrays = {name: version[name] for name in version.files}
    arrays["qual"][0] += 1
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="fingerprint"):
        main([*args, "--alpha-ibd", "0.3"])
    assert manifest_path.read_bytes() == manifest


@pytest.mark.parametrize("flags", [
    ["--soft-depth", "--max-depth-ratio", "2"],
    ["--genetic-map", "map.tsv", "--local-lam"],
    ["--local-lam", "--lam", "0.002"],
    ["--genetic-map", "map.tsv", "--lam", "0.002"],
    ["--alpha-ibd", "0.3", "--estimate-alpha-ibd"],
])
def test_cli_rejects_conflicting_options(cohort_inputs, tmp_path, flags):
    call, *_ = cohort_inputs
    with pytest.raises(SystemExit) as raised:
        main([*call, "--out", str(tmp_path / "not-created.vcf"), *flags])
    assert raised.value.code == 2


def test_kwin_can_upgrade_legacy_cache_to_optional_phred(tmp_path):
    example = Path(__file__).resolve().parents[1] / "examples" / "tiny_tetraploid"
    argv = [
        "count", "--ref", str(example / "ref.fa"), "--sites", str(example / "sites.tsv"),
        "--panel", str(example / "panel.tsv"), "--samplesheet", str(example / "samples.tsv"),
        "--cache-dir", str(tmp_path), "--jobs", "1", "--kwin-threads", "1",
    ]
    main(argv)
    path = tmp_path / "sample_01.obs.npz"
    with np.load(path) as legacy:
        assert "qual" not in legacy.files
        original = {name: legacy[name] for name in legacy.files}
    main([*argv, "--base-qualities"])
    with np.load(path) as with_quality:
        for name, values in original.items():
            np.testing.assert_array_equal(with_quality[name], values)
        qual = with_quality["qual"]
        assert len(qual) == len(original["site"]) > 0
        assert np.isfinite(qual).all() and qual.min() >= 20

"""Verify denovo EM defaults to site counts while preserving fragment calling and opt-in overrides."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from polydose import cli, cohort
from polydose._inference import ChunkInference, InferenceOptions
from polydose.cohort import fit_cohort_panel
from polydose.panel import load_sites


def _make_cached_cohort(tmp_path: Path, n_samples: int = 2) -> tuple[object, Path, Path, dict[str, tuple[Path, Path]]]:
    ref_fa = tmp_path / "ref.fa"
    ref_fa.write_text(">chr1\n" + ("ACGT" * 60) + "\n", encoding="ascii")
    sites_tsv = tmp_path / "sites.tsv"
    sites_tsv.write_text("chr1\t40\tA\tG\nchr1\t100\tC\tT\nchr1\t160\tG\tA\n", encoding="ascii")
    sites = load_sites(sites_tsv)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    cache_map: dict[str, tuple[Path, Path]] = {}
    for idx in range(n_samples):
        name = f"s{idx + 1}"
        counts = cache_dir / f"{name}.counts.npz"
        obs = cache_dir / f"{name}.obs.npz"
        np.savez(counts, ref=np.array([4, 2, 3], dtype=np.uint32), alt=np.array([2, 4, 3], dtype=np.uint32))
        np.savez(
            obs,
            frag=np.repeat(np.arange(3, dtype=np.uint64), 3),
            site=np.tile(np.arange(3, dtype=np.uint32), 3),
            allele=np.array([0, 1, 0, 0, 1, 0, 1, 0, 1], dtype=np.uint8),
        )
        (cache_dir / f"{name}.done").write_text("sites=3\n", encoding="ascii")
        cache_map[name] = (counts, obs)
    return sites, sites_tsv, ref_fa, cache_map


def test_denovo_defaults_to_site_em_even_with_obs(tmp_path, monkeypatch):
    sites, _, _, cache_map = _make_cached_cohort(tmp_path)
    frag_calls = 0

    def spy_em_reads(self, observations, panel, rho, read_err):
        nonlocal frag_calls
        frag_calls += 1
        raise AssertionError("denovo default should not invoke fragment EM")

    monkeypatch.setattr(ChunkInference, "_em_reads", spy_em_reads)
    summary = tmp_path / "denovo_default.json"
    q, _ = fit_cohort_panel(
        sites=sites,
        sample_names=list(cache_map),
        cache_map=cache_map,
        out_q_path=tmp_path / "denovo.q.tsv",
        mode="denovo",
        k_founders=2,
        iters=1,
        nproc=1,
        inference_options=InferenceOptions(engine="python"),
        summary_json=summary,
    )
    assert q.shape == (3, 2)
    assert frag_calls == 0
    payload = json.loads(summary.read_text(encoding="utf-8"))
    assert payload["em_use_fragments"] is False
    assert payload["fragment_samples"] == 0


def test_denovo_explicit_em_fragments_true_uses_obs(tmp_path, monkeypatch):
    sites, _, _, cache_map = _make_cached_cohort(tmp_path)
    orig = ChunkInference._em_reads
    frag_calls = 0

    def spy_em_reads(self, observations, panel, rho, read_err):
        nonlocal frag_calls
        frag_calls += 1
        return orig(self, observations, panel, rho, read_err)

    monkeypatch.setattr(ChunkInference, "_em_reads", spy_em_reads)
    summary = tmp_path / "denovo_frag.json"
    fit_cohort_panel(
        sites=sites,
        sample_names=list(cache_map),
        cache_map=cache_map,
        out_q_path=tmp_path / "denovo_frag.q.tsv",
        mode="denovo",
        k_founders=2,
        iters=1,
        nproc=1,
        inference_options=InferenceOptions(engine="python"),
        em_use_fragments=True,
        summary_json=summary,
    )
    assert frag_calls == 2
    payload = json.loads(summary.read_text(encoding="utf-8"))
    assert payload["em_use_fragments"] is True
    assert payload["fragment_samples"] == 2


def test_augment_defaults_to_fragment_em_and_can_opt_out(tmp_path, monkeypatch):
    sites, _, _, cache_map = _make_cached_cohort(tmp_path)
    panel = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    orig = ChunkInference._em_reads
    frag_calls: list[int] = []

    def spy_em_reads(self, observations, panel_c, rho, read_err):
        frag_calls.append(1)
        return orig(self, observations, panel_c, rho, read_err)

    monkeypatch.setattr(ChunkInference, "_em_reads", spy_em_reads)

    s_default = tmp_path / "aug_default.json"
    fit_cohort_panel(
        sites=sites,
        sample_names=list(cache_map),
        cache_map=cache_map,
        out_q_path=tmp_path / "aug_default.q.tsv",
        mode="augment",
        panel_mat=panel,
        panel_hap_names=["h1", "h2"],
        k_new=1,
        iters=1,
        nproc=1,
        inference_options=InferenceOptions(engine="python"),
        summary_json=s_default,
    )
    assert len(frag_calls) == 2
    assert json.loads(s_default.read_text(encoding="utf-8"))["em_use_fragments"] is True
    assert json.loads(s_default.read_text(encoding="utf-8"))["fragment_samples"] == 2

    frag_calls.clear()
    s_no_frag = tmp_path / "aug_site.json"
    fit_cohort_panel(
        sites=sites,
        sample_names=list(cache_map),
        cache_map=cache_map,
        out_q_path=tmp_path / "aug_site.q.tsv",
        mode="augment",
        panel_mat=panel,
        panel_hap_names=["h1", "h2"],
        k_new=1,
        iters=1,
        nproc=1,
        inference_options=InferenceOptions(engine="python"),
        em_use_fragments=False,
        summary_json=s_no_frag,
    )
    assert len(frag_calls) == 0
    assert json.loads(s_no_frag.read_text(encoding="utf-8"))["em_use_fragments"] is False
    assert json.loads(s_no_frag.read_text(encoding="utf-8"))["fragment_samples"] == 0


def test_cli_learn_and_run_em_fragments_and_call_keeps_fragments(tmp_path, monkeypatch):
    _, sites_tsv, ref_fa, cache_map = _make_cached_cohort(tmp_path, n_samples=1)
    counts, obs = cache_map["s1"]
    sheet_tsv = tmp_path / "samples.tsv"
    sheet_tsv.write_text(f"sample\tcounts\ns1\t{counts}\n", encoding="ascii")
    panel_tsv = tmp_path / "panel.tsv"
    panel_tsv.write_text("snp\th1\th2\nchr1_40\t0\t1\nchr1_100\t1\t0\nchr1_160\t0\t1\n", encoding="ascii")

    orig_em = ChunkInference._em_reads
    em_calls = 0

    def spy_em(self, observations, panel_c, rho, read_err):
        nonlocal em_calls
        em_calls += 1
        return orig_em(self, observations, panel_c, rho, read_err)

    monkeypatch.setattr(ChunkInference, "_em_reads", spy_em)

    # 1. learn --mode augment --no-em-fragments opts out
    aug_sum = tmp_path / "learn_aug_no_frag.json"
    cli.main([
        "learn", "--sites", str(sites_tsv), "--panel", str(panel_tsv), "--samplesheet", str(sheet_tsv),
        "--cache-dir", str(counts.parent), "--mode", "augment", "--no-em-fragments", "--k-new", "1",
        "--iters", "1", "--threads", "1", "--hmm-engine", "python", "--out", str(tmp_path / "aug.q.tsv"),
        "--summary-json", str(aug_sum),
    ])
    assert em_calls == 0
    assert json.loads(aug_sum.read_text(encoding="utf-8"))["em_use_fragments"] is False

    # 2. run --em-mode denovo without --em-fragments uses site EM, while final call still uses fragments
    call_obs_seen: list[list[Path | None]] = []
    orig_joint_call = cohort.joint_call_cohort

    def spy_joint_call(*args, **kwargs):
        cmap = kwargs.get("cache_map") or args[2]
        call_obs_seen.append([cmap[k][1] for k in sorted(cmap)])
        return orig_joint_call(*args, **kwargs)

    monkeypatch.setattr(cli, "joint_call_cohort", spy_joint_call)
    run_sum = tmp_path / "run_denovo.json"
    cli.main([
        "run", "--ref", str(ref_fa), "--sites", str(sites_tsv), "--counts", str(counts), "--obs", str(obs),
        "--sample", "s1", "--work-dir", str(tmp_path / "work"), "--out", str(tmp_path / "out.vcf"),
        "--em-mode", "denovo", "--k-founders", "2", "--em-iters", "1", "--threads", "1",
        "--hmm-engine", "python", "--summary-json", str(run_sum),
    ])
    assert em_calls == 0
    assert call_obs_seen == [[obs]]
    assert json.loads(run_sum.read_text(encoding="utf-8"))["fragment_samples"] == 1

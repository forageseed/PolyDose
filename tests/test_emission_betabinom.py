"""Compatibility, stability and calibration of the polyploid count emission."""
from __future__ import annotations

import gzip
from itertools import count
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import betabinom

from polydose._hmm_rust import RustHMM
from polydose.cli import main as cli_main
from polydose.emission import (
    EmissionParams,
    calibration_metrics,
    cap_depth,
    count_evidence,
    dosage_likelihoods,
    estimate_emission_params,
    fit_copy_mismatch,
)
from polydose.hmm import _dosage_freq_logs


@pytest.mark.parametrize("ploidy", [2, 3, 4, 6, 8])
def test_zero_rho_reproduces_legacy_binomial(ploidy: int) -> None:
    rng = np.random.default_rng(902 + ploidy)
    depth = rng.integers(0, 110, size=(44, 3))
    alt = rng.binomial(depth, 0.41)
    lf, l1f = _dosage_freq_logs(ploidy, 0.01)
    ll = lf[None, :, None] * alt[:, None, :] + l1f[None, :, None] * (depth - alt)[:, None, :]
    expected = np.exp(ll - ll.max(axis=1, keepdims=True)).astype(np.float32)
    actual = dosage_likelihoods(alt, depth, ploidy)
    zero_rho = dosage_likelihoods(alt, depth, ploidy, params=EmissionParams("betabinom", 0.0))
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(zero_rho, actual)
    np.testing.assert_array_equal(dosage_likelihoods(alt[:, 0], depth[:, 0], ploidy), expected[:, :, 0])


def test_betabinom_matches_scipy_and_remains_finite() -> None:
    alt = np.array([0, 1, 5, 13])
    depth = np.array([0, 6, 10, 13])
    rho, bias = 0.05, 0.64
    p = 0.01 + np.arange(5) / 4.0 * 0.98
    p = p * bias / (p * bias + 1.0 - p)
    c = (1.0 - rho) / rho
    ll = betabinom.logpmf(alt[:, None], depth[:, None], p * c, (1.0 - p) * c)
    expected = np.exp(ll - ll.max(axis=1, keepdims=True))
    actual = dosage_likelihoods(alt, depth, 4, params=EmissionParams("betabinom", rho, bias))
    np.testing.assert_allclose(actual, expected, atol=1e-7)

    near_binomial = dosage_likelihoods(alt, depth, 4, params=EmissionParams("betabinom", 1e-12, bias))
    biased_binomial = dosage_likelihoods(alt, depth, 4, params=EmissionParams(ref_bias=bias))
    np.testing.assert_allclose(near_binomial, biased_binomial, atol=1e-7)
    extreme = dosage_likelihoods([500_000], [1_000_000], 4, params=EmissionParams("betabinom", rho))
    assert np.isfinite(extreme).all() and extreme.max() == 1.0
    endpoint = dosage_likelihoods([1], [2], 1, seq_err=0.0, params=EmissionParams("betabinom", rho))
    np.testing.assert_array_equal(endpoint, [[1.0, 1.0]])


def test_depth_cap_preserves_fraction_and_uses_sample_medians() -> None:
    depth = np.array([[0, 0], [4, 100], [7, 0], [70, 4000]], dtype=float)
    alt = depth * 0.37
    capped_alt, capped_dp = cap_depth(alt, depth, 2.0)
    np.testing.assert_allclose(capped_dp, [[0, 0], [4, 100], [7, 0], [14, 4000]])
    np.testing.assert_allclose(capped_alt, capped_dp * 0.37, atol=1e-14)
    capped_alt, capped_dp = cap_depth(alt, depth, 1.25, median_depth=[4, 80])
    np.testing.assert_allclose(capped_dp, [[0, 0], [4, 100], [5, 0], [5, 100]])
    np.testing.assert_allclose(capped_alt, capped_dp * 0.37, atol=1e-14)
    np.testing.assert_array_equal(cap_depth(alt[:, 0], depth[:, 0], None)[1], depth[:, 0])
    np.testing.assert_array_equal(cap_depth(np.zeros(5), np.zeros(5), 2.0)[1], np.zeros(5))


def _simulate_counts(
    rng: np.random.Generator,
    truth: np.ndarray,
    depth: np.ndarray,
    rho: float,
    bias: float,
) -> np.ndarray:
    p = 0.01 + truth / 4.0 * 0.98
    p = p * bias / (p * bias + 1.0 - p)
    concentration = (1.0 - rho) / rho
    site_p = rng.beta(p * concentration, (1.0 - p) * concentration)
    return rng.binomial(depth, site_p)


def test_cohort_moments_recover_simulated_bias_and_dispersion() -> None:
    rng = np.random.default_rng(28134)
    truth = rng.integers(0, 5, size=(7400, 3))
    depth = rng.integers(2, 13, size=truth.shape)
    alt = _simulate_counts(rng, truth, depth, 0.07, 0.61)
    rho, bias = estimate_emission_params(alt, depth, truth, 4)
    assert abs(rho - 0.07) < 0.02
    assert abs(bias - 0.61) < 0.06
    one_hot = (np.arange(5)[None, :, None] == truth[:, None, :]).astype(np.float32)
    np.testing.assert_allclose(estimate_emission_params(alt, depth, one_hot, 4), (rho, bias), atol=1e-14)
    assert estimate_emission_params(np.zeros(4), np.zeros(4), np.zeros(4), 4) == (0.0, 1.0)


def test_depth_guard_limits_evidence_from_extreme_repeats() -> None:
    params = EmissionParams("betabinom", 0.05, 0.65)
    alt = np.array([1, 2, 20, 80])
    depth = np.array([5, 10, 50, 200])
    a, d, likelihood = count_evidence(alt, depth, 4, params=params, max_depth_ratio=2, median_depth=5)
    capped = dosage_likelihoods(a, d, 4, params=params)
    np.testing.assert_array_equal(d, [5, 10, 10, 10])
    np.testing.assert_allclose(a / d, alt / depth)
    np.testing.assert_array_equal(likelihood[:2], capped[:2])
    np.testing.assert_allclose(likelihood[2], 0.8 + 0.2 * capped[2], atol=1e-7)
    np.testing.assert_allclose(likelihood[3], 0.95 + 0.05 * capped[3], atol=1e-7)
    assert np.ptp(likelihood[3]) < np.ptp(likelihood[2])


@pytest.mark.parametrize("true_theta", [0.0, 0.04])
def test_masked_count_likelihood_recovers_copy_mismatch(true_theta: float) -> None:
    rng = np.random.default_rng(60297)
    nominal = rng.integers(0, 5, size=6000)
    actual = rng.binomial(nominal, 1 - true_theta) + rng.binomial(4 - nominal, true_theta)
    depth = rng.integers(4, 12, size=len(actual))
    alt = _simulate_counts(rng, actual, depth, 0.05, 0.55)
    source = np.eye(5)[nominal]
    likelihoods = dosage_likelihoods(alt, depth, 4, params=EmissionParams("betabinom", 0.05, 0.55))

    fitted = fit_copy_mismatch(source, likelihoods, initial=0.02)
    assert abs(fitted - true_theta) < 0.005
    assert fit_copy_mismatch(source, np.ones_like(likelihoods), initial=0.02) == 0.02


def test_robust_emission_improves_contaminated_low_depth_calibration() -> None:
    rng = np.random.default_rng(82304)
    n = 18_000
    truth = rng.integers(0, 5, size=n)
    depth = rng.poisson(4.2, n)
    rho, bias = 0.05, 0.43
    alt = _simulate_counts(rng, truth, depth, rho, bias)
    contaminated = rng.random(n) < 0.05
    depth[contaminated] = rng.integers(65, 110, size=contaminated.sum())
    alt[contaminated] = rng.binomial(depth[contaminated], 0.25)

    # The same independent dosage hint represents the information from flanking
    # markers in both comparisons. It is wrong for seven percent of the sites.
    hint = truth.copy()
    incorrect_hint = rng.random(n) < 0.07
    hint[incorrect_hint] = (hint[incorrect_hint] + rng.integers(1, 5, size=incorrect_hint.sum())) % 5
    prior = np.full((n, 5), 0.07 / 4.0)
    prior[np.arange(n), hint] = 0.93

    def evaluate(a: np.ndarray, d: np.ndarray, params: EmissionParams) -> dict[str, float]:
        post = prior * dosage_likelihoods(a, d, 4, params=params)
        post /= post.sum(axis=1, keepdims=True)
        return calibration_metrics(post, truth)

    baseline = evaluate(alt, depth, EmissionParams())
    capped_alt, capped_depth = cap_depth(alt, depth, 2.0)
    robust = evaluate(capped_alt, capped_depth, EmissionParams("betabinom", rho, bias))
    assert robust["accuracy"] > baseline["accuracy"] + 0.01
    assert robust["ece"] < baseline["ece"] - 0.005
    assert robust["false_het_rate"] < baseline["false_het_rate"] - 0.005
    assert robust["brier"] < baseline["brier"]


def test_guarded_fragment_call_keeps_phase_and_filters_repeat_observations(tmp_path: Path, monkeypatch, capsys) -> None:
    # Marginal evidence at the two covered markers cannot distinguish 00/11
    # from 01/10. Only the fragment pairs identify the true copied haplotypes.
    # The final SNP in each block tests the resulting dosage without reads.
    blocks = 40
    panel = np.tile([[0, 0, 1, 1], [0, 1, 1, 0], [0, 1, 0, 1], [0, 0, 0, 1]], (blocks, 1))
    repeats = np.arange(1, len(panel), 20)
    true_dosage = panel[:, [0, 0, 3, 3]].sum(axis=1)
    rows = []
    fragment_ids = count()
    for start in range(0, len(panel), 4):
        for allele in (0, 1):
            fragment = next(fragment_ids)
            rows.append((fragment, start, allele))
            if start + 1 in repeats:
                rows.append((fragment, start + 1, 1))
            rows.append((fragment, start + 2, allele))
        if start + 1 in repeats:
            rows.extend((next(fragment_ids), start + 1, 1) for _ in range(58))
    frag, site, allele = np.asarray(rows).T
    depth = np.bincount(site, minlength=len(panel))
    alt = np.bincount(site, weights=allele, minlength=len(panel)).astype(np.uint32)
    counts_path = tmp_path / "sample.counts.npz"
    obs_path = tmp_path / "sample.obs.npz"
    np.savez(counts_path, ref=(depth - alt).astype(np.uint32), alt=alt)
    np.savez(obs_path, frag=frag, site=site, allele=allele)
    manifest = tmp_path / "samples.tsv"
    manifest.write_text(f"sample\tcounts\tobs\nsample\t{counts_path.name}\t{obs_path.name}\n", encoding="ascii")
    positions = 1 + 20 * np.arange(len(panel))
    sites_path = tmp_path / "sites.tsv"
    sites_path.write_text("".join(f"chr1\t{pos}\tA\tG\n" for pos in positions), encoding="ascii")
    panel_path = tmp_path / "panel.tsv"
    panel_path.write_text(
        "snp\th0\th1\th2\th3\n"
        + "".join(f"chr1_{pos}\t" + "\t".join(map(str, row)) + "\n" for pos, row in zip(positions, panel)),
        encoding="ascii",
    )

    observed = []
    native_reads = RustHMM.call_reads

    def record_reads(self, obs_frag, obs_site, obs_allele, *args, **kwargs):
        observed.append((obs_frag, obs_site, obs_allele, kwargs["likelihoods"]))
        return native_reads(self, obs_frag, obs_site, obs_allele, *args, **kwargs)

    monkeypatch.setattr(RustHMM, "call_reads", record_reads)
    command = [
        "call", "--sites", str(sites_path), "--panel", str(panel_path),
        "--samplesheet", str(manifest), "--cache-dir", str(tmp_path / "cache"),
        "--threads", "1", "--lam", "1e-5", "--hmm-engine", "rust",
        "--emission", "betabinom", "--emission-rho", "0.05",
    ]

    def call(name, *flags):
        path = tmp_path / f"{name}.vcf.gz"
        cli_main([*command, "--out", str(path), *flags])
        with gzip.open(path, "rt", encoding="ascii") as fh:
            fields = [line.split("\t")[9].split(":") for line in fh if not line.startswith("#")]
        np.testing.assert_array_equal([int(cell[-1]) for cell in fields], depth)
        return np.array([cell[0].split("/").count("1") for cell in fields])

    guarded = call("guarded", "--max-depth-ratio", "2.0")
    assert "backend=rust" in (guard_log := capsys.readouterr().out)
    assert "fragment_samples=1" in guard_log
    assert len(observed) == 1
    keep = ~np.isin(site, repeats)
    for actual, original in zip(observed[0][:3], (frag, site, allele)):
        np.testing.assert_array_equal(actual, original[keep])
    _, _, expected_likelihoods = count_evidence(
        alt, depth, 4, params=EmissionParams("betabinom", 0.05), max_depth_ratio=2.0,
    )
    np.testing.assert_array_equal(observed[0][3], expected_likelihoods)
    assert np.all(np.unique(observed[0][0], return_counts=True)[1] == 2)

    site_only = call("site-only", "--max-depth-ratio", "2.0", "--site-only")
    assert len(observed) == 1
    unguarded = call("unguarded")
    assert len(observed) == 2 and len(observed[-1][1]) == len(site)
    call("estimated-copy", "--max-depth-ratio", "2.0", "--estimate-copy-mismatch")
    assert len(observed) == 3 and len(observed[-1][1]) == int(keep.sum())

    heterozygous = (true_dosage > 0) & (true_dosage < 4)
    guard_accuracy = np.mean(guarded[heterozygous] == true_dosage[heterozygous])
    assert guard_accuracy >= 0.95
    assert guard_accuracy > np.mean(site_only[heterozygous] == true_dosage[heterozygous]) + 0.20
    assert np.all(guarded[repeats] == 0) and np.any(unguarded[repeats] != 0)


def test_copy_mismatch_estimation_handles_missing_panel_entries(tmp_path: Path) -> None:
    from polydose._inference import ChunkInference, InferenceOptions
    from polydose.cohort import _estimate_copy_mismatch_from_flanks
    from polydose.hmm import prepare_panel_arrays
    from polydose.panel import load_sites

    rng = np.random.default_rng(77123)
    n_sites, n_haps, n_samples = 240, 5, 4
    sites_path = tmp_path / "sites.tsv"
    sites_path.write_text(
        "".join(f"chr1\t{1 + 100 * i}\tA\tG\n" for i in range(n_sites)), encoding="ascii",
    )
    sites = load_sites(sites_path)
    panel = rng.integers(0, 2, size=(n_sites, n_haps)).astype(np.float32)
    # Give every SNP one NaN haplotype (never h0..h3 so copied haplotypes remain binary).
    panel[:, 4] = np.nan
    xr, xs = prepare_panel_arrays(q_mat=None, panel_mat=panel, theta=0.05)

    true_theta = 0.09
    paths = []
    for s in range(n_samples):
        copies = panel[:, rng.choice(4, size=4, replace=True)]
        nominal = copies.sum(axis=1).astype(np.int64)
        actual = rng.binomial(nominal, 1.0 - true_theta) + rng.binomial(4 - nominal, true_theta)
        dp = rng.integers(8, 16, size=n_sites)
        alt = rng.binomial(dp, 0.01 + 0.98 * actual / 4.0)
        p = tmp_path / f"s{s}.counts.npz"
        np.savez(p, ref=(dp - alt).astype(np.uint32), alt=alt.astype(np.uint32))
        paths.append(p)

    inf = ChunkInference(InferenceOptions(engine="rust", estimate_copy_mismatch=True), 4, 0.01, 0.05)
    fitted = _estimate_copy_mismatch_from_flanks(
        inf, sites, xr, xs, paths, lam=1e-4, theta=0.01, median_depths=None,
    )
    assert abs(fitted - true_theta) < 0.035
    assert fitted != pytest.approx(0.01)


def test_fragment_tempering_prevents_localized_burst_switch_and_matches_rust() -> None:
    from polydose.hmm import build_states, call_chunk_reads

    n, h, ploidy = 40, 4, 4
    # Copied haplotypes: (0, 0, 1, 2). Each 3-SNP flanking block has distinct haplotype patterns
    # ([1,0,0], [0,1,0], [0,0,1], [0,1,1]) so flanks uniquely anchor (0,0,1,2).
    # Zero-depth interior site 19 has panel[19]=[1,0,1,0] -> true dosage 3.
    # At burst sites [18, 20], panel=[0,1,0,1] gives true dosage 1 (AF=0.25), while a 25-read ALT
    # burst per site pulls un-tempered HMM to switch toward h3/h1 across [18..20], dragging site 19 < 3.
    panel = np.zeros((n, h), dtype=np.float32)
    for start in range(0, 18, 3):
        panel[start, 0] = 1.0
        panel[start + 1, 1] = 1.0
        panel[start + 2, 2] = 1.0
        panel[start + 1, 3] = 1.0
        panel[start + 2, 3] = 1.0
    for start in range(21, 39, 3):
        panel[start, 0] = 1.0
        panel[start + 1, 1] = 1.0
        panel[start + 2, 2] = 1.0
        panel[start + 1, 3] = 1.0
        panel[start + 2, 3] = 1.0
    panel[18, [1, 3]] = 1.0
    panel[19, [0, 2]] = 1.0
    panel[20, [1, 3]] = 1.0
    xr = np.where(panel > 0.5, 0.99, 0.01).astype(np.float32)
    xs = np.where(panel > 0.5, 0.95, 0.05).astype(np.float32)
    rho = np.full(n, 0.001, dtype=np.float32)
    rho[0] = 0.0

    rows = []
    fid = 0
    for start in (*range(0, 18, 3), *range(21, 39, 3)):
        for hap in (0, 0, 1, 2):
            for off in range(3):
                rows.append((fid, start + off, 1 if panel[start + off, hap] > 0.5 else 0))
            fid += 1
    # Localized discordant 25-read burst at each of [18, 20] (total 50 fragments pulling 2 -> 3).
    for s_idx in (18, 20):
        for _ in range(25):
            rows.append((fid, s_idx, 1))
            fid += 1
    frag, loc, allele = np.asarray(rows).T
    depth = np.bincount(loc, minlength=n).astype(np.float32)
    alt = np.bincount(loc, weights=allele, minlength=n).astype(np.float32)
    assert depth[19] == 0.0

    c, nt = build_states(h, ploidy)
    nmat = nt.T.tocsr()
    rust = RustHMM(h, ploidy)

    unt_py = call_chunk_reads(
        frag, loc, allele, alt, depth, xr, xs, rho, c, nt, nmat, ploidy, frag_rho=0.0,
    )
    unt_rs = rust.call_reads(frag, loc, allele, alt, depth, xr, xs, rho, frag_rho=0.0)
    np.testing.assert_allclose(unt_rs, unt_py, atol=1e-5, rtol=0.0)

    tmp_py = call_chunk_reads(
        frag, loc, allele, alt, depth, xr, xs, rho, c, nt, nmat, ploidy, frag_rho=0.25,
    )
    tmp_rs = rust.call_reads(frag, loc, allele, alt, depth, xr, xs, rho, frag_rho=0.25)
    np.testing.assert_allclose(tmp_rs, tmp_py, atol=1e-5, rtol=0.0)

    # Un-tempered HMM breaks across [18..20] and drags zero-depth site 19 down from dosage 3.
    # Tempered HMM (frag_rho=0.25) bounds the burst pull so site 19 retains dosage 3.
    assert unt_rs[19].argmax() < 3
    assert tmp_rs[19].argmax() == 3

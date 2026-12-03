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

"""Regression coverage for window selection and active multiset smoothing."""
from __future__ import annotations

import numpy as np
import pytest

from polydose import hmm_pruned
from polydose.hmm import build_hap_membership, build_states, call_chunk_site, em_chunk_batch
from polydose.hmm_pruned import call_chunk_pruned
from polydose.panel_select import select_chunk_haplotypes


def _mosaic_fixture(h, ploidy, n_sites, depth_mean, copies, seed):
    rng = np.random.default_rng(seed)
    haplotypes = rng.integers(0, 2, (n_sites, h), dtype=np.int8)
    copies = np.asarray(copies)
    left = haplotypes[: n_sites // 2, copies].sum(axis=1)
    after_switch = copies.copy()
    after_switch[0] = h - 1
    right = haplotypes[n_sites // 2 :, after_switch].sum(axis=1)
    truth = np.concatenate((left, right))
    depth = rng.poisson(depth_mean, n_sites)
    alt = rng.binomial(depth, 0.01 + 0.98 * truth / ploidy)
    panel = (0.05 + 0.90 * haplotypes).astype(np.float32)
    rho = np.full(n_sites, 0.002, dtype=np.float32)
    rho[0] = 0.0
    return panel, alt, depth, rho, truth


def test_panel_selection_preserves_distinct_patterns_and_column_mapping():
    unique = np.asarray([[0, 0, 1, 1], [1, 0, 1, 0], [1, 1, 0, 0]], dtype=np.float32)
    panel = np.tile(unique, (1, 5))
    alt, depth = np.array([0, 4, 2]), np.array([4, 4, 4])
    subpanel, columns = select_chunk_haplotypes(panel, alt, depth, ploidy=4, max_panel_haps=4)
    np.testing.assert_array_equal(subpanel, panel[:, columns])
    assert np.unique(subpanel, axis=1).shape[1] == 4
    _, repeated = select_chunk_haplotypes(panel, alt, depth, ploidy=4, max_panel_haps=4)
    np.testing.assert_array_equal(columns, repeated)


def test_large_panel_prescreen_keeps_dosage_accuracy():
    copies = [0, 5, 5, 14]
    panel, alt, depth, rho, truth = _mosaic_fixture(48, 4, 320, 5.0, copies, seed=81317)
    sub, cols = select_chunk_haplotypes(panel, alt, depth, ploidy=4, max_panel_haps=12)
    assert set(copies + [47]).issubset(set(cols))
    assert len(cols) == 12
    c, nt = build_states(12, 4)
    post = call_chunk_site(alt[:, None], depth[:, None], sub, rho, c, nt, nt.T.tocsr())
    assert np.mean(post[:, :, 0].argmax(axis=1) == truth) >= 0.88


def test_wide_beam_matches_exact_smoothing_and_em(monkeypatch):
    rng = np.random.default_rng(4782)
    h, ploidy, n_sites = 5, 3, 48
    panel = rng.uniform(0.05, 0.95, size=(n_sites, h)).astype(np.float32)
    depth = rng.poisson(5, n_sites)
    alt = rng.binomial(depth, 0.36)
    rho = rng.uniform(0.0, 0.15, n_sites).astype(np.float32)
    c, nt = build_states(h, ploidy)
    expected = call_chunk_site(
        alt[:, None], depth[:, None], panel, rho, c, nt, nt.T.tocsr(), ploidy=ploidy,
    )[:, :, 0]
    expected_num, expected_den = em_chunk_batch(
        alt[:, None], depth[:, None], panel, rho, c, nt, nt.T.tocsr(),
        build_hap_membership(c, h, ploidy), ploidy=ploidy,
    )
    captured = {0: None, n_sites - 1: None}
    kwargs = dict(beam_max_states=len(c), beam_mass=1.0, state_posteriors=captured, collect_em=True)
    post, num, den = call_chunk_pruned(alt, depth, panel, rho, ploidy, **kwargs)
    np.testing.assert_allclose(post, expected, atol=1e-6, rtol=0)
    np.testing.assert_allclose(num, expected_num, atol=1e-5, rtol=0)
    np.testing.assert_allclose(den, expected_den, atol=1e-5, rtol=0)
    for states, posterior in captured.values():
        assert len(states) == len(c)
        assert np.all(states[:, 1:] >= states[:, :-1])
        np.testing.assert_allclose(posterior.sum(), 1.0, atol=1e-12)
    monkeypatch.setattr(hmm_pruned, "_FRAME_BUDGET", 1)
    replay = call_chunk_pruned(alt, depth, panel, rho, ploidy, **kwargs)
    for after, before in zip(replay, (post, num, den)):
        np.testing.assert_array_equal(after, before)


@pytest.mark.parametrize(
    ("h", "ploidy", "copies", "theoretical"),
    [
        (16, 6, [0, 1, 1, 3, 4, 7], 54264),
        (12, 8, [0, 1, 1, 3, 4, 7, 7, 10], 75582),
    ],
)
def test_high_ploidy_active_states_improve_over_read_ratio(h, ploidy, copies, theoretical):
    panel, alt, depth, rho, truth = _mosaic_fixture(h, ploidy, 224, 4.6, copies, seed=6800 + ploidy)
    stats = {}
    post = call_chunk_pruned(alt, depth, panel, rho, ploidy, beam_max_states=512, stats=stats)
    assert np.all(np.isfinite(post))
    np.testing.assert_allclose(post.sum(axis=1), 1.0, atol=1e-6, rtol=0)
    assert stats["total_states"] == theoretical
    assert 0.0 < stats["mean_states"] <= stats["peak_states"] <= 512
    assert stats["peak_candidates"] < theoretical
    ratio = np.rint(ploidy * alt / np.maximum(depth, 1))
    assert np.mean(post.argmax(axis=1) == truth) >= np.mean(ratio == truth) + 0.15


def test_pruned_external_likelihood_and_extreme_depth_are_finite():
    panel = np.array([[0.0], [1.0], [0.0]])
    depth = np.array([1e9, 1e9, 0])
    alt = np.array([1e9, 0, 0])
    external = np.array([[0, 0, 1], [1, 0, 0], [1, 1, 1]], dtype=np.float32)
    rho = np.array([0.0, 0.1, 1.0])
    post = call_chunk_pruned(alt, depth, panel, rho, 2, likelihoods=external)
    np.testing.assert_array_equal(post, np.eye(3)[[0, 2, 0]])
    np.testing.assert_array_equal(call_chunk_pruned(alt, depth, panel, rho, 2), post)


@pytest.mark.parametrize(("h", "ploidy"), [(16, 6), (12, 8)])
@pytest.mark.parametrize("read_mode", [False, True])
def test_rust_beam_matches_python_for_robust_likelihood_and_sv_anchors(h, ploidy, read_mode):
    from polydose._hmm_rust import call_rust_beam
    from polydose.emission import EmissionParams, count_evidence

    rng = np.random.default_rng(69704 + ploidy)
    sites = 80
    read_panel = rng.integers(0, 2, (sites, h)).astype(np.float32)
    selected = rng.integers(h, size=ploidy)
    truth = read_panel[:, selected].sum(1) / ploidy
    depth = rng.poisson(2.0, sites)
    alt = rng.binomial(depth, 0.01 + 0.98 * truth)
    q = read_panel * 0.96 + 0.02
    rho = np.full(sites, 0.001, dtype=np.float32)
    rho[4] = 1.0
    rho[7] = 0.0
    a, d, like = count_evidence(
        alt, depth, ploidy, params=EmissionParams("betabinom", 0.05, 0.93), max_depth_ratio=2.0,
    )
    obs = None
    if read_mode:
        starts = rng.integers(sites - 4, size=40)
        loc = (starts[:, None] + np.arange(4)).ravel()
        origins = np.repeat(rng.choice(selected, size=len(starts)), 4)
        obs = np.repeat(np.arange(len(starts)), 4), loc, read_panel[loc, origins].astype(np.uint8)
    ref_states = dict.fromkeys((sites - 1, 0, 24))
    native_states = dict.fromkeys(ref_states)
    args = (a, d, q, rho, ploidy)
    kwargs = dict(obs=obs, xr=read_panel, likelihoods=like, beam_max_states=384, collect_em=True)
    ref = call_chunk_pruned(*args, state_posteriors=ref_states, **kwargs)
    got = call_rust_beam(*args, state_posteriors=native_states, threads=2, **kwargs)
    for left, right in zip(ref, got):
        np.testing.assert_allclose(left, right, atol=1e-5, rtol=0.0)
    np.testing.assert_allclose(got[0].sum(1), 1.0, atol=1e-6)
    for site in ref_states:
        want_states, want_weights = ref_states[site]
        states, weights = native_states[site]
        np.testing.assert_array_equal(want_states, states)
        np.testing.assert_allclose(want_weights, weights, atol=1e-5, rtol=0.0)
        np.testing.assert_allclose(weights.sum(), 1.0, atol=1e-12, rtol=0.0)



def test_native_beam_rayon_batch_matches_serial_calls():
    from polydose._hmm_rust import call_rust_beam

    rng = np.random.default_rng(9937)
    sites, haps, ploidy = 40, 9, 6
    xr = rng.integers(0, 2, (sites, haps)).astype(np.float32)
    q = 0.1 + 0.8 * xr
    alt = rng.poisson(1.0, (sites, 3))
    depth = alt + rng.poisson(1.0, (sites, 3))
    rho = rng.uniform(0.001, 0.01, sites).astype(np.float32)
    obs = [
        None,
        (np.repeat(np.arange(24), 3), rng.integers(sites, size=72), rng.integers(2, size=72)),
        tuple(np.empty(0, dtype=np.int64) for _ in range(3)),
    ]
    anchors = [dict.fromkeys((0, 26, sites - 1)) for _ in obs]
    kwargs = dict(xr=xr, beam_max_states=128, collect_em=True)
    batch = call_rust_beam(alt, depth, q, rho, ploidy, obs=obs, state_posteriors=anchors, threads=3, **kwargs)
    singles = []
    for i, r in enumerate(obs):
        local = dict.fromkeys(anchors[i])
        prediction = call_rust_beam(alt[:, i], depth[:, i], q, rho, ploidy, obs=r, state_posteriors=local, **kwargs)
        singles.append(prediction)
        for site in local:
            for left, right in zip(local[site], anchors[i][site]):
                np.testing.assert_array_equal(left, right)
    np.testing.assert_array_equal(batch[0], np.stack([x[0] for x in singles], axis=2))
    for stat in (1, 2):
        np.testing.assert_array_equal(batch[stat], np.stack([x[stat] for x in singles]).sum(0))


def test_native_beam_stays_bounded_for_large_state_spaces():
    from polydose._hmm_rust import call_rust_beam

    rng = np.random.default_rng(1943)
    sites, haps, ploidy = 20, 32, 8
    q = rng.uniform(0.04, 0.96, size=(sites, haps)).astype(np.float32)
    d = rng.poisson(2, sites)
    a = rng.binomial(d, 0.32)
    rho = np.full(sites, 0.013, dtype=np.float32)
    ref_stats, got_stats = {}, {}
    args = (a, d, q, rho, ploidy)
    want = call_chunk_pruned(*args, beam_max_states=32, stats=ref_stats)
    got = call_rust_beam(*args, beam_max_states=32, stats=got_stats)
    np.testing.assert_allclose(want, got, atol=1e-5, rtol=0.0)
    assert got_stats["total_states"] > 10_000_000
    assert got_stats["peak_states"] <= 32
    assert got_stats["peak_candidates"] < 32 * haps * ploidy + haps * ploidy


def test_beam_depth_guard_keeps_remaining_linked_observations():
    from polydose._inference import ChunkInference, InferenceOptions
    from polydose.emission import EmissionParams

    rng = np.random.default_rng(1031)
    sites, haps, ploidy = 30, 10, 6
    xr = rng.integers(0, 2, (sites, haps)).astype(np.float32)
    xs = 0.03 + 0.94 * xr
    alt = np.ones(sites)
    depth = 2 * alt
    rho = np.full(sites, 0.01, dtype=np.float32)
    alt[4], depth[4] = 1, 30
    options = InferenceOptions(
        engine="rust", beam_max_states=192, max_depth_ratio=2.0,
        emission=EmissionParams("betabinom", 0.08, 1.05),
    )
    assert options.backend(haps, ploidy) == "beam-rust"
    infer = ChunkInference(options, ploidy, 0.01, 0.05)
    obs = np.array([1, 1, 1]), np.array([2, 4, 7]), np.array([0, 1, 1])
    keep = obs[1] != 4
    post = infer.call_sample(alt, depth, xr, xs, rho, obs=obs, median_depth=2)
    masked = infer.call_sample(alt, depth, xr, xs, rho, obs=tuple(x[keep] for x in obs), median_depth=2)
    count = infer.call_sample(alt, depth, xr, xs, rho, median_depth=2)
    np.testing.assert_array_equal(post, masked)
    assert np.max(np.abs(post - count)) > 1e-3


def test_native_beam_keeps_uniform_proposals_when_local_mass_is_zero():
    from polydose._hmm_rust import call_rust_beam

    rng = np.random.default_rng(742)
    sites, haps, ploidy = 45, 12, 6
    q = rng.uniform(0.03, 0.97, size=(sites, haps)).astype(np.float32)
    depth = rng.poisson(2.0, sites)
    alt = rng.binomial(depth, 0.29)
    rho = np.ones(sites, dtype=np.float32)
    want_states = dict.fromkeys((0, 15, sites - 1))
    got_states = dict.fromkeys(want_states)
    kwargs = dict(unif=1.0, beam_max_states=32, beam_mass=0.999)
    want = call_chunk_pruned(alt, depth, q, rho, ploidy, state_posteriors=want_states, **kwargs)
    got = call_rust_beam(alt, depth, q, rho, ploidy, state_posteriors=got_states, **kwargs)
    np.testing.assert_allclose(want, got, atol=1e-5, rtol=0.0)
    for site in want_states:
        np.testing.assert_array_equal(want_states[site][0], got_states[site][0])
        np.testing.assert_allclose(want_states[site][1], got_states[site][1], atol=1e-5, rtol=0.0)

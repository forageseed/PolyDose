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

"""Compare the Rust engine with the SciPy reference over small deterministic panels."""
from __future__ import annotations

import numpy as np
import pytest

from polydose._hmm_rust import RustHMM, rust_abi_version, rust_available
from polydose.hmm import (
    _dosage_freq_logs,
    build_hap_membership,
    build_states,
    call_chunk_reads,
    call_chunk_site,
    em_chunk_batch,
    em_chunk_reads,
)


@pytest.mark.parametrize("ploidy", [2, 3, 4, 6])
@pytest.mark.parametrize("seed", [171, 192, 407])
def test_native_matches_reference(ploidy: int, seed: int) -> None:
    assert rust_available(), "Build the release Rust HMM before running native parity tests"
    rng = np.random.default_rng(seed + ploidy)
    n, h, b = (137 if seed == 407 else 27), (1 if seed == 192 else 6), 3
    seq_err, read_err = 0.03, 0.08
    unif = {171: 0.09, 192: 0.0, 407: 1.0}[seed]
    probabilities = rng.uniform(0.02, 0.98, (n, h)).astype(np.float32)
    probabilities[::2] = np.where(probabilities[::2] > 0.5, 0.95, 0.05)
    xr = rng.uniform(0.01, 0.99, probabilities.shape).astype(np.float32)
    rho = rng.uniform(0.0, 0.3, n).astype(np.float32)
    rho[3::9] = 0.0
    rho[4::9] = 1.0
    depth = rng.poisson(5, size=(n, b)).astype(np.float32)
    alt = rng.binomial(depth.astype(np.int32), 0.33).astype(np.float32)
    c, nt = build_states(h, ploidy)
    nmat = nt.T.tocsr()
    membership = build_hap_membership(c, h, ploidy)
    hmm = RustHMM(h, ploidy)
    # Include the chromosome ends, an out-of-order request and a duplicated anchor.
    anchors = [n - 1, 0, n // 2, n // 2]
    np.testing.assert_array_equal(hmm.states, c)

    expected = call_chunk_site(alt, depth, probabilities, rho, c, nt, nmat, ploidy, seq_err, unif)
    observed, site_states = hmm.call_site(
        alt, depth, probabilities, rho, seq_err=seq_err, unif=unif, threads=2, anchor_sites=anchors,
    )
    assert np.max(np.abs(expected - observed)) < 1e-5
    np.testing.assert_allclose(observed.sum(axis=1), 1.0, atol=1e-6)
    assert site_states.shape == (b, len(anchors), len(c))
    for sample in range(b):
        reference = dict.fromkeys(anchors)
        cols = slice(sample, sample + 1)
        call_chunk_site(
            alt[:, cols], depth[:, cols], probabilities, rho, c, nt, nmat, ploidy, seq_err, unif,
            state_posteriors=reference,
        )
        assert np.max(np.abs(site_states[sample] - np.stack([reference[t][1] for t in anchors]))) < 1e-5
    np.testing.assert_allclose(site_states.sum(axis=-1), 1.0, atol=1e-6)
    want_num, want_den = em_chunk_batch(
        alt, depth, probabilities, rho, c, nt, nmat, membership, ploidy, seq_err, unif,
    )
    num, den = hmm.em_batch(alt, depth, probabilities, rho, seq_err=seq_err, unif=unif, threads=2)
    assert np.max(np.abs(want_num - num)) < 1e-5
    assert np.max(np.abs(want_den - den)) < 1e-5
    for actual, expected in zip(
        hmm.em_batch(alt, depth, probabilities, rho, seq_err=seq_err, unif=unif), (num, den),
    ):
        np.testing.assert_array_equal(actual, expected)

    nfrags = 0 if seed == 192 else 37
    sizes = rng.integers(1, min(8, n), size=nfrags)
    frag_ids = np.repeat(np.arange(nfrags, dtype=np.uint64), sizes)
    obs_loc = np.array([
        i for size in sizes for i in sorted(rng.choice(n, size, replace=False))
    ], dtype=np.int64)
    obs_allele = rng.integers(0, 2, len(obs_loc), dtype=np.uint8)
    reference = dict.fromkeys(anchors)
    expected = call_chunk_reads(
        frag_ids, obs_loc, obs_allele, alt[:, 0], depth[:, 0], xr, probabilities,
        rho, c, nt, nmat, ploidy, read_err, seq_err, unif,
        state_posteriors=reference,
    )
    observed, read_states = hmm.call_reads(
        frag_ids, obs_loc, obs_allele, alt[:, 0], depth[:, 0], xr, probabilities,
        rho, read_err=read_err, seq_err=seq_err, unif=unif, anchor_sites=anchors,
    )
    assert np.max(np.abs(expected - observed)) < 1e-5
    np.testing.assert_allclose(observed.sum(axis=1), 1.0, atol=1e-6)
    assert np.max(np.abs(read_states - np.stack([reference[t][1] for t in anchors]))) < 1e-5
    np.testing.assert_allclose(read_states.sum(axis=-1), 1.0, atol=1e-6)


def test_external_dosage_likelihoods_and_empty_windows() -> None:
    hmm = RustHMM(2, 2)
    x = np.array([[0.1, 0.8], [0.95, 0.05]], dtype=np.float32)
    a = np.array([[1.0], [2.0]], dtype=np.float32)
    dp = np.array([[3.0], [2.0]], dtype=np.float32)
    rho = np.array([0.0, 0.05], dtype=np.float32)
    lf, l1f = _dosage_freq_logs(2, 0.01)
    log_lik = lf[None, :, None] * a[:, None, :] + l1f[None, :, None] * (dp - a)[:, None, :]
    lik = np.exp(log_lik - log_lik.max(axis=1, keepdims=True)).astype(np.float32)

    np.testing.assert_array_equal(hmm.call_site(a, dp, x, rho), hmm.call_site(a, dp, x, rho, likelihoods=lik))
    for default, supplied in zip(hmm.em_batch(a, dp, x, rho), hmm.em_batch(a, dp, x, rho, likelihoods=lik)):
        np.testing.assert_array_equal(default, supplied)
    reads = (np.array([3, 3]), np.array([0, 1]), np.array([0, 1]))
    np.testing.assert_array_equal(
        hmm.call_reads(*reads, a[:, 0], dp[:, 0], x, x, rho),
        hmm.call_reads(*reads, a[:, 0], dp[:, 0], x, x, rho, likelihoods=lik[:, :, 0]),
    )
    imposed = np.zeros_like(lik)
    imposed[:, 0] = 1
    np.testing.assert_array_equal(hmm.call_site(a, dp, x, rho, likelihoods=imposed), imposed)
    np.testing.assert_array_equal(
        hmm.call_reads(*reads, a[:, 0], dp[:, 0], x, x, rho, likelihoods=imposed[:, :, 0]),
        imposed[:, :, 0],
    )
    assert hmm.call_site(a[:0], dp[:0], x[:0], rho[:0]).shape == (0, 3, 1)
    assert hmm.call_site(a[:, :0], dp[:, :0], x, rho).shape == (2, 3, 0)
    post, states = hmm.call_site(a[:0], dp[:0], x[:0], rho[:0], anchor_sites=[])
    assert post.shape == (0, 3, 1) and states.shape == (1, 0, 3)
    for invalid in ([-1], [2], [0.5], [[0]]):
        with pytest.raises(ValueError, match="anchor_sites"):
            hmm.call_site(a, dp, x, rho, anchor_sites=invalid)
    with pytest.raises(ValueError, match="valid site indices"):
        hmm.call_reads(np.array([3]), np.array([-1]), np.array([0]), a[:, 0], dp[:, 0], x, x, rho)


def test_native_hard_panel_ignores_impossible_count_evidence() -> None:
    hmm = RustHMM(2, 2)
    x = np.array([[0.0, 1.0], [0.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    a = np.full((3, 1), 10000, dtype=np.float32)
    rho = np.zeros(3, dtype=np.float32)
    expected = np.eye(3, dtype=np.float32)[[2, 0, 2]]
    np.testing.assert_array_equal(hmm.call_site(a, a, x, rho)[:, :, 0], expected)
    num, den = hmm.em_batch(a, a, x, rho)
    np.testing.assert_array_equal(num, [[0, 10000], [0, 0], [0, 10000]])
    np.testing.assert_array_equal(num, den)


def test_native_tiny_positive_likelihood_is_informative() -> None:
    hmm = RustHMM(2, 2)
    x = np.array([[0.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    a = np.zeros((2, 1), dtype=np.float32)
    rho = np.zeros(2, dtype=np.float32)
    tiny = np.nextafter(np.float32(0), np.float32(1))
    likelihoods = np.array([[tiny, 0.0, 2 * tiny], [tiny, 0.0, 2 * tiny]], dtype=np.float32)[:, :, None]
    post = hmm.call_site(a, a, x, rho, likelihoods=likelihoods)
    np.testing.assert_allclose(post[:, :, 0], [[0.2, 0.0, 0.8], [0.2, 0.0, 0.8]], atol=1e-6)

    # Both the state likelihood and the prediction product can underflow
    # as float32 while their normalized posterior is well-defined.
    x_soft = np.full_like(x, 1e-8)
    likelihoods[:, :2, :] = 0.0
    post = hmm.call_site(a, a, x_soft, rho, likelihoods=likelihoods)
    np.testing.assert_array_equal(post[:, :, 0], [[0, 0, 1], [0, 0, 1]])


def test_native_inconsistent_counts_retain_fragment_supported_states() -> None:
    hmm = RustHMM(2, 2)
    x = np.array([[0.0, 1.0]], dtype=np.float32)
    a = np.array([0], dtype=np.float32)
    rho = np.array([0], dtype=np.float32)
    reads = (np.array([1]), np.array([0]), np.array([1]))
    counts_support_only_ref = np.array([[1, 0, 0]], dtype=np.float32)
    no_count_support = np.zeros_like(counts_support_only_ref)
    for expected_count_likelihood in (counts_support_only_ref, no_count_support):
        post = hmm.call_reads(*reads, a, a, x, x, rho, likelihoods=expected_count_likelihood)
        np.testing.assert_allclose(post, np.array([[0.06, 0.5, 0.94]]) / 1.5, atol=1e-6)


@pytest.mark.parametrize("ploidy", [4, 6])
def test_fragment_em_parity_and_expected_coverage(ploidy):
    assert rust_abi_version() == 3
    rng = np.random.default_rng(901 + ploidy)
    sites, haps, fragments = 137, 5, 300
    q = rng.uniform(0.05, 0.95, (sites, haps)).astype(np.float32)
    rho = rng.uniform(0.0, 0.06, sites).astype(np.float32)
    frag = np.repeat(np.arange(fragments, dtype=np.uint64), 3)
    loc = (rng.integers(sites - 2, size=fragments)[:, None] + np.arange(3)).ravel()
    allele = rng.integers(0, 2, size=len(loc), dtype=np.uint8)
    obs = frag, loc, allele
    states, nt = build_states(haps, ploidy)
    want = em_chunk_reads(*obs, q, rho, states, nt, nt.T.tocsr())
    want_depth = np.bincount(loc, minlength=sites)
    kernel = RustHMM(haps, ploidy)
    order = rng.permutation(len(frag))
    got = kernel.em_reads(*(col[order] for col in obs), q, rho)
    for expected, observed in zip(want, got):
        np.testing.assert_allclose(expected, observed, atol=1e-5, rtol=0.0)
    assert np.all(got[0] <= got[1])
    np.testing.assert_allclose(got[1].sum(1), want_depth, atol=1e-10, rtol=0.0)
    empty = tuple(col[:0] for col in obs)
    for arr in kernel.em_reads(*empty, q, rho):
        np.testing.assert_array_equal(arr, np.zeros_like(q))


def test_singleton_fragment_em_falls_back_to_count_em():
    from polydose._inference import ChunkInference, InferenceOptions

    q = np.array([[0.9, 0.1], [0.8, 0.2]], dtype=np.float32)
    a = np.array([[1], [0]], dtype=np.float32)
    d = np.ones_like(a)
    rho = np.array([0.0, 0.01], dtype=np.float32)
    inference = ChunkInference(InferenceOptions(engine="rust"), 4, 0.01, 0.05)
    ids = np.array([5, 9], dtype=np.uint64)
    sites, alleles = np.array([0, 1]), np.array([1, 0])
    counts = inference.em(a, d, q, rho)
    singletons = inference.em(a, d, q, rho, observations=[(ids, sites, alleles)])
    for want, got in zip(counts, singletons):
        np.testing.assert_array_equal(want, got)
    linked = np.array([5, 5], dtype=np.uint64), sites, alleles
    got = inference.em(a, d, q, rho, observations=[linked])
    expect = RustHMM(2, 4).em_reads(*linked, q, rho)
    for want, actual in zip(expect, got):
        np.testing.assert_array_equal(want, actual)
    assert not np.allclose(got[0], counts[0])

"""Unit tests for generalized polyploid Li-Stephens HMM and chunk-overlap consistency."""
from __future__ import annotations

import math

import numpy as np

from polydose.hmm import (
    build_hap_membership,
    build_states,
    call_chunk_reads,
    call_chunk_site,
    compute_rho,
    dosage_given_state,
    em_chunk_batch,
    make_chunks,
)


def test_state_space_all_ploidies() -> None:
    for ploidy, nh in [(2, 6), (4, 6), (6, 4)]:
        C, NT = build_states(nh, ploidy=ploidy)
        expected_k = math.comb(nh + ploidy - 1, ploidy)
        assert C.shape == (expected_k, ploidy)
        assert NT.shape == (expected_k, expected_k)
        # Transition matrix N = NT.T should have rows summing to 1
        row_sums = np.asarray(NT.T.sum(1)).ravel()
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-5)

        q_t = np.linspace(0.05, 0.95, nh, dtype=np.float32)
        D = dosage_given_state(q_t, C, ploidy=ploidy)
        assert D.shape == (expected_k, ploidy + 1)
        np.testing.assert_allclose(D.sum(1), 1.0, atol=1e-5)

        M = build_hap_membership(C, nh, ploidy=ploidy)
        assert M.shape == (expected_k, nh)
        np.testing.assert_allclose(M.sum(1), 1.0, atol=1e-5)


def test_chunk_overlap_matches_full_chromosome() -> None:
    rng = np.random.default_rng(7)
    S, K, ploidy = 180, 6, 4
    C, NT = build_states(K, ploidy=ploidy)
    N = NT.T.tocsr()
    pos = np.arange(100, 100 + S * 500, 500, dtype=np.int64)
    rho = compute_rho(pos, lam=1e-4)

    Hm = rng.integers(0, 2, size=(S, K)).astype(np.float32)
    Xs = np.where(Hm == 1.0, 0.95, 0.05).astype(np.float32)
    # True mosaic copying haplotypes (0, 1, 2, 2) -> switch at site 90
    true_dosage = np.empty(S, dtype=np.int32)
    true_dosage[:90] = Hm[:90, [0, 1, 2, 2]].sum(1).astype(np.int32)
    true_dosage[90:] = Hm[90:, [0, 3, 4, 5]].sum(1).astype(np.int32)

    dp = rng.poisson(2.5, size=S).astype(np.float32)
    alt = rng.binomial(dp.astype(np.int32), true_dosage / 4.0).astype(np.float32)

    full_post = call_chunk_site(
        alt=alt[:, None],
        depth=dp[:, None],
        Xs_chunk=Xs,
        rho_chunk=rho,
        C=C,
        NT=NT,
        N=N,
        ploidy=ploidy,
    )[:, :, 0]

    chunked_post = np.empty_like(full_post)
    for ext_s0, ext_s1, core_s0, core_s1 in make_chunks(0, S, chunk_size=60, overlap=40, pos=pos, lam=1e-4):
        rho_c = rho[ext_s0:ext_s1].copy()
        rho_c[0] = 0.0
        p_ext = call_chunk_site(
            alt=alt[ext_s0:ext_s1, None],
            depth=dp[ext_s0:ext_s1, None],
            Xs_chunk=Xs[ext_s0:ext_s1],
            rho_chunk=rho_c,
            C=C,
            NT=NT,
            N=N,
            ploidy=ploidy,
        )[:, :, 0]
        off = core_s0 - ext_s0
        chunked_post[core_s0:core_s1] = p_ext[off : off + (core_s1 - core_s0)]

    max_diff = float(np.abs(full_post - chunked_post).max())
    assert max_diff < 5e-3, f"Chunk boundary drift too high: {max_diff}"
    acc = float((chunked_post.argmax(1) == true_dosage).mean())
    assert acc > 0.90


def test_read_level_emission_and_em_step() -> None:
    rng = np.random.default_rng(11)
    S, K, ploidy = 40, 4, 4
    C, NT = build_states(K, ploidy=ploidy)
    N = NT.T.tocsr()
    M = build_hap_membership(C, K, ploidy=ploidy)
    pos = np.arange(100, 100 + S * 200, 200, dtype=np.int64)
    rho = compute_rho(pos, lam=1e-4)

    Hm = rng.integers(0, 2, size=(S, K)).astype(np.float32)
    Xr = Hm.copy()
    Xs = np.where(Hm == 1.0, 0.95, 0.05).astype(np.float32)
    copies = [0, 1, 1, 3]
    true_dosage = Hm[:, copies].sum(1).astype(np.int32)

    # Generate 40 fragments spanning 3 adjacent SNPs each, sampled uniformly from the 4 copies
    frags = []
    sites_obs = []
    alleles = []
    alt_t = np.zeros(S, dtype=np.float32)
    dp_t = np.zeros(S, dtype=np.float32)
    for fi in range(80):
        s0 = int(rng.integers(0, S - 2))
        hap_copy = copies[int(rng.integers(0, ploidy))]
        for sj in range(s0, s0 + 3):
            al = int(Hm[sj, hap_copy])
            frags.append(fi + 1)
            sites_obs.append(sj)
            alleles.append(al)
            dp_t[sj] += 1
            alt_t[sj] += al

    post = call_chunk_reads(
        obs_frag=np.asarray(frags, dtype=np.uint64),
        obs_site_local=np.asarray(sites_obs, dtype=np.int64),
        obs_allele=np.asarray(alleles, dtype=np.uint8),
        alt_t=alt_t,
        depth_t=dp_t,
        Xr_chunk=Xr,
        Xs_chunk=Xs,
        rho_chunk=rho,
        C=C,
        NT=NT,
        N=N,
        ploidy=ploidy,
    )
    assert post.shape == (S, ploidy + 1)
    np.testing.assert_allclose(post.sum(1), 1.0, atol=1e-5)
    assert float((post.argmax(1) == true_dosage).mean()) > 0.92

    # EM sufficient statistics sanity check
    num, den = em_chunk_batch(
        alt=alt_t[:, None],
        depth=dp_t[:, None],
        q_chunk=Xs,
        rho_chunk=rho,
        C=C,
        NT=NT,
        N=N,
        M=M,
        ploidy=ploidy,
    )
    assert num.shape == (S, K) and den.shape == (S, K)
    assert np.all(np.isfinite(num)) and np.all(np.isfinite(den))
    np.testing.assert_allclose(den.sum(1), dp_t, atol=1e-3)
    np.testing.assert_allclose(num.sum(1), alt_t, atol=1e-3)

"""Polyploid Li-Stephens HMM for EM panel learning and dosage calling."""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy import sparse

from .model_priors import _CopyPrior, _validate_alpha, phred_to_error

DEFAULT_LAM = 1e-4
DEFAULT_THETA = 0.05
DEFAULT_READ_ERR = 0.06
DEFAULT_SEQ_ERR = 0.01
DEFAULT_UNIF = 0.05


def num_states(num_haps: int, ploidy: int) -> int:
    """Return number of multiset states C(num_haps + ploidy - 1, ploidy)."""
    return math.comb(num_haps + ploidy - 1, ploidy)


def build_states(num_haps: int, ploidy: int = 4) -> tuple[np.ndarray, sparse.csr_matrix]:
    """Build multiset hidden states C and row-normalized sparse transpose transition matrix N^T."""
    if num_haps < 1 or ploidy < 1:
        raise ValueError(f"Invalid num_haps={num_haps}, ploidy={ploidy}")
    C = np.array(list(itertools.combinations_with_replacement(range(num_haps), ploidy)), dtype=np.int16)
    idx = {tuple(c): i for i, c in enumerate(C)}
    rows: list[int] = []
    cols: list[int] = []
    for i, c in enumerate(C):
        nb: set[int] = set()
        for j in range(ploidy):
            for h in range(num_haps):
                d = list(c)
                d[j] = h
                d_t = tuple(sorted(d))
                if d_t != tuple(c):
                    nb.add(idx[d_t])
        if nb:
            rows.extend([i] * len(nb))
            cols.extend(nb)
    kst = len(C)
    if rows:
        N = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(kst, kst))
        row_sums = np.asarray(N.sum(1)).ravel()
        inv = np.where(row_sums > 0, 1.0 / np.maximum(row_sums, 1e-30), 0.0).astype(np.float32)
        N = sparse.diags(inv).astype(np.float32) @ N
    else:
        N = sparse.eye(kst, dtype=np.float32, format="csr")
    return C, N.T.tocsr()


def build_hap_membership(C: np.ndarray, num_haps: int, ploidy: int = 4) -> np.ndarray:
    """Build (Kst, H) matrix where M[s, h] is fraction of copies in state s copying haplotype h."""
    M = np.zeros((len(C), num_haps), dtype=np.float32)
    w = np.float32(1.0 / ploidy)
    ar = np.arange(len(C))
    for j in range(ploidy):
        np.add.at(M, (ar, C[:, j]), w)
    return M


def dosage_given_state(q_t: np.ndarray, C: np.ndarray, ploidy: int = 4) -> np.ndarray:
    """Compute P(D = d | state) via Poisson-binomial convolution over the P copied haplotypes."""
    Q = q_t[C]
    D = np.zeros((len(C), ploidy + 1), dtype=np.float32)
    D[:, 0] = 1.0
    for j in range(ploidy):
        p = Q[:, j : j + 1]
        D[:, 1:] = D[:, 1:] * (1.0 - p) + D[:, :-1] * p
        D[:, 0] *= 1.0 - p[:, 0]
    return D


def compute_rho(pos: np.ndarray, lam: float = DEFAULT_LAM, *, local_lam: np.ndarray | None = None) -> np.ndarray:
    """Compute switching probabilities, with an optional incoming rate per SNP."""
    if local_lam is not None:
        local = np.asarray(local_lam, dtype=np.float64)
        if local.shape != (len(pos),) or not np.all(np.isfinite(local) & (local >= 0)):
            raise ValueError("local_lam must contain one finite, nonnegative rate per SNP")
        rho = np.zeros(len(pos), dtype=np.float32)
        rho[1:] = -np.expm1(-local[1:] * np.maximum(np.diff(pos), 0))
        return rho
    if len(pos) == 0:
        return np.empty(0, dtype=np.float32)
    diffs = np.maximum(np.diff(pos), 0)
    return np.r_[0.0, 1.0 - np.exp(-lam * diffs)].astype(np.float32)


def make_chunks(
    s_start: int,
    s_end: int,
    chunk_size: int,
    overlap: int = 200,
    pos: np.ndarray | None = None,
    lam: float = DEFAULT_LAM,
    max_overlap_snps: int = 2000,
) -> list[tuple[int, int, int, int]]:
    """Split [s_start, s_end) into (ext_s0, ext_s1, core_s0, core_s1) chunks with flanking overlap.

    When `pos` and `lam > 0` are provided, overlap is widened up to `max_overlap_snps` so each side
    covers at least `5 / lam` bp (where Markov boundary leakage drops below ~exp(-5) < 0.007).
    """
    if s_end <= s_start:
        return []
    if chunk_size <= 0 or (s_end - s_start) <= chunk_size:
        return [(s_start, s_end, s_start, s_end)]
    return [
        _extend_chunk(s_start, s_end, c0, min(s_end, c0 + chunk_size), overlap, pos, lam, max_overlap_snps)
        for c0 in range(s_start, s_end, chunk_size)
    ]


def _extend_chunk(
    s_start: int,
    s_end: int,
    c0: int,
    c1: int,
    overlap: int,
    pos: np.ndarray | None,
    lam: float,
    max_overlap_snps: int = 2000,
) -> tuple[int, int, int, int]:
    """Apply the same chromosome-bounded overlap to an arbitrary SNP core."""
    e0 = max(s_start, c0 - overlap)
    e1 = min(s_end, c1 + overlap)
    min_bp = (5.0 / lam) if (pos is not None and lam > 0) else 0.0
    cap = max(overlap, max_overlap_snps)
    if pos is not None and min_bp > 0.0:
        c0_bp = int(pos[c0 - s_start])
        while e0 > s_start and (c0 - e0) < cap and (c0_bp - int(pos[e0 - s_start])) < min_bp:
            e0 -= 1
        c1_bp = int(pos[c1 - 1 - s_start])
        while e1 < s_end and (e1 - c1) < cap and (int(pos[e1 - 1 - s_start]) - c1_bp) < min_bp:
            e1 += 1
    return e0, e1, c0, c1


def prepare_panel_arrays(
    q_mat: np.ndarray | None,
    panel_mat: np.ndarray | None,
    theta: float = DEFAULT_THETA,
    freeze_panel: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (Xr, Xs) emission probability matrices for read-level and dosage-level steps."""
    if panel_mat is None and q_mat is None:
        raise ValueError("At least one of q_mat or panel_mat must be provided")
    if q_mat is None:
        assert panel_mat is not None
        known = ~np.isnan(panel_mat)
        hz = np.nan_to_num(panel_mat, nan=0.5).astype(np.float32)
        xr = np.where(known, hz, 0.5).astype(np.float32)
        xs = np.where(known, hz * (1.0 - theta) + (1.0 - hz) * theta, 0.5).astype(np.float32)
        return xr, xs
    q32 = np.asarray(q_mat, dtype=np.float32)
    if panel_mat is None or not freeze_panel:
        return q32, q32
    k0 = panel_mat.shape[1]
    known = ~np.isnan(panel_mat)
    hz = np.nan_to_num(panel_mat, nan=0.5).astype(np.float32)
    xr = q32.copy()
    xs = q32.copy()
    xr[:, :k0] = np.where(known, hz, q32[:, :k0])
    xs[:, :k0] = np.where(known, hz * (1.0 - theta) + (1.0 - hz) * theta, q32[:, :k0])
    return xr, xs


def _dosage_freq_logs(ploidy: int, seq_err: float) -> tuple[np.ndarray, np.ndarray]:
    d = np.arange(ploidy + 1, dtype=np.float64) / ploidy
    f = d * (1.0 - seq_err) + (1.0 - d) * seq_err
    return np.log(f), np.log(1.0 - f)


def _initial_prior(states, haps, alpha_ibd):
    alpha = _validate_alpha(alpha_ibd)
    if alpha == 0.0 or haps == 1 or states.shape[1] == 1:
        return None
    return _CopyPrior(haps, states.shape[1], alpha).weights(states).astype(np.float32)


def _jump(values, unif, size, prior, forward):
    if prior is None:
        return unif * values.sum(0) / size
    if forward:
        shape = (size,) if values.ndim == 1 else (size, 1)
        return (unif * values.sum(0)) * prior.reshape(shape)
    return unif * (prior @ values)


def em_chunk_batch(
    alt: np.ndarray,
    depth: np.ndarray,
    q_chunk: np.ndarray,
    rho_chunk: np.ndarray,
    C: np.ndarray,
    NT: sparse.csr_matrix,
    N: sparse.csr_matrix,
    M: np.ndarray,
    ploidy: int = 4,
    seq_err: float = DEFAULT_SEQ_ERR,
    unif: float = DEFAULT_UNIF,
    *,
    likelihoods: np.ndarray | None = None,
    alpha_ibd: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run forward-backward on one chunk x sample batch and return (num, den) EM sufficient statistics."""
    sc, b = alt.shape
    kst = len(C)
    k = q_chunk.shape[1]
    prior = _initial_prior(C, k, alpha_ibd)
    lf, l1f = _dosage_freq_logs(ploidy, seq_err)

    def lik(t: int) -> np.ndarray:
        if likelihoods is not None:
            return likelihoods[t]
        ref = np.maximum(depth[t] - alt[t], 0.0)
        ll = lf[:, None] * alt[t][None] + l1f[:, None] * ref[None]
        return np.exp(ll - ll.max(0)).astype(np.float32)

    alpha = np.empty((sc, kst, b), dtype=np.float32)
    prev = None
    for t in range(sc):
        E = dosage_given_state(q_chunk[t], C, ploidy) @ lik(t)
        if prev is None:
            x = E / kst if prior is None else E * prior[:, None]
        else:
            r_ = float(rho_chunk[t])
            mix = (1.0 - r_) * prev + r_ * ((1.0 - unif) * (NT @ prev) + _jump(prev, unif, kst, prior, True))
            x = E * mix
        x /= np.maximum(x.sum(0, keepdims=True), 1e-30)
        alpha[t] = x
        prev = x

    num = np.zeros((sc, k), dtype=np.float64)
    den = np.zeros((sc, k), dtype=np.float64)
    beta = np.ones((kst, b), dtype=np.float32) / kst
    for t in range(sc - 1, -1, -1):
        E = dosage_given_state(q_chunk[t], C, ploidy) @ lik(t)
        g = alpha[t] * beta
        g /= np.maximum(g.sum(0, keepdims=True), 1e-30)
        w = M.T @ g
        wa = w * q_chunk[t][:, None]
        wr = w * (1.0 - q_chunk[t])[:, None]
        ra = alt[t][None] * wa / np.maximum(wa.sum(0, keepdims=True), 1e-30)
        ref_t = np.maximum(depth[t] - alt[t], 0.0)
        rr = ref_t[None] * wr / np.maximum(wr.sum(0, keepdims=True), 1e-30)
        num[t] = ra.sum(1)
        den[t] = (ra + rr).sum(1)
        if t > 0:
            r_ = float(rho_chunk[t])
            y = E * beta
            beta = (1.0 - r_) * y + r_ * ((1.0 - unif) * (N @ y) + _jump(y, unif, kst, prior, False))
            beta /= np.maximum(beta.sum(0, keepdims=True), 1e-30)
    return num, den


def prepare_observations(obs_frag, obs_site_local, obs_allele, sites, *, qual=None):
    """Validate and group observations in fragment and local SNP order."""
    frag, loc, allele = map(np.asarray, (obs_frag, obs_site_local, obs_allele))
    if frag.ndim != 1 or not (frag.shape == loc.shape == allele.shape):
        raise ValueError("Observation arrays must be one-dimensional and have matching lengths")
    if qual is not None:
        qual = np.asarray(qual)
        if qual.shape != frag.shape:
            raise ValueError("qual must contain one Phred score per observation")
    if frag.size > 0 and (
        not np.issubdtype(frag.dtype, np.integer) or not np.issubdtype(loc.dtype, np.integer)
        or np.any(frag < 0) or np.any(loc < 0) or np.any(loc >= sites) or np.any((allele != 0) & (allele != 1))
    ):
        raise ValueError("Observations must contain integer fragment IDs, valid site indices and 0/1 alleles")
    frag = np.require(frag, dtype=np.uint64, requirements=("C", "A"))
    loc = np.require(loc, dtype=np.uint64, requirements=("C", "A"))
    allele = np.require(allele, dtype=np.uint8, requirements=("C", "A"))
    if len(frag) > 1 and np.any(
        (frag[1:] < frag[:-1]) | ((frag[1:] == frag[:-1]) & (loc[1:] < loc[:-1]))
    ):
        order = np.lexsort((loc, frag))
        frag, loc, allele = frag[order], loc[order], allele[order]
        if qual is not None:
            qual = qual[order]
    return (frag, loc, allele) if qual is None else (frag, loc, allele, qual)



def _fragment_likelihoods(obs_frag, obs_site, obs_allele, q, read_err, *, errors=None):
    """Return fragment offsets, observation counts, midpoint anchors, and log likelihoods."""
    if not len(obs_frag):
        empty = np.empty(0, dtype=np.intp)
        return empty, empty, empty, np.empty((0, q.shape[1]), dtype=np.float32)
    starts = np.flatnonzero(np.r_[True, obs_frag[1:] != obs_frag[:-1]])
    sizes = np.diff(np.r_[starts, len(obs_frag)])
    anchors = obs_site[starts + sizes // 2]
    copied = q[obs_site]
    p = np.where(obs_allele[:, None] == 1, copied, 1.0 - copied)
    if errors is not None:
        read_err = errors[:, None]
    lp = np.log(np.maximum(p * (1.0 - read_err) + (1.0 - p) * read_err, 1e-30))
    return starts, sizes, anchors, np.add.reduceat(lp.astype(np.float32), starts, axis=0)


def _fragment_site_scale(depth: np.ndarray, frag_rho: float) -> np.ndarray | None:
    """Return Beta-Binomial tempering weights for site-anchored fragment log-emissions."""
    rho = float(frag_rho)
    if rho <= 0.0:
        return None
    if rho >= 1.0:
        raise ValueError("frag_rho must lie in [0, 1)")
    dp = np.maximum(np.asarray(depth, dtype=np.float32), 0.0)
    return (1.0 / (1.0 + rho * np.maximum(dp - 1.0, 0.0))).astype(np.float32)


def _fragment_emissions(sites, states, anchors, log_prob, *, site_scale=None):
    logE = np.zeros((sites, len(states)), dtype=np.float32)
    block = max(1000, int(7.75e7 / len(states)))
    for start in range(0, len(log_prob), block):
        lp = log_prob[start : start + block]
        peak = lp.max(1, keepdims=True)
        relative = np.exp(lp - peak)
        log_site = np.log(np.maximum(relative[:, states].mean(2), 1e-30)) + peak
        np.add.at(logE, anchors[start : start + block], log_site)
    logE -= logE.max(1, keepdims=True)
    if site_scale is not None:
        logE *= site_scale[:, None]
    return np.exp(logE, out=logE)


def _smooth_fragment_states(emissions, rho, NT, N, unif, prior=None):
    """Yield normalized smoothed copy-state weights from the last SNP to the first."""
    sites, k = emissions.shape
    alpha = np.empty_like(emissions)
    prev = np.full(k, 1.0 / k, dtype=np.float32) if prior is None else prior
    for t, emission in enumerate(emissions):
        switch = float(rho[t]) if t else 0.0
        prediction = (1.0 - switch) * prev + switch * ((1.0 - unif) * (NT @ prev) + _jump(prev, unif, k, prior, True))
        x = emission * prediction
        total = float(x.sum())
        if total == 0.0:
            emissions[t] = 1.0
            x = prediction
            total = float(x.sum())
        x /= total
        alpha[t] = x
        prev = x
    beta = np.full(k, 1.0 / k, dtype=np.float32)
    for t in range(sites - 1, -1, -1):
        gamma = alpha[t] * beta
        if not np.any(gamma > 0):
            gamma = alpha[t].copy()
        gamma /= float(gamma.sum())
        yield t, gamma
        if t:
            switch = float(rho[t])
            y = emissions[t] * beta
            beta = (1.0 - switch) * y + switch * ((1.0 - unif) * (N @ y) + _jump(y, unif, k, prior, False))
            total = float(beta.sum())
            if total > 0.0:
                beta /= total
            else:
                beta.fill(1.0 / k)


def _fragment_em_at(q, observations, starts, sizes, fragments, relative, states, gamma, read_err, num, den, *, errors=None):
    """Accumulate latent haplotype and true-allele responsibilities for anchored fragments."""
    obs_site, obs_allele = observations
    haps = q.shape[1]
    for fragment in fragments:
        prob = relative[fragment].astype(np.float64)
        copies = prob[states]
        mass = copies.sum(axis=1)
        weights = np.divide(gamma, mass, out=np.zeros_like(mass), where=mass > 0)
        responsibility = np.bincount(
            states.ravel(), weights=(weights[:, None] * copies).ravel(), minlength=haps,
        )
        start = starts[fragment]
        for i in range(start, start + sizes[fragment]):
            t, allele = obs_site[i], obs_allele[i]
            error = read_err if errors is None else float(errors[i])
            q_alt = q[t].astype(np.float64)
            alt_given = q_alt * (1.0 - error if allele else error)
            ref_given = (1.0 - q_alt) * (error if allele else 1.0 - error)
            scale = alt_given + ref_given
            num[t] += responsibility * np.divide(alt_given, scale, out=q_alt, where=scale > 0)
            den[t] += responsibility


def em_chunk_reads(
    obs_frag: np.ndarray,
    obs_site_local: np.ndarray,
    obs_allele: np.ndarray,
    q: np.ndarray,
    rho: np.ndarray,
    C: np.ndarray,
    NT: sparse.csr_matrix,
    N: sparse.csr_matrix,
    *,
    read_err: float = DEFAULT_READ_ERR,
    unif: float = DEFAULT_UNIF,
    qual: np.ndarray | None = None,
    alpha_ibd: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return expected ALT and total counts from latent fragment origins and alleles."""
    obs = prepare_observations(obs_frag, obs_site_local, obs_allele, len(q), qual=qual)
    obs_frag, obs_site_local, obs_allele = obs[:3]
    errors = phred_to_error(obs[3]).astype(np.float32) if qual is not None else None
    prior = _initial_prior(C, q.shape[1], alpha_ibd)
    starts, sizes, anchors, log_prob = _fragment_likelihoods(obs_frag, obs_site_local, obs_allele, q, read_err, errors=errors)
    num = np.zeros(q.shape, dtype=np.float64)
    den = np.zeros_like(num)
    if not len(starts):
        return num, den
    emissions = _fragment_emissions(len(q), C, anchors, log_prob)
    relative = np.exp(log_prob - log_prob.max(1, keepdims=True))
    order = np.argsort(anchors, kind="stable")
    bounds = np.searchsorted(anchors[order], np.arange(len(q) + 1))
    for t, gamma in _smooth_fragment_states(emissions, rho, NT, N, unif, prior):
        _fragment_em_at(
            q, (obs_site_local, obs_allele), starts, sizes, order[bounds[t] : bounds[t + 1]],
            relative, C, gamma, read_err, num, den, errors=errors,
        )
    return num, den


def call_chunk_reads(
    obs_frag: np.ndarray,
    obs_site_local: np.ndarray,
    obs_allele: np.ndarray,
    alt_t: np.ndarray,
    depth_t: np.ndarray,
    Xr_chunk: np.ndarray,
    Xs_chunk: np.ndarray,
    rho_chunk: np.ndarray,
    C: np.ndarray,
    NT: sparse.csr_matrix,
    N: sparse.csr_matrix,
    ploidy: int = 4,
    read_err: float = DEFAULT_READ_ERR,
    seq_err: float = DEFAULT_SEQ_ERR,
    unif: float = DEFAULT_UNIF,
    *,
    likelihoods: np.ndarray | None = None,
    state_posteriors: dict[int, tuple[np.ndarray, np.ndarray] | None] | None = None,
    qual: np.ndarray | None = None,
    alpha_ibd: float | None = None,
    frag_rho: float = 0.0,
) -> np.ndarray:
    """Smooth copy states from fragments and condition site dosage on the counts."""
    errors = None
    if qual is not None:
        obs_frag, obs_site_local, obs_allele, qual = prepare_observations(
            obs_frag, obs_site_local, obs_allele, len(Xr_chunk), qual=qual,
        )
        errors = phred_to_error(qual).astype(np.float32)
    _, _, anchors, log_prob = _fragment_likelihoods(obs_frag, obs_site_local, obs_allele, Xr_chunk, read_err, errors=errors)
    emissions = _fragment_emissions(
        len(Xr_chunk), C, anchors, log_prob, site_scale=_fragment_site_scale(depth_t, frag_rho),
    )
    prior = _initial_prior(C, Xr_chunk.shape[1], alpha_ibd)
    lf, l1f = _dosage_freq_logs(ploidy, seq_err)
    post = np.empty((len(Xs_chunk), ploidy + 1), dtype=np.float32)
    for t, g in _smooth_fragment_states(emissions, rho_chunk, NT, N, unif, prior):
        if state_posteriors is not None and t in state_posteriors:
            state_posteriors[t] = (C, g)
        if likelihoods is None:
            a_val = float(alt_t[t])
            ref_val = max(float(depth_t[t]) - a_val, 0.0)
            ll = lf * a_val + l1f * ref_val
            L = np.exp(ll - ll.max()).astype(np.float32)
        else:
            L = likelihoods[t]
        Pd = dosage_given_state(Xs_chunk[t], C, ploidy)
        cond = Pd * L[None, :]
        cond /= np.maximum(cond.sum(1, keepdims=True), 1e-30)
        pdist = g @ cond
        post[t] = pdist / max(float(pdist.sum()), 1e-30)
    return post


def call_chunk_site(
    alt: np.ndarray,
    depth: np.ndarray,
    Xs_chunk: np.ndarray,
    rho_chunk: np.ndarray,
    C: np.ndarray,
    NT: sparse.csr_matrix,
    N: sparse.csr_matrix,
    ploidy: int = 4,
    seq_err: float = DEFAULT_SEQ_ERR,
    unif: float = DEFAULT_UNIF,
    *,
    likelihoods: np.ndarray | None = None,
    state_posteriors: dict[int, tuple[np.ndarray, np.ndarray] | None] | None = None,
    alpha_ibd: float | None = None,
) -> np.ndarray:
    """Run site-level polyploid Li-Stephens HMM on a batch of samples; returns (Sc, ploidy+1, B) posterior."""
    sc, b = alt.shape
    if state_posteriors is not None and b != 1:
        raise ValueError("Requesting state posteriors requires a single sample")
    kst = len(C)
    prior = _initial_prior(C, Xs_chunk.shape[1], alpha_ibd)
    lf, l1f = _dosage_freq_logs(ploidy, seq_err)

    def lik(t: int) -> np.ndarray:
        if likelihoods is not None:
            return likelihoods[t]
        ref = np.maximum(depth[t] - alt[t], 0.0)
        ll = lf[:, None] * alt[t][None] + l1f[:, None] * ref[None]
        return np.exp(ll - ll.max(0)).astype(np.float32)

    alpha = np.empty((sc, kst, b), dtype=np.float32)
    prev = None
    for t in range(sc):
        E = dosage_given_state(Xs_chunk[t], C, ploidy) @ lik(t)
        if prev is None:
            x = E / kst if prior is None else E * prior[:, None]
        else:
            r_ = float(rho_chunk[t])
            x = E * ((1.0 - r_) * prev + r_ * ((1.0 - unif) * (NT @ prev) + _jump(prev, unif, kst, prior, True)))
        x /= np.maximum(x.sum(0, keepdims=True), 1e-30)
        alpha[t] = x
        prev = x

    post = np.empty((sc, ploidy + 1, b), dtype=np.float32)
    beta = np.ones((kst, b), dtype=np.float32) / kst
    for t in range(sc - 1, -1, -1):
        Pd = dosage_given_state(Xs_chunk[t], C, ploidy)
        L = lik(t)
        E = Pd @ L
        g = alpha[t] * beta
        g /= np.maximum(g.sum(0, keepdims=True), 1e-30)
        if state_posteriors is not None and t in state_posteriors:
            state_posteriors[t] = (C, g[:, 0])
        P = (Pd.T @ (g / np.maximum(E, 1e-30))) * L
        post[t] = P / np.maximum(P.sum(0, keepdims=True), 1e-30)
        if t > 0:
            r_ = float(rho_chunk[t])
            y = E * beta
            beta = (1.0 - r_) * y + r_ * ((1.0 - unif) * (N @ y) + _jump(y, unif, kst, prior, False))
            beta /= np.maximum(beta.sum(0, keepdims=True), 1e-30)
    return post

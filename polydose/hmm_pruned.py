"""A bounded, active-state forward–backward HMM for large state spaces."""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import xlogy

from .hmm import (
    DEFAULT_READ_ERR,
    _fragment_em_at,
    _fragment_likelihoods,
    _fragment_site_scale,
    prepare_observations,
)
from .model_priors import _CopyPrior, _validate_alpha, phred_to_error
from .panel_select import _fit_copy_state, _window_geometry

_MIN_LIKELIHOOD = np.finfo(np.float64).tiny
_GUIDE_WIDTH = 64
_FRAME_BUDGET = 2_000_000


class _StateCodec:
    """Represent a sorted multiset in a 64-bit word."""

    def __init__(self, h: int, ploidy: int) -> None:
        self.h = h
        self.ploidy = ploidy
        self.bits = np.uint64(max(1, (h - 1).bit_length()))
        if h > 1 and ploidy * int(self.bits) > 64:
            raise ValueError("Beam state encoding exceeds 64 bits; use fewer candidate haplotypes")
        self.shifts = np.arange(ploidy, dtype=np.uint64) * self.bits
        self.low_masks = (np.uint64(1) << self.shifts) - np.uint64(1)
        self.hap_mask = (np.uint64(1) << self.bits) - np.uint64(1)
        self.haps = np.arange(h, dtype=np.uint64)

    def pack(self, states: np.ndarray) -> np.ndarray:
        return np.bitwise_or.reduce(np.asarray(states, dtype=np.uint64) << self.shifts, axis=1)

    def unpack(self, codes: np.ndarray) -> np.ndarray:
        return ((codes[:, None] >> self.shifts) & self.hap_mask).astype(np.intp)

    def residuals(self, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Drop one copy per distinct haplotype, with its source and source degree."""
        copies = self.unpack(codes)
        distinct = np.empty(copies.shape, dtype=bool)
        distinct[:, 0] = True
        distinct[:, 1:] = copies[:, 1:] != copies[:, :-1]
        owner, position = np.nonzero(distinct)
        shifts = self.shifts[position]
        base = codes[owner]
        residual = (base & self.low_masks[position]) | ((base >> (shifts + self.bits)) << shifts)
        return residual, owner, distinct.sum(axis=1)

    def add_each(self, residual: np.ndarray) -> np.ndarray:
        """Insert each haplotype into each residual without sorting the full copy array."""
        insert = np.zeros((residual.size, self.h), dtype=np.uint8)
        for shift in self.shifts[:-1]:
            copy = (residual >> shift) & self.hap_mask
            insert += copy[:, None] < self.haps
        shifts = self.shifts[insert]
        masks = self.low_masks[insert]
        base = residual[:, None]
        return (base & masks) | (self.haps << shifts) | ((base & ~masks) << self.bits)

    def one_step(self, codes: np.ndarray) -> np.ndarray:
        if self.h == 1:
            return codes
        residual, _, _ = self.residuals(codes)
        return np.unique(self.add_each(np.unique(residual)).ravel())


@dataclass
class _Frame:
    codes: np.ndarray
    alpha: np.ndarray
    emission: np.ndarray


def _find(sorted_values: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    indices = np.minimum(np.searchsorted(sorted_values, query), len(sorted_values) - 1)
    return indices, sorted_values[indices] == query


def _top(values: np.ndarray, limit: int) -> np.ndarray:
    """Highest entries, resolving boundary ties by the original ordering."""
    if values.size <= limit:
        return np.arange(values.size)
    boundary = np.partition(values, values.size - limit)[values.size - limit]
    greater = np.flatnonzero(values > boundary)
    ties = np.flatnonzero(values == boundary)[: limit - greater.size]
    return np.sort(np.concatenate((greater, ties)))


def _warm_seeds(
    codec: _StateCodec,
    panel: np.ndarray,
    alt: np.ndarray,
    depth: np.ndarray,
    capacity: int,
) -> np.ndarray:
    early = np.flatnonzero(depth > 0)[: 2 * _GUIDE_WIDTH]
    # Draw a deterministic coverage sample from uniform combinations with
    # replacement, via the standard mapping to combinations without replacement.
    rng = np.random.default_rng(0)
    domain = codec.h + codec.ploidy - 1
    proposed = np.argpartition(
        rng.random((min(capacity, 256), domain)), codec.ploidy - 1, axis=1
    )[:, : codec.ploidy]
    random_states = codec.pack(np.sort(proposed, axis=1) - np.arange(codec.ploidy))
    if not early.size:
        return np.unique(random_states)
    gram, correlation = _window_geometry(panel[early], alt[early], depth[early])
    seeds = [_fit_copy_state(gram, correlation, codec.ploidy)[0]]
    for length in (24, _GUIDE_WIDTH):
        if length < early.size:
            sites = early[:length]
            local = _window_geometry(panel[sites], alt[sites], depth[sites])
            seeds.append(_fit_copy_state(*local, codec.ploidy)[0])
    candidates = codec.one_step(codec.one_step(codec.pack(np.stack(seeds))))
    # Reserve a small portion of initialization for states outside the fit.
    reserve = min(random_states.size, capacity // 8)
    if candidates.size > max(1, capacity - reserve):
        states = codec.unpack(candidates)
        score = 2.0 * codec.ploidy * correlation[states].sum(axis=1)
        for copy in range(codec.ploidy):
            score -= gram[states[:, copy, None], states].sum(axis=1)
        candidates = candidates[_top(score, max(1, capacity - reserve))]
    return np.union1d(candidates, random_states[:reserve])


def _jump_proposals(
    codec: _StateCodec, panel: np.ndarray, alt: np.ndarray, depth: np.ndarray
) -> list[np.ndarray]:
    proposals = []
    for start in range(0, len(panel), _GUIDE_WIDTH):
        lo, hi = max(0, start - _GUIDE_WIDTH // 2), min(len(panel), start + _GUIDE_WIDTH)
        sites = np.flatnonzero(depth[lo:hi] > 0) + lo
        if sites.size:
            terms = _window_geometry(panel[sites], alt[sites], depth[sites])
            fit, _ = _fit_copy_state(*terms, codec.ploidy)
            proposals.append(codec.one_step(codec.pack(fit[None, :])))
        else:
            proposals.append(np.empty(0, dtype=np.uint64))
    return proposals


def _predict(
    previous: _Frame, codec: _StateCodec, switch: float, unif: float, total: int, proposals: np.ndarray,
    prior: _CopyPrior | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if switch == 0.0 or codec.h == 1:
        return previous.codes, previous.alpha

    res, owner, distinct = codec.residuals(previous.codes)
    groups, membership = np.unique(res, return_inverse=True)
    src = previous.alpha / (distinct * (codec.h - 1))
    group_mass = np.bincount(membership, weights=src[owner])
    expanded = codec.add_each(groups).ravel()
    if unif > 0.0 and proposals.size:
        expanded = np.concatenate((expanded, proposals))
    candidate, destinations = np.unique(expanded, return_inverse=True)
    neighbor_mass = np.bincount(
        destinations[: group_mass.size * codec.h],
        weights=np.repeat(group_mass, codec.h),
        minlength=candidate.size,
    )
    # Each deletion fibre includes the source itself. Removing those self
    # contributions leaves precisely the distinct single-copy neighbours.
    source = np.searchsorted(candidate, previous.codes)
    local_switch = switch * (1.0 - unif)
    neighbor_mass[source] -= previous.alpha / (codec.h - 1)
    predict = local_switch * np.maximum(neighbor_mass, 0.0)
    predict[source] += (1.0 - switch) * previous.alpha
    if prior is None:
        predict += switch * unif / total
    elif unif > 0.0:
        predict += switch * unif * prior.weights(codec.unpack(candidate))
    return candidate, predict


def _backward(
    codes: np.ndarray, later: np.ndarray, y: np.ndarray, codec: _StateCodec,
    switch: float, unif: float, total: int, prior: _CopyPrior | None = None,
) -> np.ndarray:
    at, present = _find(later, codes)
    stay = np.where(present, y[at], 0.0)
    if switch == 0.0 or codec.h == 1:
        return _normalize(stay)
    right, dest, _ = codec.residuals(later)
    groups, membership = np.unique(right, return_inverse=True)
    group_mass = np.bincount(membership, weights=y[dest])
    left, source, distinct = codec.residuals(codes)
    at, present = _find(groups, left)
    neighbor = np.bincount(source, weights=np.where(present, group_mass[at], 0.0))
    neighbor -= distinct * stay
    local = np.maximum(neighbor, 0.0) / (distinct * (codec.h - 1))
    jump = unif * y.sum() / total
    if prior is not None and unif > 0.0:
        jump = unif * (prior.weights(codec.unpack(later)) @ y)
    beta = (1.0 - switch) * stay + switch * ((1.0 - unif) * local + jump)
    return _normalize(beta)


def _normalize(values: np.ndarray) -> np.ndarray:
    total = float(values.sum())
    if total > 0.0:
        return values / total
    return np.full(len(values), 1.0 / len(values), dtype=np.float64)


def _convolve(copied: np.ndarray) -> np.ndarray:
    pd = np.zeros((len(copied), copied.shape[1] + 1), dtype=np.float64)
    pd[:, 0] = 1.0
    for i, q in enumerate(copied.T):
        q = q[:, None]
        pd[:, 1 : i + 2] = pd[:, 1 : i + 2] * (1.0 - q) + pd[:, : i + 1] * q
        pd[:, 0] *= 1.0 - q[:, 0]
    return pd


@lru_cache(maxsize=32)
def _dosage_table(values: tuple[float, ...], ploidy: int) -> np.ndarray:
    base = ploidy + 1
    counts = np.asarray(list(itertools.product(range(base), repeat=len(values) - 1)), dtype=np.intp)
    used = counts.sum(axis=1)
    valid = used <= ploidy
    counts = counts[valid]
    key = counts @ (base ** np.arange(len(values) - 1))
    per_class = np.column_stack((ploidy - used[valid], counts))
    boundaries = np.cumsum(per_class[:, :-1], axis=1)
    labels = (np.arange(ploidy)[None, :, None] >= boundaries[:, None, :]).sum(axis=2)
    table = np.zeros((base ** (len(values) - 1), base), dtype=np.float64)
    table[key] = _convolve(np.asarray(values)[labels])
    return table


class _Dosage:
    """Condition Poisson-binomial dosages on the count likelihood at one site."""

    def __init__(self, q: np.ndarray, likelihood: np.ndarray, ploidy: int) -> None:
        values, groups = np.unique(q, return_inverse=True)
        self.q = q
        self.likelihood = likelihood
        self.codes = None
        if values.size <= 2 or (values.size == 3 and ploidy <= 12):
            self.codes = np.r_[0, (ploidy + 1) ** np.arange(values.size - 1)][groups]
            self.joint = _dosage_table(tuple(values), ploidy) * likelihood
            self.emission = self.joint.sum(axis=1)

    def evaluate(self, states: np.ndarray) -> np.ndarray:
        if self.codes is not None:
            return self.emission[self.codes[states].sum(axis=1)]
        return (_convolve(self.q[states]) * self.likelihood).sum(axis=1)

    def posterior(self, states: np.ndarray, gamma: np.ndarray) -> np.ndarray:
        if self.codes is not None:
            key = self.codes[states].sum(axis=1)
            group = np.bincount(key, weights=gamma, minlength=len(self.emission))
            cond = self.joint / np.maximum(self.emission[:, None], _MIN_LIKELIHOOD)
            return _normalize((cond * group[:, None]).sum(axis=0))
        joint = _convolve(self.q[states]) * self.likelihood
        cond = joint / np.maximum(joint.sum(axis=1, keepdims=True), _MIN_LIKELIHOOD)
        return _normalize((cond * gamma[:, None]).sum(axis=0))


def _site_likelihoods(alt: np.ndarray, depth: np.ndarray, ploidy: int, seq_err: float) -> np.ndarray:
    d = np.arange(ploidy + 1, dtype=np.float64) / ploidy
    f = d * (1.0 - seq_err) + (1.0 - d) * seq_err
    logl = xlogy(alt[:, None], f) + xlogy((depth - alt)[:, None], 1.0 - f)
    maximum = logl.max(axis=1, keepdims=True)
    relative = np.zeros_like(logl)
    np.subtract(logl, maximum, out=relative, where=np.isfinite(maximum))
    return np.exp(relative)


def _retain(weights: np.ndarray, capacity: int, mass: float) -> tuple[np.ndarray, float]:
    limit = _top(weights, capacity)
    total = float(weights.sum())
    if mass == 1.0:
        return limit, min(1.0, float(weights[limit].sum() / total)) if total else 1.0
    ranked = limit[np.argsort(-weights[limit], kind="stable")]
    cumulative = np.cumsum(weights[ranked])
    n = min(ranked.size, int(np.searchsorted(cumulative, total * mass)) + 1)
    return np.sort(ranked[:n]), min(1.0, float(cumulative[n - 1] / total)) if total else 1.0


def call_chunk_pruned(
    alt: np.ndarray,
    depth: np.ndarray,
    xs: np.ndarray,
    rho: np.ndarray,
    ploidy: int,
    *,
    seq_err: float = 0.01,
    unif: float = 0.05,
    beam_max_states: int = 4096,
    beam_mass: float = 0.999,
    likelihoods: np.ndarray | None = None,
    obs: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    xr: np.ndarray | None = None,
    read_err: float = DEFAULT_READ_ERR,
    stats: dict | None = None,
    state_posteriors: dict[int, tuple[np.ndarray, np.ndarray] | None] | None = None,
    collect_em: bool = False,
    qual: np.ndarray | None = None,
    alpha_ibd: float | None = None,
    frag_rho: float = 0.0,
) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth dosage on a sequence of retained multiset states.

    Given a partial beam, one-copy moves to all its neighbours are considered.
    A jump assigns the exact prior mass to considered
    states, including guided proposals, without enumerating the full graph.
    Beam mass is measured relative to the states considered at that site. With
    a restrictive beam, the omitted mass and paths make this an approximation.
    When fragments are supplied they drive the copy path and count likelihoods
    condition the dosage at each SNP. On long chunks, a bounded collection of checkpoints replaces per-site
    forward frames, which are replayed a block at a time during smoothing.
    """
    q = np.asarray(xs, dtype=np.float64)
    alt = np.asarray(alt, dtype=np.float64)
    depth = np.asarray(depth, dtype=np.float64)
    switch = np.asarray(rho, dtype=np.float64)
    if q.ndim != 2 or alt.shape != (q.shape[0],) or depth.shape != alt.shape or switch.shape != alt.shape:
        raise ValueError("xs must have shape [S,H] and alt, depth, rho must have shape [S]")
    if q.shape[1] < 1 or ploidy < 1 or beam_max_states < 1 or not 0.0 < beam_mass <= 1.0:
        raise ValueError("H, ploidy, beam_max_states must be positive, and beam_mass must be in (0,1]")
    if not 0.0 <= unif <= 1.0 or not 0.0 <= seq_err <= 1.0:
        raise ValueError("unif and seq_err must be in [0,1]")
    if not np.all(np.isfinite(alt) & np.isfinite(depth) & (alt >= 0.0) & (depth >= alt)):
        raise ValueError("counts must be finite and satisfy 0 <= alt <= depth")
    if not np.all((q >= 0.0) & (q <= 1.0)) or not np.all((switch >= 0.0) & (switch <= 1.0)):
        raise ValueError("xs and rho must contain probabilities in [0,1]")

    s, h = q.shape
    alpha = _validate_alpha(alpha_ibd)
    prior = _CopyPrior(h, ploidy, alpha) if alpha > 0.0 and h > 1 and ploidy > 1 else None
    if qual is not None and obs is None:
        raise ValueError("qual requires fragment observations")
    if state_posteriors is not None and any(not 0 <= t < s for t in state_posteriors):
        raise ValueError("state_posterior keys must be valid local site indices")
    if likelihoods is None:
        likelihood = _site_likelihoods(alt, depth, ploidy, seq_err)
    else:
        likelihood = np.asarray(likelihoods, dtype=np.float64)
        if likelihood.shape != (s, ploidy + 1) or not np.all(np.isfinite(likelihood) & (likelihood >= 0.0)):
            raise ValueError("likelihoods must be finite, nonnegative, and have shape [S,P+1]")
    likelihood = np.maximum(likelihood, _MIN_LIKELIHOOD)

    num = np.zeros((s, h), dtype=np.float64) if collect_em else None
    den = np.zeros_like(num) if collect_em else None
    posterior = np.empty((s, ploidy + 1), dtype=np.float32)
    total = math.comb(h + ploidy - 1, ploidy)
    if stats is not None:
        stats.update(total_states=total, peak_states=0, mean_states=0.0, peak_candidates=0, min_retained_mass=1.0)
    if not s:
        return (posterior, num, den) if collect_em else posterior

    if obs is not None:
        ordered = prepare_observations(*obs, s, qual=qual)
        frag, loc, allele = ordered[:3]
        errors = phred_to_error(ordered[3]).astype(np.float32) if qual is not None else None
        read_panel = np.asarray(xs if xr is None else xr, dtype=np.float32)
        if read_panel.shape != q.shape or not np.all((read_panel >= 0.0) & (read_panel <= 1.0)):
            raise ValueError("xr must match xs and contain probabilities in [0,1]")
        if not 0.0 <= read_err <= 1.0:
            raise ValueError("read_err must be in [0,1]")
        starts_read, sizes, anchors, log_prob = _fragment_likelihoods(frag, loc, allele, read_panel, read_err, errors=errors)
        relative = np.exp(log_prob - log_prob.max(1, keepdims=True)).astype(np.float64)
        read_order = np.argsort(anchors, kind="stable")
        bounds = np.searchsorted(anchors[read_order], np.arange(s + 1))

    codec = _StateCodec(h, ploidy)
    capacity = min(beam_max_states, total)
    if total <= capacity:
        combinations = list(itertools.combinations_with_replacement(range(h), ploidy))
        initial = np.sort(codec.pack(np.asarray(combinations)))
        proposals = [initial]
    else:
        initial = _warm_seeds(codec, q, alt, depth, capacity)
        proposals = _jump_proposals(codec, q, alt, depth) if unif > 0.0 else [initial]
        if prior is not None:
            diagonal = codec.pack(np.broadcast_to(codec.haps[:, None], (h, ploidy)))
            initial = np.union1d(initial, diagonal)
            proposals = [np.union1d(guide, diagonal) for guide in proposals]

    frag_scale = _fragment_site_scale(depth, frag_rho) if obs is not None else None

    def step(t: int, previous: _Frame | None) -> tuple[_Frame, int, float]:
        if previous is None:
            codes = initial
            predict = np.ones(len(initial), dtype=np.float64) / total if prior is None else prior.weights(codec.unpack(codes))
        else:
            guide = proposals[min(t // _GUIDE_WIDTH, len(proposals) - 1)]
            codes, predict = _predict(previous, codec, switch[t], unif, total, guide, prior)
        states = codec.unpack(codes)
        if obs is None:
            emission = _Dosage(q[t], likelihood[t], ploidy).evaluate(states)
            emission /= max(float(emission.max()), _MIN_LIKELIHOOD)
        else:
            at = read_order[bounds[t] : bounds[t + 1]]
            mixture = np.maximum(relative[at][:, states].mean(2), 1e-30)
            log_emission = np.log(mixture).sum(axis=0)
            scale = 1.0 if frag_scale is None else float(frag_scale[t])
            emission = np.exp((log_emission - log_emission.max()) * scale)
        weight = predict * emission
        keep, retained = _retain(weight, capacity, beam_mass)
        return _Frame(codes[keep], _normalize(weight[keep]), emission[keep]), len(codes), retained

    block_size = s if s * capacity <= _FRAME_BUDGET else max(32, math.isqrt(s))
    starts = list(range(0, s, block_size))
    checkpoints: list[_Frame | None] = []
    previous = None
    retained_sum, max_retained, max_candidates, min_mass = 0, 0, 0, 1.0
    for start in starts:
        checkpoints.append(previous)
        frames = []
        for t in range(start, min(start + block_size, s)):
            previous, examined, retained = step(t, previous)
            frames.append(previous)
            size = len(previous.codes)
            retained_sum += size
            max_retained = max(max_retained, size)
            max_candidates = max(max_candidates, examined)
            min_mass = min(min_mass, retained)

    later = None
    beta = None
    for index in range(len(starts) - 1, -1, -1):
        start = starts[index]
        if index < len(starts) - 1:
            frames = []
            previous = checkpoints[index]
            for t in range(start, min(start + block_size, s)):
                previous, _, _ = step(t, previous)
                frames.append(previous)
        for offset in range(len(frames) - 1, -1, -1):
            frame = frames[offset]
            t = start + offset
            if later is None:
                beta = np.ones(len(frame.codes), dtype=np.float64)
            else:
                beta = _backward(frame.codes, later.codes, later.emission * beta, codec, switch[t + 1], unif, total, prior)
            gamma = _normalize(frame.alpha * beta)
            states = codec.unpack(frame.codes)
            posterior[t] = _Dosage(q[t], likelihood[t], ploidy).posterior(states, gamma)
            if state_posteriors is not None and t in state_posteriors:
                state_posteriors[t] = (states, gamma)
            if num is not None and obs is not None:
                _fragment_em_at(
                    read_panel, (loc, allele), starts_read, sizes, read_order[bounds[t] : bounds[t + 1]],
                    relative, states, gamma, read_err, num, den, errors=errors,
                )
            elif num is not None:
                hap = np.bincount(states.ravel(), weights=np.repeat(gamma, ploidy), minlength=h) / ploidy
                wa, wr = hap * q[t], hap * (1.0 - q[t])
                num[t] = alt[t] * wa / max(float(wa.sum()), 1e-30)
                den[t] = num[t] + (depth[t] - alt[t]) * wr / max(float(wr.sum()), 1e-30)
            later = frame
    if stats is not None:
        stats.update(
            peak_states=max_retained, mean_states=retained_sum / s, peak_candidates=max_candidates,
            min_retained_mass=min_mass,
        )
    return (posterior, num, den) if collect_em else posterior

"""Count emissions and calibration for polyploid dosage inference."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import betaln, expit, gammaln, logit, xlogy


@dataclass(frozen=True)
class EmissionParams:
    """Dosage count model. ref_bias multiplies ALT odds, so values below 1 favor REF."""

    model: str = "binomial"
    rho: float = 0.0
    ref_bias: float = 1.0

    def __post_init__(self) -> None:
        if self.model not in ("binomial", "betabinom"):
            raise ValueError(f"Unknown emission model: {self.model!r}")
        if not (0.0 <= self.rho < 1.0):
            raise ValueError("Emission rho must be in [0, 1)")
        if not math.isfinite(self.ref_bias) or self.ref_bias <= 0.0:
            raise ValueError("ref_bias must be finite and positive")


def _dosage_frequencies(ploidy: int, seq_err: float) -> np.ndarray:
    if ploidy < 1:
        raise ValueError("Ploidy must be positive")
    if not 0.0 <= seq_err <= 1.0:
        raise ValueError("seq_err must be in [0, 1]")
    d = np.arange(ploidy + 1, dtype=np.float64) / ploidy
    return d * (1.0 - seq_err) + (1.0 - d) * seq_err


def _count_arrays(alt: np.ndarray, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    alt = np.asarray(alt, dtype=np.float64)
    depth = np.asarray(depth, dtype=np.float64)
    if alt.ndim not in (1, 2) or alt.shape != depth.shape:
        raise ValueError("alt and depth must have the same shape [S] or [S,B]")
    if not np.isfinite(alt).all() or not np.isfinite(depth).all() or np.any((alt < 0.0) | (alt > depth)):
        raise ValueError("Counts must be finite and satisfy 0 <= alt <= depth")
    return alt, depth


def _binomial_log(alt: np.ndarray, ref: np.ndarray, p: np.ndarray) -> np.ndarray:
    if np.any((p == 0.0) | (p == 1.0)):
        return xlogy(alt, p) + xlogy(ref, 1.0 - p)
    return np.log(p) * alt + np.log(1.0 - p) * ref


def _log_rising_correction(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Compute log Γ(x+k) - log Γ(x) - k log x without large-argument cancellation."""
    # For large x, apply the Stirling expansion to the difference directly.
    # Retain log1p(z) - z via its series near zero so it survives multiplication by x.
    safe_x = np.maximum(x, 8.0)
    z = k / safe_x
    lz = np.log1p(z)
    delta = lz - z
    small = z < 1e-4
    z_small = z[small]
    delta[small] = z_small**2 * (-0.5 + z_small * (1.0 / 3.0 - z_small * 0.25))
    inv_x = 1.0 / safe_x
    inv_end = 1.0 / (safe_x + k)
    correction = (inv_end - inv_x) / 12.0 - (inv_end**3 - inv_x**3) / 360.0
    large = (k - 0.5) * lz + safe_x * delta + correction
    if np.all(x >= 8.0):
        return large
    # Only evaluate the direct difference where it is well conditioned.
    small_x = np.minimum(x, 8.0)
    direct = gammaln(small_x + k) - gammaln(small_x) - k * np.log(small_x)
    return np.where(x < 8.0, direct, large)


def dosage_likelihoods(
    alt: np.ndarray,
    depth: np.ndarray,
    ploidy: int,
    *,
    seq_err: float = 0.01,
    params: EmissionParams = EmissionParams(),
) -> np.ndarray:
    """Return max-normalized dosage likelihoods in [S,P+1] or [S,P+1,B] order.

    Beta-Binomial rho is the intra-class correlation of reads at a site.
    Its beta shapes are p*(1/rho-1) and (1-p)*(1/rho-1) after the
    ALT-odds adjustment. The dosage-independent binomial coefficient
    cancels during normalization, including for fractional effective counts.
    """
    alt, depth = _count_arrays(alt, depth)
    f = _dosage_frequencies(ploidy, seq_err)
    if params.ref_bias != 1.0:
        f = expit(logit(f) + math.log(params.ref_bias))
    shape = (1, ploidy + 1) + (1,) * (alt.ndim - 1)
    a = alt[:, None]
    r = (depth - alt)[:, None]
    ll = _binomial_log(a, r, f.reshape(shape))
    if params.model == "betabinom" and params.rho > np.finfo(np.float64).tiny:
        inside = (f > 0.0) & (f < 1.0)
        p = f[inside].reshape((1, -1) + (1,) * (alt.ndim - 1))
        c = (1.0 - params.rho) / params.rho
        smallest_shape = np.finfo(np.float64).tiny
        alpha = np.maximum(p * c, smallest_shape)
        beta = np.maximum((1.0 - p) * c, smallest_shape)
        if c > 1e5:
            ll[:, inside] += (
                _log_rising_correction(alpha, a)
                + _log_rising_correction(beta, r)
                - _log_rising_correction(np.array(c), depth[:, None])
            )
        else:
            ll[:, inside] = betaln(alpha + a, beta + r) - betaln(alpha, beta)

    best = ll.max(axis=1, keepdims=True)
    # Exact endpoint probabilities can rule out every nominal dosage (e.g. a
    # mixed read at a haploid site with zero sequencing error).
    impossible = ~np.isfinite(best)
    ll = np.where(impossible, 0.0, ll - np.where(impossible, 0.0, best))
    return np.exp(ll).astype(np.float32)


def cap_depth(
    alt: np.ndarray,
    depth: np.ndarray,
    max_depth_ratio: float | None,
    *,
    median_depth: float | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Scale ALT/REF counts proportionally above a sample's median-depth multiple."""
    alt, depth = _count_arrays(alt, depth)
    if max_depth_ratio is None:
        return alt, depth
    if not math.isfinite(max_depth_ratio) or max_depth_ratio <= 0.0:
        raise ValueError("max_depth_ratio must be finite and positive")

    if median_depth is None:
        columns = depth[:, None] if depth.ndim == 1 else depth
        med = np.zeros(columns.shape[1], dtype=np.float64)
        for j, col in enumerate(columns.T):
            positive = col[col > 0.0]
            if len(positive):
                med[j] = np.median(positive)
        if depth.ndim == 1:
            med = med[0]
    else:
        med = np.asarray(median_depth, dtype=np.float64)
        if med.ndim and (depth.ndim != 2 or med.shape != (depth.shape[1],)):
            raise ValueError("median_depth must be scalar or one value per sample")
        if not np.isfinite(med).all() or np.any(med < 0.0):
            raise ValueError("median_depth must be finite and nonnegative")

    effective_depth = np.minimum(depth, max_depth_ratio * med)
    scale = np.divide(effective_depth, depth, out=np.zeros_like(depth), where=depth > 0.0)
    return np.minimum(alt * scale, effective_depth), effective_depth


def count_evidence(
    alt: np.ndarray,
    depth: np.ndarray,
    ploidy: int,
    *,
    seq_err: float = 0.01,
    params: EmissionParams = EmissionParams(),
    max_depth_ratio: float | None = None,
    median_depth: float | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build likelihoods with bounded evidence from unusually deep sites."""
    effective_alt, effective_depth = cap_depth(alt, depth, max_depth_ratio, median_depth=median_depth)
    likelihoods = dosage_likelihoods(effective_alt, effective_depth, ploidy, seq_err=seq_err, params=params)
    if max_depth_ratio is not None:
        # Depth far above the cap is evidence of a collapsed repeat. The
        # capped share of the observed depth weights genotype-specific evidence.
        # The remaining share is dosage-independent and leaves the path prior intact.
        reliable = np.divide(
            effective_depth, depth, out=np.ones_like(effective_depth), where=np.asarray(depth) > 0,
        )[:, None].astype(np.float32)
        likelihoods = 1.0 - reliable + reliable * likelihoods
    return effective_alt, effective_depth, likelihoods


def fit_copy_mismatch(
    copied_dosage_post: np.ndarray,
    read_likelihoods: np.ndarray,
    *,
    initial: float,
) -> float:
    """Fit a symmetric per-copy mismatch rate from masked-site predictions and held-out reads.

    Each row of copied_dosage_post is the distribution of nominal panel dosage,
    inferred without the corresponding reads. read_likelihoods is indexed by
    actual dosage. Both arrays have shape (observations, ploidy + 1).
    """
    prior = np.asarray(copied_dosage_post, dtype=np.float64)
    likelihood = np.asarray(read_likelihoods, dtype=np.float64)
    if prior.ndim != 2 or prior.shape != likelihood.shape or prior.shape[1] < 2:
        raise ValueError("Expected matching posterior and likelihood matrices with a dosage axis")
    if not 0.0 <= initial <= 0.5:
        raise ValueError("Copy mismatch estimation needs an initial theta in [0, 0.5]")
    if (
        not np.isfinite(prior).all()
        or np.any(prior < 0.0)
        or not np.allclose(prior.sum(axis=1), 1.0, atol=1e-4)
        or not np.isfinite(likelihood).all()
        or np.any(likelihood < 0.0)
        or np.any(likelihood.max(axis=1) == 0.0)
    ):
        raise ValueError("Expected normalized copy posteriors and nonnegative read likelihoods")
    if not np.any(np.ptp(likelihood, axis=1) > 0.0):
        return initial

    ploidy = prior.shape[1] - 1
    orders = [np.arange(copies + 1) for copies in range(ploidy + 1)]
    coefficients = [
        np.array([math.comb(copies, k) for k in range(copies + 1)], dtype=np.float64)
        for copies in range(ploidy + 1)
    ]

    def loss(theta: float) -> float:
        # Actual dosage is the sum of retained ALT copies and flipped REF copies.
        flipped = [
            coefficients[k] * theta ** orders[k] * (1 - theta) ** (k - orders[k])
            for k in range(ploidy + 1)
        ]
        transition = np.array([
            np.convolve(flipped[k][::-1], flipped[ploidy - k])
            for k in range(ploidy + 1)
        ])
        predicted = np.sum((prior @ transition) * likelihood, axis=1)
        return float(-np.log(np.maximum(predicted, np.finfo(np.float64).tiny)).sum())

    fit = minimize_scalar(loss, bounds=(0.0, 0.5), method="bounded", options={"xatol": 1e-8})
    # Evaluate endpoints explicitly so the exact-copy case can retain theta = 0.
    return float(min((initial, 0.0, fit.x, 0.5), key=loss))


def estimate_emission_params(
    alt: np.ndarray,
    depth: np.ndarray,
    post_or_dosage: np.ndarray,
    ploidy: int,
    *,
    seq_err: float = 0.01,
) -> tuple[float, float]:
    """Fit ALT-odds bias and residual Beta-Binomial rho by weighted moments.

    The calculation conditions on provisional dosages, emphasizing mixed
    genotypes where allele balance is identifiable. Capping the information
    weight of any one cell limits the influence of unusually deep sites.
    Zero-coverage cells and all-zero posterior rows are uninformative.
    """
    alt, depth = _count_arrays(alt, depth)
    f = _dosage_frequencies(ploidy, seq_err)
    provisional = np.asarray(post_or_dosage, dtype=np.float64)
    if provisional.shape == alt.shape:
        dosage = np.arange(ploidy + 1)
        post = (provisional[..., None] == dosage).astype(np.float64)
    else:
        expected_shape = (alt.shape[0], ploidy + 1) + alt.shape[1:]
        if provisional.shape != expected_shape:
            raise ValueError("Provisional dosages or posteriors do not match the count arrays")
        if not np.isfinite(provisional).all() or np.any(provisional < 0.0):
            raise ValueError("Provisional posterior weights must be finite and nonnegative")
        post = np.moveaxis(provisional, 1, -1)

    observed = depth > 0.0
    if not np.any(observed):
        return 0.0, 1.0
    n = depth[observed]
    y = alt[observed] / n
    weights = np.minimum(n, 2.0 * np.median(n))
    post = post[observed]
    total = post.sum(axis=1, keepdims=True)
    weights = weights[:, None] * np.divide(post, total, out=np.zeros_like(post), where=total > 0.0)

    informative = (f > 0.0) & (f < 1.0)
    if ploidy > 1:
        informative[[0, -1]] = False
    weights = weights[:, informative]
    by_dosage = weights.sum(axis=0)
    if not np.any(by_dosage > 0.0):
        return 0.0, 1.0

    target = np.dot(y, weights.sum(axis=1))
    base_odds = logit(f[informative])

    def score(log_bias: float) -> float:
        # A unit quadratic prior on log bias shrinks very small cohorts toward no bias.
        return float(np.dot(by_dosage, expit(base_odds + log_bias)) - target + log_bias)

    lo, hi = -8.0, 8.0
    if score(lo) >= 0.0:
        bias_log = lo
    elif score(hi) <= 0.0:
        bias_log = hi
    else:
        bias_log = brentq(score, lo, hi)
    p = expit(base_odds + bias_log)
    variance = p * (1.0 - p)
    repeated = n > 1.0
    inverse_n = 1.0 / n[repeated, None]
    effective_weights = weights[repeated]
    rho_den = np.sum(effective_weights * variance * (1.0 - inverse_n))
    if rho_den <= 0.0:
        return 0.0, math.exp(bias_log)
    rho_num = np.sum(effective_weights * (np.square(y[repeated, None] - p) - variance * inverse_n))
    rho = np.clip(rho_num / rho_den, 0.0, np.nextafter(1.0, 0.0))
    return float(rho), math.exp(bias_log)


def calibration_metrics(post: np.ndarray, truth: np.ndarray, *, n_bins: int = 10) -> dict[str, float]:
    """Compute multiclass Brier, equal-width top-label ECE, false-het rate and accuracy."""
    post = np.asarray(post, dtype=np.float64)
    truth = np.asarray(truth)
    if post.ndim < 2 or post.shape[:-1] != truth.shape or post.shape[-1] < 2 or n_bins < 1:
        raise ValueError("Expected nonempty post and truth with a final post dosage axis")
    p = post.reshape(-1, post.shape[-1])
    labels = truth.reshape(-1)
    ploidy = p.shape[1] - 1
    if not len(labels) or not np.isfinite(labels).all() or np.any((labels < 0) | (labels > ploidy)):
        raise ValueError("Truth must contain known dosages in 0..ploidy")
    d = labels.astype(np.intp)
    if np.any(d != labels):
        raise ValueError("Truth dosages must be integers")
    if np.any(p < 0.0) or not np.isfinite(p).all() or not np.allclose(p.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError("Posteriors must be normalized probability distributions")
    call = p.argmax(axis=1)
    correct = call == d
    confidence = p[np.arange(len(d)), call]
    bin_ids = np.minimum((confidence * n_bins).astype(np.intp), n_bins - 1)
    signed_error = np.bincount(bin_ids, weights=confidence - correct, minlength=n_bins)
    brier = np.mean(np.square(p).sum(axis=1) - 2.0 * p[np.arange(len(d)), d] + 1.0)
    homo = (d == 0) | (d == ploidy)
    false_het = (call[homo] > 0) & (call[homo] < ploidy)
    return {
        "brier": float(brier),
        "ece": float(np.abs(signed_error).sum() / len(d)),
        "false_het_rate": float(false_het.mean()) if np.any(homo) else float("nan"),
        "accuracy": float(correct.mean()),
    }

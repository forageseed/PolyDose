"""Optional base-error, recombination, and copy-state models for PolyDose."""

from __future__ import annotations

import gzip
import math
from pathlib import Path

import numpy as np

from .panel import Sites


def phred_to_error(qual, min_err: float = 0.005, max_err: float = 0.5) -> np.ndarray:
    """Convert numeric Phred scores to biallelic mismatch probabilities."""
    if not 0.0 < min_err <= max_err <= 0.5:
        raise ValueError("Require 0 < min_err <= max_err <= 0.5")
    q = np.asarray(qual, dtype=np.float64)
    if not np.all(np.isfinite(q) & (q >= 0)):
        raise ValueError("Phred scores must be finite and nonnegative")
    return np.clip(np.power(10.0, -q / 10.0), min_err, max_err)


def _chromosomes(sites: Sites):
    for chrom, lo, hi in sites.chrom_slices:
        pos = sites.pos[lo:hi]
        if np.any(pos[1:] < pos[:-1]):
            raise ValueError(f"Sites must be sorted by position within {chrom}")
        yield chrom, lo, hi, pos


def load_genetic_map_rho(
    sites: Sites, map_tsv: str | Path, *, max_rho: float = 0.999999, fallback_lam: float | None = None,
) -> np.ndarray:
    """Return incoming-interval switch probabilities from a three-column chrom/pos/cM map.

    Chromosome starts and same-position intervals have probability zero. Map
    endpoints are extended with the nearest interval's slope. A missing or
    one-marker chromosome needs an explicit physical-rate fallback.
    """
    if not 0.0 < max_rho <= 1.0:
        raise ValueError("max_rho must be in (0, 1]")
    if fallback_lam is not None and (not math.isfinite(fallback_lam) or fallback_lam < 0):
        raise ValueError("fallback_lam must be finite and nonnegative")
    markers: dict[str, dict[int, float]] = {}
    opener = gzip.open if str(map_tsv).endswith(".gz") else open
    with opener(map_tsv, "rt", encoding="utf-8-sig") as stream:
        for lineno, line in enumerate(stream, 1):
            row = line.partition("#")[0].split()
            if not row or [cell.lower() for cell in row] == ["chrom", "pos", "cm"]:
                continue
            try:
                chrom, pos_text, cm_text = row
                pos, cm = int(pos_text), float(cm_text)
                if pos < 0 or not math.isfinite(cm) or cm < 0:
                    raise ValueError
            except ValueError:
                raise ValueError(f"Invalid chrom/pos/cM at line {lineno} of {map_tsv}") from None
            table = markers.setdefault(chrom, {})
            if pos in table and table[pos] != cm:
                raise ValueError(f"Conflicting cM values for {chrom}:{pos} at line {lineno}")
            table[pos] = cm

    rho = np.zeros(len(sites), dtype=np.float32)
    for chrom, lo, hi, pos in _chromosomes(sites):
        if len(pos) < 2:
            continue
        points = sorted(markers.get(chrom, {}).items())
        if len(points) < 2:
            if fallback_lam is None:
                raise ValueError(f"Genetic map needs at least two distinct markers for {chrom}")
            distance = np.diff(pos).astype(np.float64) * fallback_lam
        else:
            xp, cm = np.asarray(points, dtype=np.float64).T
            if np.any(np.diff(cm) < 0):
                raise ValueError(f"Genetic positions must be nondecreasing within {chrom}")
            genetic = np.interp(pos, xp, cm)
            left, right = pos < xp[0], pos > xp[-1]
            genetic[left] += (pos[left] - xp[0]) * (cm[1] - cm[0]) / (xp[1] - xp[0])
            genetic[right] += (pos[right] - xp[-1]) * (cm[-1] - cm[-2]) / (xp[-1] - xp[-2])
            distance = np.maximum(np.diff(genetic), 0.0) / 100.0
        rho[lo + 1 : hi] = np.minimum(-np.expm1(-distance), max_rho)
    return rho


def _panel_array(sites: int, panel_mat) -> np.ndarray:
    panel = np.asarray(panel_mat)
    if panel.ndim != 2 or panel.shape[0] != sites or panel.shape[1] < 1:
        raise ValueError("panel_mat must have shape [sites, haplotypes]")
    if not np.all(np.isnan(panel) | ((panel >= 0.0) & (panel <= 1.0))):
        raise ValueError("Panel alleles must be probabilities in [0, 1] or NaN")
    return panel


def _ld_decay(pos: np.ndarray, panel: np.ndarray, lag: int) -> tuple[np.ndarray, np.ndarray]:
    """One pair per SNP, comparing comparable physical lags with pairwise deletion."""
    i = np.arange(len(pos))
    right = np.minimum(np.searchsorted(pos, pos + lag), len(pos) - 1)
    left = np.maximum(right - 1, i + 1).clip(max=len(pos) - 1)
    j = np.where(np.abs(pos[left] - pos - lag) < np.abs(pos[right] - pos - lag), left, right)
    gap = pos[j] - pos
    i = i[(gap >= lag / 2) & (gap <= lag * 2)]
    x_mid = pos[i] + gap[i] // 2
    decay = np.full(len(i), np.nan)
    for start in range(0, len(i), 4096):
        rows = i[start : start + 4096]
        x, y = panel[rows].astype(np.float64), panel[j[rows]].astype(np.float64)
        known = np.isfinite(x) & np.isfinite(y)
        n = known.sum(axis=1)
        x, y = np.where(known, x, 0.0), np.where(known, y, 0.0)
        sx, sy = x.sum(axis=1), y.sum(axis=1)
        nx, ny = sx / np.maximum(n, 1), sy / np.maximum(n, 1)
        vx, vy = (x * x).sum(axis=1) - sx * nx, (y * y).sum(axis=1) - sy * ny
        cov = (x * y).sum(axis=1) - sx * ny
        valid = (n >= 6) & (np.minimum(sx, n - sx) >= 2) & (np.minimum(sy, n - sy) >= 2)
        valid &= (vx > 1e-12) & (vy > 1e-12)
        # Remove the approximate finite-panel r² floor. Weak LD has limited
        # resolution, so cap the estimated decay rather than logging zero.
        r2 = np.divide(cov**2, vx * vy, out=np.zeros(len(rows)), where=valid)
        bias = 1.0 / np.maximum(n - 1, 1)
        corrected = (r2 - bias) / np.maximum(1.0 - bias, 1e-12)
        rate = -np.log(np.clip(corrected, 0.05, 1.0)) / gap[rows]
        decay[start : start + len(rows)] = np.where(valid, rate, np.nan)
    keep = np.isfinite(decay)
    return x_mid[keep], decay[keep]


def estimate_local_lam_from_panel(
    sites: Sites, panel_mat, window_bp: int = 1_000_000, base_lam: float = 1e-4, *,
    shrinkage_pairs: float = 50.0, min_multiplier: float = 0.1, max_multiplier: float = 5.0,
) -> np.ndarray:
    """Estimate incoming-interval rates from sliding-window panel LD decay.

    Center each chromosome on its pooled LD decay. Regularize the local
    rate ratio toward one with pseudo-pairs of chromosome-wide decay.
    This is an LD-based relative-rate proxy for the copying HMM.
    """
    if window_bp < 2 or not math.isfinite(base_lam) or base_lam < 0:
        raise ValueError("Require window_bp >= 2 and a finite, nonnegative base_lam")
    if not math.isfinite(shrinkage_pairs) or shrinkage_pairs <= 0:
        raise ValueError("shrinkage_pairs must be positive and finite")
    if not 0 < min_multiplier <= 1 <= max_multiplier < math.inf:
        raise ValueError("Multipliers must bracket 1 and be positive and finite")
    panel = _panel_array(len(sites), panel_mat)
    lam = np.full(len(sites), base_lam, dtype=np.float64)
    for _, lo, hi, pos in _chromosomes(sites):
        positive_gaps = np.diff(pos)
        positive_gaps = positive_gaps[positive_gaps > 0]
        if panel.shape[1] < 6 or not positive_gaps.size or base_lam == 0:
            continue
        lag = min(max(1, window_bp // 100, int(np.median(positive_gaps))), max(1, window_bp // 4))
        mid, decay = _ld_decay(pos, panel[lo:hi], lag)
        if not decay.size or (background := float(decay.mean())) <= 0:
            continue
        cumulative = np.r_[0.0, np.cumsum(decay)]
        interval = pos[1:] - np.diff(pos) // 2
        start = np.searchsorted(mid, interval - window_bp // 2)
        end = np.searchsorted(mid, interval + window_bp // 2, side="right")
        n = end - start
        local = np.maximum(cumulative[end] - cumulative[start], 0.0)
        # Give a prior effective count to the pooled rate; unsupported
        # windows recover the baseline exactly, including chromosome breaks.
        ratio = (local / background + shrinkage_pairs) / (n + shrinkage_pairs)
        lam[lo + 1 : hi] *= np.clip(ratio, min_multiplier, max_multiplier)
    return lam


def _validate_alpha(alpha_ibd: float | None) -> float:
    alpha = 0.0 if alpha_ibd is None else float(alpha_ibd)
    if not 0.0 <= alpha < 1.0:
        raise ValueError("alpha_ibd must be in [0, 1)")
    return alpha


class _CopyPrior:
    """Mix the background with one-pair and full-pair copying models."""

    def __init__(self, haps: int, ploidy: int, alpha: float, base: str = "uniform"):
        self.alpha = alpha if ploidy > 1 else 0.0
        self.base = base
        self.haps = haps
        self.ploidy = ploidy
        self.units = (ploidy + 1) // 2
        self.log_factorial = np.r_[0.0, np.cumsum(np.log(np.arange(1, ploidy + 1)))]
        collision = 2.0 / (haps + 1) if base == "uniform" else 1.0 / haps
        self.pair_scale = 0.5 * self.alpha / (math.comb(ploidy, 2) * collision) if self.alpha else 0.0

    def _background(self, counts: np.ndarray, ploidy: int) -> float | np.ndarray:
        if self.base == "uniform":
            return 1.0 / math.comb(self.haps + ploidy - 1, ploidy)
        return np.exp(self.log_factorial[ploidy] - self.log_factorial[counts].sum(axis=1) - ploidy * math.log(self.haps))

    def weights(self, states: np.ndarray) -> np.ndarray:
        copies = np.arange(states.shape[1])
        different = states[:, 1:] != states[:, :-1]
        starts = np.column_stack((np.ones(len(states), dtype=bool), different))
        run = copies - np.maximum.accumulate(np.where(starts, copies, 0), axis=1)
        ends = np.column_stack((different, np.ones(len(states), dtype=bool)))
        counts = np.where(ends, run + 1, 0)
        background = self._background(counts, self.ploidy)
        if self.alpha == 0.0:
            return np.broadcast_to(background, (len(states),)).copy()
        # The first component conditions exchangeable background draws on
        # a specified pair sharing its copy label.
        ordinary = background * (1.0 - self.alpha + self.pair_scale * run.sum(axis=1))
        # In the second component draw ceil(P/2) units and duplicate all
        # pairs. For odd P, one of the units stays single, uniformly at random.
        odd = counts % 2
        valid = odd.sum(axis=1) == self.ploidy % 2
        unit_counts = (counts + 1) // 2
        singleton = (odd * unit_counts).sum(axis=1) / self.units if self.ploidy % 2 else 1.0
        paired = np.where(valid, singleton * self._background(unit_counts, self.units), 0.0)
        return ordinary + (0.5 * self.alpha) * paired


def compute_state_prior(
    states, num_haps: int, alpha_ibd: float | None = None, *, base: str = "uniform",
) -> np.ndarray:
    """Return full-space prior mass for each requested multiset of copy labels.

    The background is uniform on multisets or multinomial on independent
    labelled draws. Alpha is the mixture mass assigned to two copy-sharing
    components in equal proportions: one forced equal pair and a draw of
    paired copy units. The latter also supports balanced heterozygotes.
    """
    states = np.asarray(states)
    if (states.ndim != 2 or states.shape[1] < 1 or num_haps < 1
            or not np.issubdtype(states.dtype, np.integer) or np.any((states < 0) | (states >= num_haps))):
        raise ValueError("states must have shape [states, ploidy] with valid integer haplotype indices")
    if base not in {"uniform", "multinomial"}:
        raise ValueError("base must be uniform or multinomial")
    alpha = _validate_alpha(alpha_ibd)
    ploidy = states.shape[1]
    if num_haps == 1 or (alpha == 0 and base == "uniform"):
        return np.full(len(states), 1.0 / math.comb(num_haps + ploidy - 1, ploidy))
    return _CopyPrior(num_haps, ploidy, alpha, base).weights(np.sort(states, axis=1))


def _pair_contrast(haps: int, ploidy: int, base: str) -> float:
    """Increase in identity in the two-component mixture at unit alpha."""
    if base == "uniform":
        background = 2.0 / (haps + 1)
        shared = 3.0 / (haps + 2)
        disjoint = 2.0 * (haps + 5) / ((haps + 2) * (haps + 3))
    else:
        background = shared = disjoint = 1.0 / haps
    pairs = math.comb(ploidy, 2)
    one_pair = (1.0 + 2 * (ploidy - 2) * shared + math.comb(ploidy - 2, 2) * disjoint) / pairs
    paired_units = background + (1.0 - background) * (ploidy // 2) / pairs
    return (0.5 * (one_pair + paired_units) - background) / (1.0 - background)


def estimate_alpha_ibd(
    dosage, panel_mat, ploidy: int, *, weights=None, shrinkage_sites: float = 50.0,
    max_alpha: float = 0.95, base: str = "uniform",
) -> float:
    """Fit excess copy sharing from hard dosages or normalized dosage posteriors.

    Uses the across-site deficit in allelic pairwise disagreement relative to
    the panel background. Pass a disjoint calibration subset or thin correlated
    markers with weights. Unknown hard dosages and monomorphic sites carry no
    information. Shrinkage is in equivalent maximally informative SNPs.
    """
    if ploidy < 2 or base not in {"uniform", "multinomial"}:
        raise ValueError("Require ploidy >= 2 and a uniform or multinomial background")
    if not math.isfinite(shrinkage_sites) or shrinkage_sites < 0:
        raise ValueError("shrinkage_sites must be finite and nonnegative")
    _validate_alpha(max_alpha)
    obs = np.asarray(dosage, dtype=np.float64)
    if obs.ndim not in (1, 2):
        raise ValueError("dosage must have shape [sites] or [sites, ploidy+1]")
    panel = _panel_array(len(obs), panel_mat)
    if obs.ndim == 1:
        if not np.all(np.isnan(obs) | (np.isfinite(obs) & (obs >= 0) & (obs <= ploidy) & (obs == np.floor(obs)))):
            raise ValueError("Hard dosages must be integer values in [0, ploidy] or NaN")
        disagreement = obs * (ploidy - obs)
    elif obs.shape == (len(panel), ploidy + 1):
        if not np.all(np.isfinite(obs) & (obs >= 0)) or not np.allclose(obs.sum(axis=1), 1, atol=1e-5):
            raise ValueError("Dosage posteriors must be finite, nonnegative and sum to 1")
        d = np.arange(ploidy + 1, dtype=np.float64)
        disagreement = obs @ (d * (ploidy - d))
    else:
        raise ValueError("dosage must have shape [sites] or [sites, ploidy+1]")
    w = np.ones(len(obs)) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (len(obs),) or not np.all(np.isfinite(w) & (w >= 0)):
        raise ValueError("weights must be finite, nonnegative and have shape [sites]")
    if panel.shape[1] < 2:
        return 0.0
    known = np.isfinite(panel)
    p = np.nansum(panel, axis=1, dtype=np.float64) / np.maximum(known.sum(axis=1), 1)
    q = np.where(known, panel, p[:, None])
    same = (2 * q * (1 - q)).mean(axis=1)
    separation = np.maximum(2 * p * (1 - p) - same, 0.0)
    if base == "uniform":
        separation *= panel.shape[1] / (panel.shape[1] + 1)
    background = same + separation
    contrast = _pair_contrast(panel.shape[1], ploidy, base)
    leverage = separation * contrast
    dd = disagreement * (2.0 / (ploidy * (ploidy - 1)))
    signal = w * leverage
    numerator = float(np.nansum(signal * (background - dd)))
    denominator = float(np.sum(np.where(np.isfinite(dd), signal * leverage, 0.0))) + shrinkage_sites * (0.5 * contrast) ** 2
    return float(np.clip(numerator / denominator, 0.0, max_alpha)) if denominator > 0 else 0.0

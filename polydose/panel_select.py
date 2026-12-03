"""Select a window of plausible copying haplotypes for a single sample."""
from __future__ import annotations

import numpy as np


def _window_geometry(
    panel: np.ndarray, alt: np.ndarray, depth: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted least-squares terms for fitting a multiset of copying haplotypes."""
    if not depth.size:
        h = panel.shape[1]
        return np.zeros((h, h)), np.zeros(h)
    weights = np.minimum(depth, 4.0 * np.median(depth))
    weights = weights / weights.sum()
    center = panel.mean(1)
    x = panel - center[:, None]
    return x.T @ (x * weights[:, None]), x.T @ (weights * (alt / depth - center))


def _fit_copy_state(gram: np.ndarray, correlation: np.ndarray, ploidy: int) -> tuple[np.ndarray, np.ndarray]:
    """Greedy copy additions followed by one-copy exchanges, with replacement."""
    diagonal = np.diag(gram)
    effect = -ploidy * correlation
    state = np.empty(ploidy, dtype=np.intp)
    for i in range(ploidy):
        best = int(np.argmin(2.0 * effect + diagonal))
        state[i] = best
        effect = effect + gram[:, best]
    for _ in range(4):
        changed = False
        for i, old in enumerate(state):
            effect = effect - gram[:, old]
            score = 2.0 * effect + diagonal
            best = int(np.argmin(score))
            if score[best] < score[old] - 1e-12:
                state[i] = best
                changed = True
            effect = effect + gram[:, state[i]]
        if not changed:
            break
    # For each haplotype, the extra loss from replacing the most compatible copy.
    score = 2.0 * (effect[:, None] - gram[:, state]) + diagonal[:, None]
    gap = np.maximum(np.min(score - score[state, np.arange(ploidy)][None, :], axis=1), 0.0)
    return np.sort(state), gap


def select_chunk_haplotypes(
    panel: np.ndarray,
    alt: np.ndarray,
    depth: np.ndarray,
    ploidy: int,
    max_panel_haps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the selected window and its column indices in the original panel.

    Fit a read-depth-weighted mixture of P copies in the full window and, when
    there are enough covered sites, in shorter subwindows. Copy votes take
    precedence in the ranking. Near-best substitutions and their distance to
    already selected haplotypes fill remaining slots. Columns identical at all
    observed sites contribute only one representative until distinct options
    are exhausted. Missing panel probabilities are treated as 0.5 for scoring.
    """
    panel = np.asarray(panel)
    alt = np.asarray(alt, dtype=np.float64)
    depth = np.asarray(depth, dtype=np.float64)
    if panel.ndim != 2 or alt.shape != (panel.shape[0],) or depth.shape != alt.shape:
        raise ValueError("panel must have shape [S,H], with alt and depth of shape [S]")
    if panel.shape[1] < 1 or ploidy < 1 or max_panel_haps < 1:
        raise ValueError("H, ploidy, and max_panel_haps must be positive")
    if not np.all(np.isfinite(alt) & np.isfinite(depth) & (alt >= 0.0) & (depth >= alt)):
        raise ValueError("counts must be finite and satisfy 0 <= alt <= depth")

    h = panel.shape[1]
    k = min(max_panel_haps, h)
    if k == h:
        return panel, np.arange(h, dtype=np.intp)

    observed = np.flatnonzero(depth > 0.0)
    comparable = panel[observed] if observed.size else panel
    comparable = np.nan_to_num(comparable, nan=0.5).astype(np.float64, copy=False)
    if np.any((comparable < 0.0) | (comparable > 1.0)):
        raise ValueError("panel probabilities must be in [0, 1] or NaN")
    _, reps = np.unique(comparable.T, axis=0, return_index=True)
    reps = np.sort(reps)
    x = comparable[:, reps]

    priority = np.zeros(reps.size, dtype=np.float64)
    if observed.size:
        a, d = alt[observed], depth[observed]
        gram, corr = _window_geometry(x, a, d)
        n_windows = min(6, max(1, observed.size // 64))
        full_state, full_gap = _fit_copy_state(gram, corr, ploidy)
        votes = np.bincount(full_state, minlength=reps.size).astype(np.float64)
        quality = 1.0 / (1.0 + full_gap / max(float(np.median(np.diag(gram))), 1e-12))
        if n_windows > 1:
            local_votes = np.zeros_like(votes)
            for block in np.array_split(np.arange(observed.size), n_windows):
                local_gram, local_corr = _window_geometry(x[block], a[block], d[block])
                local_state, _ = _fit_copy_state(local_gram, local_corr, ploidy)
                local_votes += np.bincount(local_state, minlength=reps.size)
            votes = 0.5 * (votes + local_votes / n_windows)
        priority = votes + 0.15 * quality
    else:
        gram = x.T @ x / max(1, len(x))

    diag = np.diag(gram)
    distance = np.maximum(diag[:, None] + diag[None, :] - 2.0 * gram, 0.0)
    scale = max(float(distance.max(initial=0.0)), 1e-12)
    nearest = np.full(reps.size, scale, dtype=np.float64)
    selected = np.empty(min(k, reps.size), dtype=np.intp)
    for j in range(selected.size):
        index = int(np.argmax(priority + 0.10 * nearest / scale))
        selected[j] = reps[index]
        priority[index] = -np.inf
        nearest = np.minimum(nearest, distance[index])
    if selected.size < k:
        duplicates = np.setdiff1d(np.arange(h), reps, assume_unique=True)
        selected = np.concatenate((selected, duplicates[: k - selected.size]))
    indices = np.sort(selected)
    return panel[:, indices], indices

"""Chunk-local phased cohort panels with sample-level leave-one-out calling."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
from scipy.special import expit

from ._inference import ChunkInference, InferenceOptions, Observations, StatePosteriors
from .hmm import (
    DEFAULT_LAM,
    DEFAULT_READ_ERR,
    DEFAULT_SEQ_ERR,
    DEFAULT_THETA,
    DEFAULT_UNIF,
    compute_rho,
    make_chunks,
    prepare_observations,
    prepare_panel_arrays,
)
from .log import peak_rss_mib
from .panel_select import select_chunk_haplotypes


@dataclass(frozen=True)
class PhasingOptions:
    """Control posterior copying and the use of donor read evidence."""

    strategy: str = "posterior_copy"
    low_confidence: str = "soft"
    confidence: float = 0.85
    min_depth: int = 2
    novel_prior: float = 0.03
    fragment_assignment: float = 0.75
    anchor_stride: int = 8
    dense_anchor_stride: int | None = 2
    dense_min_mean_depth: float = 6.0

    def __post_init__(self) -> None:
        if self.strategy not in {"posterior_copy", "posterior_only"}:
            raise ValueError("strategy must be posterior_copy or posterior_only")
        if self.low_confidence not in {"soft", "nan"}:
            raise ValueError("low_confidence must be soft or nan")
        if not 0.5 < self.confidence <= 1 or not 0.5 < self.fragment_assignment <= 1:
            raise ValueError("confidence and fragment_assignment must be in (0.5, 1]")
        if (not 0 < self.novel_prior < 0.5 or self.min_depth < 1
                or not isinstance(self.anchor_stride, (int, np.integer)) or self.anchor_stride < 1):
            raise ValueError("Expected a novel_prior in (0, 0.5) and positive depth and anchor stride")
        if (self.dense_anchor_stride is not None
                and (not isinstance(self.dense_anchor_stride, (int, np.integer)) or self.dense_anchor_stride < 1)):
            raise ValueError("dense_anchor_stride must be a positive integer or None")
        if not np.isfinite(self.dense_min_mean_depth) or self.dense_min_mean_depth < 0:
            raise ValueError("dense_min_mean_depth must be finite and nonnegative")

    def stride_for(self, mean_depth: float) -> int:
        """Use denser state anchors for samples with enough read evidence."""
        if self.dense_anchor_stride is not None and mean_depth >= self.dense_min_mean_depth:
            return min(self.anchor_stride, self.dense_anchor_stride)
        return self.anchor_stride


@dataclass(frozen=True)
class PhasedHaplotypes:
    """One sample's locally phased [sites, copies] probabilities and ancestry."""

    sample_id: str
    probabilities: np.ndarray
    quality: np.ndarray
    sources: frozenset[str] = frozenset()


def _validate_panel(panel: np.ndarray) -> np.ndarray:
    panel = np.asarray(panel, dtype=np.float32)
    invalid = (~np.isnan(panel)) & ((panel < 0) | (panel > 1))
    if panel.ndim != 2 or min(panel.shape) < 1 or np.any(invalid):
        raise ValueError("Panel must be a nonempty [sites, haplotypes] array of probabilities or NaN")
    return panel


def _validate_counts(alt, depth, shape):
    alt = np.asarray(alt)
    depth = np.asarray(depth)
    if alt.shape != shape or depth.shape != shape:
        raise ValueError(f"ALT and depth must have shape {shape}")
    if not np.all(np.isfinite(depth) & np.isfinite(alt) & (alt >= 0) & (depth >= alt)):
        raise ValueError("Counts must be finite and satisfy 0 <= ALT <= depth")
    return alt, depth


def _align_copies(previous: np.ndarray, mode: np.ndarray) -> np.ndarray:
    """Keep shared copies on their previous tracks through a multiset transition."""
    remaining = mode.tolist()
    shared = np.isin(previous, mode)
    aligned = previous.copy()
    for i in np.flatnonzero(shared):
        if previous[i] in remaining:
            remaining.remove(previous[i])
        else:
            shared[i] = False
    aligned[~shared] = remaining
    return aligned


def _copy_probabilities(panel, state_posteriors, ploidy, confidence):
    """Use matched copies first and share only the residual allele mass."""
    anchors = np.array(sorted(site for site, row in state_posteriors.items() if row is not None))
    if not len(anchors) or anchors[0] < 0 or anchors[-1] >= len(panel):
        raise ValueError("Expected at least one populated state posterior anchor within the window")
    paths = np.empty((len(anchors), ploidy), dtype=np.intp)
    support = np.empty(paths.shape, dtype=np.float32)
    family = np.empty((len(anchors), panel.shape[1]), dtype=np.float32)

    last_states = None
    for i, site in enumerate(anchors):
        states, weights = state_posteriors[site]
        if states is not last_states:
            if (states.ndim != 2 or states.shape[1] != ploidy or len(states) < 1
                    or np.any((states < 0) | (states >= panel.shape[1]))):
                raise ValueError("State posteriors must use indices into the supplied panel")
            ordered = np.sort(states, axis=1).astype(np.intp, copy=False)
            ranks = np.zeros_like(ordered)
            for copy in range(1, ploidy):
                ranks[:, copy] = np.where(ordered[:, copy] == ordered[:, copy - 1], ranks[:, copy - 1] + 1, 0)
            copy_bins = (ordered * ploidy + ranks).ravel()
            last_states = states
        total = weights.sum(dtype=np.float64)
        if weights.shape != (len(states),) or not np.isfinite(total) or total <= 0 or np.any(weights < 0):
            raise ValueError("Expected finite nonnegative weights with positive posterior mass")
        weight = weights / total
        mode = states[weight.argmax()]
        path = mode if i == 0 else _align_copies(paths[i - 1], mode)
        paths[i] = path
        mass = np.bincount(
            copy_bins, weights=np.repeat(weight, ploidy), minlength=panel.shape[1] * ploidy,
        ).reshape(-1, ploidy)
        for hap in np.unique(path):
            copies = np.flatnonzero(path == hap)
            support[i, copies] = mass[hap, :len(copies)]
        family[i] = mass.sum(axis=1)

    # The exporter sees a local copying path, phased up to arbitrary track labels.
    sites = np.arange(len(panel))
    right = np.minimum(np.searchsorted(anchors, sites), len(anchors) - 1)
    left = np.maximum(right - 1, 0)
    closest = np.where(sites - anchors[left] <= anchors[right] - sites, left, right)
    panel = np.nan_to_num(panel, nan=0.5)
    copied = panel[sites[:, None], paths[closest]]
    expected_dosage = np.einsum("sh,sh->s", panel, family[closest])
    certainty = np.clip(support[closest], 0, 1)
    matched = certainty * copied
    unmatched = 1.0 - certainty
    unresolved = unmatched.sum(axis=1)
    background = np.divide(
        expected_dosage - matched.sum(axis=1), unresolved,
        out=np.zeros_like(unresolved), where=unresolved > 0,
    )
    q = matched + unmatched * np.clip(background, 0, 1)[:, None]
    return np.where(certainty >= confidence, copied, np.clip(q, 0, 1))


def _count_posterior(prior, alt, depth, seq_err, dosage_posterior):
    """Allocate a dosage distribution to copies using their relative allele priors."""
    n, ploidy = prior.shape
    prefix = np.zeros((ploidy + 1, n, ploidy + 1))
    prefix[0, :, 0] = 1
    for i, p in enumerate(prior.T):
        prefix[i + 1] = prefix[i] * (1 - p[:, None])
        prefix[i + 1, :, 1:] += prefix[i, :, :-1] * p[:, None]
    if dosage_posterior is None:
        freq = seq_err + (1 - 2 * seq_err) * np.arange(ploidy + 1) / ploidy
        log_lik = alt[:, None] * np.log(freq) + (depth - alt)[:, None] * np.log1p(-freq)
        likelihood = np.exp(log_lik - log_lik.max(axis=1, keepdims=True))
    else:
        # P(copy | dosage, tracks) P(dosage | reads) only uses the count
        # likelihood once, even when the state posteriors used the same reads.
        likelihood = dosage_posterior / prefix[-1]
    evidence = np.sum(prefix[-1] * likelihood, axis=1)
    post = np.empty_like(prior)
    for i in range(ploidy - 1, -1, -1):
        p = prior[:, i]
        post[:, i] = p * np.sum(prefix[i, :, :i + 1] * likelihood[:, 1:i + 2], axis=1) / evidence
        likelihood[:, :i + 1] = likelihood[:, :i + 1] * (1 - p[:, None]) + likelihood[:, 1:i + 2] * p[:, None]
    return post


def _fragment_posterior(templates, prior, alt, depth, obs, read_err, assignment_threshold):
    """Assign fragments from their flanks, withholding each focal allele in turn."""
    frag, local, allele = obs
    site = local.astype(np.intp, copy=False)
    starts = np.flatnonzero(np.r_[True, frag[1:] != frag[:-1]])
    sizes = np.diff(np.r_[starts, len(frag)])
    template_alt = templates[site]
    observed_prob = read_err + (1 - 2 * read_err) * np.where(allele[:, None], template_alt, 1 - template_alt)
    log_prob = np.log(observed_prob)
    within_fragment = frag[1:] == frag[:-1]
    same_focal_site = within_fragment & (site[1:] == site[:-1])
    focal = log_prob
    if np.any(same_focal_site):
        groups = np.flatnonzero(np.r_[True, ~same_focal_site])
        group_sizes = np.diff(np.r_[groups, len(frag)])
        focal = np.repeat(np.add.reduceat(log_prob, groups, axis=0), group_sizes, axis=0)
    flank = np.repeat(np.add.reduceat(log_prob, starts, axis=0), sizes, axis=0) - focal
    copy_weight = np.exp(flank - flank.max(axis=1, keepdims=True))
    copy_weight /= copy_weight.sum(axis=1, keepdims=True)
    linked = (np.repeat(sizes, sizes) > 1) & (copy_weight.max(axis=1) >= assignment_threshold)
    phase_sites = np.bincount(site[linked], minlength=len(templates)) > 0
    observed_depth = np.bincount(site, minlength=len(templates))
    observed_alt = np.bincount(site, weights=allele, minlength=len(templates))
    phase_sites &= (observed_depth == depth) & (observed_alt == alt)
    phase_sites[site[1:][same_focal_site]] = False

    # Per-copy Bayes factors marginalize the fragment's other possible origins.
    p = prior[site]
    background = read_err + (1 - 2 * read_err) * np.where(allele[:, None], p, 1 - p)
    other = np.sum(copy_weight * background, axis=1, keepdims=True) - copy_weight * background
    under_alt = np.where(allele == 1, 1 - read_err, read_err)[:, None]
    log_ratio = np.log(other + copy_weight * under_alt) - np.log(other + copy_weight * (1 - under_alt))
    log_odds = np.log(prior) - np.log1p(-prior)
    np.add.at(log_odds, site, log_ratio)
    return expit(log_odds), phase_sites


def extract_phased_haplotypes(
    sample_id: str,
    panel: np.ndarray,
    state_posteriors: StatePosteriors,
    alt: np.ndarray,
    depth: np.ndarray,
    ploidy: int,
    *,
    options: PhasingOptions = PhasingOptions(),
    observations: Observations | None = None,
    dosage_posterior: np.ndarray | None = None,
    seq_err: float = DEFAULT_SEQ_ERR,
    read_err: float = DEFAULT_READ_ERR,
    sources: frozenset[str] = frozenset(),
) -> PhasedHaplotypes:
    """Extract P local tracks from the anchors populated by ChunkInference.

    `panel` uses the same column coordinates as `state_posteriors`. Counts may
    update the copied prior. If fragments resolve an origin from flanking sites,
    the fragment update replaces the unphased count update at that site.
    If dosage_posterior is supplied, allocate the HMM dosage among copies
    without applying the counts a second time.
    """
    panel = _validate_panel(panel)
    alt, depth = _validate_counts(alt, depth, (len(panel),))
    if not isinstance(sample_id, str) or not sample_id or ploidy < 1 or not (0 < seq_err < 0.5 and 0 < read_err < 0.5):
        raise ValueError("Expected a sample ID, positive ploidy and error rates in (0, 0.5)")
    if dosage_posterior is not None:
        dosage_posterior = np.asarray(dosage_posterior)
        if (dosage_posterior.shape != (len(panel), ploidy + 1)
                or np.any(~np.isfinite(dosage_posterior) | (dosage_posterior < 0))
                or not np.allclose(dosage_posterior.sum(axis=1), 1, atol=1e-4)):
            raise ValueError("Expected a normalized dosage_posterior of shape [sites, ploidy+1]")
    q = _copy_probabilities(panel, state_posteriors, ploidy, options.confidence)
    covered = depth >= options.min_depth
    if options.strategy == "posterior_copy" and np.any(covered):
        prior = np.clip(q, options.novel_prior, 1 - options.novel_prior)
        dosage = None if dosage_posterior is None else dosage_posterior[covered]
        updated = _count_posterior(prior[covered], alt[covered], depth[covered], seq_err, dosage)
        if observations is not None and len(observations[0]):
            obs = prepare_observations(*observations, len(panel))
            from_fragments, phase_sites = _fragment_posterior(
                q, prior, alt, depth, obs, read_err, options.fragment_assignment,
            )
            updated[phase_sites[covered]] = from_fragments[covered & phase_sites]
        if dosage is None:
            before = q[covered]
            # Avoid replacing a concordant hard prior with the mutation floor.
            keep = ((before < options.novel_prior) & (updated <= options.novel_prior)) | (
                (before > 1 - options.novel_prior) & (updated >= 1 - options.novel_prior)
            )
            updated = np.where(keep, before, updated)
        q[covered] = updated
    quality = np.abs(2 * q - 1).mean(axis=0)
    if options.low_confidence == "nan":
        uncertain = (q > 1 - options.confidence) & (q < options.confidence)
        q[uncertain] = np.nan
    return PhasedHaplotypes(sample_id, q, quality, frozenset(sources) | {sample_id})


class DynamicCohortPanel:
    """Local probability columns with per-column owners and data dependencies.

    Duplicate representatives are chosen from eligible columns for each target.
    Shared reference columns keep their original multiplicity and order.
    """

    def __init__(self, reference: np.ndarray, donors: Sequence[PhasedHaplotypes] = ()) -> None:
        reference = _validate_panel(reference)
        self.reference_haplotypes = reference.shape[1]
        matrices = [reference]
        owners: list[str | None] = [None] * self.reference_haplotypes
        sources: list[frozenset[str]] = [frozenset()] * self.reference_haplotypes
        quality = [np.ones(self.reference_haplotypes, dtype=np.float32)]
        for donor in donors:
            q = _validate_panel(donor.probabilities)
            score = np.asarray(donor.quality, dtype=np.float32)
            if (not donor.sample_id or len(q) != len(reference) or score.shape != (q.shape[1],)
                    or not np.all(np.isfinite(score) & (score >= 0) & (score <= 1))):
                raise ValueError("Each donor must supply owner, shared sites and one quality score per copy")
            matrices.append(q)
            owners.extend([donor.sample_id] * q.shape[1])
            sources.extend([frozenset(donor.sources) | {donor.sample_id}] * q.shape[1])
            quality.append(score)
        self.probabilities = np.concatenate(matrices, axis=1)
        self.probabilities.setflags(write=False)
        self.owners = tuple(owners)
        self.sources = tuple(sources)
        self.quality = np.concatenate(quality)
        self.quality.setflags(write=False)
        canonical = self.probabilities.T.copy(order="C")
        canonical[np.isnan(canonical)] = np.nan
        canonical[canonical == 0] = 0
        self._signatures = tuple(row.tobytes() for row in canonical)
        self._donor_order = np.argsort(-self.quality[self.reference_haplotypes:], kind="stable")
        self._donor_order += self.reference_haplotypes

    def available_indices(self, target_sample_id: str) -> np.ndarray:
        """Discard all target-derived columns before selecting duplicate representatives."""
        if not target_sample_id:
            raise ValueError("Expected a target sample ID for leave-one-out selection")
        ref = self.reference_haplotypes
        representatives = list(range(ref))
        seen = set(self._signatures[:ref])
        for j in self._donor_order:
            if target_sample_id in self.sources[j] or self._signatures[j] in seen:
                continue
            representatives.append(j)
            seen.add(self._signatures[j])
        return np.array(sorted(representatives), dtype=np.intp)


def _coarse_ranking(panel, indices, alt, depth, ploidy):
    """Score one-copy improvements to the reference mixture in linear time in H."""
    obs = depth > 0
    if not np.any(obs):
        return indices[np.argsort(-panel.quality[indices], kind="stable")]

    ref = panel.reference_haplotypes
    observed_ref = panel.probabilities[obs, :ref]
    known = np.isfinite(observed_ref)
    n_known = known.sum(axis=1)
    center = np.divide(
        np.nansum(observed_ref, axis=1), n_known,
        out=np.full(len(observed_ref), 0.5, dtype=np.float32), where=n_known > 0,
    )
    delta = panel.probabilities[np.ix_(obs, indices)] - center[:, None]
    np.nan_to_num(delta, copy=False, nan=0.0)
    dp = depth[obs].astype(np.float32)
    weight = np.minimum(dp, 4 * np.median(dp))
    residual = alt[obs].astype(np.float32) / dp - center
    gains = delta * (2 * ploidy * residual[:, None] - delta) * weight[:, None]
    score = gains.sum(axis=0) / weight.sum()
    if len(gains) >= 64:
        starts = np.arange(0, len(gains), max(32, len(gains) // 4))
        local = np.add.reduceat(gains, starts, axis=0) / np.add.reduceat(weight, starts)[:, None]
        score += 0.25 * local.max(axis=0)
    return indices[np.lexsort((indices, -panel.quality[indices], -score))]


def _shortlist(panel, order, coarse_k, near_hamming):
    if not near_hamming:
        return order[:coarse_k]

    # Keep reference multiplicity even when two base columns are close.
    codes = np.rint(4 * np.nan_to_num(panel.probabilities[:, order], nan=1.25)).astype(np.uint8).T
    selected: list[int] = []
    limit = int(near_hamming * len(panel.probabilities))
    for j, col in enumerate(order):
        if (col < panel.reference_haplotypes or not selected
                or np.min(np.count_nonzero(codes[selected] != codes[j], axis=1)) > limit):
            selected.append(j)
        if len(selected) == coarse_k:
            break
    return order[selected]


def select_dynamic_window_haplotypes(
    panel: DynamicCohortPanel,
    alt: np.ndarray,
    depth: np.ndarray,
    ploidy: int,
    target_sample_id: str,
    *,
    coarse_k: int = 48,
    max_panel_haps: int = 16,
    reserve_base_haps: int = 0,
    near_hamming: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return [sites, selected] and original panel indices after LOO selection.

    `near_hamming` is the optional fraction of sites allowed to differ between
    representative columns on the shortlist, using five probability bins plus
    a separate bin for missing values. Exact deduplication runs before ranking.
    A positive reserve keeps the best-matching base columns and fills the
    remaining slots with eligible donors when enough are available.
    """
    alt, depth = _validate_counts(alt, depth, (len(panel.probabilities),))
    if not (coarse_k >= max_panel_haps >= 1 and ploidy >= 1 and 0 <= near_hamming < 1):
        raise ValueError("Expected coarse_k >= max_panel_haps > 0, ploidy > 0 and near_hamming in [0, 1)")
    if not isinstance(reserve_base_haps, (int, np.integer)) or not 0 <= reserve_base_haps <= max_panel_haps:
        raise ValueError("reserve_base_haps must be an integer in [0, max_panel_haps]")
    eligible = panel.available_indices(target_sample_id)
    ref = panel.reference_haplotypes
    if reserve_base_haps:
        bases = eligible[eligible < ref]
        _, chosen = select_chunk_haplotypes(panel.probabilities[:, bases], alt, depth, ploidy, reserve_base_haps)
        indices = bases[chosen]
        donors = eligible[eligible >= ref]
        slots = max_panel_haps - len(indices)
        if slots and len(donors):
            ranked = _coarse_ranking(panel, donors, alt, depth, ploidy)
            order = _shortlist(panel, np.r_[indices, ranked], coarse_k, near_hamming)
            candidates = np.sort(order[order >= ref])
            if len(candidates):
                _, chosen = select_chunk_haplotypes(panel.probabilities[:, candidates], alt, depth, ploidy, slots)
                indices = np.r_[indices, candidates[chosen]]
        if len(indices) < max_panel_haps:
            rest = bases[~np.isin(bases, indices)]
            if len(rest):
                _, chosen = select_chunk_haplotypes(
                    panel.probabilities[:, rest], alt, depth, ploidy, max_panel_haps - len(indices),
                )
                indices = np.r_[indices, rest[chosen]]
        indices = np.sort(indices)
    else:
        if len(eligible) > coarse_k or near_hamming:
            ranked = _coarse_ranking(panel, eligible, alt, depth, ploidy)
            core = ranked[ranked < ref][:max(1, coarse_k // 2)]
            order = np.r_[core, ranked[~np.isin(ranked, core)]]
            eligible = np.sort(_shortlist(panel, order, coarse_k, near_hamming))
        _, local = select_chunk_haplotypes(panel.probabilities[:, eligible], alt, depth, ploidy, max_panel_haps)
        indices = eligible[local]
    if any(panel.owners[j] == target_sample_id or target_sample_id in panel.sources[j] for j in indices):
        raise AssertionError(f"Target-derived haplotype selected for {target_sample_id}")
    return panel.probabilities[:, indices], indices


@dataclass(frozen=True)
class SelectionAudit:
    """Per-target proof of the inputs selected for a core's extended window."""

    target_sample_id: str
    indices: tuple[int, ...]
    owners: tuple[str | None, ...]
    sources: tuple[frozenset[str], ...]
    eligible_haplotypes: int
    uncovered_sites: int
    backend: str


@dataclass(frozen=True)
class IterativeRound:
    """Round results for one core, with subsequent overlap rows removed."""

    posterior: np.ndarray
    panel_haplotypes: int
    seconds: float
    peak_rss_mib: float | None
    selections: tuple[SelectionAudit, ...]


@dataclass(frozen=True)
class IterativeChunk:
    """A chromosome chunk with half-open input row bounds and target-ordered calls."""

    start: int
    end: int
    extended_start: int
    extended_end: int
    target_sample_ids: tuple[str, ...]
    rounds: tuple[IterativeRound, ...]


def _uncovered(q: np.ndarray, confidence: float) -> int:
    has_alt = np.any(q >= confidence, axis=1)
    has_ref = np.any(q <= 1 - confidence, axis=1)
    return int(np.count_nonzero(~(has_alt & has_ref)))


def iterative_dynamic_call(
    positions: np.ndarray,
    reference: np.ndarray | None,
    alt: np.ndarray,
    depth: np.ndarray,
    sample_ids: Sequence[str],
    *,
    ploidy: int = 4,
    learned_panel: np.ndarray | None = None,
    base_source_ids: Sequence[str] = (),
    donor_sample_ids: Sequence[str] | None = None,
    target_sample_ids: Sequence[str] | None = None,
    observation_loader: Callable[[str, int, int], Observations | None] | None = None,
    iterations: int = 2,
    chunk_size: int = 512,
    overlap: int = 64,
    coarse_k: int = 48,
    max_panel_haps: int = 16,
    reserve_base_haps: int = 0,
    near_hamming: float = 0.0,
    inference_options: InferenceOptions = InferenceOptions(),
    phasing_options: PhasingOptions = PhasingOptions(),
    median_depths: Sequence[float] | None = None,
    lam: float = DEFAULT_LAM,
    theta: float = DEFAULT_THETA,
    read_err: float = DEFAULT_READ_ERR,
    seq_err: float = DEFAULT_SEQ_ERR,
    unif: float = DEFAULT_UNIF,
    workers: int = 1,
) -> Iterator[IterativeChunk]:
    """Phase donors and call targets one overlapping chromosome window at a time.

    The base panel must be independent of the target cohort. Supply `reference`
    for a fixed panel, `learned_panel` for a learned-only base, or both to
    freeze known reference alleles while using learned fills and extra copies.
    `base_source_ids` records the base's training samples. `alt` and
    `depth` ([S,N]) may be memory mapped. The optional loader returns fragment
    arrays with site indices relative to its requested half-open input interval.
    Results have shape [core sites, ploidy+1, targets] and are yielded once per
    core. Allele probabilities and phase labels are local to a window.

    Pass 1 uses the fixed reference. Pass 2 borrows only independently phased
    donor copies. Further passes rephase donors in deterministic groups and
    attach the entire group's ancestry, including donors screened but unselected.
    Original donors remain available so repeated passes cannot echo a target's
    reads through another sample. `iterations=1` makes fixed-reference calls.
    """
    positions = np.asarray(positions)
    if reference is not None:
        reference = _validate_panel(reference)
    if learned_panel is not None:
        learned_panel = _validate_panel(learned_panel)
        if not np.isfinite(learned_panel).all():
            raise ValueError("Learned panel probabilities must be finite")
        if reference is not None and (
            learned_panel.shape[0] != len(reference) or learned_panel.shape[1] < reference.shape[1]
        ):
            raise ValueError("The learned panel must contain the reference rows and leading reference columns")
    base = reference if learned_panel is None else learned_panel
    if base is None:
        raise ValueError("Supply a reference or learned panel")
    if isinstance(base_source_ids, str) or any(not isinstance(s, str) or not s for s in base_source_ids):
        raise ValueError("Base source IDs must be nonempty sample identifiers")
    base_sources = frozenset(base_source_ids)
    ids = tuple(sample_ids)
    donors = ids if donor_sample_ids is None else tuple(donor_sample_ids)
    targets = ids if target_sample_ids is None else tuple(target_sample_ids)
    columns = {sample: i for i, sample in enumerate(ids)}
    shape = (len(base), len(ids))
    alt = np.asarray(alt)
    depth = np.asarray(depth)
    if alt.shape != shape or depth.shape != shape:
        raise ValueError(f"ALT and depth must have shape {shape}")
    if (positions.shape != (len(base),) or not np.issubdtype(positions.dtype, np.integer)
            or np.any(positions[1:] < positions[:-1])):
        raise ValueError("Expected sorted integer positions for one chromosome")
    if (len(columns) != len(ids) or not targets or not all(isinstance(s, str) and s for s in ids)
            or any(len(set(group)) != len(group) or not columns.keys() >= set(group) for group in (donors, targets))):
        raise ValueError("Sample IDs must be unique nonempty strings, with valid donor and target subsets")
    if base_sources.intersection(targets):
        raise ValueError("Base panel training sources overlap the target samples")
    if not (iterations >= 1 and ploidy >= 1 and chunk_size >= 1 and overlap >= 0 and workers >= 1
            and coarse_k >= max_panel_haps >= 1 and 0 <= near_hamming < 1):
        raise ValueError("Invalid ploidy, iteration, window, worker or panel limit")
    if not isinstance(reserve_base_haps, (int, np.integer)) or not 0 <= reserve_base_haps <= max_panel_haps:
        raise ValueError("reserve_base_haps must be an integer in [0, max_panel_haps]")
    if not (np.isfinite(lam) and lam >= 0 and 0 <= theta <= 0.5 and 0 <= unif <= 1
            and 0 < seq_err < 0.5 and 0 < read_err < 0.5):
        raise ValueError("Invalid transition, mismatch or read-error probability")
    if inference_options.estimate_emission or inference_options.estimate_copy_mismatch:
        raise ValueError("Supply fixed emission and mismatch parameters to the iterative caller")
    if median_depths is not None:
        median_depths = np.asarray(median_depths, dtype=np.float64)
        if median_depths.shape != (len(ids),) or not np.all(np.isfinite(median_depths) & (median_depths >= 0)):
            raise ValueError("Expected one finite nonnegative median depth per sample")

    phase = phasing_options
    inference = ChunkInference(replace(inference_options, max_panel_haps=0), ploidy, seq_err, unif)
    ref_haps = base.shape[1]
    donor_set = set(donors) if iterations > 1 else set()
    involved = tuple(sample for sample in ids if sample in donor_set or sample in targets)
    ordered_donors = tuple(sorted(donor_set))
    max_group = max(2, (len(ordered_donors) + 3) // 4)
    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else nullcontext(None)

    with pool as executor:
        dispatch = map if executor is None else executor.map
        for lo, hi, s0, s1 in make_chunks(0, len(positions), chunk_size, overlap, positions, lam):
            start_time = perf_counter()
            a, d = _validate_counts(alt[lo:hi], depth[lo:hi], (hi - lo, len(ids)))
            ref = None if reference is None else reference[lo:hi]
            q_ref = None if learned_panel is None else learned_panel[lo:hi]
            x_ref, s_ref = prepare_panel_arrays(q_ref, ref, theta=theta)
            rho = compute_rho(positions[lo:hi], lam)
            core = slice(s0 - lo, s1 - lo)

            def call(sample, chosen, xr, xs, *, phase_sample=False, provenance=frozenset()):
                j = columns[sample]
                median = None if median_depths is None else float(median_depths[j])
                obs = None if observation_loader is None else observation_loader(sample, lo, hi)
                if obs is not None:
                    obs = prepare_observations(*obs, hi - lo)
                    if not len(obs[0]):
                        obs = None
                state = None
                if phase_sample:
                    stride = phase.stride_for(float(d[:, j].mean(dtype=np.float64)))
                    state = dict.fromkeys(range(0, hi - lo, stride))
                    state[hi - lo - 1] = None
                post = inference.call_sample(a[:, j], d[:, j], xr, xs, rho, obs=obs, read_err=read_err,
                                             median_depth=median, state_posteriors=state)
                donor = None
                if state is not None:
                    clean_a, clean_d, _ = inference._count_evidence(a[:, j], d[:, j], median)
                    if obs is not None:
                        obs = inference._guard_fragments(obs, d[:, j], clean_d)
                    donor = extract_phased_haplotypes(
                        sample, chosen, state, clean_a, clean_d, ploidy,
                        observations=obs, dosage_posterior=post, options=phase,
                        seq_err=seq_err, read_err=read_err, sources=provenance,
                    )
                return post, donor

            def seed(sample):
                post, donor = call(sample, x_ref, x_ref, s_ref, phase_sample=sample in donor_set)
                return sample, post[core].copy(), donor

            called = {sample: (post, donor) for sample, post, donor in dispatch(seed, involved)}
            fixed_uncovered = _uncovered(x_ref[core], phase.confidence)
            fixed_backend = inference.options.backend(ref_haps, ploidy)
            fixed_indices = tuple(range(ref_haps))
            first_audit = tuple(SelectionAudit(
                sample, fixed_indices, (None,) * ref_haps, (base_sources,) * ref_haps,
                ref_haps, fixed_uncovered, fixed_backend,
            ) for sample in targets)
            rounds = [IterativeRound(
                np.stack([called[s][0] for s in targets], axis=2), ref_haps, perf_counter() - start_time,
                peak_rss_mib(), first_audit,
            )]
            raw = [called[s][1] for s in ordered_donors]
            del called
            refined: list[PhasedHaplotypes] = []
            previous_width = 1

            def choose(bank, sample):
                j = columns[sample]
                median = None if median_depths is None else float(median_depths[j])
                clean_a, clean_d, _ = inference._count_evidence(a[:, j], d[:, j], median)
                q, ix = select_dynamic_window_haplotypes(
                    bank, clean_a, clean_d, ploidy, sample,
                    coarse_k=coarse_k, max_panel_haps=max_panel_haps,
                    reserve_base_haps=reserve_base_haps, near_hamming=near_hamming,
                )
                xr = np.nan_to_num(q, nan=0.5)
                xs = xr.copy()
                base_cols = ix < bank.reference_haplotypes
                xs[:, base_cols] = s_ref[:, ix[base_cols]]
                return q, ix, xr, xs

            for turn in range(2, iterations + 1):
                round_start = perf_counter()
                if turn > 2:
                    width = min(max_group, 2 * previous_width)
                    if width > previous_width:
                        updates = []
                        for offset in range(0, len(ordered_donors), width):
                            members = ordered_donors[offset:offset + width]
                            if len(members) < 2:
                                continue
                            ancestry = frozenset(members)
                            local = DynamicCohortPanel(x_ref, [
                                donor for donor in (*raw, *refined) if donor.sources <= ancestry
                            ])

                            def rephase(sample):
                                q, _, xr, xs = choose(local, sample)
                                return call(sample, q, xr, xs, phase_sample=True, provenance=ancestry)[1]

                            updates.extend(dispatch(rephase, members))
                        refined.extend(updates)
                        previous_width = width
                bank = DynamicCohortPanel(x_ref, [*raw, *refined])

                def target_call(sample):
                    q, ix, xr, xs = choose(bank, sample)
                    post, _ = call(sample, q, xr, xs)
                    audit = SelectionAudit(
                        sample, tuple(map(int, ix)), tuple(bank.owners[j] for j in ix),
                        tuple(bank.sources[j] | base_sources for j in ix),
                        len(bank.available_indices(sample)), _uncovered(q[core], phase.confidence),
                        inference.options.backend(len(ix), ploidy),
                    )
                    return post[core].copy(), audit

                posts, audits = zip(*dispatch(target_call, targets))
                rounds.append(IterativeRound(
                    np.stack(posts, axis=2), len(bank.owners), perf_counter() - round_start, peak_rss_mib(), audits,
                ))
            yield IterativeChunk(s0, s1, lo, hi, targets, tuple(rounds))

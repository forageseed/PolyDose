"""Route a window through the exact or approximate HMM using one input contract."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Sequence

import numpy as np

from ._hmm_gpu import TorchHMM, gpu_available
from ._hmm_rust import RustHMM, call_rust_beam, rust_abi_version, rust_available, rust_priors_available
from .emission import EmissionParams, count_evidence
from .hmm import (
    DEFAULT_READ_ERR,
    build_hap_membership,
    build_states,
    call_chunk_reads,
    call_chunk_site,
    em_chunk_batch,
    em_chunk_reads,
    num_states,
    prepare_observations,
)
from .hmm_pruned import call_chunk_pruned
from .model_priors import _validate_alpha
from .panel_select import select_chunk_haplotypes

EXACT_STATE_LIMIT = 15_000
AUTO_PANEL_HAPS = 16
DEFAULT_BEAM_STATES = 4096
DEFAULT_BEAM_MASS = 0.999

StatePosteriors = dict[int, tuple[np.ndarray, np.ndarray] | None]
Observations = tuple[np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True)
class InferenceOptions:
    engine: str = "auto"
    max_panel_haps: int | None = None
    beam_max_states: int | None = None
    beam_mass: float = DEFAULT_BEAM_MASS
    emission: EmissionParams = field(default_factory=EmissionParams)
    estimate_emission: bool = False
    max_depth_ratio: float | None = None
    estimate_copy_mismatch: bool = False

    def __post_init__(self) -> None:
        if self.engine == "gpu":
            object.__setattr__(self, "engine", "cuda")
        if self.engine not in {"auto", "python", "rust", "cuda"}:
            raise ValueError("HMM engine must be auto, python, rust, gpu, or cuda")
        if self.max_panel_haps is not None and self.max_panel_haps < 0:
            raise ValueError("max_panel_haps must be nonnegative (0 disables preselection)")
        if self.beam_max_states is not None and self.beam_max_states < 1:
            raise ValueError("beam_max_states must be positive")
        if not 0.0 < self.beam_mass <= 1.0:
            raise ValueError("beam_mass must be in (0, 1]")
        if self.max_depth_ratio is not None and (
            not math.isfinite(self.max_depth_ratio) or self.max_depth_ratio <= 0.0
        ):
            raise ValueError("max_depth_ratio must be positive and finite")

    @property
    def beam_capacity(self) -> int:
        return self.beam_max_states or DEFAULT_BEAM_STATES

    @property
    def needs_count_likelihoods(self) -> bool:
        return self.max_depth_ratio is not None or self.emission != EmissionParams()

    @property
    def frag_rho(self) -> float:
        return self.emission.rho if self.emission.model == "betabinom" else 0.0

    def panel_haps(self, h: int, ploidy: int) -> int:
        limit = self.max_panel_haps
        if limit is None:
            limit = AUTO_PANEL_HAPS if num_states(h, ploidy) > EXACT_STATE_LIMIT else h
        return min(h, limit) if limit else h

    def use_beam(self, h: int, ploidy: int) -> bool:
        state_limit = min(EXACT_STATE_LIMIT, self.beam_max_states or EXACT_STATE_LIMIT)
        return num_states(h, ploidy) > state_limit

    def backend(self, h: int, ploidy: int, *, with_priors: bool = False) -> str:
        if self.engine == "cuda":
            if not gpu_available():
                raise RuntimeError(
                    "GPU HMM is unavailable (requires PyTorch with CUDA). "
                    "Use --hmm-engine auto, rust, or python."
                )
            if self.use_beam(h, ploidy):
                raise RuntimeError(
                    "GPU HMM currently supports exact state spaces only (increase --beam-max-states / reduce --max-panel-haps, or use --hmm-engine auto)."
                )
            return "cuda"
        if self.engine == "rust" and not rust_available():
            raise RuntimeError(
                "Rust HMM is unavailable. Build with cargo build --release "
                "--manifest-path rust_hmm/Cargo.toml or use --hmm-engine auto."
            )
        if with_priors and self.engine != "python" and not rust_priors_available():
            if self.engine == "rust":
                raise RuntimeError("Base qualities and alpha_ibd require a Rust HMM built with the model-priors interface")
            return "beam-python" if self.use_beam(h, ploidy) else "python"
        if self.use_beam(h, ploidy):
            if self.engine != "python" and (rust_abi_version() or 0) >= 3:
                return "beam-rust"
            if self.engine == "rust":
                raise RuntimeError("Native beam inference requires the PolyDose Rust HMM ABI 3.")
            return "beam-python"
        return "rust" if self.engine != "python" and rust_available() else "python"


@lru_cache(maxsize=4)
def _python_states(h: int, ploidy: int):
    states, transpose = build_states(h, ploidy)
    return states, transpose, transpose.T.tocsr()


@lru_cache(maxsize=4)
def _python_membership(h: int, ploidy: int) -> np.ndarray:
    return build_hap_membership(_python_states(h, ploidy)[0], h, ploidy)


@lru_cache(maxsize=4)
def _rust_kernel(h: int, ploidy: int) -> RustHMM:
    return RustHMM(h, ploidy)


@lru_cache(maxsize=4)
def _gpu_kernel(h: int, ploidy: int) -> TorchHMM:
    return TorchHMM(h, ploidy)


def _store_anchor_rows(output: StatePosteriors, anchors, states, smoothed) -> None:
    output.update((site, (states, row)) for site, row in zip(anchors, smoothed))


@dataclass(frozen=True)
class ChunkInference:
    options: InferenceOptions
    ploidy: int
    seq_err: float
    unif: float

    def _count_evidence(self, alt, depth, median_depth):
        if not self.options.needs_count_likelihoods:
            return alt, depth, None
        return count_evidence(
            alt, depth, self.ploidy, seq_err=self.seq_err, params=self.options.emission,
            max_depth_ratio=self.options.max_depth_ratio, median_depth=median_depth,
        )

    def _panel_indices(self, panel, alt, depth):
        k = self.options.panel_haps(panel.shape[1], self.ploidy)
        if k == panel.shape[1]:
            return panel, None
        return select_chunk_haplotypes(panel, alt, depth, self.ploidy, k)

    def _beam(
        self, alt, depth, panel, rho, likelihoods, *, obs=None, xr=None, read_err=DEFAULT_READ_ERR,
        state_posteriors=None, collect_em=False, qual=None, alpha_ibd=None,
    ):
        backend = self.options.backend(panel.shape[1], self.ploidy, with_priors=qual is not None or bool(alpha_ibd))
        call = call_rust_beam if backend == "beam-rust" else call_chunk_pruned
        extra = {"frag_rho": self.options.frag_rho} if backend == "beam-python" and obs is not None else {}
        return call(
            alt, depth, panel, rho, self.ploidy, seq_err=self.seq_err, unif=self.unif,
            beam_max_states=self.options.beam_capacity, beam_mass=self.options.beam_mass,
            likelihoods=likelihoods, obs=obs, xr=xr, read_err=read_err,
            state_posteriors=state_posteriors, collect_em=collect_em, qual=qual, alpha_ibd=alpha_ibd,
            **extra,
        )

    def _site_exact(
        self, alt, depth, panel, rho, likelihoods, *,
        state_posteriors: Sequence[StatePosteriors] | None = None,
        alpha_ibd: float | None = None,
    ):
        h = panel.shape[1]
        if state_posteriors is not None and len(state_posteriors) != alt.shape[1]:
            raise ValueError("Expected one anchor mapping per sample")
        backend = self.options.backend(h, self.ploidy, with_priors=bool(alpha_ibd))
        if backend in ("rust", "cuda"):
            anchors = tuple(state_posteriors[0]) if state_posteriors else None
            if anchors is not None and any(tuple(mapping) != anchors for mapping in state_posteriors):
                raise ValueError("Batched anchor mappings must request the same sites in order")
            kernel = _gpu_kernel(h, self.ploidy) if backend == "cuda" else _rust_kernel(h, self.ploidy)
            result = kernel.call_site(
                alt, depth, panel, rho, seq_err=self.seq_err, unif=self.unif, likelihoods=likelihoods,
                anchor_sites=anchors, alpha_ibd=alpha_ibd,
            )
            if anchors is None:
                return result
            post, smoothed = result
            for dest, sample_rows in zip(state_posteriors, smoothed):
                _store_anchor_rows(dest, anchors, kernel.states, sample_rows)
            return post
        c, nt, n = _python_states(h, self.ploidy)
        return call_chunk_site(
            alt, depth, panel, rho, c, nt, n, self.ploidy, self.seq_err, self.unif,
            likelihoods=likelihoods, state_posteriors=state_posteriors[0] if state_posteriors else None, alpha_ibd=alpha_ibd,
        )

    def _reads_exact(self, obs, alt, depth, xr, xs, rho, read_err, likelihoods, state_posteriors, *, qual=None, alpha_ibd=None):
        h = xs.shape[1]
        backend = self.options.backend(h, self.ploidy, with_priors=qual is not None or bool(alpha_ibd))
        if backend in ("rust", "cuda"):
            anchors = tuple(state_posteriors) if state_posteriors is not None else None
            kernel = _gpu_kernel(h, self.ploidy) if backend == "cuda" else _rust_kernel(h, self.ploidy)
            result = kernel.call_reads(
                *obs, alt, depth, xr, xs, rho, read_err=read_err, seq_err=self.seq_err, unif=self.unif,
                likelihoods=likelihoods, anchor_sites=anchors, qual=qual, alpha_ibd=alpha_ibd,
                frag_rho=self.options.frag_rho,
            )
            if anchors is None:
                return result
            post, smoothed = result
            _store_anchor_rows(state_posteriors, anchors, kernel.states, smoothed)
            return post
        c, nt, n = _python_states(h, self.ploidy)
        return call_chunk_reads(
            *obs, alt, depth, xr, xs, rho, c, nt, n, self.ploidy, read_err, self.seq_err, self.unif,
            likelihoods=likelihoods, state_posteriors=state_posteriors, qual=qual, alpha_ibd=alpha_ibd,
            frag_rho=self.options.frag_rho,
        )

    def prepare_reads_sample(
        self, alt: np.ndarray, depth: np.ndarray, obs: Observations,
        *, qual: np.ndarray | None = None, median_depth: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, Observations, np.ndarray | None, np.ndarray | None]:
        """Apply count-evidence weighting and fragment filtering consistently before exact or batched calling."""
        raw_depth = depth
        alt_eff, depth_eff, likelihoods = self._count_evidence(alt, depth, median_depth)
        if qual is not None:
            obs = prepare_observations(*obs, len(alt_eff), qual=qual)
        obs = self._guard_fragments(obs, raw_depth, depth_eff)
        if qual is not None:
            return alt_eff, depth_eff, obs[:3], obs[3], likelihoods
        return alt_eff, depth_eff, obs, None, likelihoods

    def call_reads_batch(
        self,
        obs_list: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]],
        alt: np.ndarray,
        depth: np.ndarray,
        xr: np.ndarray,
        xs: np.ndarray,
        rho: np.ndarray,
        *,
        read_err: float = DEFAULT_READ_ERR,
        likelihoods: np.ndarray | None = None,
        state_posteriors: Sequence[StatePosteriors] | None = None,
        alpha_ibd: float | None = None,
    ) -> np.ndarray:
        """Call a batch of samples with fragment observations through GPU or per-sample exact fallback."""
        h = xs.shape[1]
        if state_posteriors is not None and len(state_posteriors) != alt.shape[1]:
            raise ValueError("Expected one anchor mapping per sample")
        alpha_ibd = _validate_alpha(alpha_ibd)
        has_qual = any(len(item) > 3 and item[3] is not None for item in obs_list)
        backend = self.options.backend(h, self.ploidy, with_priors=has_qual or bool(alpha_ibd))
        if backend == "cuda":
            anchors = tuple(state_posteriors[0]) if state_posteriors else None
            if anchors is not None and any(tuple(mapping) != anchors for mapping in state_posteriors):
                raise ValueError("Batched anchor mappings must request the same sites in order")
            kernel = _gpu_kernel(h, self.ploidy)
            result = kernel.call_reads_batch(
                obs_list, alt, depth, xr, xs, rho,
                read_err=read_err, seq_err=self.seq_err, unif=self.unif,
                likelihoods=likelihoods, anchor_sites=anchors, alpha_ibd=alpha_ibd,
                frag_rho=self.options.frag_rho,
            )
            if anchors is None:
                return result
            post, smoothed = result
            for dest, sample_rows in zip(state_posteriors, smoothed):
                _store_anchor_rows(dest, anchors, kernel.states, sample_rows)
            return post

        out = np.empty((alt.shape[0], self.ploidy + 1, alt.shape[1]), dtype=np.float32)
        for j, item in enumerate(obs_list):
            obs_3 = item[:3]
            qual = item[3] if len(item) > 3 else None
            like_j = None if likelihoods is None else likelihoods[:, :, j]
            st_j = None if state_posteriors is None else state_posteriors[j]
            if self.options.use_beam(h, self.ploidy):
                out[:, :, j] = self._beam(
                    alt[:, j], depth[:, j], xs, rho, like_j, obs=obs_3, xr=xr, read_err=read_err,
                    state_posteriors=st_j, qual=qual, alpha_ibd=alpha_ibd,
                )
            else:
                out[:, :, j] = self._reads_exact(
                    obs_3, alt[:, j], depth[:, j], xr, xs, rho, read_err, like_j, st_j,
                    qual=qual, alpha_ibd=alpha_ibd,
                )
        return out

    def needs_sample_selection(self, h: int) -> bool:
        selected = self.options.panel_haps(h, self.ploidy)
        return selected < h or self.options.use_beam(selected, self.ploidy)

    def call_sites(self, alt, depth, panel, rho, *, median_depth=None, state_posteriors=None, alpha_ibd=None):
        alt, depth, likelihoods = self._count_evidence(alt, depth, median_depth)
        return self._site_exact(alt, depth, panel, rho, likelihoods, state_posteriors=state_posteriors,
                                alpha_ibd=_validate_alpha(alpha_ibd))

    def call_sample(
        self, alt, depth, xr, xs, rho, *, obs: Observations | None = None, read_err=0.06,
        median_depth=None, state_posteriors: StatePosteriors | None = None,
        qual: np.ndarray | None = None, alpha_ibd: float | None = None,
    ):
        alpha_ibd = _validate_alpha(alpha_ibd)
        if qual is not None and obs is None:
            raise ValueError("qual requires fragment observations")
        raw_depth = depth
        alt, depth, likelihoods = self._count_evidence(alt, depth, median_depth)
        xs, indices = self._panel_indices(xs, alt, depth)
        if obs is not None:
            if qual is not None:
                obs = prepare_observations(*obs, len(alt), qual=qual)
            obs = self._guard_fragments(obs, raw_depth, depth)
            if qual is not None:
                obs, qual = obs[:3], obs[3]
            xr = xr if indices is None else xr[:, indices]
        if self.options.use_beam(xs.shape[1], self.ploidy):
            post = self._beam(
                alt, depth, xs, rho, likelihoods, obs=obs, xr=xr, read_err=read_err,
                state_posteriors=state_posteriors, qual=qual, alpha_ibd=alpha_ibd,
            )
        elif obs is not None:
            post = self._reads_exact(obs, alt, depth, xr, xs, rho, read_err, likelihoods, state_posteriors,
                                     qual=qual, alpha_ibd=alpha_ibd)
        else:
            post = self._site_exact(
                alt[:, None], depth[:, None], xs, rho,
                None if likelihoods is None else likelihoods[:, :, None],
                state_posteriors=None if state_posteriors is None else (state_posteriors,),
                alpha_ibd=alpha_ibd,
            )[:, :, 0]
        if state_posteriors is not None and indices is not None:
            # Exact windows share one C and may capture many anchors in the same window.
            first = next((row for row in state_posteriors.values() if row is not None), None)
            if first is not None:
                mapped = indices[first[0]]
                for site, result in state_posteriors.items():
                    if result is not None:
                        states, weights = result
                        state_posteriors[site] = (mapped if states is first[0] else indices[states], weights)
        return post

    def _guard_fragments(self, obs, raw_depth, depth):
        if self.options.max_depth_ratio is None:
            return obs
        # Keep clean observations of a fragment together when filtering a repeat.
        keep = raw_depth[obs[1]] == depth[obs[1]]
        return obs if np.all(keep) else tuple(row[keep] for row in obs)

    def _em_reads(self, obs, panel, rho, read_err, *, qual=None, alpha_ibd=None):
        h = panel.shape[1]
        backend = self.options.backend(h, self.ploidy, with_priors=qual is not None or bool(alpha_ibd))
        if backend == "cuda":
            return _gpu_kernel(h, self.ploidy).em_reads(*obs, panel, rho, read_err=read_err, unif=self.unif,
                                                       qual=qual, alpha_ibd=alpha_ibd)
        if backend == "rust" and (rust_abi_version() or 0) >= 3:
            return _rust_kernel(h, self.ploidy).em_reads(*obs, panel, rho, read_err=read_err, unif=self.unif,
                                                       qual=qual, alpha_ibd=alpha_ibd)
        if self.options.engine == "rust":
            raise RuntimeError("Fragment EM requires the PolyDose Rust HMM ABI 3.")
        c, nt, n = _python_states(h, self.ploidy)
        return em_chunk_reads(*obs, panel, rho, c, nt, n, read_err=read_err, unif=self.unif,
                              qual=qual, alpha_ibd=alpha_ibd)

    def _em_exact(self, alt, depth, panel, rho, likelihoods, *, alpha_ibd=None):
        h = panel.shape[1]
        backend = self.options.backend(h, self.ploidy, with_priors=bool(alpha_ibd))
        if backend == "cuda":
            return _gpu_kernel(h, self.ploidy).em_batch(
                alt, depth, panel, rho, seq_err=self.seq_err, unif=self.unif, likelihoods=likelihoods, alpha_ibd=alpha_ibd,
            )
        if backend == "rust":
            return _rust_kernel(h, self.ploidy).em_batch(
                alt, depth, panel, rho, seq_err=self.seq_err, unif=self.unif, likelihoods=likelihoods, alpha_ibd=alpha_ibd,
            )
        c, nt, n = _python_states(h, self.ploidy)
        return em_chunk_batch(
            alt, depth, panel, rho, c, nt, n, _python_membership(h, self.ploidy),
            self.ploidy, self.seq_err, self.unif, likelihoods=likelihoods, alpha_ibd=alpha_ibd,
        )

    def em(self, alt, depth, panel, rho, *, median_depth=None, observations=None, read_err=DEFAULT_READ_ERR, alpha_ibd=None):
        """Collect EM counts. Per-sample observation tuples may append Phred scores."""
        alpha_ibd = _validate_alpha(alpha_ibd)
        raw_depth = depth
        alt, depth, likelihoods = self._count_evidence(alt, depth, median_depth)
        if observations is not None:
            guarded = []
            for i, obs in enumerate(observations):
                if obs is not None:
                    if len(obs) not in (3, 4):
                        raise ValueError("Expected fragment, site, allele and optional qual arrays")
                    qual = obs[3] if len(obs) == 4 else None
                    obs = prepare_observations(*obs[:3], len(alt), qual=qual)
                    obs = self._guard_fragments(obs, raw_depth[:, i], depth[:, i])
                    frag, site = obs[:2]
                    # With scalar error, singleton fragments use count EM as before.
                    linked = np.any((frag[1:] == frag[:-1]) & (site[1:] != site[:-1]))
                    if not len(frag) or (qual is None and not linked):
                        obs = None
                guarded.append(obs)
            observations = guarded if any(obs is not None for obs in guarded) else None
        if not self.needs_sample_selection(panel.shape[1]) and observations is None:
            return self._em_exact(alt, depth, panel, rho, likelihoods, alpha_ibd=alpha_ibd)
        num = np.zeros(panel.shape, dtype=np.float64)
        den = np.zeros_like(num)
        for i in range(alt.shape[1]):
            a, d = alt[:, i], depth[:, i]
            obs = None if observations is None else observations[i]
            qual = None
            if obs is not None and len(obs) == 4:
                obs, qual = obs[:3], obs[3]
            selected, indices = self._panel_indices(panel, a, d)
            if self.options.use_beam(selected.shape[1], self.ploidy):
                like = None if likelihoods is None else likelihoods[:, :, i]
                _, sample_num, sample_den = self._beam(
                    a, d, selected, rho, like, obs=obs, xr=selected, read_err=read_err, collect_em=True,
                    qual=qual, alpha_ibd=alpha_ibd,
                )
            elif obs is not None:
                if qual is not None or alpha_ibd:
                    sample_num, sample_den = self._em_reads(obs, selected, rho, read_err, qual=qual, alpha_ibd=alpha_ibd)
                else:
                    sample_num, sample_den = self._em_reads(obs, selected, rho, read_err)
            else:
                like = None if likelihoods is None else likelihoods[:, :, i:i + 1]
                sample_num, sample_den = self._em_exact(a[:, None], d[:, None], selected, rho, like, alpha_ibd=alpha_ibd)
            cols = slice(None) if indices is None else indices
            num[:, cols] += sample_num
            den[:, cols] += sample_den
        return num, den

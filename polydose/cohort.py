"""Large-scale cohort orchestration: sample sheets, chunked EM, and streaming joint VCF calling."""
from __future__ import annotations

import csv
from contextlib import ExitStack
import dataclasses
from datetime import datetime
import hashlib
import os
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from . import __version__
from ._hmm_gpu import gpu_device_info
from ._hmm_rust import rust_abi_version, rust_library_path
from ._inference import ChunkInference, InferenceOptions, StatePosteriors
from .checkpoint import CallCheckpointStore
from .cohort_qc import (
    CohortQCThresholds,
    annotate_cohort_vcf_qc,
    compute_cohort_site_qc,
    compute_soft_depth_weights,
    filter_or_cap_depth,
    thin_fragment_observations,
)
from .emission import EmissionParams, cap_depth, dosage_likelihoods, estimate_emission_params, fit_copy_mismatch
from .hmm import (
    DEFAULT_LAM,
    DEFAULT_READ_ERR,
    DEFAULT_SEQ_ERR,
    DEFAULT_THETA,
    DEFAULT_UNIF,
    _extend_chunk,
    compute_rho,
    make_chunks,
    num_states,
    prepare_panel_arrays,
)
from .iterative_panel import PhasingOptions, iterative_dynamic_call
from .kwin_runner import import_counts_file, obs_has_quality, sample_cache_paths, scan_cohort_fastq
from .log import format_duration, format_rss, get_logger, peak_rss_mib, write_summary_json, write_summary_txt
from .longread_panel import apply_phase_block_breaks_to_rho
from .model_priors import _validate_alpha, estimate_alpha_ibd, estimate_local_lam_from_panel, load_genetic_map_rho
from .panel import Sites, load_panel_matrix, save_q_matrix
from .sv import SvSite, fit_sv_carriers, infer_sv_dosage, load_sv_counts
from .vcf_out import StreamingVcfWriter, VcfFormatter

logger = get_logger("polydose.cohort")


@dataclasses.dataclass
class SampleSpec:
    """Input definition for one cohort sample."""

    sample: str
    fastqs: list[Path]
    counts: Path | None = None
    obs: Path | None = None


def _resolve_input_path(raw: str, base_dir: Path) -> Path:
    p = Path(raw.strip())
    if p.is_file() or p.is_absolute():
        return p
    cand = base_dir / p
    if cand.is_file():
        return cand
    return p


def parse_samplesheet(path: str | Path, allow_sample_only: bool = False) -> list[SampleSpec]:
    """Parse a cohort manifest TSV/CSV (headered or headerless sample, fq1[, fq2])."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Samplesheet not found: {p}")
    base_dir = p.parent

    with open(p, "r", encoding="utf-8", newline="") as fh:
        lines = [ln for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise ValueError(f"Empty samplesheet: {p}")

    first = lines[0]
    delim = "," if ("\t" not in first and "," in first and p.suffix.lower() == ".csv") else "\t"
    if delim == "\t" and "\t" not in first:
        delim = None  # whitespace fallback

    def split_row(ln: str) -> list[str]:
        if delim == ",":
            return next(csv.reader([ln]))
        if delim == "\t":
            return ln.rstrip("\r\n").split("\t")
        return ln.strip().split()

    header_tokens = [tok.strip().lower() for tok in split_row(lines[0])]
    has_header = "sample" in header_tokens or "sample_id" in header_tokens or "id" in header_tokens

    specs: list[SampleSpec] = []
    seen: set[str] = set()

    if has_header:
        col_idx = {name: idx for idx, name in enumerate(header_tokens)}
        samp_col = col_idx.get("sample", col_idx.get("sample_id", col_idx.get("id")))
        assert samp_col is not None
        fq1_col = next((col_idx[k] for k in ("fq1", "r1", "fastq1", "fastq", "fq") if k in col_idx), None)
        fq2_col = next((col_idx[k] for k in ("fq2", "r2", "fastq2") if k in col_idx), None)
        cnt_col = next((col_idx[k] for k in ("counts", "ad", "count") if k in col_idx), None)
        obs_col = next((col_idx[k] for k in ("obs", "reads") if k in col_idx), None)

        data_lines = lines[1:]
        for lineno, ln in enumerate(data_lines, 2):
            row = [c.strip() for c in split_row(ln)]
            if len(row) <= samp_col:
                continue
            sample = row[samp_col]
            if not sample:
                raise ValueError(f"Blank sample ID at line {lineno} of {p}")
            if sample in seen:
                raise ValueError(f"Duplicate sample ID '{sample}' in {p}")
            seen.add(sample)

            fastqs: list[Path] = []
            if fq1_col is not None and fq1_col < len(row) and row[fq1_col] not in ("", ".", "NA"):
                for item in row[fq1_col].split(","):
                    if item.strip():
                        fastqs.append(_resolve_input_path(item, base_dir))
            if fq2_col is not None and fq2_col < len(row) and row[fq2_col] not in ("", ".", "NA"):
                for item in row[fq2_col].split(","):
                    if item.strip():
                        fastqs.append(_resolve_input_path(item, base_dir))

            counts = None
            if cnt_col is not None and cnt_col < len(row) and row[cnt_col] not in ("", ".", "NA"):
                counts = _resolve_input_path(row[cnt_col], base_dir)
            obs = None
            if obs_col is not None and obs_col < len(row) and row[obs_col] not in ("", ".", "NA"):
                obs = _resolve_input_path(row[obs_col], base_dir)

            if not allow_sample_only and not fastqs and counts is None:
                raise ValueError(f"Sample '{sample}' has neither FASTQ nor counts path in {p}")
            specs.append(SampleSpec(sample=sample, fastqs=fastqs, counts=counts, obs=obs))
    else:
        for lineno, ln in enumerate(lines, 1):
            row = [c.strip() for c in split_row(ln)]
            if len(row) < 1 or (not allow_sample_only and len(row) < 2):
                raise ValueError(f"Expected >= 2 columns at line {lineno} of {p}")
            sample = row[0]
            if sample in seen:
                raise ValueError(f"Duplicate sample ID '{sample}' in {p}")
            seen.add(sample)
            fastqs: list[Path] = []
            for field in row[1:]:
                if field in ("", ".", "NA"):
                    continue
                for item in field.split(","):
                    if item.strip():
                        fastqs.append(_resolve_input_path(item, base_dir))
            if not allow_sample_only and not fastqs:
                raise ValueError(f"Sample '{sample}' has no FASTQ files in {p}")
            specs.append(SampleSpec(sample=sample, fastqs=fastqs))

    if not allow_sample_only:
        for sp in specs:
            for fq in sp.fastqs:
                if not fq.is_file():
                    raise FileNotFoundError(f"Sample '{sp.sample}' FASTQ not found: {fq}")
            if sp.counts is not None and not sp.counts.is_file():
                raise FileNotFoundError(f"Sample '{sp.sample}' counts file not found: {sp.counts}")
            if sp.obs is not None and not sp.obs.is_file():
                raise FileNotFoundError(f"Sample '{sp.sample}' obs file not found: {sp.obs}")

    return specs


def prepare_sample_caches(
    samples: Sequence[SampleSpec],
    sites: Sites,
    cache_dir: str | Path,
    ref_fa: str | Path | None = None,
    known_tsv: str | Path | None = None,
    panel_tsv: str | Path | None = None,
    decoy_cache: str | Path | None = None,
    kwin_bin: str | Path | None = None,
    k: int = 25,
    flank: int = 150,
    max_mm: int = 3,
    min_hits: int = 1,
    minq: int = 20,
    jobs: int = 2,
    kwin_threads: int = 4,
    lw: int = 15,
    group_hits: int = 2,
    keep_obs: bool = True,
    force: bool = False,
    allow_cached_without_obs: bool = False,
    prefer_cached_counts: bool = False,
    capture_base_quality: bool = False,
) -> dict[str, tuple[Path, Path | None]]:
    """Populate `.counts.npz` and optional `.obs.npz` caches for all samples."""
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    cache_map: dict[str, tuple[Path, Path | None]] = {}

    fq_samples: list[tuple[str, Sequence[Path]]] = []
    cache_hits = 0
    imported = 0
    for sp in samples:
        counts_npz, obs_npz, done_marker = sample_cache_paths(cdir, sp.sample)
        if not force and done_marker.is_file() and counts_npz.is_file():
            if keep_obs and capture_base_quality and sp.fastqs and (
                not obs_npz.is_file() or not obs_has_quality(obs_npz)
            ):
                fq_samples.append((sp.sample, sp.fastqs))
                continue
            if not keep_obs or obs_npz.is_file():
                cache_map[sp.sample] = (counts_npz, obs_npz if (keep_obs and obs_npz.is_file()) else None)
                cache_hits += 1
                continue
            sample_only = not sp.fastqs and sp.counts is None
            if (allow_cached_without_obs and sample_only) or (prefer_cached_counts and sp.obs is None):
                cache_map[sp.sample] = (counts_npz, None)
                cache_hits += 1
                continue
        if sp.counts is not None:
            cache_map[sp.sample] = import_counts_file(
                sample=sp.sample,
                counts_path=sp.counts,
                sites=sites,
                cache_dir=cdir,
                obs_path=sp.obs,
                force=force,
            )
            imported += 1
        elif sp.fastqs:
            fq_samples.append((sp.sample, sp.fastqs))
        else:
            raise FileNotFoundError(
                f"Sample '{sp.sample}' has no cached counts in {cdir} and no FASTQ/counts input path"
            )

    logger.info(
        "[count] samples=%d cache_hits=%d imported=%d to_scan=%d keep_obs=%s",
        len(samples),
        cache_hits,
        imported,
        len(fq_samples),
        keep_obs,
    )

    if fq_samples:
        if ref_fa is None:
            raise ValueError("--ref is required when counting FASTQ inputs")
        fq_res = scan_cohort_fastq(
            samples=fq_samples,
            ref_fa=ref_fa,
            sites=sites,
            cache_dir=cdir,
            known_tsv=known_tsv,
            panel_tsv=panel_tsv,
            decoy_cache=decoy_cache,
            kwin_bin=kwin_bin,
            k=k,
            flank=flank,
            max_mm=max_mm,
            min_hits=min_hits,
            minq=minq,
            jobs=jobs,
            kwin_threads=kwin_threads,
            lw=lw,
            group_hits=group_hits,
            keep_obs=keep_obs,
            force=force,
            capture_base_quality=capture_base_quality,
        )
        cache_map.update(fq_res)

    return cache_map


# ---------------------------------------------------------------------------
# Multiprocessing worker state (must stay top-level for Windows spawn)
# ---------------------------------------------------------------------------

_EM_CTX: dict[str, object] = {}
_CALL_CTX: dict[str, object] = {}
_WORKER_CHUNK_CACHE: dict[str, object] = {}


def _init_em_worker(
    inference: ChunkInference,
    read_err: float,
) -> None:
    _EM_CTX["inference"] = inference
    _EM_CTX["read_err"] = read_err


def _load_window_observations(path: Path | str | None, lo: int, hi: int) -> tuple[np.ndarray, ...] | None:
    if path is None:
        return None
    with np.load(path) as data:
        site = data["site"]
        keep = (site >= lo) & (site < hi)
        observations = data["frag"][keep], (site[keep] - lo).astype(np.int64), data["allele"][keep]
        return (*observations, data["qual"][keep]) if "qual" in data.files else observations


@dataclasses.dataclass
class _EmTask:
    alt: np.ndarray
    depth: np.ndarray
    q: np.ndarray
    rho: np.ndarray
    core: tuple[int, int]
    extended: tuple[int, int]
    median_depth: np.ndarray | None
    obs_paths: Sequence[Path | None] | None
    alpha_ibd: float | np.ndarray | None


def _run_em_task(task: _EmTask) -> tuple[int, int, np.ndarray, np.ndarray]:
    inference = _EM_CTX["inference"]
    observations = None if task.obs_paths is None else [
        _load_window_observations(path, *task.extended) for path in task.obs_paths
    ]
    read_err = _EM_CTX["read_err"]
    if isinstance(task.alpha_ibd, np.ndarray):
        num = np.zeros(task.q.shape, dtype=np.float64)
        den = np.zeros_like(num)
        for j, alpha in enumerate(task.alpha_ibd):
            batch = slice(j, j + 1)
            sample_num, sample_den = inference.em(
                task.alt[:, batch], task.depth[:, batch], task.q, task.rho, read_err=read_err,
                median_depth=None if task.median_depth is None else task.median_depth[batch],
                observations=None if observations is None else observations[batch],
                alpha_ibd=float(alpha),
            )
            num += sample_num
            den += sample_den
    else:
        num, den = inference.em(
            task.alt, task.depth, task.q, task.rho, median_depth=task.median_depth, observations=observations,
            read_err=read_err, alpha_ibd=task.alpha_ibd,
        )
    core_s0, core_s1 = task.core
    origin = task.extended[0]
    core = slice(core_s0 - origin, core_s1 - origin)
    return core_s0, core_s1, num[core], den[core]


def _init_call_worker(
    inference: ChunkInference,
    read_err: float,
) -> None:
    _CALL_CTX["inference"] = inference
    _CALL_CTX["read_err"] = read_err


def _load_chunk_context(chunk_ctx_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    if _WORKER_CHUNK_CACHE.get("path") != chunk_ctx_path:
        with np.load(chunk_ctx_path) as d:
            _WORKER_CHUNK_CACHE["path"] = chunk_ctx_path
            collapsed = d["collapsed"] if "collapsed" in d.files else None
            _WORKER_CHUNK_CACHE["data"] = (d["Xr"], d["Xs"], d["rho"], collapsed)
    return _WORKER_CHUNK_CACHE["data"]  # type: ignore[return-value]


@dataclasses.dataclass
class _CallTask:
    sample_indices: list[int]
    counts_paths: list[str]
    obs_paths: list[str | None]
    median_depths: np.ndarray | None
    chunk_ctx_path: str
    extended: tuple[int, int]
    core: tuple[int, int]
    state_sites: tuple[int, ...]
    alpha_ibd: float | np.ndarray | None
    collapsed_weight: float


def _run_call_batch(task: _CallTask) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray, StatePosteriors]]:
    ext_s0, ext_s1 = task.extended
    core_s0, core_s1 = task.core
    Xr_chunk, Xs_chunk, rho_chunk, collapsed = _load_chunk_context(task.chunk_ctx_path)
    inference = _CALL_CTX["inference"]
    read_err = _CALL_CTX["read_err"]
    core = slice(core_s0 - ext_s0, core_s1 - ext_s0)
    panel_haps = inference.options.panel_haps(Xs_chunk.shape[1], inference.ploidy)
    per_sample_prior = isinstance(task.alpha_ibd, np.ndarray)
    backend = inference.options.backend(panel_haps, inference.ploidy, with_priors=not per_sample_prior and bool(task.alpha_ibd))
    individual = per_sample_prior or inference.needs_sample_selection(Xs_chunk.shape[1]) or (
        bool(task.state_sites) and backend == "python"
    )
    results = []
    site_only: list[tuple[int, np.ndarray, np.ndarray, float | None]] = []
    read_batch: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray], np.ndarray | None, np.ndarray | None]] = []
    for j, (s_idx, c_path, o_path) in enumerate(zip(task.sample_indices, task.counts_paths, task.obs_paths)):
        with np.load(c_path) as cd:
            ref_ext = cd["ref"][ext_s0:ext_s1]
            alt_ext = cd["alt"][ext_s0:ext_s1]
        med = None if task.median_depths is None else task.median_depths[j]
        obs = _load_window_observations(o_path, ext_s0, ext_s1)
        if obs is None and not individual:
            site_only.append((s_idx, ref_ext, alt_ext, med))
            continue
        alt_f = alt_ext.astype(np.float32)
        depth_f = ref_ext.astype(np.float32) + alt_f
        if collapsed is not None:
            weights = compute_soft_depth_weights(depth_f, med, collapsed, collapsed_weight=task.collapsed_weight)
            alt_f, depth_f = alt_f * weights, depth_f * weights
            if obs is not None:
                obs = thin_fragment_observations(obs, weights, site_offset=ext_s0)
        if backend == "cuda" and not individual and obs is not None:
            alt_eff, depth_eff, obs_3, qual_p, like_j = inference.prepare_reads_sample(
                alt_f, depth_f, obs[:3],
                qual=obs[3] if len(obs) == 4 else None,
                median_depth=med,
            )
            read_batch.append((s_idx, ref_ext, alt_ext, alt_eff, depth_eff, obs_3, qual_p, like_j))
            continue
        states = dict.fromkeys(task.state_sites)
        post = inference.call_sample(
            alt_f, depth_f, Xr_chunk, Xs_chunk, rho_chunk,
            obs=None if obs is None else obs[:3], read_err=read_err,
            qual=obs[3] if obs is not None and len(obs) == 4 else None,
            median_depth=med, state_posteriors=states if states else None,
            alpha_ibd=float(task.alpha_ibd[j]) if per_sample_prior else task.alpha_ibd,
        )
        results.append((s_idx, post[core], ref_ext[core], alt_ext[core], states))

    if read_batch:
        alt_r = np.column_stack([item[3] for item in read_batch]).astype(np.float32)
        depth_r = np.column_stack([item[4] for item in read_batch]).astype(np.float32)
        obs_list = [(item[5][0], item[5][1], item[5][2], item[6]) for item in read_batch]
        has_likes = any(item[7] is not None for item in read_batch)
        like_r = np.stack([item[7] for item in read_batch], axis=-1) if has_likes else None
        states_r = [dict.fromkeys(task.state_sites) for _ in read_batch]
        post_r = inference.call_reads_batch(
            obs_list, alt_r, depth_r, Xr_chunk, Xs_chunk, rho_chunk,
            read_err=read_err, likelihoods=like_r,
            state_posteriors=states_r if task.state_sites else None, alpha_ibd=task.alpha_ibd,
        )
        for bi, (s_idx, ref_ext, alt_ext, *_) in enumerate(read_batch):
            results.append((s_idx, post_r[core, :, bi], ref_ext[core], alt_ext[core], states_r[bi]))

    if site_only:
        alt_b = np.column_stack([item[2] for item in site_only]).astype(np.float32)
        depth_b = np.column_stack([item[1] for item in site_only]).astype(np.float32) + alt_b
        med_b = None if task.median_depths is None else np.array([item[3] for item in site_only])
        if collapsed is not None:
            alt_b, depth_b = filter_or_cap_depth(
                alt_b, depth_b, med_b, collapsed, collapsed_weight=task.collapsed_weight,
            )
        states_b = [dict.fromkeys(task.state_sites) for _ in site_only]
        post_b = inference.call_sites(
            alt_b, depth_b, Xs_chunk, rho_chunk, median_depth=med_b,
            state_posteriors=states_b if task.state_sites else None, alpha_ibd=task.alpha_ibd,
        )
        for bi, (s_idx, ref_ext, alt_ext, _) in enumerate(site_only):
            results.append((s_idx, post_b[core, :, bi], ref_ext[core], alt_ext[core], states_b[bi]))

    return results


# ---------------------------------------------------------------------------
# Out-of-core cohort EM and streaming joint calling
# ---------------------------------------------------------------------------


def _select_em_samples(
    sample_names: Sequence[str],
    cache_map: dict[str, tuple[Path, Path | None]],
    max_samples: int,
) -> list[str]:
    if max_samples <= 0 or len(sample_names) <= max_samples:
        return list(sample_names)
    depths: list[tuple[float, int, str]] = []
    for idx, name in enumerate(sample_names):
        cpath = cache_map[name][0]
        with np.load(cpath) as d:
            mean_dp = float((d["ref"].astype(np.float64) + d["alt"].astype(np.float64)).mean())
        depths.append((mean_dp, -idx, name))
    depths.sort(reverse=True)
    selected = {item[2] for item in depths[:max_samples]}
    return [name for name in sample_names if name in selected]


def _load_counts_slice(
    counts_paths: Sequence[Path],
    s0: int,
    s1: int,
) -> tuple[np.ndarray, np.ndarray]:
    ext_len = s1 - s0
    m = len(counts_paths)
    alt = np.empty((ext_len, m), dtype=np.float32)
    depth = np.empty((ext_len, m), dtype=np.float32)
    for j, cpath in enumerate(counts_paths):
        with np.load(cpath) as d:
            r = d["ref"][s0:s1].astype(np.float32)
            a = d["alt"][s0:s1].astype(np.float32)
            alt[:, j] = a
            depth[:, j] = r + a
    return alt, depth


def _positive_depth_median(depth: np.ndarray) -> float:
    covered = depth[depth > 0]
    return float(np.median(covered)) if covered.size else 0.0


def _sample_depth_medians(paths: Sequence[Path]) -> np.ndarray:
    medians = np.empty(len(paths))
    for i, path in enumerate(paths):
        with np.load(path) as d:
            medians[i] = _positive_depth_median(d["ref"].astype(np.float64) + d["alt"])
    return medians


def _cohort_rho(
    sites: Sites, source_panel: np.ndarray, lam: float, genetic_map, local_lam: bool,
    phase_blocks=None, break_rho: float = 0.0,
) -> np.ndarray | None:
    rho = _base_cohort_rho(sites, source_panel, lam, genetic_map, local_lam)
    if phase_blocks is None or break_rho <= 0:
        return rho
    if rho is None:
        rho = np.empty(len(sites), dtype=np.float32)
        for _, lo, hi in sites.chrom_slices:
            rho[lo:hi] = compute_rho(sites.pos[lo:hi], lam=lam)
    return apply_phase_block_breaks_to_rho(sites, rho, phase_blocks, break_rho)


def _base_cohort_rho(sites: Sites, source_panel: np.ndarray, lam: float, genetic_map, local_lam: bool) -> np.ndarray | None:
    if genetic_map is not None:
        if local_lam:
            raise ValueError("Choose either a genetic map or panel-derived recombination rates")
        return load_genetic_map_rho(sites, genetic_map)
    if not local_lam:
        return None
    rates = estimate_local_lam_from_panel(sites, source_panel, base_lam=lam)
    rho = np.empty(len(sites), dtype=np.float32)
    for _, lo, hi in sites.chrom_slices:
        rho[lo:hi] = compute_rho(sites.pos[lo:hi], local_lam=rates[lo:hi])
    return rho


def _window_rho(sites: Sites, window: slice, lam: float, profile: np.ndarray | None) -> np.ndarray:
    if profile is None:
        return compute_rho(sites.pos[window], lam=lam)
    rho = profile[window].copy()
    rho[0] = 0.0
    return rho


def _pilot_windows(sites: Sites) -> list[slice]:
    windows = [
        slice(start, min(start + 256, end))
        for _, lo, end in sites.chrom_slices
        for start in range(lo, end, 256)
        if end - start >= 5
    ]
    indices = np.linspace(0, len(windows) - 1, min(8, len(windows)), dtype=int)
    return [windows[i] for i in indices]


def _cohort_copy_prior(
    inference: ChunkInference,
    sites: Sites,
    panel: np.ndarray,
    counts_paths: Sequence[Path],
    median_depths: np.ndarray | None,
    lam: float,
    rho_profile: np.ndarray | None,
    alpha_ibd: float | None,
    estimate: bool,
) -> float | np.ndarray | None:
    if not estimate:
        return _validate_alpha(alpha_ibd) or None
    if alpha_ibd is not None or inference.ploidy < 2:
        raise ValueError("Estimated alpha_ibd requires ploidy >= 2 and no fixed alpha_ibd")

    # Fit each sample on the same bounded set of spaced, covered pilot SNPs.
    windows = [(window, _window_rho(sites, window, lam, rho_profile)) for window in _pilot_windows(sites)]
    values = np.zeros(len(counts_paths))
    if not windows:
        return values
    for j, path in enumerate(counts_paths):
        with np.load(path) as counts:
            alt = counts["alt"].astype(np.float32)
            depth = counts["ref"].astype(np.float32) + alt
        median = None if median_depths is None else median_depths[j]
        pilot_post, pilot_panel = [], []
        for window, rho in windows:
            a, d = alt[window], depth[window]
            a_eff, d_eff = a, d
            if inference.options.max_depth_ratio is not None:
                a_eff, d_eff = cap_depth(a, d, inference.options.max_depth_ratio, median_depth=median)
            held = np.arange(2, len(a), 5)
            held = held[(d_eff[held] > 0) & (d_eff[held] == d[held])]
            if not len(held):
                continue
            selected, _ = inference._panel_indices(panel[window], a_eff, d_eff)
            post = inference.call_sample(a, d, selected, selected, rho, median_depth=median)
            pilot_post.append(post[held])
            pilot_panel.append(selected[held])
        if pilot_post:
            values[j] = estimate_alpha_ibd(
                np.concatenate(pilot_post), np.concatenate(pilot_panel), inference.ploidy,
            )
    return values


def _model_summary(
    sample_names: Sequence[str],
    alpha: float | np.ndarray | None,
    genetic_map,
    local_lam: bool,
    quality_samples: int,
    break_rho: float = 0.0,
) -> dict[str, object]:
    model: dict[str, object] = {}
    if genetic_map is not None or local_lam:
        model["recombination"] = "genetic_map" if genetic_map is not None else "local_lam"
    if break_rho > 0:
        model["phase_block_break_rho"] = break_rho
    if isinstance(alpha, np.ndarray):
        model["alpha_ibd"] = dict(zip(sample_names, alpha.tolist()))
    elif alpha is not None:
        model["alpha_ibd"] = alpha
    if quality_samples:
        model["base_quality_samples"] = quality_samples
    return model


def _pilot_count_windows(
    sites: Sites,
    counts_paths: Sequence[Path],
    lam: float,
    median_depths: np.ndarray | None,
    rho_profile: np.ndarray | None = None,
):
    """Sample bounded blocks of nearby SNPs without spanning chromosome boundaries."""
    sample_indices = np.linspace(0, len(counts_paths) - 1, min(24, len(counts_paths)), dtype=int)
    pilot_paths = [counts_paths[j] for j in sample_indices]
    medians = None if median_depths is None else median_depths[sample_indices]
    for window in _pilot_windows(sites):
        alt, depth = _load_counts_slice(pilot_paths, window.start, window.stop)
        yield window, alt, depth, _window_rho(sites, window, lam, rho_profile), medians


def _flanking_dosage(inference, alt, depth, panel, rho, held, medians):
    flank_alt, flank_depth = alt.copy(), depth.copy()
    flank_alt[held] = flank_depth[held] = 0.0
    if inference.needs_sample_selection(panel.shape[1]):
        return np.stack([
            inference.call_sample(
                flank_alt[:, j], flank_depth[:, j], panel, panel, rho,
                median_depth=None if medians is None else medians[j],
            )[held]
            for j in range(alt.shape[1])
        ], axis=-1)
    return inference.call_sites(flank_alt, flank_depth, panel, rho, median_depth=medians)[held]


def _estimate_from_flanks(
    inference: ChunkInference,
    sites: Sites,
    panel: np.ndarray,
    counts_paths: Sequence[Path],
    lam: float,
    median_depths: np.ndarray | None,
    rho_profile: np.ndarray | None = None,
) -> ChunkInference:
    """Estimate on held-out pilot sites whose copy priors come from neighbouring counts."""
    if not inference.options.estimate_emission:
        return inference
    neutral = dataclasses.replace(inference.options, emission=EmissionParams(), estimate_emission=False)
    pilot = dataclasses.replace(inference, options=neutral)
    alt_pilot, depth_pilot, post_pilot = [], [], []
    for window, alt, depth, rho, med in _pilot_count_windows(sites, counts_paths, lam, median_depths, rho_profile):
        held = np.arange(2, len(alt), 5)
        post = _flanking_dosage(pilot, alt, depth, panel[window], rho, held, med)
        eval_alt, eval_dp = alt[held], depth[held]
        if inference.options.max_depth_ratio is not None:
            keep = eval_dp <= inference.options.max_depth_ratio * med[None, :]
            eval_alt = np.where(keep, eval_alt, 0.0)
            eval_dp = np.where(keep, eval_dp, 0.0)
        alt_pilot.append(eval_alt)
        depth_pilot.append(eval_dp)
        post_pilot.append(post)
    if not alt_pilot:
        logger.warning("[emission] no pilot windows with at least five SNPs; using supplied parameters")
        return inference
    rho_em, bias = estimate_emission_params(
        np.concatenate(alt_pilot), np.concatenate(depth_pilot), np.concatenate(post_pilot),
        inference.ploidy, seq_err=inference.seq_err,
    )
    model = inference.options.emission.model
    fitted = EmissionParams(model=model, rho=rho_em if model == "betabinom" else 0.0, ref_bias=bias)
    logger.info(
        "[emission] model=%s estimated_rho=%.6f ALT_odds_multiplier=%.6f pilot_samples=%d heldout_sites=%d",
        model,
        fitted.rho,
        fitted.ref_bias,
        alt_pilot[0].shape[1],
        sum(len(a) for a in alt_pilot),
    )
    return dataclasses.replace(inference, options=dataclasses.replace(inference.options, emission=fitted))


def _estimate_copy_mismatch_from_flanks(
    inference: ChunkInference,
    sites: Sites,
    reference_panel: np.ndarray,
    dosage_panel: np.ndarray,
    counts_paths: Sequence[Path],
    *,
    lam: float,
    theta: float,
    median_depths: np.ndarray | None,
    rho_profile: np.ndarray | None = None,
) -> float:
    """Profile theta against the counts on masked sites with known copied panel dosage."""
    strict_copied, strict_reads = [], []
    partial_copied, partial_reads = [], []
    fallback_copied, fallback_reads = [], []
    for window, alt, depth, rho, med in _pilot_count_windows(sites, counts_paths, lam, median_depths, rho_profile):
        reference = reference_panel[window]
        base_held = np.arange(2, len(alt), 5)
        hard = reference[base_held]
        strict_mask = np.all((hard == 0.0) | (hard == 1.0), axis=1)
        if np.any(strict_mask):
            held = base_held[strict_mask]
            use_strict = True
        else:
            frac_known = np.mean((hard == 0.0) | (hard == 1.0), axis=1)
            mask_80 = frac_known >= 0.80
            cand = mask_80 if np.any(mask_80) else (frac_known >= 0.50)
            held = base_held[cand]
            use_strict = False
        if not len(held):
            continue
        eval_depth = depth[held]
        covered = eval_depth > 0
        if inference.options.max_depth_ratio is not None:
            covered &= eval_depth <= inference.options.max_depth_ratio * med[None, :]
        if not np.any(covered):
            continue

        # With no counts on these rows, the hard panel gives nominal dosage
        # without changing the path weights inferred from the flanking SNPs.
        q = dosage_panel[window].copy()
        q[held] = reference[held]
        prior = _flanking_dosage(inference, alt, depth, q, rho, held, med)
        likelihood = dosage_likelihoods(
            alt[held], eval_depth, inference.ploidy,
            seq_err=inference.seq_err, params=inference.options.emission,
        )
        p_t = prior.transpose(0, 2, 1)
        r_t = likelihood.transpose(0, 2, 1)
        if use_strict:
            strict_copied.append(p_t[covered])
            strict_reads.append(r_t[covered])
        else:
            confident = covered & (prior.max(axis=1) >= 0.90)
            if np.any(confident):
                partial_copied.append(p_t[confident])
                partial_reads.append(r_t[confident])
            else:
                fallback_copied.append(p_t[covered])
                fallback_reads.append(r_t[covered])
    if strict_copied:
        copied, reads = strict_copied, strict_reads
    elif partial_copied:
        copied, reads = partial_copied, partial_reads
    else:
        copied, reads = fallback_copied, fallback_reads
    if not copied:
        logger.warning(
            "[emission] no covered pilot SNPs with known copied haplotypes; "
            "using supplied copy mismatch theta=%.6f",
            theta,
        )
        return theta

    fitted = fit_copy_mismatch(np.concatenate(copied), np.concatenate(reads), initial=theta)
    logger.info(
        "[emission] estimated_copy_mismatch=%.6f initial_theta=%.6f heldout_observations=%d",
        fitted,
        theta,
        sum(len(a) for a in copied),
    )
    return fitted


def fit_cohort_panel(
    sites: Sites,
    sample_names: Sequence[str],
    cache_map: dict[str, tuple[Path, Path | None]],
    out_q_path: str | Path,
    mode: str = "augment",
    panel_mat: np.ndarray | None = None,
    panel_hap_names: Sequence[str] | None = None,
    ploidy: int = 4,
    k_new: int = 4,
    k_founders: int = 16,
    iters: int = 6,
    lam: float = DEFAULT_LAM,
    theta: float = DEFAULT_THETA,
    seq_err: float = DEFAULT_SEQ_ERR,
    unif: float = DEFAULT_UNIF,
    pseudocount: float = 1.0,
    chunk_size: int = 50000,
    overlap: int = 200,
    batch_size: int = 4,
    nproc: int = 4,
    em_max_samples: int = 0,
    resume: bool = False,
    seed: int = 3,
    inference_options: InferenceOptions | None = None,
    summary_json: str | Path | None = None,
    summary_txt: str | Path | None = None,
    *,
    read_err: float = DEFAULT_READ_ERR,
    genetic_map: str | Path | None = None,
    local_lam: bool = False,
    alpha_ibd: float | None = None,
    estimate_alpha: bool = False,
    phase_blocks: str | Path | Mapping[str, object] | None = None,
    break_rho: float = 0.0,
    em_use_fragments: bool | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Learn or refine haplotype allele-probability matrix `q` via chunked cohort EM."""
    t_start = time.perf_counter()
    started_at = datetime.now().isoformat(timespec="seconds")
    s_total = len(sites)
    use_fragments = (mode != "denovo") if em_use_fragments is None else bool(em_use_fragments)
    em_samples = _select_em_samples(sample_names, cache_map, em_max_samples)
    em_paths = [cache_map[name][0] for name in em_samples]
    obs_paths = [cache_map[name][1] for name in em_samples] if use_fragments else [None] * len(em_samples)
    fragment_samples = sum(path is not None for path in obs_paths)
    quality_samples = sum(path is not None and obs_has_quality(path) for path in obs_paths)
    inference = ChunkInference(inference_options or InferenceOptions(), ploidy, seq_err, unif)
    ratio = inference.options.max_depth_ratio
    medians = None if ratio is None else np.empty(len(em_paths))
    batch_size = max(1, batch_size)

    # Compute cohort allele frequency in O(S) RAM.
    t_load0 = time.perf_counter()
    alt_sum = np.zeros(s_total, dtype=np.float64)
    dp_sum = np.zeros(s_total, dtype=np.float64)
    raw_depth_sum = 0.0
    for j, cpath in enumerate(em_paths):
        with np.load(cpath) as d:
            r = d["ref"].astype(np.float64)
            a = d["alt"].astype(np.float64)
        depth = r + a
        raw_depth_sum += depth.sum()
        if medians is not None:
            medians[j] = _positive_depth_median(depth)
            a, depth = cap_depth(a, depth, ratio, median_depth=medians[j])
        alt_sum += a
        dp_sum += depth
    af = np.clip(alt_sum / np.maximum(dp_sum, 1.0), 0.01, 0.99).astype(np.float32)
    mean_dp = raw_depth_sum / max(1, s_total * len(em_paths))
    load_s = time.perf_counter() - t_load0

    rng = np.random.default_rng(seed)
    if mode in ("augment", "relearn"):
        if panel_mat is None:
            raise ValueError(f"EM mode '{mode}' requires a panel matrix")
        k0 = panel_mat.shape[1]
        k = k0 + k_new
        q = np.empty((s_total, k), dtype=np.float32)
        q[:, :k0] = np.where(np.isnan(panel_mat), af[:, None], panel_mat * (1.0 - theta) + (1.0 - panel_mat) * theta)
        if k_new > 0:
            q[:, k0:] = np.clip(af[:, None] + 0.3 * (rng.random((s_total, k_new), dtype=np.float32) - 0.5), 0.02, 0.98)
        free = np.zeros((s_total, k), dtype=bool)
        if k_new > 0:
            free[:, k0:] = True
        free[:, :k0] = True if mode == "relearn" else np.isnan(panel_mat)
        base_names = list(panel_hap_names) if panel_hap_names is not None else [f"panel_h{i}" for i in range(k0)]
        hap_names = base_names + [f"em_h{i + 1}" for i in range(k_new)]
    elif mode == "denovo":
        k0 = 0
        k = k_founders
        q = np.clip(af[:, None] + 0.3 * (rng.random((s_total, k), dtype=np.float32) - 0.5), 0.02, 0.98).astype(
            np.float32
        )
        free = np.ones((s_total, k), dtype=bool)
        hap_names = [f"founder_h{i + 1}" for i in range(k)]
    else:
        raise ValueError(f"Unknown EM mode '{mode}' (expected augment, relearn, or denovo)")

    q_path = Path(out_q_path)
    if resume and q_path.is_file():
        q_prev, prev_names = load_panel_matrix(q_path, sites)
        if q_prev.shape == (s_total, k):
            q = np.where(free, np.nan_to_num(q_prev, nan=0.5), q).astype(np.float32)
            if len(prev_names) == k:
                hap_names = prev_names
            logger.info("[em] resumed q from %s", q_path)

    t_fit0 = time.perf_counter()
    rho_profile = _cohort_rho(
        sites, q if panel_mat is None else panel_mat, lam, genetic_map, local_lam, phase_blocks, break_rho,
    )
    inference = _estimate_from_flanks(inference, sites, q, em_paths, lam, medians, rho_profile)
    alphas = _cohort_copy_prior(inference, sites, q, em_paths, medians, lam, rho_profile, alpha_ibd, estimate_alpha)
    fit_s = time.perf_counter() - t_fit0

    local_haps = inference.options.panel_haps(k, ploidy)
    backend = inference.options.backend(local_haps, ploidy, with_priors=bool(quality_samples or alpha_ibd or estimate_alpha))
    eff_batch = max(1, batch_size)
    if backend == "cuda" and not fragment_samples and not inference.needs_sample_selection(k):
        eff_batch = max(eff_batch, min(len(em_samples), 64))
    model = _model_summary(em_samples, alphas, genetic_map, local_lam, quality_samples, break_rho)
    em_params = inference.options.emission
    rss_str = format_rss(show_peak=True)
    gpu_str = f" | GPU: {gpu_device_info()}" if backend == "cuda" else ""
    logger.info(
        "[em] Panel EM: mode=%s | samples=%d/%d | sites=%s | mean depth %.2fx | K=%d (window_haps=%d, window_states=%s) | backend=%s%s",
        mode,
        len(em_samples),
        len(sample_names),
        f"{s_total:,}",
        mean_dp,
        k,
        local_haps,
        f"{num_states(local_haps, ploidy):,}",
        backend,
        gpu_str,
    )
    logger.info(
        "[em] Params: threads=%d, batch_size=%d | em_fragments=%s, fragment_samples=%d, read_err=%g | free_share=%.3f | "
        "emission=%s (rho=%.4f, ref_bias=%.4f)%s%s",
        nproc,
        eff_batch,
        use_fragments,
        fragment_samples,
        read_err,
        float(free.mean()),
        em_params.model,
        em_params.rho,
        em_params.ref_bias,
        f" | max_depth_ratio={ratio:g}" if ratio is not None else "",
        f" | {rss_str}" if rss_str else "",
    )

    chrom_chunks: list[tuple[int, int, int, int, np.ndarray]] = []
    for _, cs0, cs1 in sites.chrom_slices:
        pos_chrom = sites.pos[cs0:cs1]
        rho_chrom = _window_rho(sites, slice(cs0, cs1), lam, rho_profile)
        for ext_s0, ext_s1, core_s0, core_s1 in make_chunks(
            cs0, cs1, chunk_size, overlap=overlap, pos=pos_chrom, lam=lam
        ):
            rho_c = rho_chrom[ext_s0 - cs0 : ext_s1 - cs0].copy()
            rho_c[0] = 0.0
            chrom_chunks.append((ext_s0, ext_s1, core_s0, core_s1, rho_c))

    cols = list(range(0, len(em_paths), eff_batch))
    last_dq = 0.0
    last_sharp = 0.0

    t_em0 = time.perf_counter()

    def run_iterations(submit_fn) -> None:
        nonlocal q, last_dq, last_sharp
        for it in range(1, iters + 1):
            t_it = time.perf_counter()
            num = np.zeros((s_total, k), dtype=np.float64)
            den = np.zeros((s_total, k), dtype=np.float64)
            for ext_s0, ext_s1, core_s0, core_s1, rho_c in chrom_chunks:
                alt_c, dp_c = _load_counts_slice(em_paths, ext_s0, ext_s1)
                q_c = q[ext_s0:ext_s1]
                tasks = [
                    _EmTask(
                        alt=alt_c[:, c : c + eff_batch],
                        depth=dp_c[:, c : c + eff_batch],
                        q=q_c,
                        rho=rho_c,
                        core=(core_s0, core_s1),
                        extended=(ext_s0, ext_s1),
                        median_depth=None if medians is None else medians[c : c + eff_batch],
                        obs_paths=obs_paths[c : c + eff_batch] if fragment_samples else None,
                        alpha_ibd=alphas[c : c + eff_batch] if isinstance(alphas, np.ndarray) else alphas,
                    )
                    for c in cols
                ]
                for c0, c1, num_core, den_core in submit_fn(tasks):
                    num[c0:c1] += num_core
                    den[c0:c1] += den_core

            qn = np.clip((num + pseudocount * af[:, None]) / (den + pseudocount), 0.01, 0.99).astype(np.float32)
            dq = float(np.abs(qn - q)[free].mean()) if free.any() else 0.0
            q = np.where(free, qn, q)
            save_q_matrix(q_path, q, sites, hap_names=hap_names)
            sharp = float(((q[:, k0:] < 0.1) | (q[:, k0:] > 0.9)).mean()) if k > k0 else float(
                ((q < 0.1) | (q > 0.9)).mean()
            )
            last_dq = dq
            last_sharp = sharp
            it_dt = time.perf_counter() - t_it
            eta_s = it_dt * (iters - it) if it < iters else 0.0
            rss_str = format_rss()
            logger.info(
                "[em] iter %d/%d | mean|dq|=%.4f | sharp_share=%.3f | iter=%s | elapsed=%s | ETA %s%s",
                it,
                iters,
                dq,
                sharp,
                format_duration(it_dt),
                format_duration(time.perf_counter() - t_start),
                format_duration(eta_s),
                f" | {rss_str}" if rss_str else "",
            )

    if nproc <= 1 or backend == "cuda":
        _init_em_worker(inference, read_err)
        run_iterations(lambda tasks: [_run_em_task(t) for t in tasks])
    else:
        with Pool(nproc, initializer=_init_em_worker, initargs=(inference, read_err)) as pool:
            # A refit must reduce the same inputs in the same order before call resume.
            run_iterations(lambda tasks: pool.imap(_run_em_task, tasks, chunksize=1))

    em_s = time.perf_counter() - t_em0
    total_s = time.perf_counter() - t_start
    rss_str = format_rss(show_peak=True)
    logger.info(
        "[em] finished %s in %s | load %.1fs, fit %.1fs, em %.1fs%s",
        q_path,
        format_duration(total_s),
        load_s,
        fit_s,
        em_s,
        f" | {rss_str}" if rss_str else "",
    )
    if summary_json is not None or summary_txt is not None:
        pk = peak_rss_mib()
        em_payload = {
            "version": __version__,
            "command": "learn",
            "started_at": started_at,
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "mode": mode,
            "em_use_fragments": use_fragments,
            "samples": len(sample_names),
            "em_samples": len(em_samples),
            "fragment_samples": fragment_samples,
            "sites": s_total,
            "chroms": len(sites.chroms),
            "ploidy": ploidy,
            "K": k,
            "window_haps": local_haps,
            "window_states": num_states(local_haps, ploidy),
            "backend": backend,
            "iters": iters,
            "params": {"read_err": read_err, **model},
            "qc": {
                "mean_depth": round(mean_dp, 4),
                "free_share": round(float(free.mean()), 4),
                "final_mean_dq": round(last_dq, 6),
                "final_sharp_share": round(last_sharp, 4),
            },
            "timings_s": {
                "load": round(load_s, 3),
                "fit": round(fit_s, 3),
                "em": round(em_s, 3),
                "total": round(total_s, 3),
            },
            "peak_rss_mib": None if pk is None else round(pk, 2),
            "output": str(q_path),
        }
        if summary_json is not None:
            write_summary_json(summary_json, em_payload)
        if summary_txt is not None:
            write_summary_txt(summary_txt, em_payload)
            logger.info("[em] summary report -> %s", summary_txt)

    return q, hap_names


def _nearest_snp_indices(sites: Sites, variants: Sequence[SvSite]) -> np.ndarray:
    chrom_slices = {chrom: (lo, hi) for chrom, lo, hi in sites.chrom_slices}
    anchors = np.empty(len(variants), dtype=np.int64)
    for i, variant in enumerate(variants):
        if variant.chrom not in chrom_slices:
            raise ValueError(f"SV {variant.id} needs an SNP anchor on {variant.chrom}")
        lo, hi = chrom_slices[variant.chrom]
        right = min(hi - 1, lo + int(np.searchsorted(sites.pos[lo:hi], variant.pos)))
        left = max(lo, right - 1)
        anchors[i] = left if abs(int(sites.pos[left]) - variant.pos) <= abs(
            int(sites.pos[right]) - variant.pos
        ) else right
    return anchors


def _split_anchor_chunks(
    chunks: list[tuple[int, int, int, int]],
    unique_anchors: np.ndarray,
    target_anchors: int,
    cs0: int,
    cs1: int,
    pos_chrom: np.ndarray,
    overlap: int,
    lam: float,
) -> list[tuple[int, int, int, int]]:
    """Split only cores whose distinct SV anchors exceed the buffering budget."""
    split = []
    for chunk in chunks:
        _, _, start, stop = chunk
        lo, hi = np.searchsorted(unique_anchors, (start, stop))
        if hi - lo <= target_anchors:
            split.append(chunk)
            continue
        for anchor in unique_anchors[lo + target_anchors : hi : target_anchors]:
            cut = int(anchor)
            split.append(_extend_chunk(cs0, cs1, start, cut, overlap, pos_chrom, lam))
            start = cut
        split.append(_extend_chunk(cs0, cs1, start, stop, overlap, pos_chrom, lam))
    return split


def _call_sv_chunk(
    variants: Sequence[SvSite],
    indices: np.ndarray,
    anchors: np.ndarray,
    ext_start: int,
    priors: dict[int, list],
    counts_paths: Sequence[Path],
    carrier: np.ndarray,
    seq_err: float,
    mode: str,
    iters: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sample_counts = [load_sv_counts(path, variants, effective=True) for path in counts_paths]
    ref = np.column_stack([r[indices] for r, _ in sample_counts])
    alt = np.column_stack([a[indices] for _, a in sample_counts])
    posterior = []
    for row, idx in enumerate(indices):
        state_priors = priors[int(anchors[idx]) - ext_start]
        if any(state is None for state in state_priors):
            raise RuntimeError(f"Missing SNP copy-state posterior for {variants[idx].id}")
        probs = carrier[idx]
        if mode != "none":
            probs = fit_sv_carriers(state_priors, probs, ref[row], alt[row], mode=mode, iters=iters, seq_err=seq_err)
        posterior.append(infer_sv_dosage(state_priors, probs, ref[row], alt[row], seq_err=seq_err))
    # DEL inference uses fractional (L + R) / 2 support. VCF AD is integral.
    return np.stack(posterior).transpose(0, 2, 1), np.floor(ref + 0.5).astype(np.uint32), alt


def _matrix_fingerprint(matrix: np.ndarray | None) -> dict | None:
    if matrix is None:
        return None
    data = np.ascontiguousarray(matrix)
    return {"shape": data.shape, "dtype": data.dtype.str, "sha256": hashlib.sha256(data).hexdigest()}


def _checkpoint_depth_qc(paths: Sequence[Path], reused: np.ndarray) -> tuple[int, int]:
    depth_sum = covered_cells = 0
    for path in paths:
        with np.load(path) as counts:
            depth = counts["ref"][reused].astype(np.uint32) + counts["alt"][reused].astype(np.uint32)
        depth_sum += int(depth.sum(dtype=np.uint64))
        covered_cells += int(np.count_nonzero(depth))
    return depth_sum, covered_cells


def _collapsed_chunk_mask(counts_paths, lo, hi, depth_medians, ploidy):
    alt, depth = _load_counts_slice(counts_paths, lo, hi)
    mask = np.empty(hi - lo, dtype=bool)
    # Site QC is independent across rows. Bound the temporary float64 QC arrays.
    batch = max(1, 1_000_000 // len(counts_paths))
    for start in range(0, len(mask), batch):
        rows = slice(start, start + batch)
        qc = compute_cohort_site_qc((depth[rows] - alt[rows], alt[rows]), depth_medians, ploidy=ploidy)
        mask[rows] = qc.collapsed_repeat
    return mask


@dataclasses.dataclass(frozen=True)
class DynamicPanelOptions:
    """Options shared by the opt-in call and run routes."""

    iterations: int = 2
    coarse_k: int = 48
    max_panel_haps: int = 16
    reserve_base_haps: int = 0
    near_hamming: float = 0.0
    phasing: PhasingOptions = PhasingOptions()
    donor_ids: tuple[str, ...] | None = None
    base_source_ids: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.iterations < 1:
            raise ValueError("--panel-iterations must be positive")
        if not 1 <= self.max_panel_haps <= self.coarse_k:
            raise ValueError("Dynamic calling needs 1 <= --max-panel-haps <= --panel-coarse-k")
        if not 0 <= self.reserve_base_haps <= self.max_panel_haps:
            raise ValueError("--reserve-base-haps must be between zero and --max-panel-haps")
        if not 0 <= self.near_hamming < 1:
            raise ValueError("--panel-near-hamming must be in [0, 1)")


def _dynamic_chromosome_counts(paths, lo, hi, total_sites):
    """Load chromosome-aligned AD while retaining raw values for the VCF."""
    ref = np.empty((hi - lo, len(paths)), dtype=np.int64)
    alt = np.empty_like(ref)
    for j, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as counts:
            for key, matrix in (("ref", ref), ("alt", alt)):
                column = counts[key]
                if column.shape != (total_sites,) or not np.issubdtype(column.dtype, np.integer):
                    raise ValueError(f"{path} needs integer {key} counts aligned to all {total_sites} sites")
                values = column[lo:hi]
                if np.any((values < 0) | (values > np.iinfo(np.uint32).max)):
                    raise ValueError(f"{path} contains invalid {key} counts")
                matrix[:, j] = values
    return ref, alt


def _dynamic_round_summary(totals, result, sample_names, width):
    if tuple(audit.target_sample_id for audit in result.selections) != sample_names:
        raise AssertionError("Dynamic-panel audit does not follow VCF sample order")
    totals["seconds"] += result.seconds
    totals["candidate_haps_min"] = min(totals["candidate_haps_min"], result.panel_haplotypes)
    totals["candidate_haps_max"] = max(totals["candidate_haps_max"], result.panel_haplotypes)
    totals["target_cells"] += width * len(sample_names)
    for audit in result.selections:
        target = audit.target_sample_id
        if len(audit.indices) != len(audit.owners) or len(audit.indices) != len(audit.sources):
            raise AssertionError(f"Incomplete dynamic-panel lineage for {target}")
        if target in audit.owners or any(target in sources for sources in audit.sources):
            raise AssertionError(f"Target-derived haplotype selected for {target}")
        totals["backends"].add(audit.backend)
        totals["audited_target_windows"] += 1
        totals["audited_columns"] += len(audit.indices)
        totals["uncovered_cells"] += audit.uncovered_sites


def call_dynamic_cohort(
    sites: Sites,
    sample_names: Sequence[str],
    cache_map: Mapping[str, tuple[Path, Path | None]],
    out_vcf_path: str | Path,
    *,
    panel_mat: np.ndarray | None,
    learned_panel: np.ndarray | None,
    dynamic: DynamicPanelOptions,
    inference_options: InferenceOptions,
    ploidy: int,
    lam: float,
    theta: float,
    read_err: float,
    seq_err: float,
    unif: float,
    chunk_size: int,
    overlap: int,
    nproc: int,
    work_dir: str | Path,
    contig_lengths: dict[str, int] | None = None,
    cohort_qc: bool = False,
    qc_summary_dir: str | Path | None = None,
    summary_json: str | Path | None = None,
    summary_txt: str | Path | None = None,
) -> Path:
    """Stream an independent base and leave-one-out donor calls to a target-only VCF."""
    started_at = datetime.now().isoformat(timespec="seconds")
    start = time.perf_counter()
    targets = tuple(sample_names)
    if not targets or not len(sites):
        raise ValueError("Dynamic calling requires target samples and SNPs")
    donors = targets if dynamic.donor_ids is None else dynamic.donor_ids
    if dynamic.iterations == 1:
        donors = ()
    samples = tuple(dict.fromkeys((*targets, *donors)))
    source_ids = dynamic.base_source_ids or ()
    overlap_ids = set(targets).intersection(source_ids)
    if overlap_ids:
        raise ValueError("Base panel training sources overlap the target samples: " + ", ".join(sorted(overlap_ids)))
    counts_paths = [cache_map[name][0] for name in samples]
    obs_paths = {name: cache_map[name][1] for name in samples}
    n_targets = len(targets)
    medians = _sample_depth_medians(counts_paths) if inference_options.max_depth_ratio is not None else None
    target_slice = slice(None, n_targets)
    rounds = [
        dict(round=i + 1, seconds=0.0, candidate_haps_min=float("inf"), candidate_haps_max=0,
             target_cells=0, uncovered_cells=0, audited_target_windows=0, audited_columns=0,
             leakage=0, backends=set())
        for i in range(dynamic.iterations)
    ]
    final_path = Path(out_vcf_path)
    qc_result = None
    depth_sum = covered = 0
    logger.info("[dynamic-panel] targets=%d donors=%d passes=%d cap=%d reserve_base=%d base_sources=%s",
                n_targets, len(donors), dynamic.iterations, dynamic.max_panel_haps, dynamic.reserve_base_haps,
                "undeclared" if dynamic.base_source_ids is None else len(source_ids))

    with ExitStack() as output:
        call_path = final_path
        if cohort_qc:
            qc_dir = output.enter_context(tempfile.TemporaryDirectory(prefix="polydose_qc_", dir=work_dir))
            call_path = Path(qc_dir) / "raw.vcf"
        with StreamingVcfWriter(call_path, sites, targets, ploidy, contig_lengths, threads=max(1, nproc)) as writer:
            for chrom, lo, hi in sites.chrom_slices:
                ref, alt = _dynamic_chromosome_counts(counts_paths, lo, hi, len(sites))
                depth = ref + alt
                depth_sum += int(depth[:, target_slice].sum())
                covered += int(np.count_nonzero(depth[:, target_slice]))

                def load_observations(sample, start, end):
                    obs = _load_window_observations(obs_paths[sample], lo + start, lo + end)
                    return None if obs is None else obs[:3]

                for chunk in iterative_dynamic_call(
                    sites.pos[lo:hi], None if panel_mat is None else panel_mat[lo:hi], alt, depth, samples,
                    learned_panel=None if learned_panel is None else learned_panel[lo:hi],
                    base_source_ids=source_ids, donor_sample_ids=donors, target_sample_ids=targets,
                    observation_loader=load_observations, ploidy=ploidy, iterations=dynamic.iterations,
                    chunk_size=chunk_size, overlap=overlap, coarse_k=dynamic.coarse_k,
                    max_panel_haps=dynamic.max_panel_haps, reserve_base_haps=dynamic.reserve_base_haps,
                    near_hamming=dynamic.near_hamming, inference_options=inference_options,
                    phasing_options=dynamic.phasing, median_depths=medians, lam=lam, theta=theta,
                    read_err=read_err, seq_err=seq_err, unif=unif, workers=nproc,
                ):
                    for totals, result in zip(rounds, chunk.rounds, strict=True):
                        _dynamic_round_summary(totals, result, targets, chunk.end - chunk.start)
                    core = slice(chunk.start, chunk.end)
                    writer.write_chunk(
                        lo + chunk.start, lo + chunk.end, chunk.rounds[-1].posterior,
                        ref[core, target_slice], alt[core, target_slice],
                    )
                logger.info("[dynamic-panel] completed %s with %d SNPs", chrom, hi - lo)
        if cohort_qc:
            qc_result = annotate_cohort_vcf_qc(
                call_path, final_path, ploidy=ploidy, summary_dir=qc_summary_dir,
                sample_medians=None if medians is None else medians[target_slice], index=True,
            )
            logger.info("[qc] annotated %d/%d records -> %s", qc_result.evaluated, qc_result.records, final_path)

    for stage in rounds:
        stage["backends"] = sorted(stage["backends"])
        stage["uncovered_fraction"] = stage["uncovered_cells"] / stage["target_cells"]
        logger.info(
            "[dynamic-panel] pass=%d seconds=%.3f candidates=%d..%d uncovered=%.2f%% "
            "audited_windows=%d audited_columns=%d leakage=%d",
            stage["round"], stage["seconds"], stage["candidate_haps_min"], stage["candidate_haps_max"],
            100 * stage["uncovered_fraction"], stage["audited_target_windows"], stage["audited_columns"],
            stage["leakage"],
        )
    elapsed = time.perf_counter() - start
    logger.info("[dynamic-panel] finished %s in %s", final_path, format_duration(elapsed))
    if summary_json is not None or summary_txt is not None:
        cells = n_targets * len(sites)
        qc = {"mean_depth": round(depth_sum / cells, 4), "covered_pct": round(100 * covered / cells, 2)}
        if qc_result is not None:
            qc.update(records_evaluated=qc_result.evaluated, summary_tsv=str(qc_result.summary_tsv),
                      summary_txt=str(qc_result.summary_txt))
        payload = {
            "version": __version__, "command": "call", "started_at": started_at, "output": str(final_path),
            "finished_at": datetime.now().isoformat(timespec="seconds"), "samples": n_targets,
            "sites": len(sites), "chroms": len(sites.chrom_slices), "ploidy": ploidy,
            "fragment_samples": sum(obs_paths[name] is not None for name in targets),
            "backend": ", ".join(sorted({b for stage in rounds for b in stage["backends"]})),
            "params": dict(threads=nproc, chunk_size=chunk_size, overlap=overlap, lam=lam, theta=theta,
                           read_err=read_err, seq_err=seq_err, unif=unif, emission=inference_options.emission.model,
                           emission_rho=inference_options.emission.rho, ref_bias=inference_options.emission.ref_bias,
                           max_depth_ratio=inference_options.max_depth_ratio),
            "dynamic_panel": {
                "learned_base": learned_panel is not None, "base_sources_declared": dynamic.base_source_ids is not None,
                "base_sources": len(source_ids), "donors": len(donors), "coarse_k": dynamic.coarse_k,
                "max_panel_haps": dynamic.max_panel_haps, "reserve_base_haps": dynamic.reserve_base_haps,
                "near_hamming": dynamic.near_hamming, "phasing": dataclasses.asdict(dynamic.phasing),
                "resume_supported": False, "rounds": rounds,
            },
            "qc": qc, "timings_s": {"total": elapsed}, "peak_rss_mib": peak_rss_mib(),
        }
        if summary_json is not None:
            write_summary_json(summary_json, payload)
        if summary_txt is not None:
            write_summary_txt(summary_txt, payload)
    return final_path


def joint_call_cohort(
    sites: Sites,
    sample_names: Sequence[str],
    cache_map: dict[str, tuple[Path, Path | None]],
    out_vcf_path: str | Path,
    ploidy: int = 4,
    panel_mat: np.ndarray | None = None,
    q_mat: np.ndarray | None = None,
    freeze_panel: bool = True,
    lam: float = DEFAULT_LAM,
    theta: float = DEFAULT_THETA,
    read_err: float = DEFAULT_READ_ERR,
    seq_err: float = DEFAULT_SEQ_ERR,
    unif: float = DEFAULT_UNIF,
    chunk_size: int = 25000,
    overlap: int = 200,
    batch_size: int = 4,
    nproc: int = 4,
    contig_lengths: dict[str, int] | None = None,
    work_dir: str | Path | None = None,
    inference_options: InferenceOptions | None = None,
    sv_sites: Sequence[SvSite] = (),
    sv_counts_paths: Sequence[Path] = (),
    sv_panel: np.ndarray | None = None,
    sv_em: str = "none",
    sv_em_iters: int = 20,
    summary_json: str | Path | None = None,
    summary_txt: str | Path | None = None,
    *,
    resume: bool = False,
    checkpoint_input_paths: Mapping[str, str | Path] | None = None,
    checkpoint_parameters: Mapping[str, object] | None = None,
    cohort_qc: bool = False,
    qc_summary_dir: str | Path | None = None,
    soft_depth: bool = False,
    collapsed_weight: float = 0.25,
    genetic_map: str | Path | None = None,
    local_lam: bool = False,
    alpha_ibd: float | None = None,
    estimate_alpha: bool = False,
    phase_blocks: str | Path | Mapping[str, object] | None = None,
    break_rho: float = 0.0,
) -> Path:
    """Stream chromosome-by-chromosome, chunk-by-chunk joint calling into a multi-sample VCF."""
    t_start = time.perf_counter()
    started_at = datetime.now().isoformat(timespec="seconds")
    if resume and work_dir is None:
        raise ValueError("Call checkpoints require a work directory")
    Xr, Xs = prepare_panel_arrays(q_mat=q_mat, panel_mat=panel_mat, theta=theta, freeze_panel=freeze_panel)
    k = Xr.shape[1]
    n_samples = len(sample_names)
    requested_options = inference_options or InferenceOptions()
    if soft_depth and requested_options.max_depth_ratio is not None:
        raise ValueError("Soft depth and max_depth_ratio are mutually exclusive")
    if not 0 <= collapsed_weight <= 1:
        raise ValueError("collapsed_weight must be in [0, 1]")
    inference = ChunkInference(requested_options, ploidy, seq_err, unif)
    local_haps = inference.options.panel_haps(k, ploidy)
    window_states = num_states(local_haps, ploidy)
    counts_paths = [cache_map[name][0] for name in sample_names]
    depth_medians = (
        _sample_depth_medians(counts_paths)
        if soft_depth or cohort_qc or inference.options.max_depth_ratio is not None else None
    )
    rho_profile = _cohort_rho(
        sites, Xs if panel_mat is None else panel_mat, lam, genetic_map, local_lam, phase_blocks, break_rho,
    )
    inference = _estimate_from_flanks(inference, sites, Xs, counts_paths, lam, depth_medians, rho_profile)
    effective_theta = theta
    if inference.options.estimate_copy_mismatch:
        if panel_mat is None or (q_mat is not None and not freeze_panel):
            logger.warning(
                "[emission] copy mismatch estimation needs a fixed reference panel; "
                "using supplied theta=%.6f",
                theta,
            )
        else:
            fitted_theta = _estimate_copy_mismatch_from_flanks(
                inference, sites, Xr, Xs, counts_paths,
                lam=lam, theta=theta, median_depths=depth_medians, rho_profile=rho_profile,
            )
            if fitted_theta != theta:
                effective_theta = fitted_theta
                Xr, Xs = prepare_panel_arrays(
                    q_mat=q_mat, panel_mat=panel_mat, theta=fitted_theta, freeze_panel=freeze_panel,
                )
    alphas = _cohort_copy_prior(
        inference, sites, Xs, counts_paths, depth_medians, lam, rho_profile, alpha_ibd, estimate_alpha,
    )

    # Keep coordinator chunk buffer bounded (~400-500 MB) even for thousands of samples.
    target_cells = 25_000_000
    eff_chunk = min(chunk_size, max(2000, target_cells // max(1, n_samples)))

    anchors = _nearest_snp_indices(sites, sv_sites)
    sv_order = np.argsort(anchors, kind="stable")
    sorted_anchors = anchors[sv_order]
    unique_anchors = np.unique(sorted_anchors)
    target_anchors = None
    if sv_sites:
        if len(sv_counts_paths) != n_samples:
            raise ValueError("Provide SV counts for every sample in cohort order")
        if sv_em not in {"none", "unknown", "all"} or sv_em_iters < 1:
            raise ValueError("Choose a valid SV EM mode and a positive iteration count")
        if sv_panel is None:
            sv_panel = np.full((len(sv_sites), k), np.nan, dtype=np.float32)
        if sv_panel.shape != (len(sv_sites), k):
            raise ValueError("SV carrier matrix must match the SV rows and SNP panel haplotypes")
        # Limit the number of copy-state posterior rows buffered across the whole cohort.
        retained_states = min(window_states, inference.options.beam_capacity) if inference.options.use_beam(local_haps, ploidy) else window_states
        target_anchors = max(16, 16_000_000 // (max(1, n_samples) * retained_states))
    counts_all = [str(path) for path in counts_paths]
    obs_all = [str(cache_map[name][1]) if cache_map[name][1] is not None else None for name in sample_names]
    fragment_samples = sum(path is not None for path in obs_all)
    quality_samples = sum(path is not None and obs_has_quality(path) for path in obs_all)
    base_backend = inference.options.backend(local_haps, ploidy)
    backend = inference.options.backend(local_haps, ploidy, with_priors=bool(quality_samples or alpha_ibd or estimate_alpha))
    eff_batch = max(1, batch_size)
    if backend == "cuda" and fragment_samples == 0 and not inference.needs_sample_selection(local_haps):
        eff_batch = max(eff_batch, min(n_samples, 64))
    model = _model_summary(sample_names, alphas, genetic_map, local_lam, quality_samples, break_rho)
    prep_s = time.perf_counter() - t_start

    em_p = inference.options.emission
    rss_str = format_rss(show_peak=True)
    sv_header = (
        f" | sv_sites={len(sv_sites)}, sv_em={sv_em}, sv_anchor_backend={backend}, sv_anchor_limit={target_anchors}"
        if sv_sites else ""
    )
    depth_guard_str = (
        f", max_depth_ratio={inference.options.max_depth_ratio:g}"
        if inference.options.max_depth_ratio is not None else ""
    )
    if soft_depth:
        depth_guard_str = f", soft_depth=true, collapsed_weight={collapsed_weight:g}"
    chrom_label = "chrom" if len(sites.chroms) == 1 else "chroms"
    gpu_str = f" | GPU: {gpu_device_info()}" if backend == "cuda" else ""
    logger.info(
        "[call] Cohort: samples=%d, sites=%s (%d %s), ploidy=%dx, K=%d (window_haps=%d, window_states=%s) | "
        "backend=%s%s | chunk_size=%d, overlap=%d | fragment_samples=%d%s",
        n_samples,
        f"{len(sites):,}",
        len(sites.chroms),
        chrom_label,
        ploidy,
        k,
        local_haps,
        f"{window_states:,}",
        backend,
        gpu_str,
        eff_chunk,
        overlap,
        fragment_samples,
        sv_header,
    )
    logger.info(
        "[call] Params: threads=%d, batch_size=%d | lam=%g, theta=%.4f, read_err=%g, seq_err=%g | "
        "emission=%s (rho=%.4f, ref_bias=%.4f%s)%s",
        nproc,
        eff_batch,
        lam,
        effective_theta,
        read_err,
        seq_err,
        em_p.model,
        em_p.rho,
        em_p.ref_bias,
        depth_guard_str,
        f" | {rss_str}" if rss_str else "",
    )

    sample_idx_batches = [
        list(range(i, min(n_samples, i + eff_batch)))
        for i in range(0, n_samples, eff_batch)
    ]
    hmm_s = 0.0
    sv_s = 0.0
    write_s = 0.0
    depth_sum = 0
    covered_cells = 0
    total_sites = len(sites)
    done_sites = 0
    t_run0 = time.perf_counter()

    def chromosome_chunks():
        for cname, cs0, cs1 in sites.chrom_slices:
            pos_chrom = sites.pos[cs0:cs1]
            chunks = make_chunks(cs0, cs1, eff_chunk, overlap=overlap, pos=pos_chrom, lam=lam)
            if target_anchors is not None:
                chunks = _split_anchor_chunks(chunks, unique_anchors, target_anchors, cs0, cs1, pos_chrom, overlap, lam)
            yield cname, cs0, cs1, chunks

    def core_variants(lo, hi):
        v0, v1 = np.searchsorted(sorted_anchors, (lo, hi))
        return sv_order[v0:v1]

    checkpoint = None
    reuse_mask = np.zeros(total_sites, dtype=bool) if resume else None
    reused_chunks = new_chunks = 0
    checkpoint_prep_s = reuse_s = assembly_s = 0.0
    compression_threads = min(4, max(1, nproc))
    final_path = Path(out_vcf_path)
    qc_result = None
    qc_s = 0.0
    # Forked workers inherit the bgzip pipe. Join them before the writer waits for EOF.
    with ExitStack() as output:
        call_path = final_path
        if cohort_qc:
            qc_root = Path(work_dir) if work_dir is not None else final_path.parent
            qc_root.mkdir(parents=True, exist_ok=True)
            raw_dir = Path(output.enter_context(tempfile.TemporaryDirectory(prefix="polydose_qc_", dir=qc_root)))
            call_path = raw_dir / "raw.vcf"
        ctx_root = pool = None
        with ExitStack() as workers:
            if resume:
                t_checkpoint = time.perf_counter()
                plan = list(chromosome_chunks())
                windows = [tuple(map(int, window)) for _, _, _, chunks in plan for window in chunks]
                sv_by_chunk = {}
                if sv_sites:
                    for index, (_, _, lo, hi) in enumerate(windows):
                        variants = core_variants(lo, hi)
                        if len(variants):
                            sv_by_chunk[index] = [sv_sites[i] for i in variants]
                inputs = dict(checkpoint_input_paths or {})
                for name in sample_names:
                    counts, obs = cache_map[name]
                    inputs[f"sample:{name}:counts"] = counts
                    if obs is not None:
                        inputs[f"sample:{name}:obs"] = obs
                if sv_sites:
                    for name, counts in zip(sample_names, sv_counts_paths):
                        inputs[f"sample:{name}:sv_counts"] = counts
                use_rust = base_backend in {"rust", "beam-rust"}
                library = rust_library_path() if use_rust else None
                if library is not None:
                    inputs["rust_hmm"] = library
                if genetic_map is not None:
                    inputs["genetic_map"] = genetic_map
                if break_rho > 0 and isinstance(phase_blocks, (str, Path)):
                    inputs["phase_blocks"] = phase_blocks
                parameters = {
                    "algorithm": __version__, "backend": backend,
                    "rust_abi": rust_abi_version() if use_rust else None,
                    "windows": windows, "ploidy": ploidy, "k": k,
                    "lam": lam, "theta": theta, "effective_theta": effective_theta,
                    "read_err": read_err, "seq_err": seq_err, "unif": unif, "freeze_panel": freeze_panel,
                    "requested_inference": dataclasses.asdict(requested_options),
                    "inference": dataclasses.asdict(inference.options),
                    "chunk_size": eff_chunk, "overlap": overlap, "batch_size": max(1, batch_size),
                    "sv_em": sv_em, "sv_em_iters": sv_em_iters, "contig_lengths": contig_lengths or {},
                    "reference_panel": _matrix_fingerprint(Xr), "emission_panel": _matrix_fingerprint(Xs),
                    "sv_panel": _matrix_fingerprint(sv_panel), "upstream": dict(checkpoint_parameters or {}),
                }
                if model:
                    parameters["model"] = {**model, "rho": _matrix_fingerprint(rho_profile)}
                if soft_depth:
                    parameters["soft_depth"] = {
                        "collapsed_weight": collapsed_weight,
                        "thresholds": dataclasses.asdict(CohortQCThresholds()),
                    }
                checkpoint = output.enter_context(CallCheckpointStore(
                    work_dir, parameters=parameters, sample_names=sample_names, sites=sites,
                    chunks=[(lo, hi) for _, _, lo, hi in windows],
                    sv_sites_by_chunk=sv_by_chunk, input_paths=inputs,
                ))
                formatter = VcfFormatter(sites, sample_names, ploidy)
                checkpoint_prep_s = time.perf_counter() - t_checkpoint
            else:
                plan = chromosome_chunks()
                t_open = time.perf_counter()
                writer = output.enter_context(StreamingVcfWriter(
                    out_path=call_path, sites=sites, sample_names=sample_names, ploidy=ploidy,
                    contig_lengths=contig_lengths, threads=compression_threads, include_sv=bool(sv_sites),
                ))
                write_s += time.perf_counter() - t_open

            chunk_index = -1
            for cname, cs0, cs1, chunks in plan:
                rho_chrom = None
                peak_anchors = 0
                n_chunks = len(chunks)
                for ch_i, (ext_s0, ext_s1, core_s0, core_s1) in enumerate(chunks):
                    t_ch = time.perf_counter()
                    chunk_index += 1
                    core_len = core_s1 - core_s0
                    a0, a1 = np.searchsorted(unique_anchors, (core_s0, core_s1))
                    peak_anchors = max(peak_anchors, a1 - a0)
                    reused = False
                    if checkpoint is not None:
                        t_reuse = time.perf_counter()
                        reused = checkpoint.has_chunk(chunk_index)
                        if reused:
                            reused_chunks += 1
                            reuse_mask[core_s0:core_s1] = True
                        reuse_s += time.perf_counter() - t_reuse
                    if not reused:
                        if ctx_root is None:
                            ctx_root = Path(workers.enter_context(tempfile.TemporaryDirectory(
                                prefix="polydose_call_", dir=str(work_dir) if work_dir else None,
                            )))
                            if nproc <= 1 or backend == "cuda":
                                _init_call_worker(inference, read_err)
                            else:
                                pool = workers.enter_context(Pool(
                                    nproc, initializer=_init_call_worker, initargs=(inference, read_err),
                                ))
                        if rho_chrom is None:
                            rho_chrom = _window_rho(sites, slice(cs0, cs1), lam, rho_profile)
                        rho_chunk = rho_chrom[ext_s0 - cs0:ext_s1 - cs0].copy()
                        rho_chunk[0] = 0.0
                        ctx_path = ctx_root / f"chunk_{chunk_index}.npz"
                        chunk_arrays = {"Xr": Xr[ext_s0:ext_s1], "Xs": Xs[ext_s0:ext_s1], "rho": rho_chunk}
                        if soft_depth:
                            chunk_arrays["collapsed"] = _collapsed_chunk_mask(
                                counts_paths, ext_s0, ext_s1, depth_medians, ploidy,
                            )
                        np.savez(ctx_path, **chunk_arrays)
                        variants = core_variants(core_s0, core_s1)
                        state_sites = tuple(int(i) - ext_s0 for i in unique_anchors[a0:a1])
                        priors = {site: [None] * n_samples for site in state_sites}
                        tasks = [
                            _CallTask(
                                sample_indices=b_idxs,
                                counts_paths=[counts_all[j] for j in b_idxs],
                                obs_paths=[obs_all[j] for j in b_idxs],
                                median_depths=None if depth_medians is None else depth_medians[b_idxs],
                                chunk_ctx_path=str(ctx_path), extended=(ext_s0, ext_s1), core=(core_s0, core_s1),
                                state_sites=state_sites,
                                alpha_ibd=alphas[b_idxs] if isinstance(alphas, np.ndarray) else alphas,
                                collapsed_weight=collapsed_weight,
                            )
                            for b_idxs in sample_idx_batches
                        ]
                        post_buf = np.empty((core_len, ploidy + 1, n_samples), dtype=np.float32)
                        ref_buf = np.empty((core_len, n_samples), dtype=np.uint32)
                        alt_buf = np.empty((core_len, n_samples), dtype=np.uint32)

                        t_hmm = time.perf_counter()
                        batches = (map(_run_call_batch, tasks) if pool is None
                                   else pool.imap_unordered(_run_call_batch, tasks, chunksize=1))
                        for batch_res in batches:
                            for s_idx, post_core, ref_core, alt_core, states in batch_res:
                                post_buf[:, :, s_idx] = post_core
                                ref_buf[:, s_idx] = ref_core
                                alt_buf[:, s_idx] = alt_core
                                for s, state in states.items():
                                    priors[s][s_idx] = state
                        hmm_s += time.perf_counter() - t_hmm

                        cell_depth = ref_buf + alt_buf
                        depth_sum += int(cell_depth.sum(dtype=np.uint64))
                        covered_cells += int(np.count_nonzero(cell_depth))

                        snp_args = (core_s0, core_s1, post_buf, ref_buf, alt_buf)
                        sv_args = ()
                        if len(variants):
                            t_sv = time.perf_counter()
                            sv_post, sv_ref, sv_alt = _call_sv_chunk(
                                sv_sites, variants, anchors, ext_s0, priors, sv_counts_paths,
                                sv_panel, seq_err, sv_em, sv_em_iters,
                            )
                            sv_args = ([sv_sites[i] for i in variants], sv_post, sv_ref, sv_alt)
                            sv_s += time.perf_counter() - t_sv

                        t_wr = time.perf_counter()
                        if checkpoint is not None:
                            with checkpoint.chunk_writer(chunk_index) as sink:
                                if sv_args:
                                    formatter.write_snps_and_svs(sink, *snp_args, *sv_args)
                                else:
                                    formatter.write_snps(sink, *snp_args)
                        elif sv_args:
                            writer.write_mixed_chunk(*snp_args, *sv_args)
                        else:
                            writer.write_chunk(*snp_args)
                        write_s += time.perf_counter() - t_wr
                        ctx_path.unlink()
                        new_chunks += 1

                    done_sites += core_len
                    ch_dt = time.perf_counter() - t_ch
                    run_dt = max(1e-6, time.perf_counter() - t_run0)
                    rate = done_sites / run_dt
                    eta_s = max(0, total_sites - done_sites) / rate if rate > 0 else 0.0
                    pct = 100.0 * done_sites / max(1, total_sites)
                    ch_rss = format_rss()
                    logger.info(
                        "[call] %s  chunk %d/%d  %s / %s (%5.1f%%) | %s | %s sites/s | ETA %s%s%s",
                        cname, ch_i + 1, n_chunks, f"{done_sites:,}", f"{total_sites:,}", pct,
                        format_duration(ch_dt), f"{rate:,.0f}", format_duration(eta_s),
                        " | reused checkpoint" if reused else "", f" | {ch_rss}" if ch_rss else "",
                    )
                logger.info(
                    "[call] wrote %s (%s sites, chunks=%d%s) in %s",
                    cname, f"{cs1 - cs0:,}", n_chunks,
                    f", peak_sv_anchors_per_chunk={peak_anchors}" if sv_sites else "",
                    format_duration(time.perf_counter() - t_start),
                )

            if checkpoint is not None:
                if reused_chunks:
                    t_reuse = time.perf_counter()
                    reused_depth, reused_covered = _checkpoint_depth_qc(counts_paths, reuse_mask)
                    depth_sum += reused_depth
                    covered_cells += reused_covered
                    reuse_s += time.perf_counter() - t_reuse
                t_assembly = time.perf_counter()
                out_path = checkpoint.assemble(
                    call_path, formatter.header(contig_lengths, bool(sv_sites)),
                    threads=compression_threads, index=True,
                )
                assembly_s = time.perf_counter() - t_assembly
                logger.info(
                    "[checkpoint] %s | reused_chunks=%d, new_chunks=%d | reuse %.3fs, new HMM/SV %.3fs, assemble %.3fs",
                    checkpoint.path, reused_chunks, new_chunks, reuse_s, hmm_s + sv_s, assembly_s,
                )
            else:
                out_path = call_path
        t_close = time.perf_counter()
        if cohort_qc:
            if checkpoint is None:
                writer.close()
            t_qc = time.perf_counter()
            qc_result = annotate_cohort_vcf_qc(
                call_path, final_path, ploidy=ploidy, summary_dir=qc_summary_dir, sample_medians=depth_medians, index=True,
            )
            qc_s = time.perf_counter() - t_qc
            out_path = qc_result.vcf_path
            logger.info("[qc] annotated %d/%d records -> %s", qc_result.evaluated, qc_result.records, out_path)
    write_s += time.perf_counter() - t_close + assembly_s - qc_s

    total_s = time.perf_counter() - t_start
    total_cells = max(1, total_sites * max(1, n_samples))
    mean_dp = depth_sum / total_cells
    cov_pct = 100.0 * covered_cells / total_cells
    fin_rss = format_rss(show_peak=True)
    logger.info(
        "[call] finished %s in %s | prep %.1fs, hmm %.1fs, sv %.1fs, write %.1fs | "
        "mean depth %.2fx, covered %.1f%%%s",
        out_path,
        format_duration(total_s),
        prep_s,
        hmm_s,
        sv_s,
        write_s,
        mean_dp,
        cov_pct,
        f" | {fin_rss}" if fin_rss else "",
    )
    if summary_json is not None or summary_txt is not None:
        pk = peak_rss_mib()
        call_payload = {
            "version": __version__,
            "command": "call",
            "started_at": started_at,
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "samples": n_samples,
            "sites": total_sites,
            "chroms": len(sites.chroms),
            "ploidy": ploidy,
            "K": k,
            "window_haps": local_haps,
            "window_states": window_states,
            "backend": backend,
            "fragment_samples": fragment_samples,
            "sv_sites": len(sv_sites),
            "params": {
                "chunk_size": eff_chunk,
                "overlap": overlap,
                "threads": nproc,
                "batch_size": batch_size,
                "lam": lam,
                "theta": effective_theta,
                "read_err": read_err,
                "seq_err": seq_err,
                "unif": unif,
                "emission": em_p.model,
                "emission_rho": round(float(em_p.rho), 6),
                "ref_bias": round(float(em_p.ref_bias), 6),
                "max_depth_ratio": inference.options.max_depth_ratio,
                **model,
            },
            "qc": {
                "mean_depth": round(mean_dp, 4),
                "covered_pct": round(cov_pct, 2),
            },
            "timings_s": {
                "prep": round(prep_s, 3),
                "hmm": round(hmm_s, 3),
                "sv": round(sv_s, 3),
                "write": round(write_s, 3),
                "total": round(total_s, 3),
            },
            "peak_rss_mib": None if pk is None else round(pk, 2),
            "output": str(out_path),
        }
        if soft_depth:
            call_payload["params"].update(soft_depth=True, collapsed_weight=collapsed_weight)
        if qc_result is not None:
            call_payload["qc"].update(
                records_evaluated=qc_result.evaluated,
                summary_tsv=str(qc_result.summary_tsv), summary_txt=str(qc_result.summary_txt),
            )
            call_payload["timings_s"]["cohort_qc"] = round(qc_s, 3)
        if checkpoint is not None:
            call_payload["checkpoint"] = {
                "path": str(checkpoint.path), "reused_chunks": reused_chunks, "new_chunks": new_chunks,
                "reused_sites": int(reuse_mask.sum()),
            }
            call_payload["timings_s"].update(
                checkpoint_prep=round(checkpoint_prep_s, 3),
                checkpoint_reuse=round(reuse_s, 3),
                new_compute=round(hmm_s + sv_s, 3),
                checkpoint_assembly=round(assembly_s, 3),
            )
        if summary_json is not None:
            write_summary_json(summary_json, call_payload)
        if summary_txt is not None:
            write_summary_txt(summary_txt, call_payload)
            logger.info("[call] summary report -> %s", summary_txt)
    return out_path

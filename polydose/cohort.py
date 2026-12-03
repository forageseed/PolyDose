"""Large-scale cohort orchestration: sample sheets, chunked EM, and streaming joint VCF calling."""
from __future__ import annotations

import csv
import dataclasses
import os
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Sequence

import numpy as np

from ._inference import ChunkInference, InferenceOptions, StatePosteriors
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
from .kwin_runner import import_counts_file, sample_cache_paths, scan_cohort_fastq
from .panel import Sites, load_panel_matrix, save_q_matrix
from .sv import SvSite, fit_sv_carriers, infer_sv_dosage, load_sv_counts
from .vcf_out import StreamingVcfWriter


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
) -> dict[str, tuple[Path, Path | None]]:
    """Populate `.counts.npz` and optional `.obs.npz` caches for all samples."""
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    cache_map: dict[str, tuple[Path, Path | None]] = {}

    fq_samples: list[tuple[str, Sequence[Path]]] = []
    for sp in samples:
        counts_npz, obs_npz, done_marker = sample_cache_paths(cdir, sp.sample)
        if not force and done_marker.is_file() and counts_npz.is_file():
            if not keep_obs or obs_npz.is_file():
                cache_map[sp.sample] = (counts_npz, obs_npz if (keep_obs and obs_npz.is_file()) else None)
                continue
            if allow_cached_without_obs and not sp.fastqs and sp.counts is None:
                cache_map[sp.sample] = (counts_npz, None)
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
        elif sp.fastqs:
            fq_samples.append((sp.sample, sp.fastqs))
        else:
            raise FileNotFoundError(
                f"Sample '{sp.sample}' has no cached counts in {cdir} and no FASTQ/counts input path"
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
) -> None:
    _EM_CTX["inference"] = inference


def _run_em_task(
    args: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, int, np.ndarray | None],
) -> tuple[int, int, np.ndarray, np.ndarray]:
    alt_b, depth_b, q_chunk, rho_chunk, core_s0, core_s1, core_off, median_depth = args
    inference = _EM_CTX["inference"]
    num, den = inference.em(alt_b, depth_b, q_chunk, rho_chunk, median_depth=median_depth)
    core = slice(core_off, core_off + core_s1 - core_s0)
    return core_s0, core_s1, num[core], den[core]


def _init_call_worker(
    inference: ChunkInference,
    read_err: float,
) -> None:
    _CALL_CTX["inference"] = inference
    _CALL_CTX["read_err"] = read_err


def _load_chunk_context(chunk_ctx_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if _WORKER_CHUNK_CACHE.get("path") != chunk_ctx_path:
        with np.load(chunk_ctx_path) as d:
            _WORKER_CHUNK_CACHE["path"] = chunk_ctx_path
            _WORKER_CHUNK_CACHE["data"] = (d["Xr"], d["Xs"], d["rho"])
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


def _run_call_batch(task: _CallTask) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray, StatePosteriors]]:
    ext_s0, ext_s1 = task.extended
    core_s0, core_s1 = task.core
    Xr_chunk, Xs_chunk, rho_chunk = _load_chunk_context(task.chunk_ctx_path)
    inference = _CALL_CTX["inference"]
    read_err = _CALL_CTX["read_err"]
    core = slice(core_s0 - ext_s0, core_s1 - ext_s0)
    panel_haps = inference.options.panel_haps(Xs_chunk.shape[1], inference.ploidy)
    backend = inference.options.backend(panel_haps, inference.ploidy)
    individual = inference.needs_sample_selection(Xs_chunk.shape[1]) or (bool(task.state_sites) and backend == "python")
    keep_obs = backend != "beam"
    results = []
    site_only: list[tuple[int, np.ndarray, np.ndarray, float | None]] = []
    for j, (s_idx, c_path, o_path) in enumerate(zip(task.sample_indices, task.counts_paths, task.obs_paths)):
        with np.load(c_path) as cd:
            ref_ext = cd["ref"][ext_s0:ext_s1]
            alt_ext = cd["alt"][ext_s0:ext_s1]
        med = None if task.median_depths is None else task.median_depths[j]
        obs = None
        if o_path is not None and keep_obs:
            with np.load(o_path) as od:
                frag = od["frag"]
                site = od["site"]
                allele = od["allele"]
            mask = (site >= ext_s0) & (site < ext_s1)
            obs = (frag[mask], (site[mask] - ext_s0).astype(np.int64), allele[mask])
        if obs is None and not individual:
            site_only.append((s_idx, ref_ext, alt_ext, med))
            continue
        alt_f = alt_ext.astype(np.float32)
        depth_f = ref_ext.astype(np.float32) + alt_f
        states = dict.fromkeys(task.state_sites)
        post = inference.call_sample(
            alt_f, depth_f, Xr_chunk, Xs_chunk, rho_chunk, obs=obs, read_err=read_err,
            median_depth=med, state_posteriors=states if states else None,
        )
        results.append((s_idx, post[core], ref_ext[core], alt_ext[core], states))

    if site_only:
        alt_b = np.column_stack([item[2] for item in site_only]).astype(np.float32)
        depth_b = np.column_stack([item[1] for item in site_only]).astype(np.float32) + alt_b
        med_b = None if task.median_depths is None else np.array([item[3] for item in site_only])
        states_b = [dict.fromkeys(task.state_sites) for _ in site_only]
        post_b = inference.call_sites(
            alt_b, depth_b, Xs_chunk, rho_chunk, median_depth=med_b,
            state_posteriors=states_b if task.state_sites else None,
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


def _pilot_count_windows(
    sites: Sites,
    counts_paths: Sequence[Path],
    lam: float,
    median_depths: np.ndarray | None,
):
    """Sample bounded blocks of nearby SNPs without spanning chromosome boundaries."""
    windows = [
        (start, min(start + 256, end))
        for _, lo, end in sites.chrom_slices
        for start in range(lo, end, 256)
        if end - start >= 5
    ]
    window_indices = np.linspace(0, len(windows) - 1, min(8, len(windows)), dtype=int)
    sample_indices = np.linspace(0, len(counts_paths) - 1, min(24, len(counts_paths)), dtype=int)
    pilot_paths = [counts_paths[j] for j in sample_indices]
    medians = None if median_depths is None else median_depths[sample_indices]
    for index in window_indices:
        lo, hi = windows[index]
        window = slice(lo, hi)
        alt, depth = _load_counts_slice(pilot_paths, lo, hi)
        yield window, alt, depth, compute_rho(sites.pos[window], lam=lam), medians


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
) -> ChunkInference:
    """Estimate on held-out pilot sites whose copy priors come from neighbouring counts."""
    if not inference.options.estimate_emission:
        return inference
    neutral = dataclasses.replace(inference.options, emission=EmissionParams(), estimate_emission=False)
    pilot = dataclasses.replace(inference, options=neutral)
    alt_pilot, depth_pilot, post_pilot = [], [], []
    for window, alt, depth, rho, med in _pilot_count_windows(sites, counts_paths, lam, median_depths):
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
        print("[emission] no pilot windows with at least five SNPs; using supplied parameters", flush=True)
        return inference
    rho_em, bias = estimate_emission_params(
        np.concatenate(alt_pilot), np.concatenate(depth_pilot), np.concatenate(post_pilot),
        inference.ploidy, seq_err=inference.seq_err,
    )
    model = inference.options.emission.model
    fitted = EmissionParams(model=model, rho=rho_em if model == "betabinom" else 0.0, ref_bias=bias)
    print(
        f"[emission] model={model} estimated_rho={fitted.rho:.6f} ALT_odds_multiplier={fitted.ref_bias:.6f} "
        f"pilot_samples={alt_pilot[0].shape[1]} heldout_sites={sum(len(a) for a in alt_pilot)}",
        flush=True,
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
) -> float:
    """Profile theta against the counts on masked sites with fully known panel dosage."""
    copied, reads = [], []
    for window, alt, depth, rho, med in _pilot_count_windows(sites, counts_paths, lam, median_depths):
        reference = reference_panel[window]
        held = np.arange(2, len(alt), 5)
        hard = reference[held]
        held = held[np.all((hard == 0.0) | (hard == 1.0), axis=1)]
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
        copied.append(prior.transpose(0, 2, 1)[covered])
        reads.append(likelihood.transpose(0, 2, 1)[covered])
    if not copied:
        print("[emission] no covered pilot SNPs with a binary reference across all haplotypes; "
              f"using supplied copy mismatch theta={theta:.6f}", flush=True)
        return theta

    fitted = fit_copy_mismatch(np.concatenate(copied), np.concatenate(reads), initial=theta)
    print(
        f"[emission] estimated_copy_mismatch={fitted:.6f} initial_theta={theta:.6f} "
        f"heldout_observations={sum(len(a) for a in copied)}",
        flush=True,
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
) -> tuple[np.ndarray, list[str]]:
    """Learn or refine haplotype allele-probability matrix `q` via chunked cohort EM."""
    t0 = time.time()
    s_total = len(sites)
    em_samples = _select_em_samples(sample_names, cache_map, em_max_samples)
    em_paths = [cache_map[name][0] for name in em_samples]
    inference = ChunkInference(inference_options or InferenceOptions(), ploidy, seq_err, unif)
    ratio = inference.options.max_depth_ratio
    medians = None if ratio is None else np.empty(len(em_paths))
    batch_size = max(1, batch_size)

    # Compute cohort allele frequency in O(S) RAM.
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
            print(f"[em] resumed q from {q_path}", flush=True)

    inference = _estimate_from_flanks(inference, sites, q, em_paths, lam, medians)
    local_haps = inference.options.panel_haps(k, ploidy)
    backend = inference.options.backend(local_haps, ploidy)
    print(
        f"[em] mode={mode} em_samples={len(em_samples)}/{len(sample_names)} sites={s_total} "
        f"mean_depth={mean_dp:.2f} K={k} window_haps={local_haps} "
        f"window_states={num_states(local_haps, ploidy)} backend={backend} free_share={free.mean():.3f}",
        flush=True,
    )

    chrom_chunks: list[tuple[int, int, int, int, np.ndarray]] = []
    for _, cs0, cs1 in sites.chrom_slices:
        pos_chrom = sites.pos[cs0:cs1]
        rho_chrom = compute_rho(pos_chrom, lam=lam)
        for ext_s0, ext_s1, core_s0, core_s1 in make_chunks(
            cs0, cs1, chunk_size, overlap=overlap, pos=pos_chrom, lam=lam
        ):
            rho_c = rho_chrom[ext_s0 - cs0 : ext_s1 - cs0].copy()
            rho_c[0] = 0.0
            chrom_chunks.append((ext_s0, ext_s1, core_s0, core_s1, rho_c))

    cols = list(range(0, len(em_paths), max(1, batch_size)))

    def run_iterations(submit_fn) -> None:
        nonlocal q
        for it in range(1, iters + 1):
            num = np.zeros((s_total, k), dtype=np.float64)
            den = np.zeros((s_total, k), dtype=np.float64)
            for ext_s0, ext_s1, core_s0, core_s1, rho_c in chrom_chunks:
                alt_c, dp_c = _load_counts_slice(em_paths, ext_s0, ext_s1)
                core_off = core_s0 - ext_s0
                q_c = q[ext_s0:ext_s1]
                tasks = [
                    (
                        alt_c[:, c : c + batch_size],
                        dp_c[:, c : c + batch_size],
                        q_c,
                        rho_c,
                        core_s0,
                        core_s1,
                        core_off,
                        None if medians is None else medians[c : c + batch_size],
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
            print(
                f"[em] iter={it}/{iters} mean|dq|={dq:.4f} sharp_share={sharp:.3f} elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    if nproc <= 1:
        _init_em_worker(inference)
        run_iterations(lambda tasks: [_run_em_task(t) for t in tasks])
    else:
        with Pool(nproc, initializer=_init_em_worker, initargs=(inference,)) as pool:
            run_iterations(lambda tasks: pool.imap_unordered(_run_em_task, tasks, chunksize=1))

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
) -> Path:
    """Stream chromosome-by-chromosome, chunk-by-chunk joint calling into a multi-sample VCF."""
    t0 = time.time()
    Xr, Xs = prepare_panel_arrays(q_mat=q_mat, panel_mat=panel_mat, theta=theta, freeze_panel=freeze_panel)
    k = Xr.shape[1]
    n_samples = len(sample_names)
    inference = ChunkInference(inference_options or InferenceOptions(), ploidy, seq_err, unif)
    local_haps = inference.options.panel_haps(k, ploidy)
    backend = inference.options.backend(local_haps, ploidy)
    window_states = num_states(local_haps, ploidy)
    counts_paths = [cache_map[name][0] for name in sample_names]
    depth_medians = None if inference.options.max_depth_ratio is None else _sample_depth_medians(counts_paths)
    inference = _estimate_from_flanks(inference, sites, Xs, counts_paths, lam, depth_medians)
    if inference.options.estimate_copy_mismatch:
        if panel_mat is None or (q_mat is not None and not freeze_panel):
            print("[emission] copy mismatch estimation needs a fixed reference panel; "
                  f"using supplied theta={theta:.6f}", flush=True)
        else:
            fitted_theta = _estimate_copy_mismatch_from_flanks(
                inference, sites, Xr, Xs, counts_paths,
                lam=lam, theta=theta, median_depths=depth_medians,
            )
            if fitted_theta != theta:
                Xr, Xs = prepare_panel_arrays(
                    q_mat=q_mat, panel_mat=panel_mat, theta=fitted_theta, freeze_panel=freeze_panel,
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
        retained_states = min(window_states, inference.options.beam_capacity) if backend == "beam" else window_states
        target_anchors = max(16, 16_000_000 // (max(1, n_samples) * retained_states))
    counts_all = [str(path) for path in counts_paths]
    obs_all = [str(cache_map[name][1]) if cache_map[name][1] is not None else None for name in sample_names]
    fragment_samples = sum(path is not None for path in obs_all) if backend != "beam" else 0
    print(
        f"[call] samples={n_samples} sites={len(sites)} chroms={len(sites.chroms)} "
        f"ploidy={ploidy} K={k} window_haps={local_haps} window_states={window_states} "
        f"backend={backend} chunk_size={eff_chunk} overlap={overlap} fragment_samples={fragment_samples}"
        + (f" sv_sites={len(sv_sites)} sv_em={sv_em} sv_anchor_backend={backend} sv_anchor_limit={target_anchors}"
           if sv_sites else ""),
        flush=True,
    )

    sample_idx_batches = [
        list(range(i, min(n_samples, i + max(1, batch_size))))
        for i in range(0, n_samples, max(1, batch_size))
    ]
    tmp_ctx_dir = tempfile.TemporaryDirectory(prefix="polydose_call_", dir=str(work_dir) if work_dir else None)
    try:
        ctx_root = Path(tmp_ctx_dir.name)

        def run_chunks(dispatch_fn) -> Path:
            with StreamingVcfWriter(
                out_path=out_vcf_path,
                sites=sites,
                sample_names=sample_names,
                ploidy=ploidy,
                contig_lengths=contig_lengths,
                threads=min(4, max(1, nproc)),
                include_sv=bool(sv_sites),
            ) as writer:
                for cname, cs0, cs1 in sites.chrom_slices:
                    pos_chrom = sites.pos[cs0:cs1]
                    rho_chrom = compute_rho(pos_chrom, lam=lam)
                    chunks = make_chunks(cs0, cs1, eff_chunk, overlap=overlap, pos=pos_chrom, lam=lam)
                    if target_anchors is not None:
                        chunks = _split_anchor_chunks(
                            chunks, unique_anchors, target_anchors, cs0, cs1, pos_chrom, overlap, lam,
                        )
                    peak_anchors = 0
                    for ch_i, (ext_s0, ext_s1, core_s0, core_s1) in enumerate(chunks):
                        rho_chunk = rho_chrom[ext_s0 - cs0 : ext_s1 - cs0].copy()
                        rho_chunk[0] = 0.0
                        ctx_path = ctx_root / f"chunk_{cname}_{ch_i}.npz"
                        np.savez(
                            ctx_path,
                            Xr=Xr[ext_s0:ext_s1],
                            Xs=Xs[ext_s0:ext_s1],
                            rho=rho_chunk,
                        )
                        v0, v1 = np.searchsorted(sorted_anchors, (core_s0, core_s1))
                        variants = sv_order[v0:v1]
                        a0, a1 = np.searchsorted(unique_anchors, (core_s0, core_s1))
                        state_sites = tuple(int(i) - ext_s0 for i in unique_anchors[a0:a1])
                        peak_anchors = max(peak_anchors, len(state_sites))
                        priors = {site: [None] * n_samples for site in state_sites}
                        tasks = [
                            _CallTask(
                                sample_indices=b_idxs,
                                counts_paths=[counts_all[j] for j in b_idxs],
                                obs_paths=[obs_all[j] for j in b_idxs],
                                median_depths=None if depth_medians is None else depth_medians[b_idxs],
                                chunk_ctx_path=str(ctx_path),
                                extended=(ext_s0, ext_s1),
                                core=(core_s0, core_s1),
                                state_sites=state_sites,
                            )
                            for b_idxs in sample_idx_batches
                        ]
                        core_len = core_s1 - core_s0
                        post_buf = np.empty((core_len, ploidy + 1, n_samples), dtype=np.float32)
                        ref_buf = np.empty((core_len, n_samples), dtype=np.uint32)
                        alt_buf = np.empty((core_len, n_samples), dtype=np.uint32)

                        for batch_res in dispatch_fn(tasks):
                            for s_idx, post_core, ref_core, alt_core, states in batch_res:
                                post_buf[:, :, s_idx] = post_core
                                ref_buf[:, s_idx] = ref_core
                                alt_buf[:, s_idx] = alt_core
                                for s, state in states.items():
                                    priors[s][s_idx] = state

                        if len(variants):
                            sv_post, sv_ref, sv_alt = _call_sv_chunk(
                                sv_sites, variants, anchors, ext_s0, priors, sv_counts_paths,
                                sv_panel, seq_err, sv_em, sv_em_iters,
                            )
                            writer.write_mixed_chunk(
                                core_s0, core_s1, post_buf, ref_buf, alt_buf,
                                [sv_sites[i] for i in variants], sv_post, sv_ref, sv_alt,
                            )
                        else:
                            writer.write_chunk(core_s0, core_s1, post_buf, ref_buf, alt_buf)
                        if ctx_path.exists():
                            ctx_path.unlink()
                    print(
                        f"[call] wrote {cname} ({cs1 - cs0} sites) chunks={len(chunks)}"
                        + (f" peak_sv_anchors_per_chunk={peak_anchors}" if sv_sites else "")
                        + f" elapsed={time.time() - t0:.1f}s",
                        flush=True,
                    )
            return Path(out_vcf_path)

        if nproc <= 1:
            _init_call_worker(inference, read_err)
            out_path = run_chunks(lambda tasks: [_run_call_batch(t) for t in tasks])
        else:
            with Pool(nproc, initializer=_init_call_worker, initargs=(inference, read_err)) as pool:
                out_path = run_chunks(lambda tasks: pool.imap_unordered(_run_call_batch, tasks, chunksize=1))
    finally:
        tmp_ctx_dir.cleanup()

    print(f"[call] finished {out_path} in {time.time() - t0:.1f}s", flush=True)
    return out_path

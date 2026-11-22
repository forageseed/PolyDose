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
from scipy import sparse

from .hmm import (
    DEFAULT_LAM,
    DEFAULT_READ_ERR,
    DEFAULT_SEQ_ERR,
    DEFAULT_THETA,
    DEFAULT_UNIF,
    build_hap_membership,
    build_states,
    call_chunk_reads,
    call_chunk_site,
    compute_rho,
    em_chunk_batch,
    make_chunks,
    prepare_panel_arrays,
)
from .kwin_runner import import_counts_file, sample_cache_paths, scan_cohort_fastq
from .panel import Sites, load_panel_matrix, save_q_matrix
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
    C: np.ndarray,
    NT: sparse.csr_matrix,
    M: np.ndarray,
    ploidy: int,
    seq_err: float,
    unif: float,
) -> None:
    _EM_CTX["C"] = C
    _EM_CTX["NT"] = NT
    _EM_CTX["N"] = NT.T.tocsr()
    _EM_CTX["M"] = M
    _EM_CTX["ploidy"] = ploidy
    _EM_CTX["seq_err"] = seq_err
    _EM_CTX["unif"] = unif


def _run_em_task(
    args: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, int, int],
) -> tuple[int, int, np.ndarray, np.ndarray]:
    alt_b, depth_b, q_chunk, rho_chunk, core_s0, core_s1, core_off, core_len = args
    num, den = em_chunk_batch(
        alt=alt_b,
        depth=depth_b,
        q_chunk=q_chunk,
        rho_chunk=rho_chunk,
        C=_EM_CTX["C"],
        NT=_EM_CTX["NT"],
        N=_EM_CTX["N"],
        M=_EM_CTX["M"],
        ploidy=_EM_CTX["ploidy"],
        seq_err=_EM_CTX["seq_err"],
        unif=_EM_CTX["unif"],
    )
    return core_s0, core_s1, num[core_off : core_off + core_len], den[core_off : core_off + core_len]


def _init_call_worker(
    C: np.ndarray,
    NT: sparse.csr_matrix,
    ploidy: int,
    read_err: float,
    seq_err: float,
    unif: float,
) -> None:
    _CALL_CTX["C"] = C
    _CALL_CTX["NT"] = NT
    _CALL_CTX["N"] = NT.T.tocsr()
    _CALL_CTX["ploidy"] = ploidy
    _CALL_CTX["read_err"] = read_err
    _CALL_CTX["seq_err"] = seq_err
    _CALL_CTX["unif"] = unif


def _load_chunk_context(chunk_ctx_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if _WORKER_CHUNK_CACHE.get("path") != chunk_ctx_path:
        with np.load(chunk_ctx_path) as d:
            _WORKER_CHUNK_CACHE["path"] = chunk_ctx_path
            _WORKER_CHUNK_CACHE["data"] = (d["Xr"], d["Xs"], d["rho"])
    return _WORKER_CHUNK_CACHE["data"]  # type: ignore[return-value]


def _run_call_batch(
    args: tuple[list[int], list[str], list[str | None], str, int, int, int, int],
) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    sample_indices, counts_paths, obs_paths, chunk_ctx_path, ext_s0, ext_s1, core_s0, core_s1 = args
    Xr_chunk, Xs_chunk, rho_chunk = _load_chunk_context(chunk_ctx_path)
    C = _CALL_CTX["C"]
    NT = _CALL_CTX["NT"]
    N = _CALL_CTX["N"]
    ploidy = _CALL_CTX["ploidy"]
    read_err = _CALL_CTX["read_err"]
    seq_err = _CALL_CTX["seq_err"]
    unif = _CALL_CTX["unif"]

    core_off = core_s0 - ext_s0
    core_len = core_s1 - core_s0
    ext_len = ext_s1 - ext_s0
    results: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []

    # Separate read-level samples from site-only samples so site-only samples can still be batched.
    site_only: list[tuple[int, np.ndarray, np.ndarray]] = []
    for s_idx, c_path, o_path in zip(sample_indices, counts_paths, obs_paths):
        with np.load(c_path) as cd:
            ref_ext = cd["ref"][ext_s0:ext_s1]
            alt_ext = cd["alt"][ext_s0:ext_s1]
        ref_core = ref_ext[core_off : core_off + core_len]
        alt_core = alt_ext[core_off : core_off + core_len]

        if o_path is not None:
            with np.load(o_path) as od:
                frag = od["frag"]
                site = od["site"]
                allele = od["allele"]
            mask = (site >= ext_s0) & (site < ext_s1)
            obs_frag = frag[mask]
            obs_site_local = (site[mask] - ext_s0).astype(np.int64)
            obs_allele = allele[mask]
            alt_f = alt_ext.astype(np.float32)
            dp_f = (ref_ext + alt_ext).astype(np.float32)
            post_ext = call_chunk_reads(
                obs_frag=obs_frag,
                obs_site_local=obs_site_local,
                obs_allele=obs_allele,
                alt_t=alt_f,
                depth_t=dp_f,
                Xr_chunk=Xr_chunk,
                Xs_chunk=Xs_chunk,
                rho_chunk=rho_chunk,
                C=C,
                NT=NT,
                N=N,
                ploidy=ploidy,
                read_err=read_err,
                seq_err=seq_err,
                unif=unif,
            )
            results.append((s_idx, post_ext[core_off : core_off + core_len], ref_core, alt_core))
        else:
            site_only.append((s_idx, ref_ext, alt_ext))

    if site_only:
        b = len(site_only)
        alt_b = np.empty((ext_len, b), dtype=np.float32)
        dp_b = np.empty((ext_len, b), dtype=np.float32)
        for bi, (_, ref_ext, alt_ext) in enumerate(site_only):
            alt_b[:, bi] = alt_ext
            dp_b[:, bi] = ref_ext + alt_ext
        post_b = call_chunk_site(
            alt=alt_b,
            depth=dp_b,
            Xs_chunk=Xs_chunk,
            rho_chunk=rho_chunk,
            C=C,
            NT=NT,
            N=N,
            ploidy=ploidy,
            seq_err=seq_err,
            unif=unif,
        )
        for bi, (s_idx, ref_ext, alt_ext) in enumerate(site_only):
            results.append(
                (
                    s_idx,
                    post_b[core_off : core_off + core_len, :, bi],
                    ref_ext[core_off : core_off + core_len],
                    alt_ext[core_off : core_off + core_len],
                )
            )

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
) -> tuple[np.ndarray, list[str]]:
    """Learn or refine haplotype allele-probability matrix `q` via chunked cohort EM."""
    t0 = time.time()
    s_total = len(sites)
    em_samples = _select_em_samples(sample_names, cache_map, em_max_samples)
    em_paths = [cache_map[name][0] for name in em_samples]

    # Compute cohort allele frequency in O(S) RAM.
    alt_sum = np.zeros(s_total, dtype=np.float64)
    dp_sum = np.zeros(s_total, dtype=np.float64)
    for cpath in em_paths:
        with np.load(cpath) as d:
            r = d["ref"].astype(np.float64)
            a = d["alt"].astype(np.float64)
            alt_sum += a
            dp_sum += r + a
    af = np.clip(alt_sum / np.maximum(dp_sum, 1.0), 0.01, 0.99).astype(np.float32)
    mean_dp = float(dp_sum.mean() / max(1, len(em_paths)))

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

    C, NT = build_states(k, ploidy=ploidy)
    M = build_hap_membership(C, k, ploidy=ploidy)
    print(
        f"[em] mode={mode} em_samples={len(em_samples)}/{len(sample_names)} sites={s_total} "
        f"mean_depth={mean_dp:.2f} K={k} states={len(C)} free_share={free.mean():.3f}",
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
                core_len = core_s1 - core_s0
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
                        core_len,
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
        _init_em_worker(C, NT, M, ploidy, seq_err, unif)
        run_iterations(lambda tasks: [_run_em_task(t) for t in tasks])
    else:
        with Pool(nproc, initializer=_init_em_worker, initargs=(C, NT, M, ploidy, seq_err, unif)) as pool:
            run_iterations(lambda tasks: pool.imap_unordered(_run_em_task, tasks, chunksize=1))

    return q, hap_names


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
) -> Path:
    """Stream chromosome-by-chromosome, chunk-by-chunk joint calling into a multi-sample VCF."""
    t0 = time.time()
    Xr, Xs = prepare_panel_arrays(q_mat=q_mat, panel_mat=panel_mat, theta=theta, freeze_panel=freeze_panel)
    k = Xr.shape[1]
    n_samples = len(sample_names)

    # Keep coordinator chunk buffer bounded (~400-500 MB) even for thousands of samples.
    target_cells = 25_000_000
    eff_chunk = min(chunk_size, max(2000, target_cells // max(1, n_samples)))

    C, NT = build_states(k, ploidy=ploidy)
    print(
        f"[call] samples={n_samples} sites={len(sites)} chroms={len(sites.chroms)} "
        f"ploidy={ploidy} K={k} states={len(C)} chunk_size={eff_chunk} overlap={overlap}",
        flush=True,
    )

    sample_idx_batches = [
        list(range(i, min(n_samples, i + max(1, batch_size))))
        for i in range(0, n_samples, max(1, batch_size))
    ]
    counts_all = [str(cache_map[name][0]) for name in sample_names]
    obs_all = [str(cache_map[name][1]) if cache_map[name][1] is not None else None for name in sample_names]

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
            ) as writer:
                for cname, cs0, cs1 in sites.chrom_slices:
                    pos_chrom = sites.pos[cs0:cs1]
                    rho_chrom = compute_rho(pos_chrom, lam=lam)
                    chunks = make_chunks(cs0, cs1, eff_chunk, overlap=overlap, pos=pos_chrom, lam=lam)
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
                        tasks = [
                            (
                                b_idxs,
                                [counts_all[j] for j in b_idxs],
                                [obs_all[j] for j in b_idxs],
                                str(ctx_path),
                                ext_s0,
                                ext_s1,
                                core_s0,
                                core_s1,
                            )
                            for b_idxs in sample_idx_batches
                        ]
                        core_len = core_s1 - core_s0
                        post_buf = np.empty((core_len, ploidy + 1, n_samples), dtype=np.float32)
                        ref_buf = np.empty((core_len, n_samples), dtype=np.uint32)
                        alt_buf = np.empty((core_len, n_samples), dtype=np.uint32)

                        for batch_res in dispatch_fn(tasks):
                            for s_idx, post_core, ref_core, alt_core in batch_res:
                                post_buf[:, :, s_idx] = post_core
                                ref_buf[:, s_idx] = ref_core
                                alt_buf[:, s_idx] = alt_core

                        writer.write_chunk(core_s0, core_s1, post_buf, ref_buf, alt_buf)
                        if ctx_path.exists():
                            ctx_path.unlink()
                    print(
                        f"[call] wrote {cname} ({cs1 - cs0} sites) elapsed={time.time() - t0:.1f}s",
                        flush=True,
                    )
            return Path(out_vcf_path)

        if nproc <= 1:
            _init_call_worker(C, NT, ploidy, read_err, seq_err, unif)
            out_path = run_chunks(lambda tasks: [_run_call_batch(t) for t in tasks])
        else:
            with Pool(nproc, initializer=_init_call_worker, initargs=(C, NT, ploidy, read_err, seq_err, unif)) as pool:
                out_path = run_chunks(lambda tasks: pool.imap_unordered(_run_call_batch, tasks, chunksize=1))
    finally:
        tmp_ctx_dir.cleanup()

    print(f"[call] finished {out_path} in {time.time() - t0:.1f}s", flush=True)
    return out_path

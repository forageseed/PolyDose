"""Command-line interface for PolyDose."""
from __future__ import annotations

import argparse
from datetime import datetime
import gzip
import platform
import sys
import time
from pathlib import Path

import numpy as np

from . import __version__
from ._hmm_gpu import gpu_available, gpu_device_info
from ._hmm_rust import rust_abi_version, rust_available, rust_library_path
from ._inference import DEFAULT_BEAM_MASS, DEFAULT_BEAM_STATES, InferenceOptions
from .build_panel import build_panel_from_assemblies, build_panel_from_pafs
from .cohort import (
    DynamicPanelOptions,
    SampleSpec,
    call_dynamic_cohort,
    fit_cohort_panel,
    joint_call_cohort,
    parse_samplesheet,
    prepare_sample_caches,
)
from .cohort_qc import CohortQCThresholds, annotate_cohort_vcf_qc
from .discover import discover_sites_from_cohort, discover_sites_from_vcf
from .emission import EmissionParams
from .hmm import DEFAULT_LAM, DEFAULT_READ_ERR, DEFAULT_SEQ_ERR, DEFAULT_THETA, DEFAULT_UNIF
from .iterative_panel import PhasingOptions
from .kwin_runner import build_decoy_cache, read_contig_lengths
from .log import (
    configure_logging,
    flush_logs,
    format_duration,
    format_rss,
    get_logger,
    peak_rss_mib,
    write_summary_json,
    write_summary_txt,
)
from .longread_panel import load_phase_blocks, phased_vcf_to_panel
from .panel import load_panel_matrix, load_sites, vcf_to_panel
from .sv import load_sv_panel, load_sv_sites, scan_sv_sample

logger = get_logger("polydose.cli")


def _resolve_samples_and_sites(args: argparse.Namespace, allow_sample_only: bool = False) -> tuple[list[SampleSpec], Path | None]:
    if getattr(args, "samplesheet", None):
        samples = parse_samplesheet(args.samplesheet, allow_sample_only=allow_sample_only)
        return samples, Path(args.samplesheet).parent
    fqs = getattr(args, "fq", None) or []
    counts = getattr(args, "counts", None)
    if not fqs and not counts:
        raise SystemExit("Provide either --samplesheet or --fq / --counts")
    sample_name = getattr(args, "sample", None)
    if not sample_name:
        first_p = Path(fqs[0]) if fqs else Path(counts)
        stem = first_p.name
        for suf in (".fastq.gz", ".fq.gz", ".fastq", ".fq", ".counts.npz", ".tsv.gz", ".tsv"):
            if stem.endswith(suf):
                stem = stem[: -len(suf)]
                break
        for r_suf in ("_R1", "_1", ".R1"):
            if stem.endswith(r_suf):
                stem = stem[: -len(r_suf)]
                break
        sample_name = stem or "sample1"
    fq_paths = [Path(p) for p in fqs]
    for fq in fq_paths:
        if not fq.is_file():
            raise SystemExit(f"FASTQ file not found: {fq}")
    cpath = Path(counts) if counts else None
    if cpath is not None and not cpath.is_file():
        raise SystemExit(f"Counts file not found: {cpath}")
    opath = Path(args.obs) if getattr(args, "obs", None) else None
    return [SampleSpec(sample=sample_name, fastqs=fq_paths, counts=cpath, obs=opath)], None


def _add_kwin_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--kwin-bin", help="Path to compiled kwin binary")
    ap.add_argument("--known", help="Known SNP TSV (chrom pos ref alt) passed as KWIN_KNOWN; defaults to --sites")
    ap.add_argument("--decoy-cache", help="Path to cached decoy k-mer .bin file (or output cache when --decoy is set)")
    ap.add_argument("--decoy", nargs="+", help="Decoy FASTA file(s) to build/use decoy k-mer filter")
    ap.add_argument("--k", type=int, default=25, help="k-mer size (default: 25)")
    ap.add_argument("--flank", type=int, default=150, help="Window flank around SNPs (default: 150)")
    ap.add_argument("--max-mm", type=int, default=3, help="Max mismatches in +-lw local window (default: 3)")
    ap.add_argument("--min-hits", type=int, default=1, help="Min total anchor k-mer hits per read (default: 1)")
    ap.add_argument("--group-hits", type=int, default=2, help="Min anchor hits on placing diagonal (default: 2)")
    ap.add_argument("--minq", type=int, default=20, help="Min base quality Phred score (default: 20)")
    ap.add_argument("--lw", type=int, default=15, help="Local mismatch check half-width (default: 15)")
    ap.add_argument("--kwin-threads", type=int, default=4, help="Threads per kwin invocation (default: 4)")
    ap.add_argument("--jobs", type=int, default=2, help="Concurrent kwin sample jobs (default: 2)")
    ap.add_argument("--no-obs", action="store_true", help="Skip saving per-fragment observations (site-level only)")
    ap.add_argument("--force-count", action="store_true", help="Recompute existing cached counts")


def _add_hmm_args(ap: argparse.ArgumentParser, *, can_estimate_copy_mismatch: bool = False) -> None:
    ap.add_argument("--ploidy", type=int, default=4, help="Ploidy level P (default: 4)")
    recombination = ap.add_mutually_exclusive_group()
    recombination.add_argument("--lam", type=float, default=DEFAULT_LAM,
                               help=f"Recombination switch rate / bp (default: {DEFAULT_LAM})")
    recombination.add_argument("--genetic-map", type=Path, help="Use an anchored chrom/pos/cM TSV for recombination")
    recombination.add_argument("--local-lam", action="store_true", help="Estimate relative local rates from panel LD")
    ap.add_argument("--phase-blocks", type=Path,
                    help="Panel phase blocks JSON (default: <panel prefix>.phase_blocks.json when present)")
    ap.add_argument("--break-rho", type=float, default=0.0,
                    help="Extra switching at panel phase-block breaks; 0 disables (default: 0, try 0.25)")
    copy_prior = ap.add_mutually_exclusive_group()
    copy_prior.add_argument("--alpha-ibd", type=float, help="Fixed copy-sharing prior weight in [0, 1)")
    copy_prior.add_argument("--estimate-alpha-ibd", action="store_true",
                            help="Fit a copy-sharing prior for each sample from a count-only pilot")
    ap.add_argument("--base-qualities", action="store_true", help="Capture Phred scores when counting FASTQ fragments")
    ap.add_argument("--theta", type=float, default=DEFAULT_THETA, help=f"Panel copy mismatch rate (default: {DEFAULT_THETA})")
    ap.add_argument("--read-err", type=float, default=DEFAULT_READ_ERR, help=f"Fragment read mismatch rate (default: {DEFAULT_READ_ERR})")
    ap.add_argument("--seq-err", type=float, default=DEFAULT_SEQ_ERR, help=f"Site sequencing error rate (default: {DEFAULT_SEQ_ERR})")
    ap.add_argument("--unif", type=float, default=DEFAULT_UNIF, help=f"Uniform jump share (default: {DEFAULT_UNIF})")
    ap.add_argument("--chunk-size", type=int, default=25000, help="SNPs per core HMM chunk (default: 25000)")
    ap.add_argument("--overlap", type=int, default=200, help="Flanking overlap SNPs per chunk edge (default: 200)")
    ap.add_argument("--batch-size", type=int, default=4, help="Samples per worker batch (default: 4)")
    ap.add_argument("--threads", type=int, default=4, help="Worker processes for EM and HMM calling (default: 4)")
    ap.add_argument("--hmm-engine", choices=["auto", "python", "rust", "gpu", "cuda"], default="auto",
                    help="Exact HMM backend (auto uses Rust when available; gpu/cuda uses PyTorch CUDA)")
    ap.add_argument("--max-panel-haps", type=int,
                    help="Window haplotype limit (auto uses 16 when the full space exceeds 15000 states; 0 disables)")
    ap.add_argument("--beam-max-states", type=int,
                    help=f"Activate beam above this many states and cap live states (default cap: {DEFAULT_BEAM_STATES})")
    ap.add_argument("--beam-mass", type=float, default=DEFAULT_BEAM_MASS,
                    help=f"Forward mass target inside the candidate beam (default: {DEFAULT_BEAM_MASS})")
    ap.add_argument("--emission", choices=["binomial", "betabinom"], default="binomial",
                    help="Count emission model (default: binomial)")
    ap.add_argument("--emission-rho", type=float, default=0.0,
                    help="Beta-Binomial intraclass correlation (default: 0)")
    ap.add_argument("--ref-bias", type=float, default=1.0,
                    help="ALT odds multiplier (<1 favors REF; default: 1)")
    ap.add_argument("--estimate-emission", action="store_true",
                    help="Estimate count emission parameters from held-out cohort SNPs")
    depth_guard = ap.add_mutually_exclusive_group()
    depth_guard.add_argument("--max-depth-ratio", type=float,
                             help="Cap effective depth at this multiple of each sample's covered-site median")
    if can_estimate_copy_mismatch:
        depth_guard.add_argument("--soft-depth", action="store_true",
                                 help="Downweight high-depth observations and cohort repeat sites")
        ap.add_argument("--estimate-copy-mismatch", action="store_true",
                        help="Estimate panel copy mismatch from held-out SNP counts during calling")


def _add_call_qc_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--cohort-qc", action="store_true", help="Annotate the final VCF with cohort QC metrics")
    ap.add_argument("--qc-summary-dir", type=Path, help="Directory for qc_summary.tsv and qc_summary.txt")
    ap.add_argument("--collapsed-weight", type=float, default=0.25,
                    help="Additional multiplier on repeat sites for --soft-depth (default: 0.25)")


def _add_dynamic_panel_args(ap: argparse.ArgumentParser, flag: str) -> None:
    ap.add_argument(flag, dest="dynamic_panel", action="store_true", help="Call with a leave-one-out dynamic SNP panel")
    ap.add_argument("--panel-iterations", type=int, default=2, help="Dynamic panel passes (default: 2)")
    ap.add_argument("--panel-coarse-k", type=int, default=48, help="Dynamic shortlist size (default: 48)")
    ap.add_argument("--reserve-base-haps", type=int, default=0,
                    help="Reserve this many window slots for the best base haplotypes (default: 0)")
    ap.add_argument("--panel-base-q", type=Path, help="Independently learned base probabilities (q.tsv)")
    ap.add_argument("--panel-base-source-list", type=Path, help="Training sample IDs for the base panel, one per line")
    ap.add_argument("--panel-donor-list", type=Path,
                    help="Donor sample IDs, one per line; extra donors must have aligned caches")
    ap.add_argument("--panel-phase-strategy", choices=["posterior_copy", "posterior_only"], default="posterior_copy")
    ap.add_argument("--panel-low-confidence", choices=["soft", "nan"], default="soft")
    ap.add_argument("--panel-anchor-stride", type=int, default=8, help="Sparse state-anchor stride (default: 8)")
    ap.add_argument("--panel-dense-anchor-stride", type=int, default=2, help="Dense state-anchor stride (default: 2)")
    ap.add_argument("--panel-dense-min-depth", type=float, default=6,
                    help="Minimum mean window depth for dense anchoring (default: 6)")
    ap.add_argument("--panel-near-hamming", type=float, default=0.0,
                    help="Optional near-duplicate haplotype tolerance (default: 0)")


def _sample_id_list(path: Path | None) -> tuple[str, ...] | None:
    if path is None:
        return None
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as exc:
        raise SystemExit(f"Cannot read sample ID list {path}: {exc}") from exc
    ids = tuple(name for line in lines if (name := line.strip()) and not name.startswith("#"))
    if any(len(name.split()) != 1 for name in ids) or len(set(ids)) != len(ids):
        raise SystemExit(f"{path} must contain one unique sample ID per line")
    return ids


def _dynamic_options(args: argparse.Namespace, samples: list[SampleSpec]) -> DynamicPanelOptions | None:
    if not getattr(args, "dynamic_panel", False):
        return None
    if args.resume:
        raise SystemExit(
            "Dynamic panel mode does not support --resume. Static checkpoints do not fingerprint "
            "the independent base, training and donor lists or dynamic phasing and selection settings."
        )
    if args.q:
        raise SystemExit("Use --panel-base-q for an independent learned panel in dynamic panel mode, instead of --q")
    em_mode = getattr(args, "em_mode", "fixed")
    if em_mode not in ("auto", "fixed") or getattr(args, "resume_em", False):
        raise SystemExit("Dynamic panel mode requires --em-mode auto or fixed and cannot run or resume joint EM")
    conflicts = [
        ("--sv-sites", args.sv_sites), ("--sv-panel", args.sv_panel), ("--sv-em", args.sv_em != "none"),
        ("--soft-depth", args.soft_depth), ("--base-qualities", args.base_qualities),
        ("--genetic-map", args.genetic_map), ("--local-lam", args.local_lam),
        ("--break-rho", args.break_rho > 0),
        ("--alpha-ibd", args.alpha_ibd is not None), ("--estimate-alpha-ibd", args.estimate_alpha_ibd),
        ("--estimate-emission", args.estimate_emission),
        ("--estimate-copy-mismatch", args.estimate_copy_mismatch),
    ]
    unsupported = [flag for flag, active in conflicts if active]
    if unsupported:
        raise SystemExit("Dynamic panel mode does not support " + ", ".join(unsupported))
    if not args.panel and args.panel_base_q is None:
        raise SystemExit("Dynamic panel mode requires --panel or --panel-base-q")
    source_ids = _sample_id_list(args.panel_base_source_list)
    donors = _sample_id_list(args.panel_donor_list)
    held_out = {sample.sample for sample in samples}
    overlap = held_out.intersection(source_ids or ())
    if overlap:
        raise SystemExit("Base panel training sources overlap the target samples: " + ", ".join(sorted(overlap)))
    for name in donors or ():
        if name not in held_out and (name in (".", "..") or any(ch in name for ch in "/\\:")):
            raise SystemExit(f"Invalid cached donor sample ID: {name!r}")
    try:
        return DynamicPanelOptions(
            iterations=args.panel_iterations, coarse_k=args.panel_coarse_k,
            max_panel_haps=16 if args.max_panel_haps is None else args.max_panel_haps,
            reserve_base_haps=args.reserve_base_haps, near_hamming=args.panel_near_hamming,
            donor_ids=donors, base_source_ids=source_ids,
            phasing=PhasingOptions(
                strategy=args.panel_phase_strategy, low_confidence=args.panel_low_confidence,
                anchor_stride=args.panel_anchor_stride, dense_anchor_stride=args.panel_dense_anchor_stride,
                dense_min_mean_depth=args.panel_dense_min_depth,
            ),
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def _call_dynamic(args, dynamic, sites, samples, cache_map, cache_dir, work_dir, options, *, keep_obs):
    panel_mat, hap_names = load_panel_matrix(args.panel, sites) if args.panel else (None, None)
    learned_panel, q_names = (
        load_panel_matrix(args.panel_base_q, sites) if args.panel_base_q is not None else (None, None)
    )
    if learned_panel is not None and args.no_freeze_panel:
        panel_mat = None
    elif learned_panel is not None and hap_names and q_names[:len(hap_names)] != hap_names:
        raise SystemExit("The learned base must start with the --panel haplotypes in the same order")
    if dynamic.iterations > 1:
        extra_donors = [SampleSpec(name, []) for name in (dynamic.donor_ids or ()) if name not in cache_map]
        if extra_donors:
            cache_map = {**cache_map, **prepare_sample_caches(
                extra_donors, sites, cache_dir, keep_obs=keep_obs, allow_cached_without_obs=True,
            )}
    call_dynamic_cohort(
        sites, [s.sample for s in samples], cache_map, args.out,
        panel_mat=panel_mat, learned_panel=learned_panel, dynamic=dynamic, inference_options=options,
        ploidy=args.ploidy, lam=args.lam, theta=args.theta, seq_err=args.seq_err, read_err=args.read_err,
        unif=args.unif, chunk_size=args.chunk_size, overlap=args.overlap, nproc=args.threads, work_dir=work_dir,
        contig_lengths=read_contig_lengths(args.ref) if args.ref else None,
        cohort_qc=args.cohort_qc, qc_summary_dir=args.qc_summary_dir,
        summary_json=args.summary_json, summary_txt=args.summary_txt,
    )


def _model_args(args: argparse.Namespace) -> dict:
    return dict(
        genetic_map=args.genetic_map, local_lam=args.local_lam,
        alpha_ibd=args.alpha_ibd, estimate_alpha=args.estimate_alpha_ibd,
        **_phase_block_args(args),
    )


def _phase_block_args(args: argparse.Namespace) -> dict:
    """Resolve panel phase blocks once; they change rho only with an explicit --break-rho > 0."""
    cached = getattr(args, "_phase_block_args", None)
    if cached is not None:
        return cached
    break_rho = args.break_rho
    if not 0.0 <= break_rho <= 1.0:
        raise SystemExit("--break-rho must be in [0, 1]")
    path = args.phase_blocks
    if path is None and getattr(args, "panel", None) and str(args.panel).endswith(".panel.tsv"):
        sidecar = Path(str(args.panel)[: -len(".panel.tsv")] + ".phase_blocks.json")
        path = sidecar if sidecar.is_file() else None
    if path is None:
        if break_rho > 0:
            raise SystemExit("--break-rho needs --phase-blocks or a <panel prefix>.phase_blocks.json next to --panel")
        resolved: dict = dict(phase_blocks=None, break_rho=0.0)
    else:
        try:
            meta = load_phase_blocks(path)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"Cannot read phase blocks {path}: {exc}") from exc
        logger.info("[panel] phase blocks: %s, breaks=%d, break_rho=%g", path, len(meta.get("breaks", [])), break_rho)
        resolved = dict(phase_blocks=path if break_rho > 0 else None, break_rho=break_rho)
    args._phase_block_args = resolved
    return resolved


def _call_qc_args(args: argparse.Namespace) -> dict:
    return dict(
        cohort_qc=args.cohort_qc, qc_summary_dir=args.qc_summary_dir,
        soft_depth=args.soft_depth, collapsed_weight=args.collapsed_weight,
    )


def _inference_options(args: argparse.Namespace) -> InferenceOptions:
    return InferenceOptions(
        engine=args.hmm_engine,
        max_panel_haps=args.max_panel_haps,
        beam_max_states=args.beam_max_states,
        beam_mass=args.beam_mass,
        emission=EmissionParams(args.emission, args.emission_rho, args.ref_bias),
        estimate_emission=args.estimate_emission,
        max_depth_ratio=args.max_depth_ratio,
        estimate_copy_mismatch=getattr(args, "estimate_copy_mismatch", False),
    )


def _add_sv_args(ap: argparse.ArgumentParser, *, count_only: bool = False) -> None:
    ap.add_argument("--sv-sites", help="SV breakpoint TSV with 30 bp L/R/A sequences")
    if not count_only:
        ap.add_argument("--sv-panel", help="SV carrier matrix keyed by variant ID and haplotype name")
        ap.add_argument("--sv-em", choices=["none", "unknown", "all"], default="none",
                        help="Fit SV carrier probabilities for no, missing, or all panel entries")
        ap.add_argument("--sv-em-iters", type=int, default=20, help="Maximum SV carrier EM iterations")


def _sv_counts(args: argparse.Namespace, samples: list[SampleSpec], cache_dir: Path, *, scan: bool):
    if not args.sv_sites:
        if getattr(args, "sv_panel", None) or getattr(args, "sv_em", "none") != "none":
            raise SystemExit("--sv-panel and --sv-em require --sv-sites")
        return (), ()
    variants = load_sv_sites(args.sv_sites, args.ref)
    paths = [
        scan_sv_sample(
            sample.sample, sample.fastqs if scan else [], variants, cache_dir,
            kwin_bin=getattr(args, "kwin_bin", None),
            kwin_threads=getattr(args, "kwin_threads", 1),
            minq=getattr(args, "minq", 20),
            force=getattr(args, "force_count", False),
        )
        for sample in samples
    ]
    return variants, paths


def _maybe_build_decoy(args: argparse.Namespace, sites_path: Path, cache_dir: Path) -> Path | None:
    if getattr(args, "decoy", None):
        dc_path = Path(args.decoy_cache) if args.decoy_cache else (cache_dir / "decoy.bin")
        decoy_list: list[str] = []
        for item in args.decoy:
            decoy_list.extend(x for x in item.split(",") if x)
        return build_decoy_cache(
            ref_fa=args.ref,
            sites_tsv=sites_path,
            decoy_fastas=decoy_list,
            cache_path=dc_path,
            known_tsv=args.known,
            panel_tsv=getattr(args, "panel", None),
            kwin_bin=args.kwin_bin,
            k=args.k,
            flank=args.flank,
            max_mm=args.max_mm,
            min_hits=args.min_hits,
            minq=args.minq,
            threads=args.kwin_threads,
            lw=args.lw,
            group_hits=args.group_hits,
        )
    if getattr(args, "decoy_cache", None):
        dc = Path(args.decoy_cache)
        if not dc.is_file():
            raise SystemExit(f"Decoy cache file not found: {dc}")
        return dc
    return None


def _vcf_declares_ps(path: str | Path) -> bool:
    """True when the VCF header declares FORMAT/PS (block-phased input such as whatshap polyphase)."""
    opener = gzip.open if str(path).endswith((".gz", ".bgz")) else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.startswith("##"):
                return False
            if line.startswith("##FORMAT=<ID=PS,"):
                return True
    return False


def cmd_panel(args: argparse.Namespace) -> None:
    flopp = {}
    for value in args.flopp:
        sample, sep, path = value.partition("=")
        if not sep or not sample or not path:
            raise SystemExit(f"--flopp expects SAMPLE=HAP.txt, got {value!r}")
        flopp[sample] = path
    use_blocks = args.phase_blocks == "on" or bool(flopp) or (
        args.phase_blocks == "auto" and _vcf_declares_ps(args.vcf))
    if use_blocks:
        if args.phase_blocks == "off":
            raise SystemExit("--flopp needs block-phased mode; drop --phase-blocks off")
        if args.keep_nested:
            raise SystemExit("--keep-nested applies to graph VCFs, not block-phased input")
        stats = phased_vcf_to_panel(
            args.vcf, args.out, region=args.region, samples=args.samples, sites_filter=args.sites,
            min_block_sites=args.min_block_sites, min_block_bp=args.min_block_bp,
            keep_monomorphic=args.keep_monomorphic, flopp_haplotypes=flopp or None,
            flopp_max_gap_bp=args.flopp_max_gap,
        )
        logger.info("[panel] block-phased input: %s", {k: v for k, v in stats.items() if k != "phase_blocks"})
        return
    vcf_to_panel(
        vcf_path=args.vcf,
        out_prefix=args.out,
        region=args.region,
        samples=args.samples,
        sites_filter=args.sites,
        keep_nested=args.keep_nested,
        keep_monomorphic=args.keep_monomorphic,
    )


def _named_haplotype_inputs(values: list[str]) -> dict[str, Path]:
    named = {}
    for value in values:
        name, sep, raw_path = value.partition("=")
        if not sep:
            raw_path = value
            filename = Path(value)
            name = filename.with_suffix("").stem if filename.suffix.lower() == ".gz" else filename.stem
        if not raw_path or name in named:
            raise ValueError(f"Provide a path and a unique name for haplotype {name!r}")
        named[name] = Path(raw_path)
    return named


def cmd_build_panel(args: argparse.Namespace) -> None:
    started = datetime.now().isoformat(timespec="seconds")
    options = dict(
        region=args.region, min_mapq=args.min_mapq, min_aln_len=args.min_aln_len,
        include_sv=not args.no_sv, min_sv_len=args.min_sv_len, max_sv_len=args.max_sv_len,
    )
    if args.pafs:
        stats = build_panel_from_pafs(args.ref, _named_haplotype_inputs(args.pafs), args.out, **options)
    else:
        stats = build_panel_from_assemblies(
            args.ref, _named_haplotype_inputs(args.haps), args.out, **options,
            threads=args.threads, minimap2_bin=args.minimap2_bin, work_dir=args.work_dir,
        )
    if args.summary_json or args.summary_txt:
        payload = {
            "version": __version__, "command": "build-panel", "started_at": started,
            "finished_at": datetime.now().isoformat(timespec="seconds"), "output": args.out,
            "sites": stats["sites_written"], "sv_sites": stats["sv_sites_written"], "K": stats["haplotypes"],
            "timings_s": {"total": stats.get("total_seconds", stats["elapsed_seconds"])},
            **stats,
        }
        if args.summary_json:
            write_summary_json(args.summary_json, payload)
        if args.summary_txt:
            write_summary_txt(args.summary_txt, payload)


def cmd_discover(args: argparse.Namespace) -> None:
    filters = dict(
        region=args.region, min_depth_ratio=args.min_depth_ratio, max_depth_ratio=args.max_depth_ratio,
        min_alt_reads=args.min_alt_reads, min_maf=args.min_maf, min_alt_samples=args.min_alt_samples,
        summary_txt=args.summary_txt,
    )
    if args.vcf:
        if args.max_missing_frac is not None:
            filters["max_missing_frac"] = args.max_missing_frac
        discover_sites_from_vcf(args.vcf, args.out, **filters)
        return
    if not args.ref:
        raise ValueError("--ref is required with --bams or --samplesheet")
    if args.max_missing_frac is not None:
        raise ValueError("--max-missing-frac applies to --vcf")
    discover_sites_from_cohort(
        args.ref, args.samplesheet or args.bams, args.out, **filters,
        max_samples=args.max_samples, aligner=args.aligner, threads=args.threads,
        min_mapq=args.min_mapq, min_baseq=args.min_baseq, work_dir=args.work_dir,
    )


def cmd_index(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    decoy_list: list[str] = []
    for item in args.decoy:
        decoy_list.extend(x for x in item.split(",") if x)
    out = build_decoy_cache(
        ref_fa=args.ref,
        sites_tsv=args.sites,
        decoy_fastas=decoy_list,
        cache_path=args.out,
        known_tsv=args.known,
        panel_tsv=args.panel,
        kwin_bin=args.kwin_bin,
        k=args.k,
        flank=args.flank,
        max_mm=args.max_mm,
        min_hits=args.min_hits,
        minq=args.minq,
        threads=args.threads,
        lw=args.lw,
        group_hits=args.group_hits,
        force=args.force,
    )
    logger.info(
        "[index] wrote decoy cache: %s elapsed=%s %s",
        out,
        format_duration(time.perf_counter() - t0),
        format_rss(),
    )


def cmd_count(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    sites = load_sites(args.sites)
    samples, _ = _resolve_samples_and_sites(args)
    cache_dir = Path(args.cache_dir)
    decoy_cache = _maybe_build_decoy(args, Path(args.sites), cache_dir)
    res = prepare_sample_caches(
        samples=samples,
        sites=sites,
        cache_dir=cache_dir,
        ref_fa=args.ref,
        known_tsv=args.known,
        panel_tsv=args.panel,
        decoy_cache=decoy_cache,
        kwin_bin=args.kwin_bin,
        k=args.k,
        flank=args.flank,
        max_mm=args.max_mm,
        min_hits=args.min_hits,
        minq=args.minq,
        jobs=args.jobs,
        kwin_threads=args.kwin_threads,
        lw=args.lw,
        group_hits=args.group_hits,
        keep_obs=not args.no_obs,
        force=args.force_count,
        capture_base_quality=args.base_qualities,
    )
    variants, sv_paths = _sv_counts(args, samples, cache_dir, scan=True)
    elapsed = time.perf_counter() - t0
    rss_str = format_rss(show_peak=True)
    logger.info(
        "[count] cached %d sample(s) under %s | %s%s",
        len(res),
        cache_dir,
        format_duration(elapsed),
        f" | {rss_str}" if rss_str else "",
    )
    summary_json_path = getattr(args, "summary_json", None)
    summary_txt_path = getattr(args, "summary_txt", None)
    if summary_json_path or summary_txt_path:
        pk = peak_rss_mib()
        count_payload = {
            "version": __version__,
            "command": "count",
            "samples": len(res),
            "sites": len(sites),
            "sv_sites": len(variants),
            "cache_dir": str(cache_dir),
            "sv_cache_files": [str(p) for p in sv_paths],
            "timings_s": {"total": round(elapsed, 3)},
            "peak_rss_mib": None if pk is None else round(pk, 2),
        }
        if summary_json_path:
            write_summary_json(summary_json_path, count_payload)
        if summary_txt_path:
            write_summary_txt(summary_txt_path, count_payload)
            logger.info("[count] summary report -> %s", summary_txt_path)


def cmd_learn(args: argparse.Namespace) -> None:
    options = _inference_options(args)
    sites = load_sites(args.sites)
    samples = parse_samplesheet(args.samplesheet, allow_sample_only=True)
    cache_dir = Path(args.cache_dir)
    cache_map = prepare_sample_caches(
        samples=samples,
        sites=sites,
        cache_dir=cache_dir,
        ref_fa=args.ref,
        keep_obs=True,
        allow_cached_without_obs=True,
        prefer_cached_counts=True,
        capture_base_quality=args.base_qualities,
    )
    panel_mat = hap_names = None
    if args.panel:
        panel_mat, hap_names = load_panel_matrix(args.panel, sites)
    fit_cohort_panel(
        sites=sites,
        sample_names=[s.sample for s in samples],
        cache_map=cache_map,
        out_q_path=args.out,
        mode=args.mode,
        panel_mat=panel_mat,
        panel_hap_names=hap_names,
        ploidy=args.ploidy,
        k_new=args.k_new,
        k_founders=args.k_founders,
        iters=args.iters,
        lam=args.lam,
        theta=args.theta,
        read_err=args.read_err,
        seq_err=args.seq_err,
        unif=args.unif,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        batch_size=args.batch_size,
        nproc=args.threads,
        em_max_samples=args.em_max_samples,
        em_use_fragments=args.em_fragments,
        resume=args.resume,
        inference_options=options,
        summary_json=getattr(args, "summary_json", None),
        summary_txt=getattr(args, "summary_txt", None),
        **_model_args(args),
    )


def _checkpoint_panel_inputs(panel, q, sv_panel):
    return {key: value for key, value in (("panel", panel), ("q", q), ("sv_panel", sv_panel)) if value is not None}


def cmd_qc(args: argparse.Namespace) -> None:
    result = annotate_cohort_vcf_qc(
        args.vcf, args.out, ploidy=args.ploidy, summary_dir=args.summary_dir,
        thresholds=CohortQCThresholds(min_dr2=args.min_dr2), index=True,
    )
    logger.info("[qc] annotated %d/%d records -> %s", result.evaluated, result.records, result.vcf_path)


def cmd_call(args: argparse.Namespace) -> None:
    options = _inference_options(args)
    sites = load_sites(args.sites)
    samples, _ = _resolve_samples_and_sites(args, allow_sample_only=True)
    dynamic = _dynamic_options(args, samples)
    cache_dir = Path(args.cache_dir)
    cache_map = prepare_sample_caches(
        samples=samples,
        sites=sites,
        cache_dir=cache_dir,
        ref_fa=args.ref,
        keep_obs=not args.site_only,
        allow_cached_without_obs=True,
        capture_base_quality=args.base_qualities,
    )
    if args.site_only:
        cache_map = {name: (counts, None) for name, (counts, _) in cache_map.items()}
    if dynamic is not None:
        _call_dynamic(args, dynamic, sites, samples, cache_map, cache_dir, cache_dir, options,
                      keep_obs=not args.site_only)
        return
    panel_mat = panel_haps = None
    if args.panel:
        panel_mat, panel_haps = load_panel_matrix(args.panel, sites)
    q_mat = q_haps = None
    if args.q:
        q_mat, q_haps = load_panel_matrix(args.q, sites)
    if panel_mat is None and q_mat is None:
        raise SystemExit("Provide at least one of --panel or --q")

    contig_lengths = read_contig_lengths(args.ref) if args.ref else None
    variants, sv_paths = _sv_counts(args, samples, cache_dir, scan=False)
    carriers = _sv_carrier_matrix(args, variants, panel_haps, q_haps, freeze_panel=not args.no_freeze_panel)
    joint_call_cohort(
        sites=sites,
        sample_names=[s.sample for s in samples],
        cache_map=cache_map,
        out_vcf_path=args.out,
        ploidy=args.ploidy,
        panel_mat=panel_mat,
        q_mat=q_mat,
        freeze_panel=not args.no_freeze_panel,
        lam=args.lam,
        theta=args.theta,
        read_err=args.read_err,
        seq_err=args.seq_err,
        unif=args.unif,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        batch_size=args.batch_size,
        nproc=args.threads,
        contig_lengths=contig_lengths,
        work_dir=cache_dir,
        inference_options=options,
        sv_sites=variants,
        sv_counts_paths=sv_paths,
        sv_panel=carriers,
        sv_em=args.sv_em,
        sv_em_iters=args.sv_em_iters,
        resume=args.resume,
        checkpoint_input_paths=_checkpoint_panel_inputs(args.panel, args.q, args.sv_panel if variants else None),
        checkpoint_parameters={"capture_base_quality": True} if args.base_qualities else None,
        summary_json=getattr(args, "summary_json", None),
        summary_txt=getattr(args, "summary_txt", None),
        **_model_args(args),
        **_call_qc_args(args),
    )


def _sv_carrier_matrix(args, variants, panel_haps, q_haps, *, freeze_panel):
    if not variants:
        return None
    if freeze_panel and q_haps and panel_haps and q_haps[:len(panel_haps)] != panel_haps:
        raise ValueError("The learned panel must start with reference panel haplotypes in the same order")
    return load_sv_panel(args.sv_panel, variants, q_haps or panel_haps) if args.sv_panel else None


def cmd_run(args: argparse.Namespace) -> None:
    options = _inference_options(args)
    sites = load_sites(args.sites)
    samples, _ = _resolve_samples_and_sites(args)
    dynamic = _dynamic_options(args, samples)
    work_dir = Path(args.work_dir)
    cache_dir = work_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    decoy_cache = _maybe_build_decoy(args, Path(args.sites), cache_dir)
    cache_map = prepare_sample_caches(
        samples=samples,
        sites=sites,
        cache_dir=cache_dir,
        ref_fa=args.ref,
        known_tsv=args.known,
        panel_tsv=args.panel,
        decoy_cache=decoy_cache,
        kwin_bin=args.kwin_bin,
        k=args.k,
        flank=args.flank,
        max_mm=args.max_mm,
        min_hits=args.min_hits,
        minq=args.minq,
        jobs=args.jobs,
        kwin_threads=args.kwin_threads,
        lw=args.lw,
        group_hits=args.group_hits,
        keep_obs=not args.no_obs,
        force=args.force_count,
        capture_base_quality=args.base_qualities,
    )

    if args.no_obs:
        cache_map = {name: (counts, None) for name, (counts, _) in cache_map.items()}
    if dynamic is not None:
        _call_dynamic(args, dynamic, sites, samples, cache_map, cache_dir, work_dir, options, keep_obs=not args.no_obs)
        return
    panel_mat = hap_names = None
    if args.panel:
        panel_mat, hap_names = load_panel_matrix(args.panel, sites)

    q_mat = q_haps = None
    q_path = args.q
    if args.q:
        q_mat, q_haps = load_panel_matrix(args.q, sites)

    em_mode = args.em_mode
    if em_mode == "auto":
        if q_mat is not None:
            em_mode = "fixed"
        elif panel_mat is None:
            em_mode = "denovo"
        elif len(samples) >= 8:
            em_mode = "augment"
        else:
            em_mode = "fixed"

    freeze_panel = not args.no_freeze_panel
    upstream = {"em_mode": em_mode}
    if args.base_qualities:
        upstream["capture_base_quality"] = True
    if em_mode != "fixed":
        upstream.update(
            em_iters=args.em_iters, k_new=args.k_new, k_founders=args.k_founders,
            em_max_samples=args.em_max_samples, em_use_fragments=args.em_fragments, resume_em=args.resume_em,
        )
        q_path = work_dir / "panel_learned.q.tsv"
        q_mat, q_haps = fit_cohort_panel(
            sites=sites,
            sample_names=[s.sample for s in samples],
            cache_map=cache_map,
            out_q_path=q_path,
            mode=em_mode,
            panel_mat=panel_mat,
            panel_hap_names=hap_names,
            ploidy=args.ploidy,
            k_new=args.k_new,
            k_founders=args.k_founders,
            iters=args.em_iters,
            lam=args.lam,
            theta=args.theta,
            read_err=args.read_err,
            seq_err=args.seq_err,
            unif=args.unif,
            chunk_size=max(args.chunk_size, 50000),
            overlap=args.overlap,
            batch_size=args.batch_size,
            nproc=args.threads,
            em_max_samples=args.em_max_samples,
            em_use_fragments=args.em_fragments,
            resume=args.resume_em,
            inference_options=options,
            **_model_args(args),
        )
        if em_mode in ("relearn", "denovo"):
            freeze_panel = False
    elif panel_mat is None and q_mat is None:
        raise SystemExit("em-mode=fixed requires --panel or --q")

    contig_lengths = read_contig_lengths(args.ref) if args.ref else None
    variants, sv_paths = _sv_counts(args, samples, cache_dir, scan=True)
    carriers = _sv_carrier_matrix(args, variants, hap_names, q_haps, freeze_panel=freeze_panel)
    joint_call_cohort(
        sites=sites,
        sample_names=[s.sample for s in samples],
        cache_map=cache_map,
        out_vcf_path=args.out,
        ploidy=args.ploidy,
        panel_mat=panel_mat,
        q_mat=q_mat,
        freeze_panel=freeze_panel,
        lam=args.lam,
        theta=args.theta,
        read_err=args.read_err,
        seq_err=args.seq_err,
        unif=args.unif,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        batch_size=args.batch_size,
        nproc=args.threads,
        contig_lengths=contig_lengths,
        work_dir=work_dir,
        inference_options=options,
        sv_sites=variants,
        sv_counts_paths=sv_paths,
        sv_panel=carriers,
        sv_em=args.sv_em,
        sv_em_iters=args.sv_em_iters,
        resume=args.resume,
        checkpoint_input_paths=_checkpoint_panel_inputs(args.panel, q_path, args.sv_panel if variants else None),
        checkpoint_parameters=upstream,
        summary_json=getattr(args, "summary_json", None),
        summary_txt=getattr(args, "summary_txt", None),
        **_model_args(args),
        **_call_qc_args(args),
    )


def _add_logging_args(ap: argparse.ArgumentParser, *, is_root: bool = False) -> None:
    default_level = "INFO" if is_root else argparse.SUPPRESS
    default_bool = False if is_root else argparse.SUPPRESS
    default_file = None if is_root else argparse.SUPPRESS
    ap.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=default_level,
        help="Console/file logging level (default: INFO)",
    )
    ap.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=default_bool,
        help="Enable verbose DEBUG logging",
    )
    ap.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        default=default_bool,
        help="Only show warnings and errors on stdout",
    )
    ap.add_argument(
        "--log-file",
        default=default_file,
        help="Optional plain-text log file path, e.g. run_log.txt (appends timestamped UTF-8 logs)",
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="polydose",
        description="Haplotype-aware allele dosage calling for autopolyploids from low-depth sequencing.",
    )
    ap.add_argument("--version", action="version", version=f"polydose {__version__}")
    _add_logging_args(ap, is_root=True)
    sub = ap.add_subparsers(dest="cmd", required=True)

    # panel
    p_pan = sub.add_parser("panel", help="Convert a phased VCF to PolyDose panel.tsv and sites.tsv")
    p_pan.add_argument("vcf", help="Input phased VCF (.vcf or .vcf.gz)")
    p_pan.add_argument("out", help="Output prefix (<out>.panel.tsv, <out>.sites.tsv)")
    p_pan.add_argument("--region", help="Genomic region CHROM[:START-END]")
    p_pan.add_argument("--samples", help="Comma-separated subset of panel sample IDs")
    p_pan.add_argument("--sites", help="Restrict output to sites in TSV (chrom pos ref alt)")
    p_pan.add_argument("--keep-nested", action="store_true", help="Keep records with INFO/LV > 0")
    p_pan.add_argument("--keep-monomorphic", action="store_true", help="Keep sites with no ALT allele in panel")
    p_pan.add_argument("--phase-blocks", choices=["auto", "on", "off"], default="auto",
                       help="Block-phased input (whatshap polyphase / flopp): auto = on when FORMAT/PS is declared")
    p_pan.add_argument("--flopp", action="append", default=[], metavar="SAMPLE=HAP.txt",
                       help="Take SAMPLE's phase from flopp haplotype blocks (repeatable; implies block mode)")
    p_pan.add_argument("--flopp-max-gap", type=int, help="Split flopp blocks across het gaps longer than this (bp)")
    p_pan.add_argument("--min-block-sites", type=int, default=5, help="Mask phase blocks with fewer het sites (default: 5)")
    p_pan.add_argument("--min-block-bp", type=int, default=1000, help="Mask phase blocks shorter than this (default: 1000)")
    _add_logging_args(p_pan)
    p_pan.set_defaults(func=cmd_panel)

    p_build = sub.add_parser("build-panel", help="Build a SNP and SV panel from phased assemblies or PAFs")
    p_build.add_argument("--ref", required=True, help="Reference FASTA")
    build_inputs = p_build.add_mutually_exclusive_group(required=True)
    build_inputs.add_argument("--haps", nargs="+", help="Haplotype FASTAs, optionally NAME=PATH")
    build_inputs.add_argument("--pafs", nargs="+", help="Haplotype PAFs with cs tags, optionally NAME=PATH")
    p_build.add_argument("--out", required=True, help="Output prefix for SNP and SV tables")
    p_build.add_argument("--region", help="Genomic region CHROM[:START-END]")
    p_build.add_argument("--min-mapq", type=int, default=20)
    p_build.add_argument("--min-aln-len", type=int, default=10000)
    p_build.add_argument("--no-sv", action="store_true", help="Build the SNP panel only")
    p_build.add_argument("--min-sv-len", type=int, default=50)
    p_build.add_argument("--max-sv-len", type=int, default=100000)
    p_build.add_argument("--threads", type=int, default=4, help="Alignment threads for --haps")
    p_build.add_argument("--minimap2-bin", help="minimap2 executable for --haps")
    p_build.add_argument("--work-dir", help="Workspace for assembly alignments")
    p_build.add_argument("--summary-json", help="Write a structured run summary")
    p_build.add_argument("--summary-txt", help="Write a human-readable run summary")
    _add_logging_args(p_build)
    p_build.set_defaults(func=cmd_build_panel)

    p_disc = sub.add_parser("discover", help="Discover cohort SNPs without a phased panel")
    disc_inputs = p_disc.add_mutually_exclusive_group(required=True)
    disc_inputs.add_argument("--vcf", help="Filter an existing VCF or VCF.gz allele pileup")
    disc_inputs.add_argument("--bams", nargs="+", help="Coordinate-sorted sample BAM files")
    disc_inputs.add_argument("--samplesheet", help="Cohort FASTQ samplesheet")
    p_disc.add_argument("--ref", help="Reference FASTA, required for BAM and FASTQ inputs")
    p_disc.add_argument("--out", required=True, help="Output four-column SNP TSV")
    p_disc.add_argument("--region", help="Genomic region CHROM[:START-END]")
    p_disc.add_argument("--max-samples", type=int, default=50)
    p_disc.add_argument("--aligner", choices=["auto", "bwa-mem2", "minimap2"], default="auto")
    p_disc.add_argument("--threads", type=int, default=8)
    p_disc.add_argument("--min-mapq", type=int, default=20)
    p_disc.add_argument("--min-baseq", type=int, default=20)
    p_disc.add_argument("--min-depth-ratio", type=float, default=0.5)
    p_disc.add_argument("--max-depth-ratio", type=float, default=1.6)
    p_disc.add_argument("--min-alt-reads", type=int, default=4)
    p_disc.add_argument("--min-maf", type=float, default=0.02)
    p_disc.add_argument("--min-alt-samples", type=int, default=2)
    p_disc.add_argument("--max-missing-frac", type=float, help="Maximum missing fraction for --vcf (default: 0.5)")
    p_disc.add_argument("--work-dir", help="Workspace for alignments and pileups")
    p_disc.add_argument("--summary-txt", help="Write a human-readable filtering summary")
    _add_logging_args(p_disc)
    p_disc.set_defaults(func=cmd_discover)

    # index
    p_idx = sub.add_parser("index", help="Build and cache decoy k-mer filter for kwin")
    p_idx.add_argument("--ref", required=True, help="Reference FASTA")
    p_idx.add_argument("--sites", required=True, help="Target SNP TSV (chrom pos ref alt)")
    p_idx.add_argument("--decoy", nargs="+", required=True, help="Decoy FASTA file(s)")
    p_idx.add_argument("--out", required=True, help="Output decoy cache .bin path")
    p_idx.add_argument("--known", help="Known SNP TSV (KWIN_KNOWN)")
    p_idx.add_argument("--panel", help="Panel TSV (KWIN_PANEL)")
    p_idx.add_argument("--kwin-bin", help="Path to compiled kwin binary")
    p_idx.add_argument("--k", type=int, default=25)
    p_idx.add_argument("--flank", type=int, default=150)
    p_idx.add_argument("--max-mm", type=int, default=3)
    p_idx.add_argument("--min-hits", type=int, default=1)
    p_idx.add_argument("--group-hits", type=int, default=2)
    p_idx.add_argument("--minq", type=int, default=20)
    p_idx.add_argument("--lw", type=int, default=15)
    p_idx.add_argument("--threads", type=int, default=8)
    p_idx.add_argument("--force", action="store_true")
    _add_logging_args(p_idx)
    p_idx.set_defaults(func=cmd_index)

    # count
    p_cnt = sub.add_parser("count", help="Count alleles and fragment observations from FASTQ via kwin")
    p_cnt.add_argument("--ref", required=True, help="Reference FASTA")
    p_cnt.add_argument("--sites", required=True, help="Target SNP TSV (chrom pos ref alt)")
    p_cnt.add_argument("--panel", help="Panel TSV (KWIN_PANEL) for haplotype k-mers")
    p_cnt.add_argument("--samplesheet", help="Cohort manifest TSV/CSV (sample, fq1[, fq2])")
    p_cnt.add_argument("--fq", nargs="+", help="Single-sample FASTQ file(s) (.fq/.fq.gz)")
    p_cnt.add_argument("--sample", help="Sample name for --fq")
    p_cnt.add_argument("--cache-dir", required=True, help="Output cache directory for .counts.npz / .obs.npz")
    p_cnt.add_argument("--summary-json", help="Optional path to write machine-readable JSON run summary")
    p_cnt.add_argument("--summary-txt", help="Optional path to write a human-readable .txt run summary report")
    _add_kwin_args(p_cnt)
    p_cnt.add_argument("--base-qualities", action="store_true", help="Capture Phred scores in fragment caches")
    _add_sv_args(p_cnt, count_only=True)
    _add_logging_args(p_cnt)
    p_cnt.set_defaults(func=cmd_count)

    # learn
    p_lrn = sub.add_parser("learn", help="Learn or refine haplotype panel q via chunked cohort EM")
    p_lrn.add_argument("--sites", required=True, help="Target SNP TSV (chrom pos ref alt)")
    p_lrn.add_argument("--samplesheet", required=True, help="Cohort manifest (with counts or cached in --cache-dir)")
    p_lrn.add_argument("--cache-dir", required=True, help="Directory holding sample .counts.npz caches")
    p_lrn.add_argument("--out", required=True, help="Output learned panel matrix path (q.tsv)")
    p_lrn.add_argument("--ref", help="Optional reference FASTA")
    p_lrn.add_argument("--panel", help="Initial phased panel TSV (required for augment/relearn)")
    p_lrn.add_argument("--mode", choices=["augment", "relearn", "denovo"], default="augment")
    p_lrn.add_argument("--k-new", type=int, default=4, help="Extra founder haplotypes for augment/relearn (default: 4)")
    p_lrn.add_argument("--k-founders", type=int, default=16, help="Total founder haplotypes for denovo (default: 16)")
    p_lrn.add_argument("--iters", type=int, default=6, help="EM iterations (default: 6)")
    p_lrn.add_argument("--em-max-samples", type=int, default=0, help="Max deepest samples to use for EM (0 = all)")
    p_lrn.add_argument(
        "--em-fragments",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use fragment (.obs.npz) emission during EM (default: false for denovo, true for augment/relearn)",
    )
    p_lrn.add_argument("--resume", action="store_true", help="Resume from existing --out q.tsv")
    p_lrn.add_argument("--summary-json", help="Optional path to write machine-readable JSON run summary")
    p_lrn.add_argument("--summary-txt", help="Optional path to write a human-readable .txt run summary report")
    _add_hmm_args(p_lrn)
    _add_logging_args(p_lrn)
    p_lrn.set_defaults(func=cmd_learn)

    # call
    p_cal = sub.add_parser("call", help="Joint polyploid dosage calling to single- or multi-sample VCF")
    p_cal.add_argument("--sites", required=True, help="Target SNP TSV (chrom pos ref alt)")
    p_cal.add_argument("--samplesheet", help="Cohort manifest (counts/obs or sample IDs matching --cache-dir)")
    p_cal.add_argument("--counts", help="Single-sample counts file (.counts.npz or TSV)")
    p_cal.add_argument("--obs", help="Optional single-sample fragment observations (.obs.npz or TSV)")
    p_cal.add_argument("--sample", help="Sample name for --counts")
    p_cal.add_argument("--cache-dir", required=True, help="Directory holding sample .counts.npz / .obs.npz caches")
    p_cal.add_argument("--ref", help="Reference FASTA (for VCF contig headers)")
    p_cal.add_argument("--panel", help="Phased reference panel TSV")
    p_cal.add_argument("--q", help="Learned panel probability matrix (q.tsv)")
    p_cal.add_argument("--no-freeze-panel", action="store_true", help="Use q directly without pinning known 0/1 panel alleles")
    p_cal.add_argument("--site-only", action="store_true", help="Use count emissions even if .obs.npz exists")
    p_cal.add_argument("--resume", action="store_true", help="Reuse verified call chunks in --cache-dir/call_ckpt")
    p_cal.add_argument("--out", required=True, help="Output VCF path (.vcf or .vcf.gz)")
    p_cal.add_argument("--summary-json", help="Optional path to write machine-readable JSON run summary")
    p_cal.add_argument("--summary-txt", help="Optional path to write a human-readable .txt run summary report")
    _add_hmm_args(p_cal, can_estimate_copy_mismatch=True)
    _add_call_qc_args(p_cal)
    _add_dynamic_panel_args(p_cal, "--iterative-panel")
    _add_sv_args(p_cal)
    _add_logging_args(p_cal)
    p_cal.set_defaults(func=cmd_call)

    p_qc = sub.add_parser("qc", help="Annotate a cohort VCF with PolyDose QC")
    p_qc.add_argument("--vcf", type=Path, required=True, help="Input cohort VCF (.vcf or .vcf.gz)")
    p_qc.add_argument("--out", type=Path, required=True, help="Annotated VCF path")
    p_qc.add_argument("--ploidy", type=int, help="Ploidy if the VCF lacks a ploidy declaration")
    p_qc.add_argument("--summary-dir", type=Path, help="Directory for qc_summary.tsv and qc_summary.txt")
    p_qc.add_argument("--min-dr2", type=float, default=0.50, help="Flag DR2 below this value (default: 0.50)")
    _add_logging_args(p_qc)
    p_qc.set_defaults(func=cmd_qc)

    # run (end-to-end)
    p_run = sub.add_parser("run", help="End-to-end FASTQ -> kwin -> optional cohort EM -> joint VCF")
    p_run.add_argument("--ref", required=True, help="Reference FASTA")
    p_run.add_argument("--sites", required=True, help="Target SNP TSV (chrom pos ref alt)")
    p_run.add_argument("--samplesheet", help="Cohort manifest TSV/CSV (sample, fq1[, fq2])")
    p_run.add_argument("--fq", nargs="+", help="Single-sample FASTQ file(s) (.fq/.fq.gz)")
    p_run.add_argument("--counts", help="Single-sample counts file instead of --fq")
    p_run.add_argument("--obs", help="Optional single-sample fragment observations")
    p_run.add_argument("--sample", help="Sample name for single-sample mode")
    p_run.add_argument("--panel", help="Phased reference panel TSV (optional when --em-mode denovo)")
    p_run.add_argument("--q", help="Pre-learned panel q.tsv (skips EM when --em-mode auto/fixed)")
    p_run.add_argument("--work-dir", required=True, help="Working directory for caches and checkpoints")
    p_run.add_argument("--out", required=True, help="Output VCF path (.vcf or .vcf.gz)")
    p_run.add_argument(
        "--em-mode",
        choices=["auto", "fixed", "augment", "relearn", "denovo"],
        default="auto",
        help="Panel EM strategy (default: auto)",
    )
    p_run.add_argument("--em-iters", type=int, default=6, help="EM iterations when learning/refining panel (default: 6)")
    p_run.add_argument("--k-new", type=int, default=4, help="Extra haplotypes for augment/relearn (default: 4)")
    p_run.add_argument("--k-founders", type=int, default=16, help="Founders for denovo EM (default: 16)")
    p_run.add_argument("--em-max-samples", type=int, default=0, help="Max deepest samples for EM (0 = all)")
    p_run.add_argument(
        "--em-fragments",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use fragment (.obs.npz) emission during EM (default: false for denovo, true for augment/relearn)",
    )
    p_run.add_argument("--resume-em", action="store_true", help="Resume EM from <work-dir>/panel_learned.q.tsv")
    p_run.add_argument("--resume", action="store_true", help="Reuse verified call chunks in --work-dir/call_ckpt")
    p_run.add_argument("--no-freeze-panel", action="store_true", help="Do not pin original 0/1 panel entries when calling")
    p_run.add_argument("--summary-json", help="Optional path to write machine-readable JSON run summary")
    p_run.add_argument("--summary-txt", help="Optional path to write a human-readable .txt run summary report")
    _add_kwin_args(p_run)
    _add_hmm_args(p_run, can_estimate_copy_mismatch=True)
    _add_call_qc_args(p_run)
    _add_dynamic_panel_args(p_run, "--dynamic-panel")
    _add_sv_args(p_run)
    _add_logging_args(p_run)
    p_run.set_defaults(func=cmd_run)

    return ap


def _rust_status_label() -> str:
    if not rust_available():
        return "unavailable"
    abi = rust_abi_version()
    lib = rust_library_path()
    abi_str = f"abi={abi}" if abi is not None else "abi=?"
    return f"available({abi_str},path={lib})" if lib is not None else f"available({abi_str})"


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(
        level=args.log_level,
        log_file=args.log_file,
        quiet=args.quiet,
        verbose=args.verbose,
    )
    logger.info(
        "[polydose] PolyDose %s | cmd=%s | Python %s | NumPy %s | Rust HMM: %s",
        __version__,
        args.cmd,
        platform.python_version(),
        np.__version__,
        _rust_status_label(),
    )
    try:
        args.func(args)
    except SystemExit:
        raise
    except Exception:
        logger.exception("[polydose] command %s failed", args.cmd)
        raise
    finally:
        flush_logs()


if __name__ == "__main__":
    main()

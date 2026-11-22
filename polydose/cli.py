"""Command-line interface for PolyDose."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .cohort import SampleSpec, fit_cohort_panel, joint_call_cohort, parse_samplesheet, prepare_sample_caches
from .hmm import DEFAULT_LAM, DEFAULT_READ_ERR, DEFAULT_SEQ_ERR, DEFAULT_THETA, DEFAULT_UNIF
from .kwin_runner import build_decoy_cache, read_contig_lengths
from .panel import load_panel_matrix, load_sites, vcf_to_panel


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


def _add_hmm_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--ploidy", type=int, default=4, help="Ploidy level P (default: 4)")
    ap.add_argument("--lam", type=float, default=DEFAULT_LAM, help=f"Recombination switch rate / bp (default: {DEFAULT_LAM})")
    ap.add_argument("--theta", type=float, default=DEFAULT_THETA, help=f"Panel copy mismatch rate (default: {DEFAULT_THETA})")
    ap.add_argument("--read-err", type=float, default=DEFAULT_READ_ERR, help=f"Fragment read mismatch rate (default: {DEFAULT_READ_ERR})")
    ap.add_argument("--seq-err", type=float, default=DEFAULT_SEQ_ERR, help=f"Site sequencing error rate (default: {DEFAULT_SEQ_ERR})")
    ap.add_argument("--unif", type=float, default=DEFAULT_UNIF, help=f"Uniform jump share (default: {DEFAULT_UNIF})")
    ap.add_argument("--chunk-size", type=int, default=25000, help="SNPs per core HMM chunk (default: 25000)")
    ap.add_argument("--overlap", type=int, default=200, help="Flanking overlap SNPs per chunk edge (default: 200)")
    ap.add_argument("--batch-size", type=int, default=4, help="Samples per worker batch (default: 4)")
    ap.add_argument("--threads", type=int, default=4, help="Worker processes for EM and HMM calling (default: 4)")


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


def cmd_panel(args: argparse.Namespace) -> None:
    vcf_to_panel(
        vcf_path=args.vcf,
        out_prefix=args.out,
        region=args.region,
        samples=args.samples,
        sites_filter=args.sites,
        keep_nested=args.keep_nested,
        keep_monomorphic=args.keep_monomorphic,
    )


def cmd_index(args: argparse.Namespace) -> None:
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
    print(f"[index] wrote decoy cache: {out}")


def cmd_count(args: argparse.Namespace) -> None:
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
    )
    print(f"[count] cached {len(res)} sample(s) under {cache_dir}")


def cmd_learn(args: argparse.Namespace) -> None:
    sites = load_sites(args.sites)
    samples = parse_samplesheet(args.samplesheet, allow_sample_only=True)
    cache_dir = Path(args.cache_dir)
    cache_map = prepare_sample_caches(
        samples=samples,
        sites=sites,
        cache_dir=cache_dir,
        ref_fa=args.ref,
        keep_obs=False,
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
        seq_err=args.seq_err,
        unif=args.unif,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        batch_size=args.batch_size,
        nproc=args.threads,
        em_max_samples=args.em_max_samples,
        resume=args.resume,
    )


def cmd_call(args: argparse.Namespace) -> None:
    sites = load_sites(args.sites)
    samples, _ = _resolve_samples_and_sites(args, allow_sample_only=True)
    cache_dir = Path(args.cache_dir)
    cache_map = prepare_sample_caches(
        samples=samples,
        sites=sites,
        cache_dir=cache_dir,
        ref_fa=args.ref,
        keep_obs=not args.site_only,
        allow_cached_without_obs=True,
    )
    panel_mat = None
    if args.panel:
        panel_mat, _ = load_panel_matrix(args.panel, sites)
    q_mat = None
    if args.q:
        q_mat, _ = load_panel_matrix(args.q, sites)
    if panel_mat is None and q_mat is None:
        raise SystemExit("Provide at least one of --panel or --q")

    contig_lengths = read_contig_lengths(args.ref) if args.ref else None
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
    )


def cmd_run(args: argparse.Namespace) -> None:
    sites = load_sites(args.sites)
    samples, _ = _resolve_samples_and_sites(args)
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
    )

    panel_mat = hap_names = None
    if args.panel:
        panel_mat, hap_names = load_panel_matrix(args.panel, sites)

    q_mat = None
    if args.q:
        q_mat, _ = load_panel_matrix(args.q, sites)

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
    if em_mode != "fixed":
        out_q = work_dir / "panel_learned.q.tsv"
        q_mat, _ = fit_cohort_panel(
            sites=sites,
            sample_names=[s.sample for s in samples],
            cache_map=cache_map,
            out_q_path=out_q,
            mode=em_mode,
            panel_mat=panel_mat,
            panel_hap_names=hap_names,
            ploidy=args.ploidy,
            k_new=args.k_new,
            k_founders=args.k_founders,
            iters=args.em_iters,
            lam=args.lam,
            theta=args.theta,
            seq_err=args.seq_err,
            unif=args.unif,
            chunk_size=max(args.chunk_size, 50000),
            overlap=args.overlap,
            batch_size=args.batch_size,
            nproc=args.threads,
            em_max_samples=args.em_max_samples,
            resume=args.resume_em,
        )
        if em_mode in ("relearn", "denovo"):
            freeze_panel = False
    elif panel_mat is None and q_mat is None:
        raise SystemExit("em-mode=fixed requires --panel or --q")

    contig_lengths = read_contig_lengths(args.ref) if args.ref else None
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
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="polydose",
        description="Haplotype-aware allele dosage calling for autopolyploids from low-depth sequencing.",
    )
    ap.add_argument("--version", action="version", version=f"polydose {__version__}")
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
    p_pan.set_defaults(func=cmd_panel)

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
    _add_kwin_args(p_cnt)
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
    p_lrn.add_argument("--resume", action="store_true", help="Resume from existing --out q.tsv")
    _add_hmm_args(p_lrn)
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
    p_cal.add_argument("--site-only", action="store_true", help="Use site-level binomial emission even if .obs.npz exists")
    p_cal.add_argument("--out", required=True, help="Output VCF path (.vcf or .vcf.gz)")
    _add_hmm_args(p_cal)
    p_cal.set_defaults(func=cmd_call)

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
    p_run.add_argument("--resume-em", action="store_true", help="Resume EM from <work-dir>/panel_learned.q.tsv")
    p_run.add_argument("--no-freeze-panel", action="store_true", help="Do not pin original 0/1 panel entries when calling")
    _add_kwin_args(p_run)
    _add_hmm_args(p_run)
    p_run.set_defaults(func=cmd_run)

    return ap


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

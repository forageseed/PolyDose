"""Find read-supported, biallelic SNPs for panel-free cohort EM."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence
import gzip
import math
from pathlib import Path
import re
import shlex
import shutil
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory, TemporaryFile
import time

from .log import format_duration, format_rss, get_logger

logger = get_logger("polydose.discover")
_BASES = {"A", "C", "G", "T"}
_PLACEHOLDERS = {".", "<*>", "<NON_REF>"}
_REJECTION_LABELS = {
    "not_biallelic_snp": "Not a biallelic SNP",
    "no_depth": "No coverage",
    "low_depth": "Below depth mask",
    "high_depth": "Above depth mask",
    "missing_samples": "Too many uncovered samples",
    "no_allele_counts": "No REF/ALT read counts",
    "low_alt_reads": "Too few ALT reads",
    "low_maf": "Below pooled MAF threshold",
    "low_alt_samples": "Too few samples with ALT reads",
    "split_multiallelic": "Conflicting alleles at one position",
    "duplicate": "Duplicate record",
}


def _region_bounds(region: str | None) -> tuple[str, int, int | None] | None:
    if region is None:
        return None
    match = re.fullmatch(r"([^:,\s]+)(?::([0-9]+(?:,[0-9]{3})*)(?:-([0-9]+(?:,[0-9]{3})*))?)?", region)
    if match:
        chrom, start_text, end_text = match.groups()
        if start_text is None:
            return chrom, 1, None
        start = int(start_text.replace(",", ""))
        end = int(end_text.replace(",", "")) if end_text else start
        if 1 <= start <= end:
            return chrom, start, end
    raise ValueError(f"Invalid region {region!r}. Use CHROM or CHROM:START-END with 1-based coordinates.")


def _records(
    path: Path, region: tuple[str, int, int | None] | None, contig_order: dict[str, int],
) -> Iterator[tuple[list[str], int]]:
    open_vcf = gzip.open if path.suffix.lower() in {".gz", ".bgz", ".bgzf"} else open
    columns = None
    with open_vcf(path, "rt", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.startswith("##contig=<ID="):
                chrom = line[len("##contig=<ID="):].split(",", 1)[0].split(">", 1)[0]
                contig_order.setdefault(chrom, len(contig_order))
            if line.startswith("#CHROM\t"):
                columns = len(line.rstrip("\r\n").split("\t"))
            if line.startswith("#") or not line.strip():
                continue
            fields = line.rstrip("\r\n").split("\t")
            if columns is None or columns < 8 or len(fields) != columns:
                raise ValueError(f"{path}:{line_number}: VCF record does not match the #CHROM header")
            try:
                pos = int(fields[1])
            except ValueError:
                raise ValueError(f"{path}:{line_number}: invalid VCF position") from None
            if pos < 1:
                raise ValueError(f"{path}:{line_number}: VCF positions must be 1-based")
            chrom = fields[0]
            contig_order.setdefault(chrom, len(contig_order))
            if region is not None:
                name, start, end = region
                if chrom != name or pos < start or (end is not None and pos > end):
                    continue
            yield fields, pos
    if columns is None:
        raise ValueError(f"{path}: missing VCF #CHROM header")


def _count(value: str | None) -> int | None:
    return int(value) if value is not None and value.isascii() and value.isdecimal() else None


def _count_array(value: str) -> list[int | None]:
    return [_count(token) for token in value.split(",")]


def _allele_counts(tags: dict[str, str], alt_index: int) -> tuple[int, int] | None:
    ad = _count_array(tags.get("AD", ""))
    if alt_index < len(ad):
        ref, alt = ad[0], ad[alt_index]
        if ref is not None and alt is not None:
            return ref, alt
    dp4 = _count_array(tags.get("DP4", ""))
    if alt_index == 1 and len(dp4) == 4 and None not in dp4:
        ref_fwd, ref_rev, alt_fwd, alt_rev = dp4
        return ref_fwd + ref_rev, alt_fwd + alt_rev
    return None


def _sample_tags(fields: list[str]) -> Iterator[dict[str, str]]:
    if len(fields) > 9:
        keys = fields[8].split(":")
        for cell in fields[9:]:
            yield dict(zip(keys, cell.split(":")))


def _coverage(tags: dict[str, str]) -> int | None:
    dp = _count(tags.get("DP"))
    if dp is not None:
        return dp
    for key in ("AD", "DP4"):
        counts = [count for count in _count_array(tags.get(key, "")) if count is not None]
        if counts:
            return sum(counts)
    return None


def _pooled_depth(info: dict[str, str], fields: list[str]) -> int:
    depth = _count(info.get("DP"))
    if depth is not None:
        return depth
    per_sample = [depth for tags in _sample_tags(fields) if (depth := _coverage(tags)) is not None]
    return sum(per_sample) if per_sample else (_coverage(info) or 0)


def _info(fields: list[str]) -> dict[str, str]:
    return dict(tag.split("=", 1) for tag in fields[7].split(";") if "=" in tag)


def _depth_median(histogram: Counter[int]) -> float:
    n = histogram.total()
    if n == 0:
        return 0.0
    lower = None
    cumulative = 0
    for depth, count in sorted(histogram.items()):
        cumulative += count
        if lower is None and cumulative > (n - 1) // 2:
            lower = depth
        if cumulative > n // 2:
            return (lower + depth) / 2
    raise AssertionError("Nonempty depth histogram has no median")


def _write_atomic(path: Path, lines: Iterator[str] | Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.writelines(lines)
            stream.close()
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def _write_summary(path: str | Path, summary: dict[str, object]) -> None:
    lines = [
        "PolyDose SNP discovery",
        f"Status                       {summary['status']}",
        f"Region                       {summary['region'] or 'all contigs'}",
        f"Raw VCF records              {summary['raw_sites']:,}",
        f"Covered VCF records          {summary['covered_sites']:,}",
        f"Median pooled depth          {summary['median_depth']:g}",
        f"Pooled depth mask            {summary['min_depth']:g} to {summary['max_depth']:g}",
        f"Retained SNPs                {summary['kept_sites']:,}",
        f"SNP output path              {summary['output']}",
        f"Elapsed                      {format_duration(summary['elapsed_seconds'])}",
        "",
        "Records discarded",
    ]
    for key, label in _REJECTION_LABELS.items():
        lines.append(f"  {label:<38} {summary['rejected'][key]:,}")
    _write_atomic(Path(path), [line + "\n" for line in lines])


def _validate_filters(min_ratio, max_ratio, min_alt_reads, min_maf, min_alt_samples, max_missing_frac):
    if not 0 <= min_ratio <= max_ratio or not math.isfinite(max_ratio) or max_ratio <= 0:
        raise ValueError("Depth ratios must satisfy 0 <= min_depth_ratio <= max_depth_ratio, with finite positive maximum")
    if min_alt_reads < 0 or min_alt_samples < 0:
        raise ValueError("ALT read and sample minima must be nonnegative")
    if not 0 <= min_maf <= 0.5 or not 0 <= max_missing_frac <= 1:
        raise ValueError("min_maf must be in [0, 0.5] and max_missing_frac in [0, 1]")


def discover_sites_from_vcf(
    vcf_path: str | Path,
    out_sites_tsv: str | Path,
    *,
    region: str | None = None,
    min_depth_ratio: float = 0.5,
    max_depth_ratio: float = 1.6,
    min_alt_reads: int = 4,
    min_maf: float = 0.02,
    min_alt_samples: int = 2,
    max_missing_frac: float = 0.5,
    summary_txt: str | Path | None = None,
) -> dict[str, object]:
    """Filter plain or gzipped VCF counts without calling external programs.

    INFO/DP estimates total coverage when present. Sample depths or pooled counts
    supply coverage otherwise. The median uses all covered records in the region,
    including invariant sites when present in the VCF. REF and ALT observations
    determine MAF and sample support independently of genotype calls. For pooled
    records, per-sample support is unavailable and that filter is skipped. A run
    with no qualifying SNPs raises ValueError and preserves any existing TSV.
    """
    started = time.perf_counter()
    window = _region_bounds(region)
    _validate_filters(min_depth_ratio, max_depth_ratio, min_alt_reads, min_maf, min_alt_samples, max_missing_frac)
    vcf, out = Path(vcf_path), Path(out_sites_tsv)
    _check_output_paths(out, summary_txt, [vcf])
    contigs: dict[str, int] = {}
    histogram: Counter[int] = Counter()
    raw = 0
    for fields, _ in _records(vcf, window, contigs):
        raw += 1
        depth = _pooled_depth(_info(fields), fields)
        if depth > 0:
            histogram[depth] += 1
    median = _depth_median(histogram)
    min_depth, max_depth = median * min_depth_ratio, median * max_depth_ratio
    logger.info("[discover] VCF records=%s | median pooled depth=%g | mask=%g–%g", f"{raw:,}", median, min_depth, max_depth)

    rejected = dict.fromkeys(_REJECTION_LABELS, 0)
    passing: dict[tuple[str, int], tuple[str, str]] = {}
    ambiguous: set[tuple[str, int]] = set()
    for fields, pos in _records(vcf, window, contigs):
        ref = fields[3].upper()
        alternatives = [(i, base) for i, base in enumerate(fields[4].upper().split(","), 1) if base not in _PLACEHOLDERS]
        if ref not in _BASES or len(alternatives) != 1 or alternatives[0][1] not in _BASES:
            rejected["not_biallelic_snp"] += 1
            continue
        alt_index, alt = alternatives[0]
        if ref == alt:
            rejected["not_biallelic_snp"] += 1
            continue
        evidence = _info(fields)
        depth = _pooled_depth(evidence, fields)
        if not depth:
            rejected["no_depth"] += 1
            continue
        if depth < min_depth:
            rejected["low_depth"] += 1
            continue
        if depth > max_depth:
            rejected["high_depth"] += 1
            continue

        samples = list(_sample_tags(fields))
        observed = [tags for tags in samples if (_coverage(tags) or 0) > 0]
        if len(samples) > 1 and (len(samples) - len(observed)) / len(samples) > max_missing_frac:
            rejected["missing_samples"] += 1
            continue
        counts = [pair for tags in observed if (pair := _allele_counts(tags, alt_index)) is not None]
        pooled = tuple(map(sum, zip(*counts))) if counts else _allele_counts(evidence, alt_index)
        if not pooled or not sum(pooled):
            rejected["no_allele_counts"] += 1
            continue
        ref_reads, alt_reads = pooled
        if alt_reads < min_alt_reads:
            rejected["low_alt_reads"] += 1
            continue
        if min(ref_reads, alt_reads) / (ref_reads + alt_reads) < min_maf:
            rejected["low_maf"] += 1
            continue
        if len(samples) > 1 and sum(alt_count > 0 for _, alt_count in counts) < min_alt_samples:
            rejected["low_alt_samples"] += 1
            continue

        locus = fields[0], pos
        previous = passing.get(locus)
        if locus in ambiguous:
            rejected["split_multiallelic"] += 1
        elif previous is None:
            passing[locus] = ref, alt
        elif previous == (ref, alt):
            rejected["duplicate"] += 1
        else:
            del passing[locus]
            ambiguous.add(locus)
            rejected["split_multiallelic"] += 2

    elapsed = time.perf_counter() - started
    summary: dict[str, object] = {
        "status": "complete" if passing else "no_candidate_snps",
        "region": region,
        "raw_sites": raw,
        "covered_sites": histogram.total(),
        "median_depth": median,
        "min_depth": min_depth,
        "max_depth": max_depth,
        "depth_histogram": dict(sorted(histogram.items())),
        "kept_sites": len(passing),
        "rejected": rejected,
        "output": str(out),
        "elapsed_seconds": elapsed,
    }
    if not passing:
        if summary_txt is not None:
            _write_summary(summary_txt, summary)
        raise ValueError(f"No candidate SNPs passed the filters for {vcf}")

    loci = sorted(passing, key=lambda locus: (contigs[locus[0]], locus[1]))
    _write_atomic(out, ("\t".join((chrom, str(pos), *passing[chrom, pos])) + "\n" for chrom, pos in loci))
    summary["elapsed_seconds"] = elapsed = time.perf_counter() - started
    if summary_txt is not None:
        _write_summary(summary_txt, summary)
    rss = format_rss(show_peak=True)
    logger.info("[discover] Retained %s SNPs | %s%s", f"{len(passing):,}", format_duration(elapsed), f" | {rss}" if rss else "")
    return summary


def _check_output_paths(out: Path, summary_txt: str | Path | None, inputs: Sequence[Path]) -> None:
    protected = {path.resolve() for path in inputs}
    if out.resolve() in protected:
        raise ValueError("Discovery output cannot overwrite an input file")
    if summary_txt is not None and Path(summary_txt).resolve() in protected | {out.resolve()}:
        raise ValueError("Discovery summary must be separate from the inputs and SNP output")


def _tool(name: str) -> str:
    executable = shutil.which(name)
    if executable is None:
        raise FileNotFoundError(f"PolyDose discovery requires '{name}' on PATH")
    return executable


def _run(args: list[str]) -> None:
    logger.info("[discover] %s", shlex.join(args))
    result = subprocess.run(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=False)
    if result.returncode:
        detail = result.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"{args[0]} exited with status {result.returncode}.\n{detail}")


def _stage_file(source: Path, destination: Path) -> Path:
    try:
        destination.symlink_to(source.resolve())
    except OSError:
        shutil.copyfile(source, destination)
    return destination


def _indexed_reference(ref: Path, scratch: Path, samtools: str) -> Path:
    if Path(f"{ref}.fai").is_file() and (
        ref.suffix.lower() not in {".gz", ".bgz", ".bgzf"} or Path(f"{ref}.gzi").is_file()
    ):
        return ref
    if ref.suffix.lower() in {".gz", ".bgz", ".bgzf"}:
        staged = scratch / "reference.fa"
        with gzip.open(ref, "rb") as src, staged.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    else:
        staged = _stage_file(ref, scratch / "reference.fa")
    _run([samtools, "faidx", str(staged)])
    return staged


def _indexed_bam(bam: Path, scratch: Path, ordinal: int, samtools: str) -> Path:
    if any(index.is_file() for extension in (".bai", ".csi") for index in (Path(f"{bam}{extension}"), bam.with_suffix(extension))):
        return bam
    staged = _stage_file(bam, scratch / f"input-{ordinal:04}.bam")
    _run([samtools, "index", str(staged)])
    return staged


def _align_to_bam(command: list[str], bam: Path, samtools: str) -> None:
    logger.info("[discover] %s", shlex.join(command))
    sort_command = [samtools, "sort", "-o", str(bam), "-T", str(bam.with_suffix(".sort")), "-"]
    with TemporaryFile(dir=bam.parent) as stderr:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=stderr) as align:
            assert align.stdout is not None
            try:
                sort = subprocess.run(sort_command, stdin=align.stdout, stderr=subprocess.PIPE, check=False)
            finally:
                align.stdout.close()
            code = align.wait()
        if code or sort.returncode:
            stderr.seek(0)
            diagnostics = (stderr.read() + sort.stderr).decode("utf-8", "replace").strip()
            raise RuntimeError(f"Read alignment failed (aligner={code}, samtools sort={sort.returncode}).\n{diagnostics}")


def discover_sites_from_cohort(
    ref_fa: str | Path,
    samplesheet_or_bams: str | Path | Sequence[str | Path],
    out_sites_tsv: str | Path,
    *,
    max_samples: int = 50,
    aligner: str = "auto",
    region: str | None = None,
    threads: int = 8,
    min_mapq: int = 20,
    min_baseq: int = 20,
    min_depth_ratio: float = 0.5,
    max_depth_ratio: float = 1.6,
    min_alt_reads: int = 4,
    min_maf: float = 0.02,
    min_alt_samples: int = 2,
    work_dir: str | Path | None = None,
    summary_txt: str | Path | None = None,
) -> dict[str, object]:
    """Align a FASTQ manifest or pile up existing coordinate-sorted BAMs.

    The first max_samples entries are used. Each BAM represents one sample.
    The pileup contains invariant rows for the depth mask and allele counts for
    filtering. It does not apply a diploid genotype caller to polyploid data.
    """
    started = time.perf_counter()
    window = _region_bounds(region)
    _validate_filters(min_depth_ratio, max_depth_ratio, min_alt_reads, min_maf, min_alt_samples, 0.5)
    if max_samples < 1 or threads < 1 or min_mapq < 0 or min_baseq < 0:
        raise ValueError("max_samples/threads must be positive and read quality thresholds must be nonnegative")
    if aligner not in {"auto", "bwa-mem2", "minimap2"}:
        raise ValueError("aligner must be auto, bwa-mem2, or minimap2")
    ref = Path(ref_fa)
    out = Path(out_sites_tsv)
    samples = []
    inputs = [ref]
    if isinstance(samplesheet_or_bams, (str, Path)) and Path(samplesheet_or_bams).suffix.lower() != ".bam":
        from .cohort import parse_samplesheet

        sheet = Path(samplesheet_or_bams)
        samples = parse_samplesheet(sheet, allow_sample_only=True)[:max_samples]
        if not samples:
            raise ValueError(f"Empty FASTQ samplesheet: {sheet}")
        bams = []
        inputs.append(sheet)
        for sample in samples:
            if not 1 <= len(sample.fastqs) <= 2:
                raise ValueError(f"Sample {sample.sample!r} needs one single-end or two paired-end FASTQ paths")
            inputs.extend(sample.fastqs)
    else:
        listed = [samplesheet_or_bams] if isinstance(samplesheet_or_bams, (str, Path)) else samplesheet_or_bams
        bams = [Path(bam) for bam in listed[:max_samples]]
        if not bams or len({bam.resolve() for bam in bams}) != len(bams):
            raise ValueError("Provide at least one BAM and list each input BAM only once")
        inputs.extend(bams)
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(f"Discovery input not found: {path}")
    _check_output_paths(out, summary_txt, inputs)

    bcftools, samtools = _tool("bcftools"), _tool("samtools")
    if samples:
        chosen = ("bwa-mem2" if shutil.which("bwa-mem2") else "minimap2") if aligner == "auto" else aligner
        executable = _tool(chosen)
    workspace = Path(work_dir) if work_dir is not None else out.parent
    workspace.mkdir(parents=True, exist_ok=True)
    logger.info("[discover] Input samples=%d | work directory=%s", len(samples) or len(bams), workspace)

    with TemporaryDirectory(prefix="discover-", dir=workspace) as temporary:
        scratch = Path(temporary)
        pileup_ref = _indexed_reference(ref, scratch, samtools)
        if samples:
            if chosen == "bwa-mem2":
                align_ref = scratch / "ref-index"
                _run([executable, "index", "-p", str(align_ref), str(pileup_ref)])
                align_command = [executable, "mem"]
            else:
                align_ref = scratch / "ref.mmi"
                _run([executable, "-x", "sr", "-t", str(threads), "-d", str(align_ref), str(pileup_ref)])
                align_command = [executable, "-ax", "sr"]
            for index, sample in enumerate(samples):
                bam = scratch / f"sample-{index:04}.bam"
                command = align_command + ["-t", str(max(1, threads - 1)), str(align_ref), *map(str, sample.fastqs)]
                logger.info("[discover] Aligning sample %s", sample.sample)
                _align_to_bam(command, bam, samtools)
                bams.append(bam)

        pileup = scratch / "pileup.vcf.gz"
        command = [
            bcftools, "mpileup", "-f", str(pileup_ref), "-q", str(min_mapq), "-Q", str(min_baseq),
            "-I", "--ignore-RG", "-a", "FORMAT/AD,FORMAT/DP", "-Oz", "-o", str(pileup),
            "--threads", str(threads - 1),
        ]
        if window is not None:
            chrom, lo, hi = window
            command.extend(["-r", chrom if hi is None else f"{chrom}:{lo}-{hi}"])
            bams = [_indexed_bam(bam, scratch, index, samtools) for index, bam in enumerate(bams)]
        _run(command + list(map(str, bams)))
        summary = discover_sites_from_vcf(
            pileup, out, region=region, min_depth_ratio=min_depth_ratio, max_depth_ratio=max_depth_ratio,
            min_alt_reads=min_alt_reads, min_maf=min_maf, min_alt_samples=min_alt_samples,
            summary_txt=summary_txt,
        )
    summary["input_samples"] = len(bams)
    summary["elapsed_seconds"] = time.perf_counter() - started
    if summary_txt is not None:
        _write_summary(summary_txt, summary)
    return summary

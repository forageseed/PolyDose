"""Cohort-wide QC and depth protection for biallelic polyploid calls."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import gzip
import io
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class CohortQCThresholds:
    """Thresholds on the observed cohort, before any counts are downweighted."""

    trim_fraction: float = 0.10
    min_norm_depth: float = 0.50
    max_norm_depth: float = 1.80
    max_depth_excess_frac: float = 0.25
    severe_norm_depth: float = 2.50
    max_missing: float = 0.50
    max_excess_het_z: float = 3.0
    min_dr2: float = 0.50
    min_het_confidence: float = 0.90

    def __post_init__(self) -> None:
        if not 0 <= self.trim_fraction < 0.5:
            raise ValueError("trim_fraction must be in [0, 0.5)")
        fractions = (self.max_depth_excess_frac, self.max_missing, self.min_dr2, self.min_het_confidence)
        if any(not 0 <= value <= 1 for value in fractions):
            raise ValueError("Fractions and probability thresholds must be in [0, 1]")
        if not 0 <= self.min_norm_depth < self.max_norm_depth < self.severe_norm_depth < math.inf:
            raise ValueError("Normalized depth thresholds must be finite, nonnegative and increasing")
        if not 0 <= self.max_excess_het_z < math.inf:
            raise ValueError("max_excess_het_z must be finite and nonnegative")


@dataclass(frozen=True)
class CohortSiteQC:
    """One value per site. Undefined genotype-based metrics are NaN."""

    norm_depth_mean: np.ndarray
    norm_depth_trimmed_mean: np.ndarray
    depth_excess_frac: np.ndarray
    f_missing: np.ndarray
    af: np.ndarray
    info_dr2: np.ndarray
    emp_dr2: np.ndarray
    obs_het: np.ndarray
    exp_het_hwe: np.ndarray
    excess_het_z: np.ndarray
    allele_balance_z: np.ndarray
    collapsed_repeat: np.ndarray
    filters: tuple[str, ...]


_FILTERS = {
    "CollapsedRepeat": "Elevated cohort depth with excess heterozygosity or corroborating depth anomaly",
    "LowDepth": "Low trimmed mean sample-normalized depth",
    "HighMissing": "High fraction of samples with no read depth",
    "ExcessHet": "Excess heterozygosity relative to the binomial dosage expectation",
    "LowDR2": "Low posterior dosage information score",
}
_INFO = {
    "EMP_DR2": "Population variance of sample dosages divided by P times AF times (1-AF)",
    "NORM_DP": "Trimmed mean depth across samples normalized by covered-site sample median",
    "F_MISSING": "Fraction of samples with zero read depth",
    "EXHET_Z": "Signed Z score of observed heterozygosity against the binomial dosage expectation",
}
_DR2_DESCRIPTION = "Dosage information score from posterior variance"
_DR2_CUTS = (0.50, 0.70, 0.80, 0.90)
_DR2_LABELS = ("[0,0.50)", "[0.50,0.70)", "[0.70,0.80)", "[0.80,0.90)", "[0.90,1]", "missing")


def _validate_ploidy(ploidy: int) -> None:
    if not isinstance(ploidy, (int, np.integer)) or isinstance(ploidy, bool) or ploidy < 1:
        raise ValueError("ploidy must be a positive integer")


def _nonneg_array(values: ArrayLike, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if not np.isfinite(array).all() or np.any(array < 0):
        raise ValueError(f"{name} must be finite and nonnegative")
    return array


def _upper_tail(medians: np.ndarray) -> np.ndarray:
    return np.maximum(medians + 4.0 * np.sqrt(medians), 3.0 * medians)


def _load_count_matrices(
    counts: tuple[ArrayLike, ArrayLike] | Sequence[str | Path],
) -> tuple[np.ndarray, np.ndarray]:
    if not len(counts):
        raise ValueError("Supply (ref, alt) matrices or at least one count cache")
    if isinstance(counts[0], (str, os.PathLike)):
        ref, alt = [], []
        for path in counts:
            with np.load(path, allow_pickle=False) as cache:
                for key, columns in (("ref", ref), ("alt", alt)):
                    data = cache[key]
                    if data.ndim != 1:
                        raise ValueError(f"{path} must contain one-dimensional ref and alt arrays")
                    columns.append(data)
        return np.column_stack(ref), np.column_stack(alt)
    if len(counts) != 2:
        raise ValueError("Supply the two count matrices as (ref, alt)")
    return np.asarray(counts[0]), np.asarray(counts[1])


def _ratio(numerator: np.ndarray, denominator: np.ndarray, fill: float = np.nan) -> np.ndarray:
    return np.divide(
        numerator, denominator, out=np.full(numerator.shape, fill, dtype=np.float64),
        where=denominator > 0,
    )


def _site_metrics(
    ref: np.ndarray,
    alt: np.ndarray,
    depth: np.ndarray,
    medians: np.ndarray,
    ploidy: int,
    thresholds: CohortQCThresholds,
    dosage: np.ndarray,
    variance: np.ndarray,
    genotype: np.ndarray,
    confidence: np.ndarray,
    published_dr2: np.ndarray | None = None,
) -> CohortSiteQC:
    norm = depth / np.maximum(medians, 1e-6)
    norm_mean = norm.mean(axis=1)
    trim = int(norm.shape[1] * thresholds.trim_fraction)
    trimmed = np.sort(norm, axis=1)[:, trim:-trim].mean(axis=1) if trim else norm_mean.copy()
    depth_excess = (depth > _upper_tail(medians)).mean(axis=1)
    f_missing = (depth == 0).mean(axis=1)

    valid_ds = np.isfinite(dosage)
    n_ds = valid_ds.sum(axis=1)
    mean_ds = _ratio(np.nansum(dosage, axis=1), n_ds)
    # Counts-only AF is a pooled read fraction. Dosage-based metrics require dosages.
    ad_depth = ref + alt
    alt_sum = np.where(np.isfinite(ad_depth), alt, 0.0).sum(axis=1)
    af = np.where(n_ds > 0, mean_ds / ploidy, _ratio(alt_sum, np.nansum(ad_depth, axis=1)))
    denom = ploidy * af * (1.0 - af)
    valid_gp = np.isfinite(variance)
    n_gp = valid_gp.sum(axis=1)
    mean_var = _ratio(np.nansum(variance, axis=1), n_gp)
    posterior_af = _ratio(np.where(valid_gp, dosage, 0.0).sum(axis=1), n_gp) / ploidy
    info_denom = ploidy * posterior_af * (1.0 - posterior_af)
    var_ds = _ratio(np.nansum((dosage - mean_ds[:, None]) ** 2, axis=1), n_ds)
    info_dr2 = np.clip(1.0 - _ratio(mean_var, info_denom), 0.0, 1.0)
    emp_dr2 = _ratio(var_ds, denom)
    info_dr2[info_denom <= 1e-8] = 0.0
    emp_dr2[(denom == 0) & (n_ds > 0)] = 0.0
    if published_dr2 is not None:
        info_dr2 = np.where(np.isfinite(published_dr2), published_dr2, info_dr2)

    called = np.isfinite(genotype) & (depth > 0)
    het = called & (genotype > 0) & (genotype < ploidy)
    n_called = called.sum(axis=1)
    n_het = het.sum(axis=1)
    obs_het = _ratio(n_het, n_called)
    exp_het = np.clip(1.0 - (1.0 - af) ** ploidy - af ** ploidy, 0.0, 1.0)
    excess_z = _ratio(n_het - n_called * exp_het, np.sqrt(n_called * exp_het * (1.0 - exp_het)))

    confident = het & (confidence >= thresholds.min_het_confidence)
    alt_fraction = np.where(confident, genotype / ploidy, 0.0)
    deviation = np.where(confident, alt - ad_depth * alt_fraction, 0.0)
    ad_variance = np.where(confident, ad_depth * alt_fraction * (1.0 - alt_fraction), 0.0)
    balance_z = _ratio(np.nansum(deviation, axis=1), np.sqrt(np.nansum(ad_variance, axis=1)))

    elevated = trimmed > thresholds.max_norm_depth
    widespread = depth_excess > thresholds.max_depth_excess_frac
    excess_het = excess_z > thresholds.max_excess_het_z
    severe = trimmed > thresholds.severe_norm_depth
    collapsed = (elevated | widespread) & (excess_het | severe | (elevated & widespread))
    failed = np.column_stack((
        collapsed, trimmed < thresholds.min_norm_depth, f_missing > thresholds.max_missing,
        excess_het, info_dr2 < thresholds.min_dr2,
    ))
    filters = tuple(";".join(name for name, flag in zip(_FILTERS, row) if flag) or "PASS" for row in failed)
    return CohortSiteQC(
        norm_mean, trimmed, depth_excess, f_missing, af, info_dr2, emp_dr2,
        obs_het, exp_het, excess_z, balance_z, collapsed, filters,
    )


def compute_cohort_site_qc(
    counts: tuple[ArrayLike, ArrayLike] | Sequence[str | Path],
    sample_medians: ArrayLike,
    post: ArrayLike | None = None,
    ploidy: int = 4,
    *,
    thresholds: CohortQCThresholds = CohortQCThresholds(),
) -> CohortSiteQC:
    """Compute site metrics from (REF, ALT) matrices [site, sample] or per-sample NPZs.

    Supply positive-depth sample medians in count-column order. Posterior shape
    is [site, ploidy+1, sample], with all-zero or all-NaN vectors missing.
    Both dosage scores include valid imputed genotypes at zero read depth.
    Observed heterozygosity uses covered MAP calls. Allele balance pools reads
    against each confident heterozygote's expected ALT fraction (dosage/ploidy).
    """
    _validate_ploidy(ploidy)
    raw_ref, raw_alt = _load_count_matrices(counts)
    ref, alt = _nonneg_array(raw_ref, "REF counts"), _nonneg_array(raw_alt, "ALT counts")
    medians = _nonneg_array(sample_medians, "sample_medians")
    if ref.ndim != 2 or ref.shape != alt.shape or not ref.shape[1] or medians.shape != (ref.shape[1],):
        raise ValueError("Expected matching [site, sample] matrices and one median per sample")
    dosage = variance = genotype = confidence = np.full(ref.shape, np.nan)
    if post is not None:
        gp = np.asarray(post, dtype=np.float64)
        if gp.shape != (ref.shape[0], ploidy + 1, ref.shape[1]):
            raise ValueError("post must have shape [site, ploidy+1, sample]")
        if np.isinf(gp).any() or np.any(gp < 0) or np.any(gp > 1):
            raise ValueError("Posterior probabilities must be in [0, 1] or all missing")
        finite = np.isfinite(gp)
        if np.any(finite.any(axis=1) != finite.all(axis=1)):
            raise ValueError("Missing posterior vectors must be wholly missing")
        totals = np.nansum(gp, axis=1)
        valid = totals > 0
        if np.any(valid & ~np.isclose(totals, 1.0, atol=0.001 * (ploidy + 1))):
            raise ValueError("Nonmissing posterior probabilities must sum to one")
        gp = np.divide(gp, totals[:, None, :], out=np.zeros_like(gp), where=valid[:, None, :])
        copies = np.arange(ploidy + 1, dtype=np.float64)
        expected = np.einsum("sdn,d->sn", gp, copies)
        dosage = np.where(valid, expected, np.nan)
        variance = np.where(valid, np.maximum(np.einsum("sdn,d->sn", gp, copies**2) - expected**2, 0), np.nan)
        genotype = np.where(valid, gp.argmax(axis=1), np.nan)
        confidence = np.where(valid, gp.max(axis=1), np.nan)
    return _site_metrics(ref, alt, ref + alt, medians, ploidy, thresholds, dosage, variance, genotype, confidence)


def compute_soft_depth_weights(
    depth: ArrayLike,
    sample_medians: ArrayLike,
    collapsed_repeat: ArrayLike | None = None,
    *,
    collapsed_weight: float = 0.25,
) -> np.ndarray:
    """Weight counts by min(1, max(Poisson-tail U, 8)/DP), then weight repeat sites.

    A 1D depth array with a scalar median represents one sample across sites.
    With a vector of medians it represents one site across samples. A 2D array
    is [site, sample]. Supply one Boolean flag per site. A repeat weight of zero
    masks flagged sites. Ordinary observations at DP <= 8 retain full weight.
    """
    dp = _nonneg_array(depth, "depth")
    medians = _nonneg_array(sample_medians, "sample_medians")
    if dp.ndim not in (1, 2) or (medians.ndim != 0 and medians.shape != dp.shape[-1:]):
        raise ValueError("Expected a scalar median or one median per depth column")
    if not 0 <= collapsed_weight <= 1:
        raise ValueError("collapsed_weight must be in [0, 1]")
    cap = np.maximum(_upper_tail(medians), 8.0)
    weights = np.ones_like(dp)
    np.divide(cap, dp, out=weights, where=dp > cap)
    if collapsed_repeat is not None:
        repeat = np.asarray(collapsed_repeat)
        site_shape = dp.shape if dp.ndim == 1 and medians.ndim == 0 else dp.shape[:-1]
        if repeat.shape != site_shape or repeat.dtype.kind != "b":
            raise ValueError("Expected one Boolean collapsed_repeat flag per site")
        factors = np.where(repeat, collapsed_weight, 1.0)
        weights *= factors[:, None] if dp.ndim == 2 else factors
    return weights


def filter_or_cap_depth(
    alt: ArrayLike,
    depth: ArrayLike,
    sample_medians: ArrayLike,
    collapsed_repeat: ArrayLike | None = None,
    *,
    collapsed_weight: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Return fractional (ALT, depth) counts without mutating the raw evidence."""
    a, dp = np.asarray(alt, dtype=np.float64), np.asarray(depth, dtype=np.float64)
    if a.shape != dp.shape or not np.isfinite(a).all() or np.any((a < 0) | (a > dp)):
        raise ValueError("ALT counts must match depth and be between zero and depth")
    weight = compute_soft_depth_weights(dp, sample_medians, collapsed_repeat, collapsed_weight=collapsed_weight)
    return a * weight, dp * weight


def thin_fragment_observations(
    observations: tuple[np.ndarray, ...],
    weights: np.ndarray,
    *,
    site_offset: int = 0,
) -> tuple[np.ndarray, ...]:
    """Apply per-observation retention to an unweighted fragment HMM interface.

    Hashing fragment ID and absolute site index makes thinning deterministic
    across overlapping chunks. Untouched sites retain every observation.
    """
    if len(observations) not in (3, 4):
        raise ValueError("Expected fragment, site, allele and optional Phred scores")
    fragment, site = observations[:2]
    if fragment.ndim != 1 or any(column.shape != fragment.shape for column in observations[1:]):
        raise ValueError("Expected matching one-dimensional fragment observation arrays")
    if (
        weights.ndim != 1 or not np.all((weights >= 0) & (weights <= 1))
        or not np.issubdtype(site.dtype, np.integer) or not np.issubdtype(fragment.dtype, np.integer)
        or np.any((site < 0) | (site >= len(weights))) or np.any(fragment < 0) or site_offset < 0
    ):
        raise ValueError("Expected one sample's weights and valid observation indices")
    weight = weights[site]
    affected = weight < 1
    if not affected.any():
        return observations
    # SplitMix64 finalizer, with a distinct key for each fragment/site pair.
    key = (site[affected].astype(np.uint64) + np.uint64(site_offset)) * np.uint64(0x9E3779B97F4A7C15)
    key ^= fragment[affected].astype(np.uint64)
    key = (key ^ (key >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    key = (key ^ (key >> 27)) * np.uint64(0x94D049BB133111EB)
    key ^= key >> 31
    keep = ~affected
    keep[affected] = ((key >> 11) * (1.0 / 2**53)) < weight[affected]
    return tuple(column[keep] for column in observations)


@dataclass(frozen=True)
class VcfQCResult:
    vcf_path: Path
    summary_tsv: Path
    summary_txt: Path
    sample_medians: np.ndarray
    records: int
    evaluated: int


def _vcf_input(path: Path):
    opener = gzip.open if path.name.endswith(".vcf.gz") else open
    return opener(path, "rt", encoding="utf-8", newline="")


def _read_header(source) -> tuple[list[str], str, int, int | None]:
    header = []
    ploidy = None
    for raw in source:
        line = raw.rstrip("\r\n")
        if line.startswith("##"):
            header.append(line)
            if line.startswith("##ploidy="):
                ploidy = int(line.partition("=")[2])
            continue
        columns = line.split("\t")
        if columns[:9] == ["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT"] and len(columns) > 9:
            return header, line, len(columns) - 9, ploidy
        break
    raise ValueError("Expected a VCF header with FORMAT and at least one sample")


def _vcf_rows(source, n_samples: int):
    for raw in source:
        row = raw.rstrip("\r\n").split("\t", 8)
        if len(row) != 9:
            raise ValueError("Invalid VCF record with fewer than nine columns")
        fields = row[8].split("\t")
        if len(fields) != n_samples + 1:
            raise ValueError(f"{row[0]}:{row[1]} has the wrong number of sample columns")
        yield row, fields


def _depth_fields(values: list[str], layout: dict[str, int]) -> tuple[float, float, int]:
    dp = values[layout["DP"]] if "DP" in layout and layout["DP"] < len(values) else "."
    ad = values[layout["AD"]] if "AD" in layout and layout["AD"] < len(values) else "."
    ref = alt = np.nan
    if ad not in (".", ".,."):
        r, a = ad.split(",")
        ref = int(r) if r != "." else np.nan
        alt = int(a) if a != "." else np.nan
    depth = int(dp) if dp != "." else int(ref + alt) if np.isfinite(ref + alt) else 0
    if depth < 0 or ref < 0 or alt < 0:
        raise ValueError("VCF DP and AD must be nonnegative")
    return ref, alt, depth


def _is_biallelic(row: list[str]) -> bool:
    return row[4] != "." and "," not in row[4]


def _histogram_median(histogram: Counter) -> float:
    n = sum(histogram.values())
    if not n:
        return 0.0
    cumulative = 0
    lower = None
    for depth, count in sorted(histogram.items()):
        cumulative += count
        if lower is None and cumulative > (n - 1) // 2:
            lower = depth
        if cumulative > n // 2:
            return (lower + depth) / 2.0
    raise ValueError("Invalid depth histogram")


def _sample_vcf_medians(source, n_samples: int) -> np.ndarray:
    histograms = [Counter() for _ in range(n_samples)]
    layouts = {}
    for row, fields in _vcf_rows(source, n_samples):
        if not _is_biallelic(row):
            continue
        layout = layouts.get(fields[0])
        if layout is None:
            layout = layouts[fields[0]] = {name: i for i, name in enumerate(fields[0].split(":"))}
        dp_index = layout.get("DP", -1)
        for sample, histogram in zip(fields[1:], histograms):
            values = sample.split(":")
            dp = values[dp_index] if 0 <= dp_index < len(values) else "."
            depth = int(dp) if dp != "." else _depth_fields(values, layout)[2]
            if depth < 0:
                raise ValueError("VCF DP must be nonnegative")
            if depth:
                histogram[depth] += 1
    return np.array([_histogram_median(histogram) for histogram in histograms])


def _optional_float(value: str) -> float:
    if value == ".":
        return np.nan
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Nonfinite VCF value {value!r}")
    return result


def _vcf_dosage_fields(
    values: list[str], layout: dict[str, int], ploidy: int, native_dr2: float,
) -> tuple[float, float, float, float]:
    def field(name: str) -> str:
        index = layout.get(name, len(values))
        return values[index] if index < len(values) else "."

    ds, mp = _optional_float(field("DS")), _optional_float(field("MP"))
    if ds < 0 or ds > ploidy or mp < 0 or mp > 1:
        raise ValueError("VCF DS or MP is out of range")
    gt = field("GT")
    if "." in gt:
        genotype = np.nan
    else:
        alleles = gt.replace("|", "/").split("/")
        if len(alleles) != ploidy or any(allele not in ("0", "1") for allele in alleles):
            raise ValueError("VCF GT is incompatible with biallelic ploidy")
        genotype = float(alleles.count("1"))
    variance = np.nan
    if math.isnan(native_dr2) or math.isnan(ds) or math.isnan(mp) or math.isnan(genotype):
        gp = field("GP")
        if "." not in gp.split(","):
            probabilities = [float(item) for item in gp.split(",")]
            total = sum(probabilities)
            if len(probabilities) != ploidy + 1 or any(not 0 <= value <= 1 for value in probabilities):
                raise ValueError("VCF GP is incompatible with biallelic ploidy")
            if total:
                if abs(total - 1) > 0.001 * (ploidy + 1):
                    raise ValueError("Nonmissing VCF GP must sum to one")
                mean = sum(i * p for i, p in enumerate(probabilities)) / total
                variance = max(sum(i * i * p for i, p in enumerate(probabilities)) / total - mean**2, 0.0)
                ds = mean if math.isnan(ds) else ds
                gt_map = max(range(len(probabilities)), key=probabilities.__getitem__)
                if math.isnan(mp) and (math.isnan(genotype) or genotype == gt_map):
                    mp = probabilities[gt_map] / total
                if math.isnan(genotype):
                    genotype = float(gt_map)
    return ds, variance, genotype, mp


def _info_header(key: str, description: str) -> str:
    return f'##INFO=<ID={key},Number=1,Type=Float,Description="{description}">'


@contextmanager
def _vcf_output(path: Path, compressed: bool):
    if not compressed:
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            yield handle
        return
    bgzip = shutil.which("bgzip")
    if bgzip is None:
        with gzip.open(path, "wt", compresslevel=3, encoding="utf-8", newline="\n") as handle:
            yield handle
        return
    with path.open("wb") as raw, subprocess.Popen([bgzip, "-c"], stdin=subprocess.PIPE, stdout=raw) as proc:
        assert proc.stdin is not None
        try:
            with io.TextIOWrapper(proc.stdin, encoding="utf-8", newline="\n") as handle:
                yield handle
        except BaseException:
            proc.kill()
            raise
        if proc.wait():
            raise RuntimeError(f"bgzip failed with exit status {proc.returncode}")


def _write_chunk(output, pending, medians, ploidy, thresholds, filter_counts, dr2_counts):
    # Bounded chunks retain the original FORMAT and sample strings for output.
    evaluated = [(row, fields) for row, fields in pending if _is_biallelic(row)]
    if evaluated:
        shape = (len(evaluated), len(medians))
        ref, alt, dp, ds, var, gt, mp = np.empty((7, *shape), dtype=np.float64)
        native_dr2 = np.full(shape[0], np.nan)
        layouts = {}
        for i, (row, fields) in enumerate(evaluated):
            info = row[7].split(";") if row[7] != "." else []
            for entry in info:
                if entry.startswith("DR2="):
                    native_dr2[i] = _optional_float(entry[4:])
                    if native_dr2[i] < 0 or native_dr2[i] > 1:
                        raise ValueError("VCF DR2 must be in [0, 1]")
            layout = layouts.get(fields[0])
            if layout is None:
                layout = layouts[fields[0]] = {name: j for j, name in enumerate(fields[0].split(":"))}
            for j, sample in enumerate(fields[1:]):
                values = sample.split(":")
                ref[i, j], alt[i, j], dp[i, j] = _depth_fields(values, layout)
                ds[i, j], var[i, j], gt[i, j], mp[i, j] = _vcf_dosage_fields(values, layout, ploidy, native_dr2[i])
        qc = _site_metrics(ref, alt, dp, medians, ploidy, thresholds, ds, var, gt, mp, native_dr2)
        for i, (row, _) in enumerate(evaluated):
            filters = [item for item in row[6].split(";") if item not in (".", "PASS") and item not in _FILTERS]
            if qc.filters[i] != "PASS":
                filters.extend(qc.filters[i].split(";"))
            row[6] = ";".join(filters) or "PASS"
            filter_counts.update(filters or ("PASS",))

            info = [entry for entry in row[7].split(";") if entry != "." and entry.partition("=")[0] not in _INFO]
            dr2 = qc.info_dr2[i]
            if np.isnan(native_dr2[i]) and np.isfinite(dr2):
                info = [entry for entry in info if not entry.startswith("DR2=")]
                info.append(f"DR2={dr2:.17g}")
            metrics = (qc.emp_dr2[i], qc.norm_depth_trimmed_mean[i], qc.f_missing[i], qc.excess_het_z[i])
            info.extend(f"{key}={value:.6g}" if np.isfinite(value) else f"{key}=." for key, value in zip(_INFO, metrics))
            row[7] = ";".join(info)
            dr2_counts[bisect_right(_DR2_CUTS, dr2) if np.isfinite(dr2) else len(_DR2_CUTS) + 1] += 1
    output.writelines("\t".join(row) + "\n" for row, _ in pending)
    return len(evaluated)


def _stage(stack: ExitStack, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    os.close(fd)
    path = Path(temporary)
    stack.callback(path.unlink, missing_ok=True)
    return path


def _write_summaries(tsv, txt, n_records, evaluated, n_samples, filter_counts, dr2_counts):
    rows = [
        ("records", "total", n_records, n_records),
        ("records", "evaluated", evaluated, n_records),
        ("records", "skipped", n_records - evaluated, n_records),
    ]
    for name in dict.fromkeys(("PASS", *_FILTERS, *sorted(filter_counts))):
        rows.append(("filter", name, filter_counts[name], evaluated))
    for i, label in enumerate(_DR2_LABELS):
        rows.append(("dr2_bin", label, dr2_counts[i], evaluated))
    with tsv.open("w", encoding="utf-8", newline="\n") as table, txt.open("w", encoding="utf-8", newline="\n") as report:
        table.write("section\tmetric\tcount\tfraction\n")
        report.write(f"PolyDose cohort QC\nSamples  {n_samples:,}\n")
        for group, name, count, total in rows:
            fraction = count / total if total else 0.0
            table.write(f"{group}\t{name}\t{count}\t{fraction:.8f}\n")
            report.write(f"{group:10s} {name:22s} {count:>12,}  {fraction:>8.2%}\n")
        report.write("\nFilter counts can overlap. Filter and DR2 fractions use evaluated records.\n")


def annotate_cohort_vcf_qc(
    input_vcf: str | Path,
    output_vcf: str | Path,
    *,
    summary_dir: str | Path | None = None,
    ploidy: int | None = None,
    sample_medians: ArrayLike | None = None,
    thresholds: CohortQCThresholds = CohortQCThresholds(),
    chunk_size: int = 256,
    index: bool = False,
) -> VcfQCResult:
    """Stream PolyDose VCF into a new VCF and two summaries.

    Use a first pass of depth histograms for exact covered-site medians unless
    the caller supplies them. FORMAT/sample text and unrelated tags are kept.
    Multiallelic and nonvariant records pass through unchanged and are counted
    as skipped. A malformed input leaves existing output files intact.
    """
    src, dst = Path(input_vcf), Path(output_vcf)
    if any(not path.name.endswith((".vcf", ".vcf.gz")) for path in (src, dst)):
        raise ValueError("Expected input and output ending in .vcf or .vcf.gz")
    if src.resolve() == dst.resolve() or (dst.exists() and os.path.samefile(src, dst)):
        raise ValueError("Input and output VCF must be different files")
    if not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    summaries = dst.parent if summary_dir is None else Path(summary_dir)
    tsv, txt = summaries / "qc_summary.tsv", summaries / "qc_summary.txt"
    if sample_medians is None:
        with _vcf_input(src) as source:
            _, _, n_samples, _ = _read_header(source)
            sample_medians = _sample_vcf_medians(source, n_samples)
    medians = _nonneg_array(sample_medians, "sample_medians")

    compressed = dst.name.endswith(".vcf.gz")
    tabix = shutil.which("tabix") if index and compressed and shutil.which("bgzip") else None
    with ExitStack() as stack:
        staged_vcf, staged_tsv, staged_txt = (_stage(stack, target) for target in (dst, tsv, txt))
        staged_index = Path(f"{staged_vcf}.tbi")
        stack.callback(staged_index.unlink, missing_ok=True)
        with _vcf_input(src) as source, _vcf_output(staged_vcf, compressed) as output:
            header, columns, n_samples, declared = _read_header(source)
            if ploidy is None:
                ploidy = declared
            _validate_ploidy(ploidy)
            if declared is not None and declared != ploidy:
                raise ValueError("Requested ploidy disagrees with the VCF header")
            if medians.shape != (n_samples,):
                raise ValueError("Expected one median per VCF sample in header order")
            has_dr2_header = False
            for line in header:
                match = re.match(r"^##(INFO|FILTER)=<ID=([^,>]+)", line)
                if match:
                    group, key = match.groups()
                    if (group == "INFO" and key in _INFO) or (group == "FILTER" and key in _FILTERS):
                        continue
                    has_dr2_header |= group == "INFO" and key == "DR2"
                output.write(line + "\n")
            if not has_dr2_header:
                output.write(_info_header("DR2", _DR2_DESCRIPTION) + "\n")
            for name, description in _FILTERS.items():
                output.write(f'##FILTER=<ID={name},Description="{description}">\n')
            for name, description in _INFO.items():
                output.write(_info_header(name, description) + "\n")
            output.write(columns + "\n")

            filter_counts, dr2_counts = Counter(), Counter()
            n_records = evaluated = 0
            pending = []
            for record in _vcf_rows(source, n_samples):
                pending.append(record)
                n_records += 1
                if len(pending) == chunk_size:
                    evaluated += _write_chunk(output, pending, medians, ploidy, thresholds, filter_counts, dr2_counts)
                    pending.clear()
            if pending:
                evaluated += _write_chunk(output, pending, medians, ploidy, thresholds, filter_counts, dr2_counts)
        _write_summaries(staged_tsv, staged_txt, n_records, evaluated, n_samples, filter_counts, dr2_counts)
        if tabix is not None:
            subprocess.run([tabix, "-f", "-p", "vcf", str(staged_vcf)], check=True)
            if not staged_index.is_file():
                raise RuntimeError("tabix did not create an index for the staged QC VCF")
        for staged, target in ((staged_tsv, tsv), (staged_txt, txt), (staged_vcf, dst)):
            os.replace(staged, target)
        if index and compressed:
            final_index = Path(f"{dst}.tbi")
            if tabix is not None:
                os.replace(staged_index, final_index)
            else:
                final_index.unlink(missing_ok=True)
            Path(f"{dst}.csi").unlink(missing_ok=True)
    return VcfQCResult(dst, tsv, txt, medians, n_records, evaluated)

import gzip

import numpy as np
import pytest

from polydose.cohort_qc import (
    CohortQCThresholds,
    annotate_cohort_vcf_qc,
    compute_cohort_site_qc,
    compute_soft_depth_weights,
    filter_or_cap_depth,
    thin_fragment_observations,
)
from polydose.vcf_out import compute_site_info


def one_hot(dosage, ploidy):
    return np.eye(ploidy + 1, dtype=np.float32)[dosage].transpose(0, 2, 1)


@pytest.mark.parametrize("ploidy", [4, 6])
def test_poisson_2x_preserves_observations_and_recalls_collapsed_repeats(ploidy):
    rng = np.random.default_rng(4871 + ploidy)
    n_normal, n_repeat, n_samples = 300, 200, 384
    depth = np.vstack((
        rng.poisson(2, (n_normal, n_samples)),
        rng.poisson(6, (n_repeat, n_samples)),
    ))
    normal_dosage = rng.binomial(ploidy, 0.40, (n_normal, n_samples))
    repeat_dosage = np.full((n_repeat, n_samples), ploidy // 2)
    dosage = np.vstack((normal_dosage, repeat_dosage))
    alt = rng.binomial(depth, dosage / ploidy)
    medians = np.full(n_samples, 2.0)
    qc = compute_cohort_site_qc((depth - alt, alt), medians, one_hot(dosage, ploidy), ploidy)
    assert not qc.collapsed_repeat[:n_normal].any()
    assert qc.collapsed_repeat[n_normal:].mean() >= 0.95
    assert (qc.excess_het_z[n_normal:] > 3).mean() >= 0.95
    weighted_alt, weighted_dp = filter_or_cap_depth(alt, depth, medians, qc.collapsed_repeat)
    normal = np.arange(len(depth))[:, None] < n_normal
    observed = normal & (depth > 0)
    precious = normal & (depth >= 4) & (depth <= 6)
    assert precious.any()
    assert np.all(weighted_dp[observed] > 0)
    np.testing.assert_array_equal(weighted_dp[precious], depth[precious])
    np.testing.assert_array_equal(weighted_alt[precious], alt[precious])


def test_repeat_filter_requires_heterozygosity_or_corroborating_depth():
    depth = np.array([[2] * 99 + [202], [4] * 100, [4] * 100, [6] * 100])
    dosage = np.array([[0] * 50 + [4] * 50, [0] * 50 + [4] * 50, [2] * 100, [0] * 50 + [4] * 50])
    alt = depth * dosage // 4
    qc = compute_cohort_site_qc((depth - alt, alt), np.full(100, 2), one_hot(dosage, 4))
    np.testing.assert_array_equal(qc.norm_depth_mean, [2, 2, 2, 3])
    np.testing.assert_array_equal(qc.norm_depth_trimmed_mean, [1, 2, 2, 3])
    np.testing.assert_allclose(qc.depth_excess_frac, [0.01, 0, 0, 0])
    assert qc.filters == ("PASS", "PASS", "CollapsedRepeat;ExcessHet", "CollapsedRepeat")
    strict = CohortQCThresholds(severe_norm_depth=3.1, min_dr2=0)
    no_post = compute_cohort_site_qc((depth - alt, alt), np.full(100, 2), thresholds=strict)
    assert not no_post.collapsed_repeat.any()
    assert np.isnan(no_post.excess_het_z).all()


@pytest.mark.parametrize("ploidy", [4, 6])
def test_dr2_fixed_missing_imputed_and_variance_boundaries(ploidy):
    depth = np.full((7, 4), 2)
    depth[4:7] = 0
    post = np.zeros((7, ploidy + 1, 4))
    post[0, 0] = post[1, ploidy] = 1
    post[2, 0, :2] = post[2, ploidy, 2:] = 1
    post[3, ploidy // 2 - 1] = post[3, ploidy // 2 + 1] = 0.5
    post[5] = post[2]
    post[6] = np.nan
    alt = depth * (post.argmax(axis=1) > 0)
    qc = compute_cohort_site_qc((depth - alt, alt), np.full(4, 2), post, ploidy)
    rows = [0, 1, 2, 3, 5]
    *_, af, dr2, _ = compute_site_info(post[rows], depth[rows], ploidy)
    np.testing.assert_allclose(qc.af[rows], af)
    np.testing.assert_allclose(qc.info_dr2[rows], dr2, atol=1e-7)
    np.testing.assert_allclose(qc.emp_dr2[rows], [0, 0, ploidy, 0, ploidy])
    assert np.isnan(qc.af[[4, 6]]).all()
    assert np.isnan(qc.info_dr2[[4, 6]]).all()
    assert np.isnan(qc.emp_dr2[[4, 6]]).all()
    assert np.isnan(qc.obs_het[4:]).all()
    assert qc.f_missing[5] == 1
    assert qc.filters[4] == qc.filters[5] == "LowDepth;HighMissing"
    assert "LowDR2" in qc.filters[0]


def test_cache_input_and_dosage_specific_allele_balance(tmp_path):
    ref = np.array([[3, 1], [0, 2], [2, 0], [0, 0]])
    alt = np.array([[1, 3], [4, 2], [2, 0], [0, 0]])
    post = one_hot(np.array([[1, 3], [1, 3], [2, 0], [0, 0]]), 4)
    post[1, 2, 1] = 0.2
    post[1, 3, 1] = 0.8
    post[3, :, 1] = 0
    caches = [tmp_path / f"sample{i}.counts.npz" for i in range(2)]
    for i, cache in enumerate(caches):
        np.savez(cache, ref=ref[:, i], alt=alt[:, i])
    qc = compute_cohort_site_qc(caches, [3, 3], post)
    assert qc.allele_balance_z[0] == 0
    assert qc.allele_balance_z[1] == pytest.approx(3 / np.sqrt(0.75))
    assert qc.allele_balance_z[2] == 0
    assert np.isnan(qc.allele_balance_z[3])
    assert qc.obs_het[2] == 1
    depth_only = compute_cohort_site_qc([caches[0]], [3])
    np.testing.assert_allclose(depth_only.af, [0.25, 1, 0.5, np.nan])
    assert np.isnan(depth_only.info_dr2).all()


def test_mask_and_fractional_soft_caps_preserve_allele_fraction():
    depth = np.array([[0, 20], [6, 2], [10, 10]])
    alt = depth / 2
    collapsed = np.array([False, True, False])
    high_tail = 3 + 4 * np.sqrt(3)
    expected = np.array([[1, high_tail / 20], [0.25, 0.25], [0.8, high_tail / 10]])
    weights = compute_soft_depth_weights(depth, [2, 3], collapsed)
    np.testing.assert_allclose(weights, expected)
    weighted_alt, weighted_dp = filter_or_cap_depth(alt, depth, [2, 3], collapsed)
    np.testing.assert_allclose(weighted_dp, depth * expected)
    np.testing.assert_allclose(2 * weighted_alt, weighted_dp)
    np.testing.assert_allclose(compute_soft_depth_weights(depth[:, 0], 2, collapsed, collapsed_weight=0), [1, 0, 0.8])
    np.testing.assert_allclose(compute_soft_depth_weights(depth[2], [2, 3], np.bool_(True)), expected[2] * 0.25)


def test_fragment_thinning_consistent_in_overlapping_windows():
    n = 5000
    fragment = np.repeat(np.arange(n, dtype=np.uint64), 4)
    site = np.tile(np.arange(4), n)
    allele = fragment % 2
    weights = np.array([1.0, 0.25, 0.0, 1.0])
    full = thin_fragment_observations((fragment, site, allele), weights, site_offset=375)
    kept = np.bincount(full[1], minlength=4)
    assert kept[0] == kept[3] == n
    assert 0.22 < kept[1] / n < 0.28
    assert not kept[2]
    subset = (site >= 1) & (site <= 2)
    overlap = thin_fragment_observations((fragment[subset], site[subset] - 1, allele[subset]), weights[1:3], site_offset=376)
    np.testing.assert_array_equal(overlap[0], full[0][full[1] == 1])


@pytest.mark.parametrize("bad", [-1, np.nan, np.inf])
def test_reject_invalid_medians_and_posterior_support(bad):
    raw = np.zeros((1, 2))
    with pytest.raises(ValueError, match="sample_medians"):
        compute_cohort_site_qc((raw, raw), [2, bad])
    with pytest.raises(ValueError, match="sample_medians"):
        compute_soft_depth_weights(raw, [2, bad])
    post = np.ones((1, 5, 2))
    with pytest.raises(ValueError, match="sum to one"):
        compute_cohort_site_qc((raw, raw), [2, 2], post)


HEADER = (
    "##fileformat=VCFv4.2\n"
    "##ploidy=4\n"
    "##contig=<ID=chr1,length=100>\n"
    '##FILTER=<ID=q10,Description="Prior filter">\n'
    '##INFO=<ID=DR2,Number=1,Type=Float,Description="Input confidence">\n'
    '##INFO=<ID=EMP_DR2,Number=1,Type=Float,Description="Stale annotation">\n'
    '##INFO=<ID=FLAG,Number=0,Type=Flag,Description="Flag">\n'
    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tA\tB\n"
)
PASS = (
    "chr1\t1\t.\tA\tG\t.\tPASS\tDR2=0.9;FLAG;EMP_DR2=9\tGT:DS:GP:AD:DP"
    "\t0/0/0/1:1.000:0,1,0,0,0:1,1:2\t0|1|1|1:3.000:0,0,0,1,0:0,2:2\n"
)
INFERRED = (
    "chr1\t2\t.\tA\tG\t.\tq10\t.\tDP:AD:GT:GP:DS"
    "\t.:12,0:0/0/0/0:1,0,0,0,0:0\t12:0,12:1/1/1/1:0,0,0,0,1:4\n"
)
MISSING = (
    "chr1\t3\t.\tA\tG\t.\t.\t.\tGT:DS:GP:AD:DP"
    "\t./././.:.:.:.,.:.\t.:.:.:0,0:0\n"
)
SKIP = "chr1\t4\t.\tA\tG,T\t.\t.\t.\tGT:AD\t0/0/1/2:1,1,1\t.:.\n"


@pytest.mark.parametrize("zipped", [False, True])
def test_streaming_vcf_preserves_format_and_reannotates(zipped, tmp_path):
    suffix = ".vcf.gz" if zipped else ".vcf"
    opener = gzip.open if zipped else open
    source = tmp_path / f"calls{suffix}"
    annotated = tmp_path / f"annotated{suffix}"
    with opener(source, "wt", encoding="utf-8", newline="") as handle:
        handle.write((HEADER + PASS + INFERRED + MISSING + SKIP).replace("\n", "\r\n"))
    result = annotate_cohort_vcf_qc(source, annotated, sample_medians=[2, 2], chunk_size=2)
    assert result.records == 4
    assert result.evaluated == 3
    with opener(annotated, "rt", encoding="utf-8") as handle:
        text = handle.read()
    rows = [line.split("\t") for line in text.splitlines() if not line.startswith("#")]
    for got, original in zip(rows, (PASS, INFERRED, MISSING, SKIP)):
        expected = original.rstrip("\n").split("\t")
        assert got[:6] == expected[:6]
        assert got[8:] == expected[8:]
    assert rows[0][6:8] == ["PASS", "DR2=0.9;FLAG;EMP_DR2=1;NORM_DP=1;F_MISSING=0;EXHET_Z=0.534522"]
    assert rows[1][6] == "q10;CollapsedRepeat"
    assert "EMP_DR2=4;" in rows[1][7]
    assert rows[1][7].startswith("DR2=1;")
    assert rows[2][6:8] == ["LowDepth;HighMissing", "EMP_DR2=.;NORM_DP=0;F_MISSING=1;EXHET_Z=."]
    assert "\t".join(rows[3]) + "\n" == SKIP
    assert text.count("##INFO=<ID=EMP_DR2,") == 1
    assert text.count("##INFO=<ID=DR2,") == 1
    assert "dr2_bin\t[0.90,1]\t2\t0.66666667" in result.summary_tsv.read_text()
    assert "dr2_bin\tmissing\t1\t0.33333333" in result.summary_tsv.read_text()
    assert "Filter counts can overlap." in result.summary_txt.read_text()
    again = tmp_path / f"again{suffix}"
    annotate_cohort_vcf_qc(annotated, again, sample_medians=[2, 2])
    with opener(again, "rt", encoding="utf-8") as handle:
        assert handle.read() == text
    estimated = annotate_cohort_vcf_qc(source, tmp_path / "estimated.vcf")
    np.testing.assert_array_equal(estimated.sample_medians, [7, 7])


def test_vcf_parse_failure_leaves_existing_outputs_intact(tmp_path):
    source = tmp_path / "calls.vcf"
    source.write_text(HEADER + PASS + INFERRED.replace(":12,0:", ":-1,0:"), encoding="utf-8")
    targets = [tmp_path / name for name in ("out.vcf.gz", "qc_summary.tsv", "qc_summary.txt")]
    for target in targets:
        target.write_bytes(b"existing")
    with pytest.raises(ValueError, match="nonnegative"):
        annotate_cohort_vcf_qc(source, targets[0], sample_medians=[2, 2], chunk_size=1)
    assert [target.read_bytes() for target in targets] == [b"existing"] * 3
    assert not list(tmp_path.glob("*.tmp"))

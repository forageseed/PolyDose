from pathlib import Path
import gzip

import numpy as np
import pytest

from polydose import discover
from polydose._inference import InferenceOptions
from polydose.cohort import fit_cohort_panel
from polydose.panel import load_panel_matrix, load_sites


def _vcf(path, rows, samples=(), *, contigs=("chr2", "chr1")):
    header = ["##fileformat=VCFv4.2"]
    header += [f"##contig=<ID={chrom},length=10000>" for chrom in contigs]
    columns = "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO"
    if samples:
        columns += "\tFORMAT\t" + "\t".join(samples)
    text = "\n".join([*header, columns, *rows]) + "\n"
    if path.suffix == ".gz":
        with gzip.open(path, "wt", encoding="utf-8") as stream:
            stream.write(text)
    else:
        path.write_text(text, encoding="utf-8")


def _row(chrom, pos, ref, alt, info, counts=(), fmt="GT:AD:DP"):
    values = [chrom, str(pos), ".", ref, alt, ".", ".", info]
    if counts:
        values.extend([fmt, *counts])
    return "\t".join(values)


def _cells(counts):
    # Missing genotypes must not erase read evidence in low-depth polyploids.
    return [f"./.:{ref},{alt}:{ref + alt}" for ref, alt in counts]


@pytest.mark.parametrize("ploidy", [4, 6])
def test_multisample_simplex_filters_and_panel_free_em(tmp_path, ploidy):
    vcf, out, summary_path = tmp_path / "calls.vcf.gz", tmp_path / "sites.tsv", tmp_path / "discovery.txt"
    samples = [f"s{i}" for i in range(6)]
    baseline = [(ploidy, 0)] * len(samples)
    simplex = [(ploidy - 1, 1)] * 4 + baseline[4:]
    depth = sum(ref + alt for ref, alt in baseline)
    all_ref = [f"./.:{ploidy}:{ploidy}"] * len(samples)
    # dp=None exercises the FORMAT/DP fallback when INFO/DP is absent.
    def snp(chrom, pos, counts, alt="C", dp=depth):
        return _row(chrom, pos, "A", alt, "." if dp is None else f"DP={dp}", _cells(counts))

    rows = [
        snp("chr1", 20, simplex, dp=None),
        snp("chr2", 11, simplex),
        snp("chr2", 6, simplex),
        snp("chr2", 30, [(ploidy - 4, 4)] + baseline[1:]),  # single-sample ALT
        snp("chr2", 31, [(ploidy - 1, 1)] * 2 + baseline[2:]),  # sparse noise
        snp("chr2", 32, [(4 * ref, 4 * alt) for ref, alt in simplex], dp=4 * depth),
        snp("chr2", 33, [(0, 1)] * 2 + [(0, 0)] * 4, dp=2),
        snp("chr2", 34, simplex, alt="AC"),
        snp("chr2", 35, simplex, alt="C,G"),
        snp("chr2", 36, simplex, alt="N"),
        snp("chr2", 37, [(0, ploidy)] * 6),  # fails minor allele frequency
        snp("chr2", 38, [(3 * ploidy - 2, 2)] * 2 + [(0, 0)] * 4),
        snp("chr2", 40, simplex, alt="G"),
        snp("chr2", 40, simplex, alt="C"),  # split multiallelic representation
        snp("chr2", 6, simplex),
    ]
    rows += [_row("chr1", pos, "C", ".", f"DP={depth}", all_ref) for pos in range(100, 113)]
    _vcf(vcf, rows, samples)
    result = discover.discover_sites_from_vcf(vcf, out, summary_txt=summary_path)
    assert result["raw_sites"] == len(rows)
    assert result["covered_sites"] == len(rows)
    assert result["median_depth"] == depth
    assert result["min_depth"] == depth * 0.5
    assert result["max_depth"] == depth * 1.6
    assert result["kept_sites"] == 3
    assert sum(result["rejected"].values()) + result["kept_sites"] == len(rows)
    assert result["rejected"] == {
        "not_biallelic_snp": 16,
        "no_depth": 0,
        "low_depth": 1,
        "high_depth": 1,
        "missing_samples": 1,
        "no_allele_counts": 0,
        "low_alt_reads": 1,
        "low_maf": 1,
        "low_alt_samples": 1,
        "split_multiallelic": 2,
        "duplicate": 1,
    }
    assert out.read_text(encoding="utf-8") == "chr2\t6\tA\tC\nchr2\t11\tA\tC\nchr1\t20\tA\tC\n"
    human = summary_path.read_text(encoding="utf-8")
    assert f"Median pooled depth          {depth}" in human
    assert "Retained SNPs                3" in human
    assert "Above depth mask" in human

    sites = load_sites(out)
    assert sites.ids == ["chr2_6", "chr2_11", "chr1_20"]
    cache = {}
    for sample, (ref, alt) in zip(samples, simplex):
        count_file = tmp_path / f"{sample}.counts.npz"
        np.savez(count_file, ref=np.full(len(sites), ref), alt=np.full(len(sites), alt))
        cache[sample] = count_file, None
    q_path = tmp_path / "denovo.q.tsv"
    q, names = fit_cohort_panel(
        sites, samples, cache, q_path, mode="denovo", ploidy=ploidy, k_founders=3, iters=2, nproc=1,
        inference_options=InferenceOptions(engine="python"),
    )
    learned, written_names = load_panel_matrix(q_path, sites)
    assert q.shape == (3, 3)
    assert np.all(np.isfinite(q))
    assert names == written_names
    np.testing.assert_allclose(learned, q, atol=1e-4)


@pytest.mark.parametrize("gt_count", [0, 1])
def test_pooled_counts_and_covered_depth_scope(tmp_path, gt_count):
    vcf, out = tmp_path / "pooled.vcf", tmp_path / "sites.tsv"
    samples = ["pool"] if gt_count else []
    counts = ["./."] if gt_count else []

    def row(pos, alt, info, chrom="chr1"):
        return _row(chrom, pos, "G", alt, info, counts, "GT")

    rows = [row(pos, ".", "DP=20") for pos in range(1, 8)]
    rows += [
        row(8, "T", "DP=80;AD=75,5"),
        row(9, "T", "AD=40,6"),
        row(10, "T", "DP=40;DP4=17,17,3,3"),
        row(11, "T", "DP=20;DP4=7,8,2,3"),
        row(12, "T", "DP=20;AD=15,5"),
        row(13, "T", "DP=20;AD=20,0"),
        row(14, "T", "DP=0;AD=0,0"),
        row(200, "T", "DP=200;AD=150,50"),
        row(12, "T", "DP=200;AD=150,50", "chr2"),
    ]
    _vcf(vcf, rows, samples)
    result = discover.discover_sites_from_vcf(vcf, out, region="chr1:1-14")
    assert result["raw_sites"] == 14
    assert result["covered_sites"] == 13
    assert result["median_depth"] == 20
    assert result["rejected"]["high_depth"] == 3
    assert result["rejected"]["no_depth"] == 1
    assert load_sites(out).ids == ["chr1_11", "chr1_12"]


def test_mpileup_placeholders_and_multi_sample_evidence(tmp_path):
    path, out = tmp_path / "pileup.vcf", tmp_path / "sites.tsv"
    observations = ["2,2,.:4", "2,2,0:4", "4,0,0:4", ".:."]
    rows = [
        _row("chr1", 1, "A", "C,<*>", "DP=12", observations, "AD:DP"),
        _row("chr1", 2, "A", "C,G,<*>", "DP=12", observations, "AD:DP"),
        _row("chr1", 3, "A", "C,*", "DP=12", observations, "AD:DP"),
        _row("chr1", 4, "A", "C", "DP=12;DP4=4,4,2,2", ["4", "4", "4", "."], "DP"),
        _row("chr1", 5, "A", "<*>,C", "DP=12", ["2,0,2:4", "2,0,2:4", "4,0,0:4", ".:."], "AD:DP"),
    ]
    _vcf(path, rows, ["s1", "s2", "s3", "s4"])
    result = discover.discover_sites_from_vcf(path, out)
    assert load_sites(out).ids == ["chr1_1", "chr1_5"]
    assert result["rejected"]["low_alt_samples"] == 1
    assert result["rejected"]["not_biallelic_snp"] == 2
    previous = out.read_bytes()
    report = tmp_path / "empty.txt"
    with pytest.raises(ValueError, match="No candidate SNPs"):
        discover.discover_sites_from_vcf(path, out, max_missing_frac=0.2, summary_txt=report)
    assert out.read_bytes() == previous
    assert "Status                       no_candidate_snps" in report.read_text(encoding="utf-8")
    missing = tmp_path / "new.tsv"
    with pytest.raises(ValueError, match="No candidate SNPs"):
        discover.discover_sites_from_vcf(path, missing, max_missing_frac=0.2)
    assert not missing.exists()


def test_cohort_selects_bams_and_reports_missing_tools(tmp_path, monkeypatch):
    reference = tmp_path / "ref.fa"
    reference.write_text(">chr1\nACGT\n", encoding="utf-8")
    bam = tmp_path / "sample.bam"
    bam.touch()
    out = tmp_path / "sites.tsv"
    monkeypatch.setattr(discover.shutil, "which", lambda _: None)
    sheet = tmp_path / "empty.tsv"
    sheet.write_text("sample\tfq1\tfq2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Empty FASTQ samplesheet"):
        discover.discover_sites_from_cohort(reference, sheet, out)
    with pytest.raises(FileNotFoundError, match="bcftools.*PATH"):
        discover.discover_sites_from_cohort(reference, [bam], out)
    with pytest.raises(ValueError, match="overwrite an input"):
        discover.discover_sites_from_cohort(reference, [bam], reference)
    assert reference.read_text(encoding="utf-8") == ">chr1\nACGT\n"


def test_cohort_uses_full_pileup_and_respects_bam_limit(tmp_path, monkeypatch):
    reference = tmp_path / "ref.fa"
    reference.touch()
    Path(f"{reference}.fai").touch()
    bam = tmp_path / "sample.bam"
    bam.touch()
    Path(f"{bam}.bai").touch()
    out = tmp_path / "sites.tsv"
    calls = []

    def run(args):
        calls.append(args)
        assert args[0:2] == ["bcftools", "mpileup"]
        assert "--ignore-RG" in args
        assert args[-1:] == [str(bam)]
        assert args[args.index("-r") + 1] == "chr1:1-20"
        pileup = Path(args[args.index("-o") + 1])
        _vcf(pileup, [_row("chr1", 4, "G", "C", "DP=12;AD=8,4")])

    monkeypatch.setattr(discover, "_run", run)
    monkeypatch.setattr(discover, "_tool", lambda name: name)
    result = discover.discover_sites_from_cohort(
        reference, [bam, tmp_path / "not_selected.bam"], out,
        max_samples=1, threads=3, region="chr1:1-20", work_dir=tmp_path / "scratch",
    )
    assert len(calls) == 1
    assert result["input_samples"] == 1
    assert load_sites(out).ids == ["chr1_4"]

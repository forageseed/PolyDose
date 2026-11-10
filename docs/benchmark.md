# Benchmark standard

**English** | [中文](benchmark.zh-CN.md)

This page defines how PolyDose and other low-depth dosage callers are evaluated, and reports the first benchmark: autotetraploid alfalfa, chromosome 1. Any new species, panel or method should follow the same rules so that numbers stay comparable.

## 1. Where the standard comes from

Low-coverage genotype imputation in humans has a mature evaluation practice. We follow it and add what polyploid dosage needs.

| Practice | Source | Adopted here |
|---|---|---|
| Truth = high-coverage sequencing of the **same** individuals; low coverage made by **downsampling** those reads | QUILT (Davies et al. 2021), GLIMPSE2 (Rubinacci et al. 2023), low-pass benchmarks (e.g. Kim et al. 2021) | yes |
| Downsample per molecule, i.e. keep or drop both mates of a pair together | QUILT | yes (`samtools view -s`, which hashes the read name) |
| Ignore truth genotypes with low depth | QUILT (truth depth ≥ 6 in diploids) | yes, full depth ≥ 20 (tetraploid) |
| Remove the test individuals (and ideally their population) from the reference panel | QUILT, GLIMPSE2 | yes; relatedness checked per sample (§4.4) |
| Accuracy as squared Pearson r between imputed dosage and truth, pooled per allele-frequency bin | QUILT, GLIMPSE2 | yes (`r2`) |
| Non-reference discordance (NRD) | GLIMPSE / GLIMPSE2 | yes, extended to dosage (§3) |
| Stratify by allele frequency | all of the above | yes |

What changes for polyploids:

- **The truth itself is uncertain.** At about 30× a tetraploid has about 7.5 reads per allele copy, so dosage 2 is hard to separate from 1 or 3 even at full depth. Filtering truth by confidence removes these calls selectively: with posterior ≥ 0.99, only 1.5% of the remaining truth calls are dosage 2, against 15.7% at ≥ 0.90. Accuracy on a confidence-filtered truth is therefore inflated, and it favours methods that are good at homozygous calls. The standard reports metrics that do not depend on that filter (`soft`) or on the class mix (`bal`, per-class recall) next to the classical number.
- **The truth caller must not be one of the compared methods.** An earlier truth required agreement between the read ratio and updog. That is circular for the read-ratio baseline and keeps only the easy sites (69% of calls). The truth caller is now updog alone, run once on full depth, and no method under test is part of it.

## 2. Rules

1. **Samples.** Truth samples are sequenced deeply (≥ 25× at the SNPs for tetraploids; deeper is better). Split them into a tuning half and a test half. Tune parameters on the tuning half only, and report only the test half.
2. **Downsampling.** Use `samtools view -s SEED.FRACTION` on the full BAM, with the fraction set from the sample's median depth at the SNPs. Use the same subset for every method: FASTQ for k-mer tools, allele counts for alignment-based ones.
3. **Truth genotypes.** Call dosages on the full-depth reads with a single model-based caller that is independent of the compared methods: updog (`norm` prior), fitted per site across all samples. Keep a sample × site only if its full depth is ≥ 20.
4. **Panel.** Test samples must not be in the reference panel. Report per-sample accuracy so that a sample related to the panel shows up as an outlier.
5. **Sites.** Biallelic SNPs passing a site filter defined without looking at any method's output: depth between 0.5 and 1.6 × the sample median in every sample, which removes collapsed repeats. Report how many sample × site pairs have truth.
6. **Metrics.** Report all metrics in §3, per depth. Report runtime and peak memory with the same thread count.

## 3. Metrics

Let *d* be the truth dosage and *c* the called dosage. **Hard truth** is the set of truth calls with posterior ≥ 0.95.

| Name | Definition | Why |
|---|---|---|
| `soft` | mean over all truth sites of P_truth(*d* = *c*) | no confidence filter, so dosage 2 is not depleted. Until the full truth posterior is stored, it is approximated conservatively: credit = truth max posterior if *c* equals the truth mode, else 0 |
| `hard` | accuracy on hard truth | the classical number; comparable to earlier reports |
| `bal` | mean of the per-class recalls for *d* = 0…4 on hard truth | insensitive to the class mix |
| `het` | accuracy on hard-truth *d* ∈ {1, 2, 3} | the difficult part of the problem |
| `nrd` | mismatches / all pairs except *c* = *d* = 0, on hard truth | non-reference discordance, extended to dosage; hom-ref pairs would otherwise dominate |
| `rec0`…`rec4` | per-class recall on hard truth | shows the direction of errors |
| `r2_<bin>` | squared Pearson r between the method's dosage (posterior mean if available) and the truth posterior mean, pooled per minor-allele-frequency bin (< 5, 5–10, 10–20, 20–50%) | standard imputation metric; the posterior mean is the dosage most often used downstream (GWAS, genomic prediction) |
| calibration | observed accuracy per bin of the method's own posterior | whether a posterior filter such as pp ≥ 0.9 means what it says |
| `call_rate` | fraction of truth sites where the method gives a call | the read ratio cannot call sites with no reads |

## 4. Alfalfa chromosome 1

### 4.1 Data

- **Samples.** 36 short-read accessions of *M. sativa* (BGISEQ-500 or HiSeq X Ten), aligned with bwa-mem2 to ZM4 haplotype 2. Median depth at the SNPs is 30–34×. Even-index runs form the tuning half and odd-index runs the test half (18 runs).
- **SNPs.** 50,000 biallelic chr1 SNPs, sampled at random from those passing the depth mask. A legacy condition also required HiFi data at the SNP in at least 3 accessions; it will be dropped when the benchmark moves to all SNPs.
- **Panel.** 16 haplotypes: ZM4, ZM3, Bolivia and Msf, 4 haplotypes each, from phased T2T assemblies. None of the panel accessions is a test sample. One test sample (Zhongmu No.1) belongs to the same breeding series as ZM3 and ZM4; it is not an outlier (§4.4).
- **Downsampling.** Real read subsampling to 1, 2, 5 and 10× at the SNPs.

### 4.2 Truth

- Sample × site pairs with full depth ≥ 20: 885,540 (98.4%).
- Hard truth (posterior ≥ 0.95): 652,369 (73.7%). Class mix: *d* = 0 31.8%, 1 19.9%, 2 11.7%, 3 15.9%, 4 20.8%.
- Expected truth error (1 − max posterior): 5.7% over all truth sites, 0.75% on hard truth.

### 4.3 Results

Rows are sorted by depth, then method. PolyDose uses λ = 1e-4/bp and θ = 0.05.

| Depth | Method | soft | hard | bal | het | NRD | r² all | r² MAF 20–50% |
|---|---|---|---|---|---|---|---|---|
| 1× | read ratio¹ | 0.443 | 0.561 | 0.458 | 0.090 | 0.641 | 0.557 | 0.453 |
| 1× | varigraph 1.0.8 | 0.271 | 0.260 | 0.286 | 0.424 | 0.783 | 0.247 | 0.099 |
| 1× | varigraph `--poly-mix`² | 0.551 | 0.625 | 0.584 | 0.500 | 0.502 | 0.696 | 0.573 |
| 1× | **PolyDose** | **0.578** | **0.661** | **0.617** | 0.499 | **0.463** | **0.754** | **0.640** |
| 2× | read ratio¹ | 0.497 | 0.614 | 0.520 | 0.197 | 0.564 | 0.631 | 0.529 |
| 2× | varigraph 1.0.8 | 0.295 | 0.289 | 0.312 | 0.448 | 0.763 | 0.322 | 0.162 |
| 2× | varigraph `--poly-mix`² | 0.606 | 0.690 | 0.648 | 0.555 | 0.426 | 0.754 | 0.652 |
| 2× | **PolyDose** | **0.643** | **0.733** | **0.692** | **0.578** | **0.373** | **0.822** | **0.737** |
| 5× | read ratio | 0.627 | 0.737 | 0.671 | 0.455 | 0.384 | 0.801 | 0.727 |
| 5× | varigraph 1.0.8 | 0.353 | 0.362 | 0.374 | 0.491 | 0.711 | 0.472 | 0.315 |
| 5× | varigraph `--poly-mix`² | 0.673 | 0.767 | 0.725 | 0.633 | 0.329 | 0.815 | 0.736 |
| 5× | **PolyDose** | **0.739** | **0.837** | **0.805** | **0.721** | **0.234** | **0.901** | **0.852** |
| 10× | read ratio | 0.718 | 0.820 | 0.775 | 0.623 | 0.264 | 0.906 | 0.865 |
| 10× | varigraph 1.0.8 | 0.447 | 0.486 | 0.469 | 0.515 | 0.630 | 0.598 | 0.461 |
| 10× | varigraph `--poly-mix`² | 0.718 | 0.819 | 0.778 | 0.684 | 0.260 | 0.850 | 0.784 |
| 10× | **PolyDose** | **0.807** | **0.909** | **0.886** | **0.828** | **0.133** | **0.945** | **0.916** |

¹ The read ratio has no call at sites without reads; call rate is 0.66 at 1× and 0.88 at 2×.
² [JiaoLab2021/varigraph#23](https://github.com/JiaoLab2021/varigraph/pull/23), run on a dense 246k-SNP graph.

Per-class recall (hard truth), PolyDose:

| Depth | *d* = 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 1× | 0.841 | 0.519 | 0.479 | 0.490 | 0.755 |
| 2× | 0.897 | 0.596 | 0.550 | 0.577 | 0.838 |
| 5× | 0.953 | 0.748 | 0.677 | 0.719 | 0.926 |
| 10× | 0.986 | 0.852 | 0.787 | 0.827 | 0.976 |

### 4.4 Per-sample spread (PolyDose, hard truth)

| Depth | Mean | SD | Min | Max |
|---|---|---|---|---|
| 2× | 0.733 | 0.017 | 0.714 | 0.778 |
| 10× | 0.909 | 0.009 | 0.900 | 0.933 |

Zhongmu No.1 scores 0.725 at 2× and 0.906 at 10×, close to the mean. There is no sign that it gains from the related ZM3 and ZM4 haplotypes in the panel.

### 4.5 Development results (1× and 2×)

These runs are being developed, so the numbers will change. All of them use the same 18 test samples, the same downsampled reads and the same truth as §4.3. Allele counts come from kwin on the chr1 reads.

| Version | SNPs in HMM | hard | bal | het | NRD | r² all | rec0 | rec4 | Time / memory (18 samples) |
|---|---|---|---|---|---|---|---|---|---|
| Site-level, mpileup counts (§4.3) | 50k | 0.733 | 0.692 | 0.578 | 0.373 | 0.822 | 0.897 | 0.838 | — |
| Site-level, kwin counts | 50k | 0.727 | 0.686 | 0.575 | 0.380 | 0.815 | 0.885 | 0.833 | 5.5 min / 1.6 GB |
| Site-level, kwin counts | 281k | 0.753 | 0.709 | 0.588 | 0.349 | 0.828 | 0.915 | 0.881 | 30 min / 8.9 GB |
| **Read-level emission**, kwin fragments, e = 0.06 | 281k | **0.789** | **0.764** | **0.708** | **0.293** | **0.861** | 0.882 | 0.831 | 21 min / 9.1 GB |

What the rows show:
- **kwin counts lose almost nothing.** On the same 50k SNPs they are within 0.6 points of the mpileup counts.
- **More SNPs mostly help homozygous calls.** Going to all 281k SNPs raises *d* = 0 and 4 recall; heterozygous accuracy gains only 1 point.
- **Read-level emission is the larger step.** A fragment (read pair) covering several SNPs comes from one chromosome copy. Scoring the whole fragment against each copy, rather than each SNP separately, uses that phase information and counts every fragment once. Heterozygous accuracy rises from 0.588 to 0.708.
- **Fragments.** At 2× there are about 206k fragments per sample, covering 2.58 SNPs on average.

Calibration of the read-level run: calls with posterior 0.9–0.99 are correct 98.2% of the time, so its posteriors are conservative.

Open issue: homozygous recall is a little lower with read-level emission (rec0 0.882 vs 0.915). Combining the two emissions is the next step.

At 1×, same setup:

| Version | SNPs in HMM | hard | bal | het | NRD | r² all | rec0 | rec4 | Time / memory (18 samples) |
|---|---|---|---|---|---|---|---|---|---|
| Site-level, mpileup counts (§4.3) | 50k | 0.661 | 0.617 | 0.499 | 0.463 | 0.754 | 0.841 | 0.755 | — |
| Site-level, kwin counts | 50k | 0.657 | 0.614 | 0.500 | 0.466 | 0.750 | 0.831 | 0.750 | 5.5 min / 1.6 GB |
| Site-level, kwin counts | 281k | 0.691 | 0.641 | 0.500 | 0.429 | 0.770 | 0.884 | 0.833 | 30 min / 8.9 GB |
| **Read-level emission**, kwin fragments, e = 0.06 | 281k | **0.727** | **0.699** | **0.638** | **0.372** | **0.815** | 0.838 | 0.761 | 20 min / 9.1 GB |

Sensitivity to the read mismatch parameter at 2×: with e = 0.03, hard is 0.786, bal 0.763 and het 0.712, against 0.789, 0.764 and 0.708 with e = 0.06. The result does not depend on fine-tuning e.
Simple ensembling does not work. Averaging the posterior-mean dosages of the site-level (281k) and read-level runs and rounding gives 0.774 at 2× with equal weights and 0.778 with weight 0.7 on read-level, both below read-level alone (0.789). Rounding an averaged mean pulls calls toward the middle, so the two emissions have to be combined inside the model.

### 4.6 Known limitations of this truth

- **Shared reads.** Truth and test reads overlap: the low-depth subset is part of the full-depth reads. This is the standard design (QUILT, GLIMPSE2), but it slightly favours read-based methods over population-based ones. A stricter variant, with truth called from the reads left out of the subset, is planned.
- **Truth error.** On hard truth it is about 0.75%, so accuracies above about 0.99 cannot be resolved.
- **Approximate `soft`.** It is a conservative approximation until the full updog posterior is stored.
- **Scope.** One chromosome. The full-depth samples (about 30×) are themselves only moderately deep for a tetraploid; a deeper truth subset (≥ 60×) would sharpen dosage 2.

## 5. Reproducing

The evaluation script (`eval_v2.py`) will be added under `benchmarks/` together with the pipeline. Its inputs are the full-depth updog calls, the per-depth allele-count matrices and each method's output.

## References

- Davies RW et al. Rapid genotype imputation from sequence with reference panels. *Nat Genet* (2021).
- Rubinacci S et al. Imputation of low-coverage sequencing data from 150,119 UK Biobank genomes. *Nat Genet* (2023).
- Kim S et al. Evaluation of low-pass genome sequencing in polygenic risk score calculation for Parkinson's disease. *Hum Genomics* 15, 58 (2021).
- Gerard D et al. Genotyping polyploids from messy sequencing data. *Genetics* 210, 789–807 (2018).
- Li N, Stephens M. Modeling linkage disequilibrium and identifying recombination hotspots using single-nucleotide polymorphism data. *Genetics* 165, 2213–2233 (2003).

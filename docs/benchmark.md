# Benchmark standard

**English** | [中文](benchmark.zh-CN.md)

This page defines how PolyDose and other low-depth dosage callers are evaluated, and reports the first benchmark: autotetraploid alfalfa, chromosome 1. Any new species, panel or method should follow the same rules so that numbers stay comparable.

For standard WGS runs, the default remains binomial count likelihoods with fragment emissions when linked observations are available. Report explicit beta-binomial or depth-guard settings with the benchmark arm that uses them.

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
| Combined emission (read-level for fragments with ≥ 2 SNPs, site-level for the rest) | 281k | 0.789 | 0.765 | 0.709 | 0.293 | 0.861 | 0.883 | 0.831 | 14 min / 8.8 GB |

What the rows show:
- **kwin counts lose little when it sees only chr1 reads.** On the same 50k SNPs they are within 0.6 points of the mpileup counts. On whole-genome reads the loss is larger (§4.6).
- **More SNPs mostly help homozygous calls.** Going to all 281k SNPs raises *d* = 0 and 4 recall; heterozygous accuracy gains only 1 point.
- **Read-level emission is the larger step.** A fragment (read pair) covering several SNPs comes from one chromosome copy. Scoring the whole fragment against each copy, rather than each SNP separately, uses that phase information and counts every fragment once. Heterozygous accuracy rises from 0.588 to 0.708.
- **Fragments.** At 2× there are about 206k fragments per sample, covering 2.58 SNPs on average.

Calibration of the read-level run: calls with posterior 0.9–0.99 are correct 98.2% of the time, so its posteriors are conservative.

Homozygous recall is a little lower with read-level emission (rec0 0.882 vs 0.915). Combining the two emissions inside the model does not recover it: 42% of fragments cover one SNP, and moving them to the site-level emission changes hard accuracy by less than 0.001 at both depths. The emission is not what limits accuracy here (§4.7).

At 1×, same setup:

| Version | SNPs in HMM | hard | bal | het | NRD | r² all | rec0 | rec4 | Time / memory (18 samples) |
|---|---|---|---|---|---|---|---|---|---|
| Site-level, mpileup counts (§4.3) | 50k | 0.661 | 0.617 | 0.499 | 0.463 | 0.754 | 0.841 | 0.755 | — |
| Site-level, kwin counts | 50k | 0.657 | 0.614 | 0.500 | 0.466 | 0.750 | 0.831 | 0.750 | 5.5 min / 1.6 GB |
| Site-level, kwin counts | 281k | 0.691 | 0.641 | 0.500 | 0.429 | 0.770 | 0.884 | 0.833 | 30 min / 8.9 GB |
| **Read-level emission**, kwin fragments, e = 0.06 | 281k | **0.727** | **0.699** | **0.638** | **0.372** | **0.815** | 0.838 | 0.761 | 20 min / 9.1 GB |
| Combined emission | 281k | 0.728 | 0.700 | 0.638 | 0.371 | 0.815 | 0.839 | 0.762 | 13 min / 8.8 GB |

Sensitivity to the read mismatch parameter at 2×: with e = 0.03, hard is 0.786, bal 0.763 and het 0.712, against 0.789, 0.764 and 0.708 with e = 0.06. The result does not depend on fine-tuning e.
Simple ensembling does not work. Averaging the posterior-mean dosages of the site-level (281k) and read-level runs and rounding gives 0.774 at 2× with equal weights and 0.778 with weight 0.7 on read-level, both below read-level alone (0.789). Rounding an averaged mean pulls calls toward the middle, so the two emissions have to be combined inside the model.

### 4.6 Alignment-free counting on whole-genome reads

The kwin rows in §4.5 used only the reads that belong to chr1. Here kwin receives the whole-genome reads of each downsampled sample, as it would in practice, and the counts go into the same site-level HMM on the 50k SNPs.

| Depth | hard, align + mpileup | hard, kwin | bal, align | bal, kwin | rec0, align | rec0, kwin |
|---|---|---|---|---|---|---|
| 1× | 0.661 | 0.644 | 0.617 | 0.606 | 0.841 | 0.798 |
| 2× | 0.733 | 0.713 | 0.692 | 0.676 | 0.897 | 0.852 |
| 5× | 0.837 | 0.807 | 0.805 | 0.778 | 0.953 | 0.906 |
| 10× | 0.909 | 0.867 | 0.886 | 0.845 | 0.986 | 0.936 |

- **kwin is less accurate on whole-genome reads, and the gap grows with depth** (1.7 points at 1×, 4.2 at 10×). The loss is mostly in homozygous calls, so some reads from other chromosomes are being placed on chr1 SNPs. Heterozygous accuracy is unchanged at 1× and 2× (0.505 and 0.578 against 0.499 and 0.578).
- With chr1 reads only, the gap was 0.6 points (§4.5). The difference between the two is the cost of misplaced reads.

Cost of counting, 10× whole-genome reads, mean of 3 samples, 16 threads each:

| Pipeline | Wall time | CPU time | Peak memory |
|---|---|---|---|
| bwa-mem2 + sort + index + mpileup | 54.9 min | 13.5 h | 14.9 GB |
| kwin | 4.3 min | 0.5 h | 1.6 GB |

kwin is about 13 times faster in wall time and uses about a tenth of the memory.

**Where the misplaced reads come from, and a fix (kwin v2).** On the same 10× reads, at sample-sites that are clean homozygotes at full depth, a read of the other allele is a wrong read:

| Counter (6 test samples, 10×) | Depth at sites | Wrong reads, truth dosage 0 | Wrong reads, truth dosage 4 |
|---|---|---|---|
| align + mpileup | 10.5 | < 0.01% | < 0.01% |
| kwin v1 | 11.0 | 2.98% | 2.07% |
| kwin + decoy filter | 10.3 | 0.68% | 0.56% |
| **kwin v2: decoy filter + ≥ 2 anchor k-mers on the diagonal** | 10.3 | 0.57% | 0.46% |
| kwin + decoy + whole-read mismatch limit (≤ 14) | 8.1 | 0.22% | 0.19% |

- The wrong reads are systematic: 1% of the sites carry about two thirds of them and 5% carry nearly all; 85–90% of the sites never show one.
- v1 only required an anchor k-mer to be unique in the reference haplotype. The **decoy filter** also drops every anchor k-mer that occurs on a non-homologous sequence of any panel assembly (16 haplotypes), so paralogs that are missing or diverged in the reference haplotype can no longer anchor reads. It removes 2.7% of the anchor k-mers. The scan is done once (7.7 min, 7.2 GB) and cached.
- A limit on mismatches over the whole read removes more wrong reads but also a fifth to a third of all reads, and it weakens the heterozygous signal. Placement is ungapped, so reads with an indel are counted as full of mismatches; this option is not used.

Whole-genome reads, 18 test samples, site-level HMM on the 50k SNPs:

| Depth | hard, align + mpileup | hard, kwin v1 | hard, kwin v2 | rec0, align | rec0, v1 | rec0, v2 | het, align | het, v1 | het, v2 |
|---|---|---|---|---|---|---|---|---|---|
| 1× | 0.661 | 0.644 | **0.656** | 0.841 | 0.798 | 0.830 | 0.499 | 0.505 | 0.500 |
| 2× | 0.733 | 0.713 | **0.726** | 0.897 | 0.852 | 0.884 | 0.578 | 0.578 | 0.574 |
| 5× | 0.837 | 0.807 | **0.822** | 0.953 | 0.906 | 0.938 | 0.721 | 0.703 | 0.702 |
| 10× | 0.909 | 0.867 | **0.883** | 0.986 | 0.936 | 0.968 | 0.828 | 0.789 | 0.790 |

- **v2 closes about two thirds of the gap at 1× and 2×** (0.5 and 0.7 points left) **and a third to a half at 5× and 10×** (1.5 and 2.6 points left). The gain is in homozygous calls.
- **What is left at higher depth is in heterozygous calls**, which the filter does not change (0.790 against 0.828 at 10×). Its cause is not known yet.

### 4.7 Where the errors come from: the panel

To see whether the 16-haplotype panel limits accuracy, the HMM was run on the full-depth counts (about 30×) of the test samples, and each SNP was predicted from the panel path alone, leaving the reads at that SNP out. With deep data at every other SNP the path is as well determined as it can be, so a wrong leave-one-out call means that no mosaic of four panel haplotypes represents the sample at that SNP. Run time: 3 min, 3.2 GB.

- The panel explains **82.9%** of hard-truth genotypes (97.0% within one dose). By dosage 0–4: 0.895, 0.790, 0.748, 0.767, 0.858.
- Accuracy of the low-depth runs, split by whether the panel explains the genotype:

| Run | All | Panel explains | Panel does not explain | Share of errors at unexplained sites |
|---|---|---|---|---|
| Site-level 1× | 0.661 | 0.731 | 0.319 | 34% |
| Site-level 2× | 0.733 | 0.807 | 0.376 | 40% |
| Site-level 5× | 0.837 | 0.899 | 0.538 | 49% |
| Site-level 10× | 0.909 | 0.950 | 0.708 | 55% |
| Read-level 1× | 0.727 | 0.806 | 0.343 | 41% |
| Read-level 2× | 0.789 | 0.867 | 0.413 | 48% |

- **The panel is the main limit.** The 17% of genotypes it cannot explain produce 34–55% of all errors. Where it does explain the genotype, read-level emission already reaches 0.867 at 2×.
- This split overstates what a better panel would give, because the explained sites are also the easier ones. It does show that 0.85 at 2× needs a panel that covers the samples better, not more tuning of the emission.

### 4.8 Learning the panel from the cohort (EM), first trial

The panel is turned into a matrix q[t, k] = P(alt | haplotype k, SNP t). The 16 assembled haplotypes keep their alleles; their missing alleles (7.2% of the panel, previously fixed at 0.5) are learned, and extra founder haplotypes are added that start near the cohort allele frequency. Each EM iteration runs the PolyDose forward-backward on every sample, splits each read over the haplotypes in proportion to their expected usage, and updates q (the tetraploid analogue of STITCH). Six iterations, site-level emission, 50k SNPs, test samples scored at their real downsampled depth.

| Panel | Learned from | hard 1× | hard 2× | hard 5× | hard 10× | het 2× | rec0 2× | rec4 2× | Time / memory per process |
|---|---|---|---|---|---|---|---|---|---|
| 16 haplotypes, fixed (§4.3) | — | 0.661 | 0.733 | 0.837 | 0.909 | 0.578 | 0.897 | 0.838 | — |
| 16, missing alleles learned | 18 tune samples, full depth | 0.681 | 0.750 | 0.847 | 0.914 | 0.588 | 0.914 | 0.871 | 31 min / 3.2 GB |
| 16 + 4 new haplotypes | 18 tune samples, full depth | 0.690 | 0.757 | 0.853 | 0.919 | 0.588 | 0.926 | 0.885 | 74 min / 7.1 GB |
| 16 + 4 new haplotypes | all 36 samples at 2×, no truth | 0.682 | 0.736 | 0.842 | 0.914 | 0.538 | 0.929 | 0.893 | 68 min / 7.1 GB |

- **Learning the panel helps, but by 2–3 points, not the 13 the diagnostic in §4.7 left room for.** Most of the gain comes from filling in the missing panel alleles (+1.7 at 2×); four new haplotypes add 0.7.
- **The gain is in homozygous calls.** Heterozygous accuracy at 2× moves from 0.578 to 0.588 with deep learning data and falls to 0.538 when the panel is learned from 2× data alone.
- **36 samples are too few to learn founder haplotypes from low-depth reads.** After six iterations only 38–49% of the new haplotype entries are sharper than 0.1 / 0.9, and EM has not converged (mean change in q still 0.015).
- The test samples are not used when learning from the tune samples. The 2× cohort run uses the test reads but no truth.

### 4.9 Learned panel with read-level emission

The two improvements are put together. The panel is learned as in §4.8, but on all 281k chr1 SNPs, from the full-depth counts of the 18 tune samples (six EM iterations, site-level emission; 18% of the panel alleles are missing on these SNPs). The test samples are then called with read-level emission (§4.5), where a learned entry q replaces the 0/1 allele: a read that shows ALT has probability q(1 − e) + (1 − q)e. For speed and memory the chromosome is cut into six independent pieces; the control row shows that this changes nothing.

| Panel (281k SNPs, read-level emission, e = 0.06) | hard 1× | hard 2× | bal 2× | het 2× | NRD 2× | r² 2× | rec0 2× | rec4 2× | Learning | Calling, per depth |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 haplotypes, fixed (§4.5) | 0.727 | 0.789 | 0.764 | 0.708 | 0.293 | 0.861 | 0.882 | 0.831 | — | 21 min / 9.1 GB |
| Same, chromosome in six pieces (control) | 0.727 | 0.789 | 0.764 | 0.708 | 0.293 | 0.861 | 0.882 | 0.831 | — | 23 min / 2.5 GB |
| 16, missing alleles learned | 0.750 | 0.808 | 0.784 | 0.725 | 0.268 | 0.875 | 0.897 | 0.863 | 91 min / 1.7 GB | 11 min / 2.5 GB |
| **16 + 4 new haplotypes** | **0.761** | **0.819** | **0.794** | **0.733** | **0.255** | **0.884** | **0.908** | **0.877** | 171 min / 3.5 GB | 25 min / 3.6 GB |
| 16 + 4 new, 12 iterations | 0.764 | 0.822 | 0.797 | 0.736 | 0.251 | 0.886 | 0.910 | 0.882 | + 234 min / 3.5 GB | 39 min / 3.6 GB |
| 16 + 8 new (4 continued, 4 added; 8 more iterations) | 0.764 | 0.821 | 0.797 | 0.736 | 0.252 | 0.886 | 0.909 | 0.881 | + 317 min / 3.5 GB | 37 min / 3.5 GB |

Memory is per process (16–18 processes for learning, 9–18 for calling); the runs shared the machine, so times are upper bounds.

- **The two gains add up.** Learning the panel gives +3.0 points at 2× and +3.4 at 1× on top of read-level emission, about what it gave with site-level emission (§4.8).
- **Heterozygous calls improve too** (0.708 to 0.733 at 2×), unlike in §4.8.
- **New haplotypes help more on dense SNPs**: +1.1 points at 2×, against +0.7 on the 50k SNPs.
- **More EM iterations and more new haplotypes do not help.** Six more iterations add 0.3 points at 2× (mean change in q falls from 0.013 to 0.005). Eight new haplotypes instead of four give the same accuracy (0.821); only 41% of their entries become sharper than 0.1 / 0.9, against 52% with four. With 18 learning samples the panel is as good as this approach can make it.
- **0.82 is the best 2× result so far; the 0.85 target is 3 points away** and needs more samples to learn from, not more fitting on these.

### 4.10 A larger unphased cohort, and a panel with no assemblies

164 further alfalfa samples (in-house resequencing, unphased short reads, 11–24× raw depth relative to one haploid genome, about 4× per chromosome copy) were added to the 18 tune samples for learning. Their chr1 reads were realigned and counted exactly as for the other samples (mean 12 reads per site). They are used only for learning the panel; truth and test samples are unchanged. Two panels were learned from the 182 samples and used with read-level emission:

| Panel (281k SNPs, read-level emission) | Assemblies used | hard 1× | hard 2× | bal 2× | het 2× | NRD 2× | r² 2× | rec0 2× | rec4 2× | Learning | Calling, per depth |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 haplotypes, fixed (§4.5) | 16 | 0.727 | 0.789 | 0.764 | 0.708 | 0.293 | 0.861 | 0.882 | 0.831 | — | 21 min / 9.1 GB |
| 16 + 4 new, 18 samples, 12 iterations (§4.9) | 16 | 0.764 | 0.822 | 0.797 | 0.736 | 0.251 | 0.886 | 0.910 | 0.882 | see §4.9 | 39 min / 3.6 GB |
| **16 + 4 new, 182 samples**, 4 more iterations | 16 | **0.769** | **0.826** | **0.802** | **0.741** | **0.245** | **0.889** | 0.914 | 0.888 | 795 min / 2.3 GB | 20 min / 3.6 GB |
| **16 founder haplotypes learned from scratch, 182 samples**, 10 iterations | **none** | 0.746 | 0.809 | 0.777 | 0.690 | 0.270 | 0.882 | **0.928** | **0.902** | 817 min / 1.3 GB | 8 min / 2.4 GB |

Memory is per process (36 processes for learning, 18 for calling); the two learning runs shared the machine with other jobs.

- **A panel learned only from unphased short reads works.** With no assembly at all, 16 founder haplotypes learned from 182 samples reach 0.809 at 2×, above the 16 assembled haplotypes used as they are (0.789). Homozygous calls are better (rec0 0.928 against 0.882), heterozygous calls a little worse (0.690 against 0.708).
- **Adding 164 samples to the assembled panel gives another 0.5 points** (0.822 to 0.826). After four iterations 59% of the new-haplotype entries are sharper than 0.1 / 0.9, against 52% with 18 samples.
- **The learned-from-scratch panel is not converged** after ten iterations (56% of entries sharp, mean change in q 0.010), so its numbers are a lower bound.
- These 164 samples are shallow for a tetraploid. Whether deeper samples (60× and more) teach the panel better is not tested here.
- **0.826 is the best 2× result so far.**

### 4.11 Cohort LD on top of the HMM (first look)

polyRAD's LD step fails on 18 samples at 2× because it estimates LD from the low-depth samples themselves (hard accuracy 0.408 with it, 0.525 without, on the same counts). Here LD is estimated in the 182 learning samples instead: dosage estimates 4·alt/depth, with their sampling variance removed from the variances (reliability correction, as in LD estimation for polyploids from uncertain genotypes). For each evaluation SNP, the 20 SNPs within ±50 kb in strongest LD give a linear predictor of its dosage; on a test sample the predictor is fed the PolyDose posterior means of those SNPs. The prediction is combined with the PolyDose call by a two-parameter log-linear model, fitted by 2-fold cross-validation over the 18 test samples. The control is the same model without the LD term.

| 2×, learned panel + read-level emission (§4.10, 0.826) | hard | het |
|---|---|---|
| PolyDose calls as they are | 0.826 | 0.741 |
| LD predictor alone (neighbours only, no reads at the SNP) | 0.797 | — |
| Combination without class offsets: control → with LD | 0.823 → 0.826 | 0.742 → **0.753** |
| Combination with class offsets: control → with LD | 0.832 → **0.839** | 0.712 → 0.727 |

- **Cohort LD adds a little: about 1 point**, either in heterozygous accuracy (no class offsets) or in hard accuracy (with class offsets, which move calls toward homozygotes and cost heterozygous accuracy). At 1× the picture is the same (het 0.667 to 0.685 without offsets).
- **Most of the LD information is already in the HMM**: neighbours alone predict the genotype with 0.797 accuracy, close to the full call.
- This is a post-hoc test. PolyDose's posterior was rebuilt from the call, its probability and the posterior mean, which loses information (the control without offsets is 0.3 points below the original calls), and the weights were fitted on test samples by cross-validation. A proper version would put the LD term inside the model. Run time: 6 min, 1.4 GB.

**The LD term inside the model.** The predictor was computed for all 280,735 SNPs (39 s, 1.7 GB). Sites whose neighbours are nearly collinear get unstable weights (sum of absolute weights above 10; predictions as far as −508 and 364) and are given no LD term; 91.4% of the SNPs keep one, and the prediction m is clipped to 0–4. The term is F(d) = exp(−β (d − m)² / (2 (v + 0.1))), v being the residual variance of the predictor, and m uses the posterior means of a first pass without LD. Mode A multiplies it into the dosage step only, so the haplotype path is unchanged and β = 0 is the original model; mode B also uses it as an emission factor of the state, so it can move the path. Full posteriors, no rebuilding.

| 2×, 18 test samples | β | hard | het | recall of dosage 0 / 4 |
|---|---|---|---|---|
| original calls (= mode A, β 0) | 0 | 0.8263 | 0.7408 | 0.914 / 0.888 |
| A: dosage step | 0.3 | 0.8270 | 0.7513 | 0.907 / 0.878 |
| A | 0.6 | 0.8269 | 0.7570 | 0.902 / 0.872 |
| A | 1 | 0.8250 | 0.7604 | 0.896 / 0.865 |
| A | 1.5 | 0.8221 | 0.7616 | 0.889 / 0.858 |
| B: also emission | 0.15 | 0.8269 | 0.7516 | 0.907 / 0.878 |
| B | 0.3 | 0.8267 | 0.7569 | 0.902 / 0.871 |
| B | 0.6 | 0.8255 | 0.7612 | 0.896 / 0.865 |

- **Heterozygous accuracy rises by about 2 points, hard accuracy does not move.** With β chosen on the other half of the test samples: het 0.739 → 0.760 (A) and 0.760 (B), mean per sample; hard 0.826 → 0.826 (A) and 0.827 (B). The LD term turns some true homozygotes into heterozygotes, which cancels the gain.
- **Letting LD move the path adds nothing**: B at β is the same as A at 2β, within 0.001. The LD predictor is built from the first pass of the same model, so it carries little that the path does not already have.
- **Inside the model is slightly better than post-hoc** (het 0.760 against 0.753), but cohort LD remains worth 1–2 points of heterozygous accuracy and nothing on hard accuracy. 0.826 stays the best 2× hard result.
- Each run: 114–122 min wall on a heavily loaded server (load above 300), 18 processes, 3.6 GB peak per process. A first run without the stability rule gave invalid values at 715 of 5.05 million cells in mode A and on every site in mode B; those numbers are discarded.

### 4.12 Known limitations of this truth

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

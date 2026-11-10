# PolyDose

**English** | [中文](README.zh-CN.md)

**Haplotype-aware allele dosage calling for autopolyploids from low-depth sequencing.**

PolyDose estimates SNP allele dosage (0–4 for a tetraploid) from low-coverage (1–10×) short reads by modelling each sample as a mosaic of haplotypes from a phased reference panel. Per-site callers such as updog or a read ratio see only the reads at one site. A haplotype segment is shared by many neighbouring sites, so PolyDose pools their reads, which is where most of its gain at low depth comes from.

> Status: research prototype. It has been validated on one chromosome of autotetraploid alfalfa (*Medicago sativa*). Interfaces and file formats will change.

## How it works

1. **Reference panel.** Phased haplotype assemblies (for example 4 tetraploid T2T assemblies × 4 haplotypes = 16) are aligned to a reference, and each haplotype's allele (0/1/missing) is read out at every candidate SNP.
2. **Allele counts.** For each sample, PolyDose needs ref/alt read counts at the candidate SNPs. They can come from:
   - an existing alignment (`bcftools mpileup -a AD`), or
   - **kwin**, an alignment-free counter. kwin anchors reads with genome-unique k-mers taken from the reference and the panel haplotypes, then checks only a ±15 bp window around each SNP. Known neighbouring variants and indels elsewhere in the read therefore do not cause the read to be rejected.
3. **Polyploid Li–Stephens HMM.**
   - **Hidden state:** a multiset of *P* panel haplotypes (*P* = ploidy, sampled with replacement): C(H+P−1, P) states, e.g. 3,876 for H = 16, P = 4.
   - **Transitions:** between adjacent SNPs one copy may switch to another haplotype, with rate λ per bp. A small uniform jump is added for robustness. The cost is linear in the number of states.
   - **Emission:** each copy may differ from the haplotype it copies with probability θ. This gives a distribution over the true dosage *d*, which is combined with a binomial read likelihood on *d/P* that includes a sequencing error term.
   - **Output:** forward–backward gives, per site, the posterior over dosage, the maximum-posterior call, the posterior probability (for filtering) and the posterior mean dosage (for GWAS or genomic prediction).

PolyDose needs no pedigree, no prior genotype calls and no per-site allele-bias fit.

## Preliminary results

Data: alfalfa, chromosome 1, 50,000 SNPs, 16-haplotype panel, 18 held-out samples (620,448 sample × site calls).

- **Downsampling.** Reads were really downsampled from the same libraries.
- **Truth.** The same sample at full depth (~30×), using sites where three per-site callers agree with high posterior. This truth covers only about 70% of sites, mostly the easier ones, so absolute accuracies are optimistic. The ranking of methods is the more reliable result.

Exact dosage accuracy (0–4):

| Depth | PolyDose | varigraph 1.0.8 | varigraph + our polyploid fixes¹ | Read ratio² |
|---|---|---|---|---|
| 1× | **0.673** | 0.251 | 0.636 | 0.591 |
| 2× | **0.746** | 0.281 | 0.702 | 0.642 |
| 5× | **0.850** | 0.355 | 0.780 | 0.760 |
| 10× | **0.922** | 0.486 | 0.834 | 0.842 |

¹ [JiaoLab2021/varigraph#23](https://github.com/JiaoLab2021/varigraph/pull/23)
² Scored only at sites with at least one read: 66% of sites at 1× and 88% at 2×.

Other results:
- At 10×, heterozygous sites (dosage 1–3) are called correctly 0.846 of the time.
- Keeping only calls with posterior ≥ 0.9 gives 0.986 accuracy at 10×, with 71% of calls retained.
- Runtime is a few minutes and about 3 GB of memory for 18 samples per depth.

## Roadmap

- [ ] Clean command-line tools: `polydose panel`, `kwin`, `polydose call`, with VCF in and out
- [ ] Denser SNP sets (all known SNPs instead of a subset)
- [ ] Read-level emission: reads that span several SNPs carry phase information
- [ ] Whole-genome runs and ploidy 6 and 8
- [ ] Larger panels: pre-select candidate haplotypes per region
- [ ] Benchmarks on more species and panels

## Related work

- **Model.** Li & Stephens haplotype copying model (2003). Diploid low-coverage imputation tools such as QUILT and GLIMPSE2 build on the same idea.
- **Polyploid haplotype HMMs.** MAPpoly, polyqtlR and PolyOrigin require F1 or multiparental pedigrees.
- **Per-site dosage callers.** updog, polyRAD and fitPoly call dosage one site at a time.
- **k-mer graph genotyper.** varigraph.

## Citation

Manuscript in preparation.

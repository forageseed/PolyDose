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

PolyDose needs no pedigree, no prior genotype calls and no per-site allele-bias fit. Flowchart of the whole pipeline: [docs/workflow.md](docs/workflow.md). Full model: [docs/method.md](docs/method.md).

## Preliminary results

Data and truth:
- Alfalfa chromosome 1, 50,000 SNPs, a 16-haplotype panel and 18 held-out samples.
- Reads were really downsampled from the same libraries.
- Truth is updog on the same samples at full depth (~30×), and is independent of every compared method. The full evaluation standard is in [docs/benchmark.md](docs/benchmark.md). Check of that truth against a second caller (DeepCaller), and the effect of panel size: [docs/truth-check.md](docs/truth-check.md).

Dosage accuracy (0–4) on truth calls with posterior ≥ 0.95. Balanced accuracy, the mean recall over dosage classes, is in parentheses:

| Depth | PolyDose | varigraph 1.0.8 | varigraph + our polyploid fixes¹ | Read ratio² |
|---|---|---|---|---|
| 1× | **0.661** (0.617) | 0.260 (0.286) | 0.625 (0.584) | 0.561 (0.458) |
| 2× | **0.733** (0.692) | 0.289 (0.312) | 0.690 (0.648) | 0.614 (0.520) |
| 5× | **0.837** (0.805) | 0.362 (0.374) | 0.767 (0.725) | 0.737 (0.671) |
| 10× | **0.909** (0.886) | 0.486 (0.469) | 0.819 (0.778) | 0.820 (0.775) |

¹ [JiaoLab2021/varigraph#23](https://github.com/JiaoLab2021/varigraph/pull/23)
² Scored only at sites with at least one read: 66% of sites at 1× and 88% at 2×.

Other results:
- Dosage r² against truth at 2× is 0.82 for PolyDose and 0.63 for the read ratio.
- At 10×, heterozygous sites (dosage 1–3) are called correctly 0.828 of the time.
- Runtime is a few minutes and about 3 GB of memory for 18 samples per depth.

## Quick start (CLI)

Build `kwin` (requires Rust toolchain) and install the `polydose` Python package (optionally via `environment.yml`, or `environment-bench.yml` for full benchmark tools):

```bash
# Optional conda setup:
# conda env create -f environment.yml && conda activate polydose

cargo build --release --manifest-path kwin/Cargo.toml
pip install -e .
```

Try default fragment-based calling on the bundled 100-SNP example. [Example data](examples/tiny_tetraploid/README.md)

```bash
polydose run \
  --ref examples/tiny_tetraploid/ref.fa \
  --sites examples/tiny_tetraploid/sites.tsv \
  --panel examples/tiny_tetraploid/panel.tsv \
  --samplesheet examples/tiny_tetraploid/samples.tsv \
  --work-dir work_tiny \
  --out work_tiny/cohort.vcf.gz \
  --ploidy 4 \
  --em-mode fixed \
  --threads 2 \
  --jobs 1 \
  --kwin-threads 2
```

End-to-end joint calling from paired-end FASTQ (`samples.tsv` with `sample`, `fq1`, `fq2`):

```bash
# 1. Optional: extract panel and sites from a phased VCF
polydose panel panel_phased.vcf.gz ref_panel

# 2. End-to-end FASTQ -> kwin -> chunked cohort EM -> multi-sample VCF
polydose run --ref ref.fa --sites ref_panel.sites.tsv --panel ref_panel.panel.tsv \
  --samplesheet samples.tsv --work-dir work/ --out cohort.vcf.gz --ploidy 4 --threads 8

# Or run step by step (count -> learn -> call), including assembly-free denovo EM:
polydose count --ref ref.fa --sites sites.tsv --samplesheet samples.tsv --cache-dir work/cache --jobs 4 --kwin-threads 4
polydose learn --sites sites.tsv --samplesheet samples.tsv --cache-dir work/cache --mode denovo --k-founders 16 --out work/q.tsv --threads 8
polydose call --ref ref.fa --sites sites.tsv --samplesheet samples.tsv --cache-dir work/cache --q work/q.tsv --out cohort.vcf.gz --threads 8
```

VCF records emit cohort `INFO` (`NS`, `DP`, `AC`, `AN`, `AF`, `DR2`) and per-sample `FORMAT` (`GT:DS:GP:MP:AD:DP`).

## Roadmap

- [x] Clean command-line tools (`polydose panel`, `count`, `learn`, `call`, `run`) with FASTQ input and multi-sample VCF output
- [x] Denser SNP sets (all known SNPs instead of a subset)
- [x] Read-level emission: reads that span several SNPs carry phase information (prototype: accuracy 0.661 → 0.727 at 1× and 0.733 → 0.789 at 2×, see [docs/benchmark.md](docs/benchmark.md#45-development-results-1-and-2))
- [ ] Whole-genome benchmarks and ploidy 6 and 8 validation (multi-chromosome `kwin` and arbitrary ploidy `--ploidy` implemented)
- [ ] Larger panels: pre-select candidate haplotypes per region
- [ ] Benchmarks on more species and panels

## Related work

- **Model.** Li & Stephens haplotype copying model (2003). Diploid low-coverage imputation tools such as QUILT and GLIMPSE2 build on the same idea.
- **Polyploid haplotype HMMs.** MAPpoly, polyqtlR and PolyOrigin require F1 or multiparental pedigrees.
- **Per-site dosage callers.** updog, polyRAD and fitPoly call dosage one site at a time.
- **k-mer graph genotyper.** varigraph.

## Citation

Manuscript in preparation.

## License

MIT License. See [LICENSE](LICENSE).

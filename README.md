# PolyDose

**English** | [中文](README.zh-CN.md)

**Haplotype-aware SNP and structural variant allele dosage calling for autopolyploids from low-depth sequencing.**

PolyDose estimates allele dosage (`0`–`P` for ploidy *P*) from low-coverage (1–10×) short reads by modelling each sample as a mosaic of haplotypes from a phased reference panel—or from founder haplotypes learned directly from an unphased cohort via EM. Per-site callers such as updog or a read ratio see only the reads at one site. A haplotype segment is shared by many neighbouring sites, so PolyDose pools their reads and fragment-level phase information, which is where most of its gain at low depth comes from.

> Status: active research prototype. Real-data accuracy benchmarks currently cover autotetraploid alfalfa (*Medicago sativa*) chromosome 1; the native Rust HMM engine, large-panel preselection, 6×/8× beam pruning, robust count emissions, and DEL/INS joint calling are implemented and verified on synthetic cohorts, with real whole-genome and multi-species benchmarks pending.

## How it works

1. **Reference panel (or assembly-free EM).** Phased haplotype assemblies or a phased VCF (`polydose panel`) provide a SNP × haplotype matrix (0/1/missing). When an unphased cohort is available, chunked cohort EM can impute missing entries, add new founder haplotypes (`augment`), or learn a panel from scratch without assemblies (`denovo`).
2. **Alignment-free allele & SV breakpoint counts (`kwin`).** PolyDose accepts counts from existing alignments (`bcftools mpileup -a AD`) or runs **kwin**, an alignment-free Rust counter:
   - For SNPs, `kwin` anchors reads using genome-unique k-mers (with optional pan-genome decoy filtering) and checks only a ±15 bp local window around each SNP, avoiding reference bias from neighbouring variants or indels. Multi-SNP fragments are cached for read-level phase emission.
   - For deletions and insertions (`kwin sv`), `kwin` tallies tolerant breakpoint matches across left/right reference and alternate junction windows.
3. **Polyploid Li–Stephens HMM (`rust_hmm` + Python).**
   - **Hidden state:** a multiset of *P* panel haplotypes (sampled with replacement): C(H+P−1, P) states, e.g. 3,876 for H = 16, P = 4.
   - **Exact native engine & scaling:** `rust_hmm` uses a structured single-copy transition over *(P−1)*-copy remainder groups and checkpointed forward passes; for large panels or high ploidy, window-level haplotype preselection (`--max-panel-haps`) and active-state beam pruning (`--beam-max-states`) keep memory and runtime bounded.
   - **Emission & depth guard:** supports fragment/read-level phase emission and site-level binomial or Beta-Binomial emissions (with optional `--ref-bias`, parameter estimation, and `--max-depth-ratio` repeat protection).
   - **Joint SV calling & output:** attaches DEL/INS loci to their nearest SNP's copy-state posterior, optionally refines noisy SV carrier panels via cohort EM (`--sv-em`), and streams a joint multi-sample VCF with maximum-posterior calls, posterior probabilities, and posterior mean dosages (for GWAS and genomic prediction).

PolyDose needs no pedigree and no prior genotype calls. Pipeline overview: [docs/workflow.md](docs/workflow.md). Full model: [docs/method.md](docs/method.md). Advanced options (native engine, large panels, emissions, SVs): [docs/algorithm-options.md](docs/algorithm-options.md).

## Preliminary results (alfalfa chr1)

Data and truth:
- Alfalfa chromosome 1, 50,000 SNPs (and dense 281k SNPs below), a 16-haplotype panel and 18 held-out samples.
- Reads were really downsampled from the same libraries.
- Truth is updog on the same samples at full depth (~30×), independent of every compared method. Evaluation standard: [docs/benchmark.md](docs/benchmark.md). Truth check against DeepCaller and panel-size tests: [docs/truth-check.md](docs/truth-check.md). Deletion feasibility: [docs/sv-feasibility.md](docs/sv-feasibility.md).

Dosage accuracy (0–4) on 50k SNPs with site-level emission (truth posterior ≥ 0.95; balanced accuracy in parentheses):

| Depth | PolyDose | varigraph 1.0.8 | varigraph + our polyploid fixes¹ | Read ratio² |
|---|---|---|---|---|
| 1× | **0.661** (0.617) | 0.260 (0.286) | 0.625 (0.584) | 0.561 (0.458) |
| 2× | **0.733** (0.692) | 0.289 (0.312) | 0.690 (0.648) | 0.614 (0.520) |
| 5× | **0.837** (0.805) | 0.362 (0.374) | 0.767 (0.725) | 0.737 (0.671) |
| 10× | **0.909** (0.886) | 0.486 (0.469) | 0.819 (0.778) | 0.820 (0.775) |

¹ [JiaoLab2021/varigraph#23](https://github.com/JiaoLab2021/varigraph/pull/23)
² Scored only at sites with at least one read: 66% of sites at 1× and 88% at 2×.

Further alfalfa chr1 results (see [docs/benchmark.md](docs/benchmark.md) and [docs/sv-feasibility.md](docs/sv-feasibility.md)):
- **Dense SNPs (281k) + read-level emission + cohort EM (`16 + 4` panel, 182 learning samples):** 2× hard accuracy **0.826**, het accuracy **0.741**, dosage $r^2$ **0.889** (1× hard **0.769**).
- **Assembly-free `denovo` EM (16 founders learned from 182 unphased short-read samples, no assemblies):** 2× hard accuracy **0.809**, dosage $r^2$ **0.882**.
- **Deletions (SV) at 2× (`ride + reads + SV EM`):** hard accuracy **0.929**, het accuracy **0.596** (over 2× the per-site baseline `0.285`).

## Quick start (CLI)

Build both Rust crates (`kwin` counter and `rust_hmm` native HMM engine) and install the `polydose` Python package (optionally via [environment.yml](environment.yml), or [environment-bench.yml](environment-bench.yml) for full benchmark tools):

```bash
# Optional conda setup:
# conda env create -f environment.yml && conda activate polydose

cargo build --locked --release --manifest-path kwin/Cargo.toml
cargo build --locked --release --manifest-path rust_hmm/Cargo.toml
pip install -e .
```

Try default fragment-based calling on the bundled 100-SNP example ([examples/tiny_tetraploid](examples/tiny_tetraploid/README.md)):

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

End-to-end and modular workflows from paired-end FASTQ (`samples.tsv` with `sample`, `fq1`, `fq2`):

```bash
# 1. Optional: extract panel and sites from a phased VCF
polydose panel panel_phased.vcf.gz ref_panel

# 2. End-to-end FASTQ -> kwin -> chunked cohort EM -> multi-sample VCF (uses rust_hmm automatically)
polydose run --ref ref.fa --sites ref_panel.sites.tsv --panel ref_panel.panel.tsv \
  --samplesheet samples.tsv --work-dir work/ --out cohort.vcf.gz --ploidy 4 --threads 8

# 3. Step-by-step (count -> learn -> call), including assembly-free denovo EM
polydose count --ref ref.fa --sites sites.tsv --samplesheet samples.tsv --cache-dir work/cache --jobs 4 --kwin-threads 4
polydose learn --sites sites.tsv --samplesheet samples.tsv --cache-dir work/cache --mode denovo --k-founders 16 --out work/q.tsv --threads 8
polydose call --ref ref.fa --sites sites.tsv --samplesheet samples.tsv --cache-dir work/cache --q work/q.tsv --out cohort.vcf.gz --threads 8

# 4. Large panels / high ploidy (window haplotype preselection + active-state beam pruning)
polydose run --ref ref.fa --sites sites.tsv --panel large_panel.tsv --samplesheet samples.tsv \
  --work-dir work_6x/ --out cohort_6x.vcf.gz --ploidy 6 --max-panel-haps 16 --beam-max-states 4096

# 5. Overdispersed counts & repeat depth guard (keeps fragment phase for normal-depth SNPs)
polydose run --ref ref.fa --sites sites.tsv --panel panel.tsv --samplesheet samples.tsv \
  --work-dir work_robust/ --out cohort_robust.vcf.gz --emission betabinom --estimate-emission --max-depth-ratio 2.0

# 6. Joint SNP + DEL/INS structural variant calling
polydose run --ref ref.fa --sites sites.tsv --panel panel.tsv --samplesheet samples.tsv \
  --sv-sites sv.tsv --sv-panel sv_carriers.tsv --sv-em all \
  --work-dir work_sv/ --out cohort_joint.vcf.gz

# 7. Only a linear reference plus a few HiFi/ONT samples: whatshap polyphase or flopp -> panel -> call
whatshap polyphase --ploidy 4 --reference ref.fa -o lr_phased.vcf hifi_calls.vcf.gz hifi.bam
polydose panel lr_phased.vcf lr_panel          # FORMAT/PS detected: also writes lr_panel.phase_blocks.{tsv,json}
polydose panel hifi_calls.vcf.gz lr_flopp --flopp S1=S1.flopp.txt --flopp-max-gap 20000
polydose call --sites lr_panel.sites.tsv --panel lr_panel.panel.tsv --samplesheet samples.tsv \
  --cache-dir work/cache --out cohort_lr.vcf.gz   # optional: --break-rho 0.25 at phase-block breaks
```

With block-phased input, heterozygous genotypes outside a phase block (or in blocks with fewer than `--min-block-sites` hets or shorter than `--min-block-bp`) become missing, while unphased homozygous genotypes are kept. Graph VCFs from PGGB / Minigraph-Cactus normally do not declare `FORMAT/PS` and keep the previous conversion; force either path with `--phase-blocks on|off`. `--break-rho` is off by default: on a 3 Mb alfalfa window with four HiFi samples it did not change accuracy, because the per-site switch rate is already high at block scale.

VCF records emit cohort `INFO` (`NS`, `DP`, `AC`, `AN`, `AF`, `DR2`, plus `SVTYPE`, `END`, `SVLEN` when SV calling is enabled) and per-sample `FORMAT` (`GT:DS:GP:MP:AD:DP`). See [docs/algorithm-options.md](docs/algorithm-options.md) for full parameter details.

## Roadmap

- [x] Clean command-line tools (`polydose panel`, `count`, `learn`, `call`, `run`) with FASTQ input and joint multi-sample VCF output
- [x] Denser SNP sets and read-level fragment emission
- [x] Native Rust HMM engine (`rust_hmm`) with structured single-copy transitions and checkpointed memory
- [x] Large-panel window haplotype preselection (`--max-panel-haps`) and high-ploidy beam pruning (`--beam-max-states`, verified on synthetic 6×/8×)
- [x] Optional Beta-Binomial overdispersion, high-depth repeat protection, and DEL/INS breakpoint counting + joint SV calling (`kwin sv`, `--sv-sites`, `--sv-em`)
- [ ] Real whole-genome benchmarks on alfalfa and real 6×/8× multi-species datasets
- [ ] Downstream GWAS and genomic prediction benchmarks at 1–2× vs full depth

## Related work

- **Model.** Li & Stephens haplotype copying model (2003). Diploid low-coverage imputation tools such as STITCH, QUILT and GLIMPSE2 build on the same idea.
- **Polyploid haplotype HMMs.** MAPpoly, polyqtlR and PolyOrigin require F1 or multiparental pedigrees.
- **Per-site dosage callers.** updog, polyRAD and fitPoly call dosage one site at a time.
- **k-mer graph genotyper.** varigraph.

## Citation

Manuscript in preparation.

## License

MIT License. See [LICENSE](LICENSE).

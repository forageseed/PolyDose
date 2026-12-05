# Workflow

**English** | [中文](workflow.zh-CN.md)

PolyDose has three steps: prepare the panel, count reads, and call dosage with the HMM. The panel is prepared once; every new sample then goes through the last two steps only.

```mermaid
flowchart TD
    subgraph IN["Inputs"]
        REF["Reference genome<br/>+ candidate SNP sites"]
        ASM["Phased haplotype assemblies<br/>(optional, e.g. 4 tetraploids × 4 = 16)"]
        VCF["or a phased VCF<br/>(PGGB, Minigraph-Cactus, ...)"]
        COH["Unphased cohort short reads<br/>(optional, tens to hundreds of samples)"]
        SMP["Low-depth short reads of the sample<br/>(1–10×)"]
    end

    subgraph P["Step 1: panel (once)"]
        P1["Align haplotypes to the reference<br/>minimap2"]
        P2["SNP × haplotype matrix<br/>0 / 1 / missing"]
        P3["Allele counts of the cohort samples"]
        P4["Cohort EM panel learning<br/>fills missing alleles, adds new haplotypes"]
        P5["Panel q<br/>probability that each haplotype<br/>carries ALT at each SNP"]
    end

    subgraph C["Step 2: read counting (per sample)"]
        C1["Alignment route<br/>bwa-mem2 + bcftools mpileup"]
        C2["Alignment-free route, kwin<br/>unique k-mer anchors + decoy filter<br/>+ local window check at the SNP"]
        C3["For every read: REF or ALT<br/>at each SNP it covers"]
    end

    subgraph M["Step 3: polyploid Li–Stephens HMM (per sample)"]
        M1["Hidden state: P panel haplotypes<br/>(with replacement; 3,876 states for 16, tetraploid)"]
        M2["Read-level emission<br/>a read over several SNPs keeps their linkage"]
        M3["Transition: between adjacent SNPs<br/>one copy may switch haplotype"]
        M4["Forward–backward"]
        M5["Cohort LD term (optional)"]
    end

    subgraph OUT["Output (per sample, per SNP)"]
        O1["Posterior over dosage 0–P"]
        O2["Call + maximum posterior<br/>(for filtering)"]
        O3["Posterior mean dosage<br/>(for GWAS, genomic prediction)"]
    end

    ASM --> P1 --> P2 --> P4
    VCF -- "polydose panel" --> P2
    REF --> P1
    COH --> P3 --> P4
    P2 -. "used as is without a cohort" .-> P5
    P4 --> P5
    SMP --> C1 --> C3
    SMP --> C2 --> C3
    REF --> C1
    P2 -. "provides k-mers" .-> C2
    P5 --> M1
    C3 --> M2
    M1 --> M4
    M2 --> M4
    M3 --> M4
    M4 --> M5 --> O1
    O1 --> O2
    O1 --> O3
```

## What each step does

| Step | Input | Output | Notes |
|---|---|---|---|
| Panel: read out from assemblies | phased assemblies, reference, candidate SNPs | SNP × haplotype matrix of 0/1/missing | see [method §2](method.md) |
| Panel: cohort EM learning | that matrix (may be absent), allele counts of an unphased cohort | panel q | known alleles stay fixed (`augment`); or all haplotypes learned from scratch (`denovo`) |
| Counting: alignment route | reads, reference | per-read observations at SNPs | most accurate, needs whole-genome alignment |
| Counting: kwin / kwin sv | reads, k-mer index or SV breakpoint table | SNP counts/fragments and DEL/INS breakpoint counts | no alignment, scans raw FASTQ |
| HMM calling | panel q, read observations or counts | dosage posterior, call, posterior mean | uses `rust_hmm` exact engine, with window preselection and beam pruning for large panels / high ploidy; see [algorithm-options.md](algorithm-options.md) |
| SV joint calling (optional) | anchor SNP state posteriors, SV breakpoint counts, carrier matrix | DEL/INS dosage posteriors in the joint VCF | refines noisy SV carrier panels via `sv-em` |
| Cohort LD term | allele counts of the learning cohort, posterior means of a first pass | adjusted dosage posterior | optional; a small gain at heterozygous sites only |

## Three ways to get a panel

| What is available | How the panel is built | Accuracy at 2× (alfalfa chromosome 1) |
|---|---|---|
| Phased assemblies only | the 16 assembled haplotypes as they are | 0.789 |
| Phased assemblies + unphased cohort | assembled haplotypes fixed, EM fills missing alleles and adds 4 haplotypes | **0.826** |
| Unphased cohort only, no assemblies | all 16 haplotypes learned by EM | 0.809 |

These are for 18 test samples, 281k SNPs, read-level emission and the alignment route; the evaluation standard is in [benchmark.md](benchmark.md).

## Status of each part

| Part | Status |
|---|---|
| Panel read-out, alignment-route counting, HMM calling, read-level emission | validated on alfalfa chromosome 1 |
| Cohort EM panel learning (`augment`, `relearn`, `denovo`) | validated on alfalfa chromosome 1 (`polydose learn` / `run`) |
| `kwin` alignment-free SNP counting | validated on alfalfa chromosome 1; 0.5–2.6 points below the alignment route on whole-genome reads |
| Native `rust_hmm` engine, large-panel preselection, 6×/8× beam pruning, Beta-Binomial & depth guard | implemented in CLI and verified on synthetic cohorts ([algorithm-options.md](algorithm-options.md)); pending real whole-genome / multi-species benchmarks |
| Structural-variant (`DEL`/`INS`) breakpoint counting & joint calling | implemented in CLI (`kwin sv`, `--sv-sites`, `--sv-panel`, `--sv-em`) and verified on synthetic cohorts; deletion feasibility on alfalfa chr1 in [sv-feasibility.md](sv-feasibility.md) |
| Cohort LD term | experimental; heterozygous accuracy at 2× 0.741 → 0.760, hard accuracy unchanged |
| Panel from a phased VCF (PGGB, Minigraph-Cactus) | implemented in CLI (`polydose panel` / [`scripts/vcf_to_panel.py`](../scripts/vcf_to_panel.py)); checked by round trip of the alfalfa panel (245,743 sites × 16 haplotypes) |
| Real whole-genome runs, real 6× and 8× benchmarks | pending server benchmarks |

## CLI workflows

### Build a panel from phased assemblies

~~~sh
polydose build-panel --ref ref.fa --haps h1.fa h2.fa h3.fa h4.fa --out panel
polydose build-panel --ref ref.fa --pafs h1=h1.paf h2=h2.paf h3=h3.paf h4=h4.paf \
  --out panel --summary-json panel.json --summary-txt panel.txt
~~~

`--haps` aligns to the reference with minimap2. `--pafs` accepts existing PAFs with `cs` tags. Either input accepts `NAME=PATH` to set the panel column name. The prefix produces `.sites.tsv` and `.panel.tsv`, plus `.sv_sites.tsv` and `.sv_panel.tsv` when eligible breakpoint alleles are present. Use `--no-sv` for an SNP-only panel.

### Discover SNPs without a phased panel

~~~sh
polydose discover --vcf pileup.vcf.gz --out sites.tsv --summary-txt discovery.txt
polydose discover --ref ref.fa --bams s1.bam s2.bam --out sites.tsv
polydose discover --ref ref.fa --samplesheet samples.tsv --out sites.tsv
polydose run --ref ref.fa --sites sites.tsv --samplesheet samples.tsv \
  --em-mode denovo --work-dir run --out calls.vcf.gz
~~~

The VCF route reads allele counts. The BAM and FASTQ routes use samtools and bcftools. FASTQ alignment uses bwa-mem2 or minimap2. The output site table can be passed directly to `run`.

### Call with a leave-one-out dynamic SNP panel

Use `call --iterative-panel` for existing caches or `run --dynamic-panel` to count FASTQs first and use the same dynamic caller. Both flags default to off. The caller phases donors from an independent base panel, then calls each target with its own and target-derived donor columns excluded.

```bash
polydose call --iterative-panel --sites sites.tsv --samplesheet targets.tsv \
  --cache-dir cache --panel assembly.tsv --panel-base-q p182.q.tsv \
  --panel-base-source-list training.ids --panel-donor-list donors.ids \
  --max-panel-haps 20 --reserve-base-haps 16 --cohort-qc \
  --out calls.vcf.gz --summary-json dynamic.json --summary-txt dynamic.txt
```

This design reserves the 16 best-matching base columns in each 20-slot window. Up to four remaining slots come from eligible donor haplotypes. The default capacity is 16, with `--reserve-base-haps 0` for unconstrained selection. `--panel-coarse-k` defaults to 48 and must be at least the window capacity. `--panel-iterations` defaults to 2. One pass calls the independent base alone.

Without `--panel-base-q`, use an assembly panel via `--panel`. With both inputs, the learned matrix starts with the assembly haplotypes in the same order. Known assembly alleles stay fixed and learned probabilities supply missing alleles and extra columns. Use `--panel-base-q` alone for a learned-only base. Provide the complete training list to audit its independence. Overlap with the VCF targets is rejected before counting. If the list is omitted, the run summary labels the training sources as undeclared.

The donor list has one sample ID per line. Omit it to borrow among the targets or pass an empty list to call without borrowing. Donors named outside the target sheet use aligned, completed caches in `--cache-dir` or `<work-dir>/cache`. They do not become VCF samples. The VCF keeps the original AD and DP values and supports `--cohort-qc`.

The default `--panel-phase-strategy posterior_copy` uses donor read evidence. `posterior_only` uses copying-state probabilities. `--panel-low-confidence` defaults to `soft` and also accepts `nan`. The sparse `--panel-anchor-stride` defaults to 8. With local mean depth at least `--panel-dense-min-depth` (default 6), `--panel-dense-anchor-stride` reduces the stride to 2 by default. Use 1 for per-site anchors. `--panel-near-hamming` defaults to 0 and controls optional near-duplicate removal.

Dynamic calling in `run` accepts `--em-mode auto` or `fixed` and uses the supplied independent base in either case. Joint EM, `--resume-em`, `--q`, joint SV calling, base-quality weighting, `--genetic-map`, `--local-lam`, fitted emission or mismatch parameters, copy priors and `--soft-depth` are outside this route. Fixed depth caps through `--max-depth-ratio` are available. Dynamic calls currently start from scratch. Static `--resume` fingerprints cover the static inputs and lack the independent base, training and donor lists, dynamic phasing and window selection settings required for dynamic resume. The run log and summaries record pass timings, candidate panel sizes, uncovered fractions and leave-one-out audit totals.

### Resume joint calling

~~~sh
polydose call --sites panel.sites.tsv --panel panel.panel.tsv --samplesheet samples.tsv \
  --cache-dir cache --out calls.vcf.gz --resume --summary-json call.json
~~~

`call --resume` stores validated chunks under `<cache-dir>/call_ckpt`. `run --resume` uses `<work-dir>/call_ckpt`. Repeat the command with the same ordered samples, inputs and inference options to reuse completed SNP and SV chunks. An input or option mismatch reports the checkpoint location and preserves its files. The finished VCF is published atomically and indexed when `bgzip` and `tabix` are available. The summary records reused and new chunks and their timings. `run --resume-em` separately continues the panel fit from an existing q matrix.

### Native beam and fragment EM

With a Rust ABI 3 library, `--hmm-engine auto` or `--hmm-engine rust` supports native beam inference for large local state spaces, including 6× and 8× analysis. The beam can use fragments, external count likelihoods and SV anchors. `learn` and `run` use fragment-level EM when cached observations link SNPs within a window. `--read-err` sets the fragment mismatch rate for EM and calling. Windows with only count evidence use site-level EM.

### Cohort QC and soft depth protection

`polydose qc --vcf` annotates an existing cohort VCF and writes `qc_summary.tsv`
and `qc_summary.txt`. Use `--summary-dir` to choose their directory. PolyDose
reads ploidy from the input header unless you supply `--ploidy`. The default
`--min-dr2` is 0.50.

`call` and `run` can annotate the published VCF directly with `--cohort-qc`
and `--qc-summary-dir`. On `.vcf.gz` output, a BGZF file and tabix index are
generated when both tools are installed.

~~~bash
polydose qc --vcf calls.vcf.gz --out audited.vcf.gz --summary-dir qc --min-dr2 0.7
polydose call --sites sites.tsv --samplesheet samples.tsv --cache-dir cache \
  --panel panel.tsv --soft-depth --cohort-qc --qc-summary-dir qc --out guarded.vcf.gz
~~~

`--soft-depth` caps high-depth evidence relative to each sample's covered-site
median. Cohort repeat sites receive the additional `--collapsed-weight`
multiplier, which defaults to 0.25 and can be set to 0 to mask those sites.
The HMM uses fractional counts and deterministically thinned fragment
observations. VCF `AD` and `DP` retain the original counts. Choose one of
`--soft-depth` and `--max-depth-ratio`. QC annotation can be requested
independently of either guard.

### Recombination, copy priors and base qualities

`learn`, `call` and `run` accept one recombination option. Use `--lam` for a
fixed per-base rate, `--genetic-map` for a `chrom pos cM` TSV with at least two
map positions per chromosome with multiple target SNPs, or `--local-lam` to estimate relative
rates from panel LD. PolyDose estimates local rates before cutting HMM
windows. A supplied reference panel is the LD source when available.

`--alpha-ibd` sets a copy-sharing prior weight in `[0, 1)`. The default is the
uniform multiset prior. `--estimate-alpha-ibd` fits a weight for each sample
using dosage posteriors at spaced, covered SNPs in a small count-only pilot.
Use either the fixed or the estimated weight. The summary JSON records
effective weights when a nonzero fixed or a per-sample fitted prior is used.

Use `--base-qualities` when counting FASTQ inputs to store the optional
`qual` column in `.obs.npz`. Calling and EM use those Phred values when
present. Existing three-column caches use the scalar `--read-err`. Native
quality-aware emissions and copy-state priors use Rust ABI 3 with priors
extension version 1. Soft depth settings, the recombination profile, the
copy prior and observation cache contents are checked on call resume.

## Logging and telemetry

All CLI subcommands accept `--log-level {DEBUG,INFO,WARNING,ERROR}`, `-v`/`--verbose`, `-q`/`--quiet`, and `--log-file PATH` (e.g. `run_log.txt`, placed either before or after the subcommand) to emit timestamped plain-text progress lines with chunk/sample ETA, stage timing, and RSS telemetry. `build-panel`, `count`, `learn`, `call`, and `run` accept `--summary-txt PATH` and `--summary-json PATH`. `discover` accepts `--summary-txt PATH`.

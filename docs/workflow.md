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

## Logging and telemetry

All CLI subcommands accept `--log-level {DEBUG,INFO,WARNING,ERROR}`, `-v`/`--verbose`, `-q`/`--quiet`, and `--log-file PATH` (e.g. `run_log.txt`, placed either before or after the subcommand) to emit timestamped plain-text progress lines with chunk/sample ETA, stage timing, and RSS telemetry. `count`, `learn`, `call`, and `run` also accept `--summary-txt PATH` (human-readable `.txt` report) and `--summary-json PATH` (machine-readable JSON).

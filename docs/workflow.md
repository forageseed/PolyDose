# Calling dosage on your data

[Quick start](../README.md) · [中文](workflow.zh-CN.md)

Use one reference assembly and matching contig names for every input. Create a tab-separated `samples.tsv` with unique sample IDs. Relative paths start at the directory containing the sample sheet.

```text
sample	fq1	fq2
A	reads/A_1.fq.gz	reads/A_2.fq.gz
B	reads/B_1.fq.gz	reads/B_2.fq.gz
```

The examples below use different ploidies. Choose the one that matches your samples. Use a fresh work directory when you change the reference, site list or reads.

## 1. Start from a phased VCF

Convert the donor genotypes to haplotype columns and call a diploid cohort against that fixed panel.

```sh
polydose panel donors.vcf.gz donors
polydose run --ref ref.fa --sites donors.sites.tsv --panel donors.panel.tsv \
  --samplesheet samples.tsv --ploidy 2 --em-mode fixed \
  --work-dir work_fixed --out fixed.vcf.gz --summary-json fixed.json
```

The converter writes a four-column SNP table (`chrom`, 1-based `pos`, `ref`, `alt`) and a panel matrix. When the VCF declares `FORMAT/PS`, the converter tracks phase blocks. Keep the phase block files with the panel.

## 2. Learn from a cohort without a panel

If you have a four-column biallelic SNP table, skip the first command. Otherwise, discover candidates from pooled reads. FASTQ discovery uses `samtools`, `bcftools` and either `bwa-mem2` or `minimap2`. Use a representative cohort for discovery and learning.

```sh
polydose discover --ref ref.fa --samplesheet samples.tsv --out sites.tsv \
  --threads 4 --summary-txt discovery.txt
polydose run --ref ref.fa --sites sites.tsv --samplesheet samples.tsv \
  --ploidy 4 --em-mode denovo --work-dir work_denovo \
  --out denovo.vcf.gz --summary-json denovo.json
```

Discovery produces candidate SNPs. The second command learns founder haplotypes, saves `work_denovo/panel_learned.q.tsv` and calls the samples. The default learning step uses counts. The calling step uses available fragment observations. Check `fragment_samples` in the summary.

## 3. Genotype known deletions and insertions

Start with one FASTA per phased haplotype. The first command uses `minimap2` and creates the SV tables only when it finds eligible breakpoints. The default minimum length is 50 bp. Check that both SV tables exist before the second command.

```sh
polydose build-panel --ref ref.fa --haps h1.fa h2.fa h3.fa h4.fa --out asm
polydose run --ref ref.fa --sites asm.sites.tsv --panel asm.panel.tsv \
  --sv-sites asm.sv_sites.tsv --sv-panel asm.sv_panel.tsv --sv-em none \
  --samplesheet samples.tsv --ploidy 4 --em-mode fixed \
  --work-dir work_joint --out joint.vcf.gz --summary-json joint.json
```

`--sv-em none` keeps the input carrier probabilities fixed. Use `unknown` to learn missing entries from the cohort. Each event needs a SNP anchor on the same chromosome. The VCF reports the dosage of a defined deletion or insertion allele. Absolute copy number, duplications and unrestricted small-indel discovery are outside this workflow.

## Check the calls

```sh
polydose qc --vcf joint.vcf.gz --out joint.qc.vcf.gz --summary-dir qc
```

Review `qc/qc_summary.tsv` and the VCF depth and confidence fields. At a site with `DP=0` the model can still infer a genotype from linked markers. For a long run, add `--resume` from the first invocation of `run` and repeat the same command after an interruption to reuse verified chunks.

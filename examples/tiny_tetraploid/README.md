# Tiny Tetraploid Example Dataset

A self-contained synthetic autotetraploid cohort for verifying a PolyDose installation end to end in a few seconds.

## Contents

- `ref.fa`: 2 synthetic chromosomes (`chr1`, `chr2`), 10,000 bp each.
- `sites.tsv`: 100 biallelic SNPs (50 per chromosome, about 188 bp apart).
- `panel.tsv`: 4 phased founder haplotypes (`h1`–`h4`).
- `fastq/sample_01_R1.fq.gz` … `sample_04_R2.fq.gz`: ~5× paired-end reads (110 bp mates) for 4 tetraploid mosaic samples.
- `samples.tsv`: sample manifest pointing to the gzipped FASTQs.
- `truth_dosages.tsv`: ground-truth allele dosages (`0`–`4`) used for smoke-test verification.

## Run PolyDose

From the repository root (after building `kwin` and installing `polydose`):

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

The 240 bp paired-end fragments can span adjacent SNPs, so the default run exercises fragment-based calling.

## Regenerate

```bash
python examples/generate_tiny_example.py
```

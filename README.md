# PolyDose

[中文](README.zh-CN.md) · [Tutorials](docs/workflow.md) · [MIT license](LICENSE)

PolyDose estimates how many copies of an alternate allele a sample carries. It uses nearby SNPs and reads that span multiple variants to infer dosage from low-depth sequencing. Supply phased haplotypes or let PolyDose learn them from the cohort.

Set `--ploidy 2` for diploids or `--ploidy 4` for autotetraploids. Ploidy is the number of chromosome copies. A sample sequenced at 2× can have either ploidy. Run samples of different ploidies separately.

## Install from source

Use Python 3.10 or newer and a current stable Rust toolchain with Cargo. Run these commands in a Python environment you control.

```sh
git clone https://github.com/forageseed/PolyDose.git
cd PolyDose
cargo build --locked --release --manifest-path kwin/Cargo.toml
cargo build --locked --release --manifest-path rust_hmm/Cargo.toml
python -m pip install -e .
polydose --version
```

The FASTQ counter (`kwin`) and the Rust HMM are built separately. The editable install locates both in this checkout. If you move them, set `POLYDOSE_KWIN_BIN` and `POLYDOSE_HMM_LIB` to their absolute paths.

## Try the bundled example

Run from the repository root in a shell that supports `\` line continuation. In PowerShell, enter the command on one line without those characters.

```sh
polydose run \
  --ref examples/tiny_tetraploid/ref.fa \
  --sites examples/tiny_tetraploid/sites.tsv \
  --panel examples/tiny_tetraploid/panel.tsv \
  --samplesheet examples/tiny_tetraploid/samples.tsv \
  --work-dir work_tiny --out work_tiny/cohort.vcf.gz \
  --ploidy 4 --em-mode fixed --threads 2 --jobs 1 --kwin-threads 2
```

Expect 100 SNP records and four samples. The [synthetic dataset](examples/tiny_tetraploid/README.md) includes the true dosages.

## Read the output

| VCF field | Meaning |
| --- | --- |
| `GT` | Unphased genotype for the most probable dosage |
| `DS` | Posterior mean number of ALT copies |
| `GP` | Probabilities of dosages 0 through the chosen ploidy |
| `MP` | Highest dosage probability |
| `AD`, `DP` | REF and ALT counts, and their total |

For example, a diploid with `GP=0.1,0.7,0.2` has `GT=0/1`, `DS=1.1` and `MP=0.7`. Use `DS` when an analysis can retain dosage uncertainty.

[Run on your data](docs/workflow.md) with a phased VCF, a cohort without a panel, or known deletion and insertion breakpoints. Use `polydose run --help` for all options.

**Author** · Zhicheng Jia

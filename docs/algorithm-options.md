# Optional native HMM, larger panels and SV calling

**English** | [中文](algorithm-options.zh-CN.md)

From the source checkout, build the two Rust crates with Cargo on Windows or Linux.

~~~sh
cargo build --locked --release --manifest-path kwin/Cargo.toml
cargo build --locked --release --manifest-path rust_hmm/Cargo.toml
~~~

The CLI uses the native HMM for exact SNP inference when it can load the shared library. Set
POLYDOSE_HMM_LIB to the absolute library path when the Python package is installed away from the
source checkout. Use --hmm-engine python for the SciPy implementation or --hmm-engine rust to require
that the native library loads. ABI 2 or newer provides native exact anchor posteriors. Native beam
inference and fragment-level EM use ABI 3. The FASTQ SNP counter is the separate kwin executable.

## Large panels and high ploidy

When a full panel yields over 15,000 distinct multiset states, the CLI selects at most 16 local
haplotypes per sample and window. Use --max-panel-haps K to choose a limit, or 0 to keep every
haplotype eligible. The selection favours nonredundant local haplotypes that explain the counts
jointly. It maps the original panel columns into each local state space.

When the local state space still exceeds 15,000 states, the CLI runs a beam HMM with fragment or count emissions. Its
defaults keep up to 4,096 states and target 0.999 of the calculated candidate mass. Use
--beam-max-states to choose an explicit switching threshold and capacity, and --beam-mass to
change the target. Mass outside the candidate expansion is approximate. Retained states supply
both the forward and backward calculations.

## Count emissions and depth protection

Use --emission betabinom --emission-rho 0.05 to allow overdispersion. A value of zero uses the
binomial model. --ref-bias B multiplies the ALT odds by B. The adjusted ALT fraction is
*pB/(pB + 1 − p)*, so values below 1 favour the reference allele. With --estimate-emission,
learn and call estimate cohort parameters using the SNP copy paths inferred from flanking counts
at a sampled set of masked positions.

--max-depth-ratio 2.0 caps effective depth at twice the median across covered SNPs in each sample.
It retains the ALT fraction and reduces the contrast of the dosage-specific likelihood by
the ratio of capped to observed depth, accounting for potential repeat-derived reads. VCF AD and
DP report the original counts.

With fragment observations, exact and beam inference use fragments to infer copy paths and apply the
configured count likelihood when computing the dosage posterior at each site. Depth protection
removes each fragment observation that lands at a site above that sample's depth cap. The same
fragment can still link its remaining normal-depth observations. Use --site-only for call or
--no-obs for run to choose counts alone.

With a fixed binary reference panel, use --estimate-copy-mismatch on call or run to fit the
per-copy allele mismatch rate from SNP counts during calling. PolyDose infers the nominal
panel dosage from flanking counts with the target SNP masked, then fits the mismatch rate
against the observed reads at those SNPs. The supplied --theta sets the initial flanking
model and is used if the sampled data have no suitable panel rows. Sites above the depth
cap are excluded from the fit when --max-depth-ratio is set. With --estimate-emission,
the copy mismatch fit uses the estimated allele bias and overdispersion.

## DEL and INS breakpoint counts

Add --sv-sites sv.tsv to count or run. The header contains chrom, pos, end, svtype, svlen,
ref_left, ref_right and alt_junction. The sequence fields contain three 30-base windows with
15 bases on each side. An optional id column supplies a unique VCF ID. POS is the 1-based
REF anchor base. END is the last deleted base for DEL and POS for INS. SVLEN is negative
for DEL and positive for INS. The optional ref column supplies the anchor base when using
call without a FASTA. Fastq-based workflows can obtain that base from the reference.

Add --sv-panel carriers.tsv to run or call to provide the SV carrier matrix. The first column is
the SV ID and each remaining column is keyed by a SNP panel haplotype name. Entries are probabilities
from 0 to 1 or NA. --sv-em unknown learns missing entries and --sv-em all also allows known entries
to move. --sv-em none uses supplied probabilities. The closest SNP on the same chromosome supplies
the state posterior. Exact Rust calling returns those posteriors directly, including for reads
with fragment observations. SNP core sizes follow the ordinary chromosome plan and only cores
whose distinct SV anchors exceed the memory budget are split. Each SV needs an SNP on its
chromosome. DEL reference support uses the
mean of the two reference breakpoints for inference and integer rounding for VCF AD. INS uses
reference and alternate support for the supplied breakpoint. Both SV types are written in
coordinate order alongside SNPs in the same VCF.

count writes sample.sv.counts.npz alongside the SNP caches. call can reuse these files when
passed the same SV table and cache directory.

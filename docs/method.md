# Method

**English** | [中文](method.zh-CN.md)

## 1. Idea

The *P* chromosome copies of a sample (*P* = ploidy) are modelled as copies of haplotypes in a phased reference panel. Over a stretch of chromosome each copy follows one panel haplotype, and now and then it switches to another. This is the Li & Stephens (2003) haplotype-copying model, extended here from 2 copies to *P*.

At low depth a single SNP has too few reads to call dosage. Adjacent SNPs share the same copied haplotypes, so the HMM pools reads over tens to hundreds of SNPs. This is why it is much more accurate than per-site callers at 1–2×.

## 2. Reference panel

1. Align each phased haplotype to the reference with `minimap2 -x asm20 --cs`. Use only primary alignments (`tp:A:P`) with MAPQ ≥ 5.
2. At every candidate SNP, read the haplotype's allele:
   - 0 if it matches REF, 1 if it matches ALT;
   - missing if the SNP falls in a deletion, the base is a third allele, or overlapping alignments disagree.
3. The result is a SNP × haplotype matrix of 0/1/missing.

## 3. Allele counts

PolyDose takes ref and alt read counts per sample and SNP.

**From alignments.** Use `bcftools mpileup -q 20 -Q 20 -I -a AD`.

**From reads, without alignment (kwin).**

1. **Index.** Take the canonical k-mers (k = 25) of ±150 bp windows around the SNPs, from:
   - the reference;
   - every panel haplotype;
   - every known ALT allele placed alone on the reference background.
2. **Uniqueness.** Keep a k-mer only if it cannot come from elsewhere in the genome: a reference k-mer must occur exactly once in the whole reference, and a non-reference k-mer not at all.
3. **Anchoring.** A read's k-mer hits are grouped by strand and diagonal. An indel in the read splits it into two groups, each of which still places its own part.
4. **Counting.** For each SNP that a group covers, PolyDose requires:
   - an anchor within 15 bp of the SNP;
   - at most 3 mismatches in the ±15 bp window, not counting known ALT bases.

   The base at the SNP then counts as REF or ALT if its quality is ≥ 20. The two mates of a pair are counted once per SNP.

Judging each SNP only in its own window matters. When mismatches were counted over the whole read, kwin kept 62% of the mpileup depth and the ALT share fell from 0.439 to 0.338, a strong reference bias. With the local window it keeps 98% of the depth and the ALT share is 0.447 (alfalfa, 10×).

## 4. Model

### 4.1 States

A state is a multiset of *P* panel haplotypes drawn with replacement:

s = {h₁, …, h_P}, h_i ∈ {1..H}, |S| = C(H+P−1, P)

For H = 16 and P = 4 there are 3,876 states. Copies are exchangeable, so using multisets instead of ordered tuples removes a P! redundancy. Repeating a haplotype within a state represents homozygous segments.

### 4.2 Transitions

Between adjacent SNPs *d_t* bp apart, let ρ_t = 1 − exp(−λ d_t). Then:

- the state stays the same with probability 1 − ρ_t;
- with probability ρ_t (1 − u), exactly one copy changes: the next state is drawn uniformly from the states that differ from the current one in exactly one copy;
- with probability ρ_t · u, the next state is drawn uniformly from all states. This keeps the model robust.

The one-copy moves form a sparse matrix (each state has at most P(H−1) neighbours), so each step costs O(|S|).

### 4.3 Emission

Each copy carries ALT with probability q:

| Panel allele of the copied haplotype | q |
|---|---|
| 1 | 1 − θ |
| 0 | θ |
| missing | 0.5 |

θ absorbs differences between a sample and the haplotype it copies: private mutations, gene conversion and errors in reading the panel alleles.

P(D = d | s) is obtained by convolving the *P* copies. The reads enter through a binomial with sequencing error ε:

L_t(d) = Binom(a_t | n_t, f_d), f_d = (d/P)(1−ε) + (1 − d/P) ε

The emission is E_t(s) = Σ_d P(D = d | s) L_t(d).

### 4.4 Inference

Forward–backward runs along the chromosome from a uniform initial distribution, normalised at every step. With state posterior γ_t(s), the dosage posterior is

P(D_t = d | reads) = Σ_s γ_t(s) · P(D = d | s) L_t(d) / E_t(s)

Outputs per SNP:
- the maximum-posterior dosage;
- its posterior probability, for filtering;
- the posterior mean dosage, for GWAS or genomic prediction.

### 4.5 Parameters

| Parameter | Value | How chosen |
|---|---|---|
| λ (switch rate per copy) | 1e-4 / bp | grid {1e-5, 1e-4, 1e-3} on the tuning half |
| θ (copy mismatch) | 0.05 | grid {0.01, 0.05, 0.15} on the tuning half |
| u (uniform jump share) | 0.05 | fixed |
| ε (sequencing error) | 0.01 | fixed |

### 4.6 Default allele-bias setting and optional robust emissions

We tested an updog-style bias *p = f / (f + h(1 − f))* fitted by EM, and it remains off by default:
- **Per-site *h*:** overfits at low depth with a loose prior (−2 points of accuracy), and shrinks to *h* ≈ 1 with no effect under a tight prior.
- **Fixed *h*:** learned on the tuning half at full depth and applied to the test half, it changed accuracy by less than ±0.4 points.

For cohorts with count overdispersion, global reference bias, or collapsed-repeat depth spikes, PolyDose provides opt-in extensions ([algorithm-options.md](algorithm-options.md)):
- **Beta-Binomial and ALT-odds bias (`--emission betabinom`, `--ref-bias`):** replaces the binomial read likelihood with a Beta-Binomial intraclass correlation ρ and optional global ALT-odds multiplier, both optionally estimated from flanking-imputed masked pilot sites (`--estimate-emission`).
- **High-depth repeat protection (`--max-depth-ratio`):** caps effective site depth at a multiple of each sample's covered-site median while attenuating dosage contrast toward 1, and filters fragment observations landing on capped sites without discarding normal-depth observations on the same fragment.
- **Copy mismatch estimation (`--estimate-copy-mismatch`):** fits θ on masked reference-panel pilot SNPs against observed reads.

### 4.7 Read-level emission, panel EM, scaling and SVs

- **Read-level fragment emission.** Reads/fragments covering multiple SNPs are scored coherently per copy with mismatch rate `read_err`, preserving local phase across SNPs while keeping configured site-level count likelihoods for the final dosage posterior.
- **Cohort EM panel learning.** Missing panel entries, augmented new haplotypes (`augment`), or entirely assembly-free panels (`denovo`) are learned from unphased cohort counts via chunked forward–backward EM.
- **Structured Rust transitions & checkpointing (`rust_hmm`).** Exact forward–backward exploits the fact that distinct single-copy neighbours share a `(P−1)`-copy remainder multiset, summing remainder groups rather than storing an explicit sparse transition matrix, and uses block checkpoints to bound memory.
- **Large panels & high ploidy.** When `C(H+P−1, P)` exceeds 15,000 states, per-window haplotype preselection (`--max-panel-haps`) chooses a non-redundant local subset via weighted least-squares copy fitting; if the local state space still exceeds the threshold, a 64-bit packed active-state beam HMM (`--beam-max-states`, `--beam-mass`) expands only single-copy neighbours of retained states plus local jump proposals.
- **DEL/INS joint calling (`kwin sv` + `polydose/sv.py`).** Breakpoint windows (left/right reference and ALT junction, 30 bp) are tallied with tolerant matching (`≤ 2` mismatches with 15 bp exact anchor, `≥ 3` mismatch margin over the opponent allele, paired-mate deduplication). Each SV borrows the copy-state posterior of the nearest SNP on the same chromosome, optionally updates noisy carrier panels via EM (`--sv-em`), and outputs symbolic `<DEL>`/`<INS>` records in the joint VCF.

## 5. Cost

On alfalfa chr1, with 50,000 SNPs and 3,876 states, one depth for 18 samples in the original Python/SciPy implementation takes a few minutes and about 3 GB of memory, scaling with SNPs × states. The optional native `rust_hmm` backend reduces both runtime and peak memory by over an order of magnitude on exact inference, and window preselection + beam pruning bound cost for larger panels and 6×/8× ploidies.

## 6. Limitations and next steps

- **Real whole-genome and multi-species validation.** Real-data accuracy benchmarks currently cover alfalfa chromosome 1 (tetraploid). Real whole-genome runs, real 6×/8× datasets, and additional species remain to be benchmarked.
- **Non-DEL/INS and multi-allelic variation.** Biallelic SNPs and biallelic DEL/INS breakpoints are supported; inversions, translocations, and multi-allelic sites are not yet modelled.
- **`kwin` whole-genome heterozygous gap.** On whole-genome alfalfa reads at 10×, `kwin v2` still trails `bwa-mem2` by ~3.8 points on heterozygous SNPs; diagnosing and closing that gap is ongoing.
- **Panel coverage.** While cohort EM and window preselection help scale panels, haplotypes absent from both the assemblies and learning cohort remain approximated by their closest founder plus θ.

## 7. Relation to other methods

- **STITCH, QUILT and GLIMPSE2.** Same Li–Stephens copying framework for low-coverage data (STITCH for cohort EM without a panel, QUILT for read-aware phasing, GLIMPSE2 for large-panel chunking), originally designed for 2-copy diploids.
- **MAPpoly, polyqtlR and PolyOrigin.** Polyploid haplotype HMMs that need F1 or multiparental pedigrees.
- **updog, polyRAD and fitPoly.** Per-site dosage callers. polyRAD can add linkage-based priors.
- **varigraph.** A k-mer graph genotyper. Its polyploid mode only allowed states that copy a whole panel individual; see [JiaoLab2021/varigraph#23](https://github.com/JiaoLab2021/varigraph/pull/23).

# Structural-variant genotyping: feasibility

**English** | [中文](sv-feasibility.zh-CN.md)

PolyDose currently calls SNP dosage only. This note asks whether structural variants (SVs: insertions and deletions of 50 bp or more) can be added, using alfalfa chromosome 1 and the 16-haplotype panel. No sample has been genotyped for SVs yet.

## 1. SV panel

The source is the base-level difference record of the panel haplotypes aligned to the reference (`minimap2 -cx asm20 --cs`); no extra alignment is needed. Insertions and deletions of 50 bp or more inside an alignment are taken; events of the same type within 20 bp and within 10% in length are merged. A haplotype is 0 at an SV if a primary alignment spans 50 bp on both sides without the event, and missing if none does.

| Item | Value |
|---|---|
| Events before merging | 236,674 |
| SVs after merging | 104,016 (40,407 deletions, 63,609 insertions) |
| Length quantiles (5 / 25 / 50 / 75 / 95%) | 55 / 108 / 204 / 716 / 7,452 bp |
| Missing share of the matrix | 24.3% |
| SVs called in all 16 haplotypes | 21,307 |
| SVs carried by exactly one haplotype | 64,232 (62%) |

Limits: large SVs that break the alignment, inversions and translocations are not included; insertions were compared by position and length only, not by sequence. Run time 78 s, 0.19 GB.

## 2. How far flanking SNPs alone can go

The cheapest design lets SVs ride along: the HMM infers from SNPs which panel haplotype each copy follows, and the SV state is read from that haplotype. Its ceiling can be estimated inside the panel: leave one haplotype out, find the most similar other haplotype over 20 SNPs on each side of the SV (median span 15 kb), and borrow its SV state. 88,699 polymorphic SVs, about 1.07 million haplotype–SV pairs.

| Group | Accuracy | Accuracy of always "not carried" | Carrier recall | Carrier precision |
|---|---|---|---|---|
| All | 0.868 | 0.851 | 0.589 | 0.617 |
| Deletions | 0.865 | 0.813 | 0.688 | 0.721 |
| Insertions | 0.870 | 0.871 | 0.497 | 0.521 |
| SVs carried by at least 2 haplotypes | 0.869 | 0.740 | 0.795 | 0.788 |
| Most similar haplotype identical in the flanks (55%) | 0.912 | 0.859 | 0.711 | 0.734 |

- **Riding along is not enough**: 1.7 points above always answering "not carried", and only 59% of carriers are found.
- **The panel is small**: 60% of polymorphic SVs are carried by one haplotype, which the others cannot predict once it is left out. For SVs with at least 2 carriers, carrier recall is 0.795.
- **The SV calls are noisy**: accuracy is only 0.912 when the flanks are identical, so some events were not merged or a broken alignment gave a false "not carried".
- 50 SNPs on each side give the same picture (0.866 overall). Each run 210 s, 0.95 GB.

## 3. Conclusion and next steps

1. **SVs need read evidence of their own**: two sets of breakpoint k-mers per SV (reference-spanning and ALT junction), counted by kwin and used as the emission at that site, in the same HMM as the SNPs.
2. **Start from a trusted subset**: called in at least 12 haplotypes, carried by at least 2, with sequence-level merging of events at the same position.
3. **Learn SV carrier probabilities by cohort EM**, as is done for missing SNP alleles, to make up for the small panel.
4. **Truth**: full-depth alignments of the 36 samples are available, so spanning and supporting reads can be counted at the breakpoints; deletions first, where the evidence is cleanest. A rule for tetraploid SV dosage still has to be set.

## 4. First genotyping of deletions (chromosome 1, 18 test samples)

**Sites.** 21,538 deletions are called in at least 12 panel haplotypes and are at most 10 kb long; removing those whose junction cannot be told from the reference within ±300 bp (mostly in tandem repeats) leaves 16,733, of which 8,970 are carried by at least 2 panel haplotypes.

**Breakpoint reads.** Each deletion has three junctions: the deletion junction (A), the reference across the left breakpoint (L) and across the right one (R), 15 bp on each side. A read is counted if one side matches exactly, the other side has at most 2 mismatches at the implied position, and it fits one allele better than the other by at least 3 mismatches. The read sequence is searched directly, independent of how an aligner represents the deletion. A first version that required 30 exact bases had a depth of only 14.2 and was biased toward "not carried"; it is discarded.

**Truth.** Binomial model on A and (L+R)/2 at full depth (error 0.01, flat prior); depth ≥ 20 and posterior ≥ 0.95 is hard truth. Mean depth 19.8; 45% of the cells have hard truth. Dosage 0–4 shares: 0.795 / 0.068 / 0.012 / 0.032 / 0.093. The depth is about half of what the sequencing depth predicts; the reason is not known yet.

**Calling.** The SNP model is unchanged (panel p182, read-level emission). Each deletion is attached to the SNP nearest to its centre (median distance 220 bp) and uses the state posterior there: `ride` uses no read at the deletion; `ride + reads` multiplies in the likelihood of the breakpoint reads. Where the panel allele of the deletion is unknown (missing in the panel, the 4 learned haplotypes) the deletion allele frequency of the 18 tune samples is used. The per-site baseline uses only the deletion's own reads, with the dosage frequencies of the tune samples at that deletion as prior.

| Depth | Method | hard | het | recall of dosage 0–4 | mean of the 5 |
|---|---|---|---|---|---|
| — | prior only, no reads | 0.875 | 0.144 | — | — |
| 2× | per site | **0.906** | 0.285 | 0.991 / 0.272 / 0.135 / 0.371 / 0.936 | 0.541 |
| 2× | ride | 0.813 | 0.554 | 0.858 / 0.582 / 0.486 / 0.518 / 0.748 | 0.638 |
| 2× | ride + reads | 0.833 | **0.621** | 0.870 / 0.653 / 0.537 / 0.585 / 0.778 | **0.685** |
| 1× | per site | **0.891** | 0.207 | 0.987 / 0.194 / 0.077 / 0.284 / 0.904 | 0.489 |
| 1× | ride | 0.810 | 0.509 | 0.862 / 0.533 / 0.446 / 0.483 / 0.731 | 0.611 |
| 1× | ride + reads | 0.822 | **0.546** | 0.870 / 0.572 / 0.471 / 0.519 / 0.747 | **0.636** |

- **The haplotype path doubles heterozygous accuracy** (2×: 0.285 → 0.621), and most of it comes from riding along; at 2× a deletion has 1.2 breakpoint reads on average.
- **Homozygous cells get worse, so hard accuracy is below the per-site baseline**: 11.7% of true 0 are called 1, and 16.6% of true 4 are called 3. Those cells have almost no deletion reads at full depth (2% of them have one or more), so the model is wrong there, not the truth.
- **The errors sit where the sample disagrees with the panel**: for deletions carried by one panel haplotype, recall of true 4 is 0.04; for deletions carried by 9 or more, recall of true 0 is 0.33. The posteriors are also diffuse: only 14% of the calls have a posterior of 0.9 or more (those are 0.997 accurate).
## 5. Carrier probabilities learned by cohort EM

The carrier probability of every deletion on every haplotype is learned on the 18 tune samples at full depth (deletions added as extra sites to the 280,735 SNPs; SNP rows fixed at p182; 4 iterations, 18 processes, 2.1 GB per process, 3.2 h). `unknown` learns only the entries missing in the panel and the 4 learned haplotypes; `all` also lets the known panel entries move. Test samples are never read.

| Depth | Carrier probabilities | Method | hard | het | recall of dosage 0–4 |
|---|---|---|---|---|---|
| 2× | allele frequency (section 4) | ride + reads | 0.833 | 0.621 | 0.870 / 0.653 / 0.537 / 0.585 / 0.778 |
| 2× | learned, unknown only | ride | 0.822 | 0.596 | 0.859 / 0.614 / 0.550 / 0.575 / 0.783 |
| 2× | learned, unknown only | ride + reads | 0.838 | **0.650** | 0.870 / 0.678 / 0.580 / 0.618 / 0.800 |
| 2× | learned, all | ride | 0.913 | 0.538 | 0.970 / 0.522 / 0.533 / 0.575 / 0.886 |
| 2× | learned, all | ride + reads | **0.929** | 0.596 | 0.978 / 0.587 / 0.560 / 0.629 / 0.914 |
| 1× | allele frequency | ride + reads | 0.822 | 0.546 | 0.870 / 0.572 / 0.471 / 0.519 / 0.747 |
| 1× | learned, unknown only | ride + reads | 0.828 | 0.575 | 0.870 / 0.599 / 0.495 / 0.554 / 0.775 |
| 1× | learned, all | ride + reads | **0.914** | 0.522 | 0.974 / 0.514 / 0.498 / 0.547 / 0.884 |

- **Learning all entries is what matters**: hard 0.833 → 0.929 at 2×, above the per-site baseline (0.906) and above 0.85; het 0.596 is still twice the per-site value (0.285). Learning only the unknown entries adds 0.5 point.
- **The panel's own deletion calls are the main error source**: letting the known entries move fixes most homozygous errors (recall of true 0: 0.870 → 0.978; true 4: 0.778 → 0.914). The panel deletion states from the aligner are noisy, as section 2 suggested.
- Het is lower with `all` than with `unknown` (0.596 vs 0.650): the learned probabilities become sharper (83% below 0.1 or above 0.9), which favours homozygous calls.
- Runs: calling 28 min (2×) and 25 min (1×), 3.6 GB per process, 18 processes.
- Caveat: tune and test samples are disjoint, but the truth of both comes from the same breakpoint-read model.

Runs: full-depth counting about 8 min and 0.11 GB per sample; truth 6 min, 0.34 GB; calling 27 min per depth, 18 processes, 3.6 GB per process.

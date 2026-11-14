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

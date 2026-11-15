# Truth check with DeepCaller, and panel size

**English** | [中文](truth-check.zh-CN.md)

The benchmark truth is updog on the full-depth reads of the same sample ([benchmark.md](benchmark.md)). This note checks it against a second, independent caller, [DeepCaller](https://github.com/JiaoLab2021/DeepCaller) (deep-learning dosage caller for polyploids, model `Bolivia_Alfalfa`), and records what a larger panel adds. Alfalfa chromosome 1, the 18 test samples, 280,735 SNPs.

## 1. Setup

- DeepCaller 1.0.1, default parameters (`-p 4`, minimum allele fraction 0.1, minimum depth 8), run on the full-depth alignments (mean depth 37×) inside ±30 bp windows around the known sites (11.7 Mb). Sites DeepCaller does not list are taken as dosage 0; a site counts as called only if the known alternative allele is among the listed ones.
- Run time 9 min per sample, 2.1 GB, 6 samples in parallel with 16 threads.
- Cells with full depth ≥ 20; hard truth = updog posterior ≥ 0.95, as in the benchmark.
- The software's README states that full use is permitted on publication of its manuscript; the numbers here are a validity check of our truth, not a comparison of tools.

## 2. Agreement with updog

Over 652,369 hard-truth cells DeepCaller and updog agree on 0.872 (per sample 0.840–0.918); heterozygous cells 0.736. Recall by truth dosage 0–4: 1.00 / 0.57 / 0.72 / 0.94 / 0.99.

The disagreement depends on the site depth relative to the sample median:

| Site depth / sample median | Cells | Agreement | Truth non-zero but DeepCaller 0 |
|---|---|---|---|
| ≤ 0.8 | 82,322 | 0.950 | 4.7% |
| 0.8–1.0 | 233,325 | 0.943 | 5.9% |
| 1.0–1.2 | 218,992 | 0.870 | 17.0% |
| 1.2–1.5 | 116,539 | 0.680 | 46.6% |
| 1.5–2.0 | 1,191 | 0.565 | 70.0% |

- Where DeepCaller works normally (depth at most the median) it agrees with updog 0.94–0.95, an independent confirmation of the truth there.
- The missing calls are at high-depth sites. Cells with truth 2 and DeepCaller 0 have a mean allele fraction of 0.468 (expected 0.5), and in one sample they are `RefCall 0/0/0/0` records at depth 47–52: the site was not taken as a candidate. Whether this is a depth filter or collapsed repeats was not determined.
- So DeepCaller as truth on all cells is not usable, and the agreement of 0.872 is a lower bound on how well updog is confirmed.

## 3. PolyDose scored against three truths (18 test samples)

| Panel | Depth | updog hard (benchmark) | updog hard, site depth ≤ 1.0× median | Consensus (updog hard = DeepCaller) | DeepCaller, all cells |
|---|---|---|---|---|---|
| p182 | 2× | 0.826 | 0.823 | 0.840 | 0.688 |
| p182 | 1× | 0.769 | 0.768 | 0.785 | 0.643 |
| d40 | 2× | 0.826 | 0.823 | 0.840 | 0.688 |
| d40 | 1× | 0.768 | 0.767 | 0.784 | 0.643 |
| p204 | 2× | 0.829 | 0.825 | 0.843 | 0.690 |
| dk4b | 2× | 0.822 | 0.818 | 0.835 | 0.684 |

- Restricting to cells that the second caller confirms raises the numbers by about 1.5 points; the 0.826 is not an artefact of updog. The best value, 0.843 (p204), is still below 0.85.
- The consensus truth keeps only easy cells and is optimistic; the last column is pessimistic because of the DeepCaller misses in section 2.

## 4. Panel size

| Panel | Learned from | 2× hard | 1× hard |
|---|---|---|---|
| p182 | 16 assembled + 4 learned, 182 samples | 0.826 | 0.769 |
| d40 | 22 extra samples sequenced at 40× + 18 tune samples | 0.826 | 0.768 |
| p204 | 204 samples (18 tune + 186 cohort) | 0.829 | — |

Adding 22 deep samples changes nothing, and going from 182 to 204 samples adds 0.2 points. More samples do not move the panel further.

Runs: learning d40 took 4.9 h (8 iterations) and p204 8.1 h (3 iterations); calling 22 min per depth, 3.6 GB per process.

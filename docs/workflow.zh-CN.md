# 总体流程

[English](workflow.md) | **中文**

PolyDose 分三步：准备面板、数读段、用 HMM 判剂量。面板只需要准备一次，之后每个新样本只走后两步。

```mermaid
flowchart TD
    subgraph IN["输入"]
        REF["参考基因组<br/>+ 候选 SNP 位点"]
        ASM["已分相的单倍型组装<br/>（可选，例如 4 个四倍体 × 4 条 = 16 条）"]
        VCF["或已分相的 VCF<br/>（PGGB、Minigraph-Cactus 等）"]
        COH["未分相的群体短读段<br/>（可选，几十到几百个样本）"]
        SMP["待测样本的低深度短读段<br/>（1–10×）"]
    end

    subgraph P["第一步：面板（只做一次）"]
        P1["单倍型比对到参考<br/>minimap2"]
        P2["SNP × 单倍型矩阵<br/>0 / 1 / 缺失"]
        P3["群体样本的等位计数"]
        P4["群体 EM 学习面板<br/>补缺失等位，增加新单倍型"]
        P5["面板 q<br/>每条单倍型在每个 SNP 上<br/>带 ALT 的概率"]
    end

    subgraph C["第二步：数读段（每个样本）"]
        C1["比对路线<br/>bwa-mem2 + bcftools mpileup"]
        C2["免比对路线 kwin<br/>唯一 k-mer 锚定 + 诱饵过滤<br/>+ SNP 局部窗口检查"]
        C3["每条读段在它覆盖的<br/>各个 SNP 上看到 REF 还是 ALT"]
    end

    subgraph M["第三步：多倍体 Li–Stephens HMM（每个样本）"]
        M1["隐状态：从面板中取 P 条单倍型<br/>（可重复，16 条四倍体为 3,876 个状态）"]
        M2["读段级发射<br/>一条读段跨多个 SNP 时保留连锁信息"]
        M3["转移：相邻 SNP 之间<br/>一条拷贝可以换到另一条单倍型"]
        M4["前向–后向"]
        M5["群体 LD 项（可选）"]
    end

    subgraph OUT["输出（每个样本、每个 SNP）"]
        O1["剂量后验分布 0–P"]
        O2["判型 + 最大后验概率<br/>（用于过滤）"]
        O3["后验平均剂量<br/>（用于 GWAS、基因组预测）"]
    end

    ASM --> P1 --> P2 --> P4
    VCF -- "polydose panel" --> P2
    REF --> P1
    COH --> P3 --> P4
    P2 -. "没有群体数据时直接用" .-> P5
    P4 --> P5
    SMP --> C1 --> C3
    SMP --> C2 --> C3
    REF --> C1
    P2 -. "提供 k-mer" .-> C2
    P5 --> M1
    C3 --> M2
    M1 --> M4
    M2 --> M4
    M3 --> M4
    M4 --> M5 --> O1
    O1 --> O2
    O1 --> O3
```

## 每一步做什么

| 步骤 | 输入 | 输出 | 说明 |
|---|---|---|---|
| 面板：从组装读出 | 分相组装、参考、候选 SNP | SNP × 单倍型的 0/1/缺失矩阵 | 见 [方法 §2](method.zh-CN.md) |
| 面板：群体 EM 学习 | 上一步的矩阵（可以没有）、未分相群体的等位计数 | 面板 q | 已有等位保持不变（`augment`），只学缺失和新增单倍型；没有组装时全部从头学（`denovo`） |
| 数读段：比对路线 | 读段、参考 | 每条读段在各 SNP 上的观测 | 最准，但要做全基因组比对 |
| 数读段：`kwin` / `kwin sv` | 读段、k-mer 索引或 SV 断点表 | SNP 计数/片段观测与 DEL/INS 断点计数 | 不比对，直接扫原始 FASTQ |
| HMM 判型 | 面板 q、读段观测或计数 | 剂量后验、判型、后验均值 | 使用 `rust_hmm` 精确引擎；大面板和高倍体自动启用按窗预选与束搜索剪枝，见 [algorithm-options.zh-CN.md](algorithm-options.zh-CN.md) |
| SV 联合分型（可选） | 锚点 SNP 状态后验、SV 断点计数、载体矩阵 | 联合 VCF 中的 DEL/INS 剂量后验 | 可通过 `sv-em` 修正嘈杂的 SV 载体面板 |
| 群体 LD 项 | 学习群体的等位计数、第一遍的后验均值 | 修正后的剂量后验 | 可选，只对杂合位点有小幅提高 |

## 面板的三种来源

| 手头有什么 | 面板怎么来 | 2× 准确率（苜蓿 1 号染色体） |
|---|---|---|
| 只有分相组装 | 直接用 16 条组装单倍型 | 0.789 |
| 分相组装 + 未分相群体 | 组装单倍型固定，EM 补缺失并新增 4 条 | **0.826** |
| 只有未分相群体，没有组装 | 16 条单倍型全部由 EM 学出 | 0.809 |

数字是 18 个测试样本、28 万个 SNP、读段级发射、比对路线下的结果，评测标准见 [benchmark.zh-CN.md](benchmark.zh-CN.md)。

## 各部分现在的状态

| 部分 | 状态 |
|---|---|
| 面板读出、比对路线计数、HMM 判型、读段级发射 | 已在苜蓿 1 号染色体上验证 |
| 群体 EM 学习面板（`augment`、`relearn`、`denovo`） | 已在苜蓿 1 号染色体上验证（`polydose learn` / `run`） |
| `kwin` 免比对 SNP 计数 | 已在苜蓿 1 号染色体上验证；全基因组读段上比比对路线低 0.5–2.6 个百分点 |
| 原生 `rust_hmm` 引擎、大面板预筛选、6×/8× 束搜索剪枝、Beta-Binomial 与高深度保护 | 已接入 CLI 并完成合成队列验证（[algorithm-options.zh-CN.md](algorithm-options.zh-CN.md)），待真实全基因组与多物种评测 |
| 结构变异（`DEL`/`INS`）断点计数与联合分型 | 已接入 CLI（`kwin sv`、`--sv-sites`、`--sv-panel`、`--sv-em`）并完成合成队列验证；苜蓿 1 号染色体缺失可行性见 [sv-feasibility.zh-CN.md](sv-feasibility.zh-CN.md) |
| 群体 LD 项 | 试验性，2× 杂合准确率 0.741 → 0.760，总准确率不变 |
| 从已分相 VCF（PGGB、Minigraph-Cactus）读入面板 | 已接入 CLI（`polydose panel` / [`scripts/vcf_to_panel.py`](../scripts/vcf_to_panel.py)），用苜蓿面板做了 245,743 位点 × 16 单倍型往返验证 |
| 真实全基因组运行、真实 6× 与 8× 基准评测 | 待服务器评测 |

## CLI 用法

### 从分相组装构建面板

~~~sh
polydose build-panel --ref ref.fa --haps h1.fa h2.fa h3.fa h4.fa --out panel
polydose build-panel --ref ref.fa --pafs h1=h1.paf h2=h2.paf h3=h3.paf h4=h4.paf \
  --out panel --summary-json panel.json --summary-txt panel.txt
~~~

`--haps` 用 minimap2 将单倍型组装比对到参考。`--pafs` 读取带 `cs` 标签的已有比对。两种输入都接受 `NAME=PATH` 来指定面板列名。输出包括 `.sites.tsv` 和 `.panel.tsv`，有合格断点等位时另写 `.sv_sites.tsv` 和 `.sv_panel.tsv`。仅需 SNP 面板时可加 `--no-sv`。

### 无分相面板时发现 SNP

~~~sh
polydose discover --vcf pileup.vcf.gz --out sites.tsv --summary-txt discovery.txt
polydose discover --ref ref.fa --bams s1.bam s2.bam --out sites.tsv
polydose discover --ref ref.fa --samplesheet samples.tsv --out sites.tsv
polydose run --ref ref.fa --sites sites.tsv --samplesheet samples.tsv \
  --em-mode denovo --work-dir run --out calls.vcf.gz
~~~

VCF 路径直接读取等位计数。BAM 与 FASTQ 路径调用 samtools 和 bcftools，FASTQ 先经 bwa-mem2 或 minimap2 比对。输出位点表可直接传给 `run`。

### 使用留一动态面板判定 SNP 剂量

缓存就绪时用 `call --iterative-panel`。从 FASTQ 起跑时用 `run --dynamic-panel`，计数后进入同一条动态路径。两个开关默认关闭。供体先用独立底座定相，每个目标调用时排除它自身和间接来自它的供体列。

```bash
polydose call --iterative-panel --sites sites.tsv --samplesheet targets.tsv \
  --cache-dir cache --panel assembly.tsv --panel-base-q p182.q.tsv \
  --panel-base-source-list training.ids --panel-donor-list donors.ids \
  --max-panel-haps 20 --reserve-base-haps 16 --cohort-qc \
  --out calls.vcf.gz --summary-json dynamic.json --summary-txt dynamic.txt
```

此设置在每个 20 列窗口保留与目标最匹配的 16 条基础列，余槽最多容纳 4 条合格供体列。默认容量为 16，`--reserve-base-haps 0` 表示由筛选统一分配槽位。`--panel-coarse-k` 默认 48，至少等于窗口容量。`--panel-iterations` 默认 2，设为 1 时只调用独立底座。

只用组装底座时传 `--panel`。组装与学习面板并用时，学习矩阵的前导单倍型列必须与组装列同序。组装面板的已知等位保持固定，缺失等位与额外列使用学习概率。纯学习底座只传 `--panel-base-q`。提供完整的训练样本清单可核验其独立性，清单与 VCF 目标有交集时会在计数前报错。未提供清单时，运行摘要将训练来源标记为未声明。

供体清单每行一个 ID。省略时允许目标互借，空清单关闭借用。目标清单以外的供体使用 `--cache-dir` 或 `<work-dir>/cache` 中已就绪且与位点表对齐的缓存。VCF 只包含目标样本，保留原始 AD 和 DP，兼容 `--cohort-qc`。

`--panel-phase-strategy posterior_copy` 默认使用供体读段，`posterior_only` 只使用拷贝状态概率。`--panel-low-confidence` 默认 `soft`，也可用 `nan`。稀疏锚点步长 `--panel-anchor-stride` 默认 8。窗口平均深度达到 `--panel-dense-min-depth`（默认 6）时，`--panel-dense-anchor-stride` 默认将步长缩至 2。设为 1 时逐位点设锚。`--panel-near-hamming` 默认 0，可控制近重复列的筛除。

动态 `run` 接受 `--em-mode auto` 或 `fixed`，两者均直接使用提供的独立底座。联合 EM、`--resume-em`、`--q`、联合 SV、碱基质量加权、`--genetic-map`、`--local-lam`、发射或错配参数拟合、拷贝先验和 `--soft-depth` 属于现有常规路径。动态路径可使用 `--max-depth-ratio`。动态调用每次完整运行，现有 `--resume` 的静态指纹尚未纳入独立底座、训练和供体清单、动态定相及窗口筛选设置。运行日志和摘要记录各轮耗时、候选面板规模、未覆盖率及留一审计汇总。

### 断点续跑联合分型

~~~sh
polydose call --sites panel.sites.tsv --panel panel.panel.tsv --samplesheet samples.tsv \
  --cache-dir cache --out calls.vcf.gz --resume --summary-json call.json
~~~

`call --resume` 使用 `<cache-dir>/call_ckpt`，`run --resume` 使用 `<work-dir>/call_ckpt`。使用相同的样本顺序、输入和推断选项重跑时，已校验的 SNP 和 SV 分块可直接复用。参数或输入不匹配时会报告检查点位置，并保留原文件。最终 VCF 原子发布，存在 `bgzip` 和 `tabix` 时生成索引。摘要记录复用块、新计算块和各段耗时。`run --resume-em` 用已有 q 矩阵继续面板拟合。

### 原生束搜索与片段 EM

Rust ABI 3 支持大状态空间的原生束搜索，包括 6× 和 8× 分析。`--hmm-engine auto` 或 `--hmm-engine rust` 可启用原生路径，支持片段、外部计数似然和 SV 锚点。窗口内有跨 SNP 的缓存片段观测时，`learn` 和 `run` 自动采用片段 EM。`--read-err` 设置拟合和分型的片段错配率，只有计数证据的窗口沿用位点级 EM。

### 群体质控和软深度保护

`polydose qc --vcf` 为已有群体 VCF 添加质控注记，输出
`qc_summary.tsv` 和 `qc_summary.txt`。用 `--summary-dir` 指定汇总目录。
倍性默认从输入头部读取，也可用 `--ploidy` 指定。`--min-dr2` 默认为 0.50。

`call` 和 `run` 可用 `--cohort-qc` 为最终 VCF 添加同样的注记，
用 `--qc-summary-dir` 指定汇总目录。系统提供 bgzip 和 tabix 时，
压缩输出会生成 BGZF 文件和 tabix 索引。

~~~bash
polydose qc --vcf calls.vcf.gz --out audited.vcf.gz --summary-dir qc --min-dr2 0.7
polydose call --sites sites.tsv --samplesheet samples.tsv --cache-dir cache \
  --panel panel.tsv --soft-depth --cohort-qc --qc-summary-dir qc --out guarded.vcf.gz
~~~

`--soft-depth` 按各样本有覆盖位点的中位深度限制高深度证据，
群体深度预筛标记为重复区的位点再乘 `--collapsed-weight`，默认 0.25，
设为 0 可屏蔽。HMM 使用加权的浮点计数和确定性稀疏保留的片段观测。
VCF 的 `AD` 和 `DP` 保留原始计数。`--soft-depth` 与
`--max-depth-ratio` 二选一，群体质控注记可以独立启用。

### 重组率、拷贝先验和碱基质量

`learn`、`call` 和 `run` 可在三种重组设置中择一。`--lam` 使用固定物理率，
`--genetic-map` 读取 `chrom pos cM` 三列图谱，含多个目标 SNP 的染色体至少需要两个锚点。
`--local-lam` 按面板的连锁不平衡估计局部相对率，再按 HMM 窗口切片。
提供参考面板时优先使用参考面板计算局部率。

`--alpha-ibd` 将拷贝共享先验权重固定在 `[0, 1)`，默认使用均匀多重集先验。
`--estimate-alpha-ibd` 基于首轮计数推断，从稀疏抽取的有覆盖位点中为
每个样本估计权重。这两个选项互斥，估计值可在运行 JSON 中查询。

扫描 FASTQ 时加 `--base-qualities` 可把 Phred 碱基质量保存到
`.obs.npz` 的可选 `qual` 列。调用和 EM 会使用已保存的质量值。
旧三列缓存沿用统一的 `--read-err`。原生质量感知发射和拷贝先验需要
Rust ABI 3 与 priors 扩展 ABI 1。调用续跑会校验软深度、重组率、拷贝先验
和片段观测缓存内容。

## 运行日志与统计汇总

所有子命令（子命令前后均可放置）均支持 `--log-level {DEBUG,INFO,WARNING,ERROR}`、`-v`/`--verbose`、`-q`/`--quiet` 与 `--log-file PATH`（如 `run_log.txt`），输出带时间戳的纯文本样本/chunk 进度、吞吐速率、ETA、分阶段耗时与峰值内存 RSS。`build-panel`、`count`、`learn`、`call` 和 `run` 支持 `--summary-txt PATH` 与 `--summary-json PATH`。`discover` 支持 `--summary-txt PATH`。

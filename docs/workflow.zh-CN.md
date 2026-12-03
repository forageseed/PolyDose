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

## 运行日志与统计汇总

所有子命令（子命令前后均可放置）均支持 `--log-level {DEBUG,INFO,WARNING,ERROR}`、`-v`/`--verbose`、`-q`/`--quiet` 与 `--log-file PATH`（如 `run_log.txt`），输出带时间戳的纯文本样本/chunk 进度、吞吐速率、ETA、分阶段耗时与峰值内存 RSS。`count`、`learn`、`call`、`run` 另支持 `--summary-txt PATH`（人可读 `.txt` 运行报告）与 `--summary-json PATH`（结构化 JSON 摘要）。

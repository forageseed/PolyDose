# PolyDose

[English](README.md) | **中文**

**基于单倍型的同源多倍体低深度测序 SNP 与结构变异等位剂量推断工具。**

PolyDose 用低深度（1–10×）短读段估计等位剂量（倍性为 *P* 时范围为 `0`–`P`）。它把每个样本看作由已分相参考单倍型面板（或直接由未分相群体通过 EM 从头学出的创始人单倍型）拼接而成的“镶嵌体”。updog、读段比例等逐位点方法只看单个位点的读段；PolyDose 让同一段单倍型上的许多相邻位点共享读段及跨位点片段相位证据，这是它在低深度下更准的主要原因。

> 状态：研究原型持续演进中。真实测序数据的准确率基准目前覆盖同源四倍体苜蓿（*Medicago sativa*）1 号染色体；原生 Rust HMM 内核、大面板窗口预筛选、6×/8× 束搜索剪枝、稳健发射模型与 DEL/INS 联合分型均已实现并通过本地合成队列验证，真实全基因组与多物种评测待后续开展。

## 原理

1. **参考面板（或无组装从头学习）。** 由分相单倍型组装或已分相 VCF（`polydose panel`）提取 SNP × 单倍型矩阵（0/1/缺失）。有未分相群体短读段时，分块群体 EM 可补全缺失等位、扩充新单倍型（`augment`），或在完全没有组装时从零学习创始人单倍型（`denovo`）。
2. **免比对等位与 SV 断点计数（`kwin`）。** 支持现有比对结果（`bcftools mpileup -a AD`），也可直接运行 Rust 免比对计数器 **kwin**：
   - 对于 SNP，`kwin` 用全基因组唯一 k-mer（可选泛基因组 decoy 过滤）锚定读段，仅在每个 SNP 前后 ±15 bp 局部窗口判定，避免邻近变异和 indel 引起的参考偏好；跨多 SNP 的片段观测会缓存用于读段级相位发射。
   - 对于缺失和插入（`kwin sv`），`kwin` 对左右参考断点与替代连接断点窗口执行容错匹配与双端去重计数。
3. **多倍体 Li–Stephens HMM（`rust_hmm` + Python）。**
   - **隐状态：** 从面板中有放回地取 *P* 条单倍型组成的多重集，共 C(H+P−1, P) 个；H = 16、P = 4 时为 3,876 个。
   - **原生引擎与大状态扩展：** `rust_hmm` 利用 *(P−1)*-拷贝余数边缘组实现结构化单拷贝转移，并用前向检查点压缩内存；面对大面板或高倍体时，通过窗口单倍型预筛选（`--max-panel-haps`）和活跃状态束搜索剪枝（`--beam-max-states`）控制耗时与内存。
   - **发射与高深度保护：** 支持读段级片段相位发射与位点级二项/Beta-Binomial 发射（可选 `--ref-bias`、参数估计与 `--max-depth-ratio` 重复区高深度防护）。
   - **SV 联合分型与输出：** 将 DEL/INS 挂载到最近 SNP 的拷贝状态后验，可选用群体 EM 修正嘈杂的 SV 载体矩阵（`--sv-em`），并流式输出联合多样本 VCF（含最大后验剂量、后验概率及适合 GWAS/GS 的后验均值剂量）。

PolyDose 不需要系谱，也不需要预先分型。整体流程图见 [docs/workflow.zh-CN.md](docs/workflow.zh-CN.md)，完整模型见 [docs/method.zh-CN.md](docs/method.zh-CN.md)，进阶算法参数与 SV 用法见 [docs/algorithm-options.zh-CN.md](docs/algorithm-options.zh-CN.md)。

## 初步结果（苜蓿 1 号染色体）

数据与真值：
- 苜蓿 1 号染色体，5 万个 SNP（及下文的全部 28.1 万密 SNP），16 条单倍型面板，18 个留出样本。
- 低深度数据从同一测序文库真实下采样得到。
- 真值是同一样本全深度（约 30×）数据的 updog 分型，不依赖任何参评方法。完整评测标准见 [docs/benchmark.zh-CN.md](docs/benchmark.zh-CN.md)，DeepCaller 交叉核验与面板规模影响见 [docs/truth-check.zh-CN.md](docs/truth-check.zh-CN.md)，缺失 SV 可行性评估见 [docs/sv-feasibility.zh-CN.md](docs/sv-feasibility.zh-CN.md)。

在 5 万个 SNP、位点级发射（真值后验 ≥ 0.95）下的剂量精确率（括号内为各剂量召回率均值）：

| 深度 | PolyDose | varigraph 1.0.8 | varigraph + 我们的多倍体修复¹ | 读段比例² |
|---|---|---|---|---|
| 1× | **0.661** (0.617) | 0.260 (0.286) | 0.625 (0.584) | 0.561 (0.458) |
| 2× | **0.733** (0.692) | 0.289 (0.312) | 0.690 (0.648) | 0.614 (0.520) |
| 5× | **0.837** (0.805) | 0.362 (0.374) | 0.767 (0.725) | 0.737 (0.671) |
| 10× | **0.909** (0.886) | 0.486 (0.469) | 0.819 (0.778) | 0.820 (0.775) |

¹ [JiaoLab2021/varigraph#23](https://github.com/JiaoLab2021/varigraph/pull/23)
² 只统计至少有一条读段的位点：1× 时为 66%，2× 时为 88%。

苜蓿 1 号染色体进一步实测结果（详见 [docs/benchmark.zh-CN.md](docs/benchmark.zh-CN.md) 与 [docs/sv-feasibility.zh-CN.md](docs/sv-feasibility.zh-CN.md)）：
- **全密 SNP（28.1 万）+ 读段级发射 + 群体 EM（182 样本学出 `16 + 4` 面板）：** 2× hard 精确率 **0.826**，杂合精确率 **0.741**，剂量 $r^2$ **0.889**（1× hard **0.769**）。
- **无组装 `denovo` EM（仅用 182 份未分相短读段从零学出 16 条单倍型）：** 2× hard 精确率 **0.809**，剂量 $r^2$ **0.882**。
- **缺失结构变异（SV，2× 下 `ride + reads + SV EM`）：** hard 精确率 **0.929**，杂合精确率 **0.596**（超过逐位点基线 `0.285` 的两倍）。

## 快速开始（命令行）

编译两个 Rust crate（计数器 `kwin` 与原生 HMM 引擎 `rust_hmm`）并安装 `polydose`（可选用 [environment.yml](environment.yml) 建环境；完整基准工具见 [environment-bench.yml](environment-bench.yml)）：

```bash
# 可选 conda 环境：
# conda env create -f environment.yml && conda activate polydose

cargo build --locked --release --manifest-path kwin/Cargo.toml
cargo build --locked --release --manifest-path rust_hmm/Cargo.toml
pip install -e .
```

内置示例包含 100 个 SNP，默认使用片段分型（[示例说明](examples/tiny_tetraploid/README.md)）：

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

从双端 FASTQ 列表（`samples.tsv`，含 `sample`、`fq1`、`fq2`）直接运行完整或分步流程：

```bash
# 1. 可选：从已分相 VCF 提取面板和候选 SNP
polydose panel panel_phased.vcf.gz ref_panel

# 2. 一步完成 FASTQ -> kwin -> 分块群体 EM -> 多样本联合 VCF（自动启用 rust_hmm）
polydose run --ref ref.fa --sites ref_panel.sites.tsv --panel ref_panel.panel.tsv \
  --samplesheet samples.tsv --work-dir work/ --out cohort.vcf.gz --ploidy 4 --threads 8

# 3. 分步运行（计数 -> 学习面板 -> 联合判型），支持无参考组装的 denovo 从头学习
polydose count --ref ref.fa --sites sites.tsv --samplesheet samples.tsv --cache-dir work/cache --jobs 4 --kwin-threads 4
polydose learn --sites sites.tsv --samplesheet samples.tsv --cache-dir work/cache --mode denovo --k-founders 16 --out work/q.tsv --threads 8
polydose call --ref ref.fa --sites sites.tsv --samplesheet samples.tsv --cache-dir work/cache --q work/q.tsv --out cohort.vcf.gz --threads 8

# 4. 大面板 / 高倍体（窗口单倍型预筛选 + 活跃状态束搜索剪枝）
polydose run --ref ref.fa --sites sites.tsv --panel large_panel.tsv --samplesheet samples.tsv \
  --work-dir work_6x/ --out cohort_6x.vcf.gz --ploidy 6 --max-panel-haps 16 --beam-max-states 4096

# 5. 过离散计数与高深度重复区防护（正常深度位点保留片段相位证据）
polydose run --ref ref.fa --sites sites.tsv --panel panel.tsv --samplesheet samples.tsv \
  --work-dir work_robust/ --out cohort_robust.vcf.gz --emission betabinom --estimate-emission --max-depth-ratio 2.0

# 6. SNP + DEL/INS 结构变异联合分型
polydose run --ref ref.fa --sites sites.tsv --panel panel.tsv --samplesheet samples.tsv \
  --sv-sites sv.tsv --sv-panel sv_carriers.tsv --sv-em all \
  --work-dir work_sv/ --out cohort_joint.vcf.gz
```

输出 VCF 包含群体 `INFO`（`NS`、`DP`、`AC`、`AN`、`AF`、`DR2`，启用 SV 分型时另含 `SVTYPE`、`END`、`SVLEN`）和逐样本 `FORMAT`（`GT:DS:GP:MP:AD:DP`）。详细参数见 [docs/algorithm-options.zh-CN.md](docs/algorithm-options.zh-CN.md)。

## 计划

- [x] 整理命令行工具（`polydose panel`、`count`、`learn`、`call`、`run`），支持 FASTQ 输入与联合多样本 VCF 输出
- [x] 用更密的 SNP 集并实现读段级片段相位发射
- [x] 原生 Rust HMM 引擎（`rust_hmm`），基于结构化单拷贝转移与前向检查点降内存
- [x] 大面板按窗单倍型预筛选（`--max-panel-haps`）与高倍体束搜索剪枝（`--beam-max-states`，已完成合成 6×/8× 验证）
- [x] 可选 Beta-Binomial 过离散、重复区高深度防护，以及 DEL/INS 断点计数与联合 SV 分型（`kwin sv`、`--sv-sites`、`--sv-em`）
- [ ] 苜蓿全基因组实测与真实 6×/8× 多物种数据集基准评测
- [ ] 1–2× 低深度剂量用于下游 GWAS 与基因组选择（GS）的收益对比

## 相关工作

- **模型来源：** Li & Stephens 单倍型拷贝模型（2003）。二倍体低深度填充工具 STITCH、QUILT、GLIMPSE2 基于同一思路。
- **多倍体单倍型 HMM：** MAPpoly、polyqtlR、PolyOrigin 需要 F1 或多亲本杂交群体的系谱。
- **逐位点剂量分型：** updog、polyRAD、fitPoly 逐个位点判定剂量。
- **k-mer 图分型：** varigraph。

## 引用

论文准备中。

## 许可证

MIT License，详见 [LICENSE](LICENSE)。

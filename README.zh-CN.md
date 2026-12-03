# PolyDose

[English](README.md) | **中文**

**基于单倍型的同源多倍体低深度测序等位剂量推断。**

PolyDose 用低深度（1–10×）短读段估计 SNP 的等位剂量（四倍体为 0–4）。它把每个样本看作由已分相的参考单倍型面板拼接而成的“镶嵌体”。updog、读段比例等逐位点方法只看单个位点的读段；PolyDose 让同一段单倍型上的许多相邻位点共享读段证据，这是它在低深度下更准的主要原因。

> 状态：研究原型。目前只在同源四倍体苜蓿（*Medicago sativa*）的一条染色体上验证过，接口和文件格式还会改变。

## 原理

1. **参考面板。** 把已分相的单倍型组装（例如 4 个四倍体 T2T 组装 × 每个 4 条单倍型 = 16 条）比对到参考基因组，在每个候选 SNP 上读出各单倍型的等位（0/1/缺失）。
2. **等位计数。** 需要每个样本在候选 SNP 上的 ref/alt 读段数，有两种来源：
   - 已有的比对结果（`bcftools mpileup -a AD`）；
   - **kwin**，不经比对的计数器。它用参考和面板单倍型中“全基因组唯一”的 k-mer 锚定读段，只在每个 SNP 前后 ±15 bp 内判断，所以已知的相邻变异和读段其他位置的插入缺失不会导致整条读段被丢弃。
3. **多倍体 Li–Stephens HMM。**
   - **隐状态：** 从面板中有放回地取 *P* 条单倍型（*P* 为倍性）组成的多重集，共 C(H+P−1, P) 个；H = 16、P = 4 时为 3,876 个。
   - **转移：** 相邻 SNP 之间允许一条拷贝以每 bp 速率 λ 换成另一条单倍型，另加少量均匀跳转以增强稳健性。计算量与状态数成线性。
   - **发射：** 每条拷贝以概率 θ 与被拷贝的单倍型不同，由此得到真实剂量 *d* 的分布；再结合以 *d/P* 为期望比例、含测序错误项的二项读段似然。
   - **输出：** 前向–后向算法给出每个位点的剂量后验，以及最大后验剂量、后验概率（可用于过滤）和后验均值剂量（可直接用于 GWAS 或基因组预测）。

PolyDose 不需要系谱，不需要预先分型，也不需要逐位点拟合等位偏好。整体流程图见 [docs/workflow.zh-CN.md](docs/workflow.zh-CN.md)，完整模型见 [docs/method.zh-CN.md](docs/method.zh-CN.md)。

## 初步结果

数据与真值：
- 苜蓿 1 号染色体，5 万个 SNP，16 条单倍型的面板，18 个留出样本。
- 低深度数据从同一测序文库真实下采样得到。
- 真值是同一样本全深度（约 30×）数据的 updog 分型，不依赖任何参评方法。完整评测标准见 [docs/benchmark.zh-CN.md](docs/benchmark.zh-CN.md)。 用第二个软件（DeepCaller）核对该真值、以及面板规模的影响见 [docs/truth-check.zh-CN.md](docs/truth-check.zh-CN.md)。

在后验 ≥ 0.95 的真值判型上的剂量精确率（0–4）。括号内是平衡精确率，即各剂量类别召回率的平均：

| 深度 | PolyDose | varigraph 1.0.8 | varigraph + 我们的多倍体修复¹ | 读段比例² |
|---|---|---|---|---|
| 1× | **0.661** (0.617) | 0.260 (0.286) | 0.625 (0.584) | 0.561 (0.458) |
| 2× | **0.733** (0.692) | 0.289 (0.312) | 0.690 (0.648) | 0.614 (0.520) |
| 5× | **0.837** (0.805) | 0.362 (0.374) | 0.767 (0.725) | 0.737 (0.671) |
| 10× | **0.909** (0.886) | 0.486 (0.469) | 0.819 (0.778) | 0.820 (0.775) |

¹ [JiaoLab2021/varigraph#23](https://github.com/JiaoLab2021/varigraph/pull/23)
² 只统计至少有一条读段的位点：1× 时为 66%，2× 时为 88%。

其他结果：
- 2× 时剂量与真值的 r²：PolyDose 为 0.82，读段比例为 0.63。
- 10× 时杂合位点（剂量 1–3）的精确率为 0.828。
- 每个深度 18 个样本，运行几分钟，内存约 3 GB。

## 快速开始（命令行）

编译免比对计数器 `kwin`（需要 Rust 工具链）并安装 `polydose`（可选使用 `environment.yml` 建环境；复现完整基准测试可用 `environment-bench.yml`）：

```bash
# 可选 conda 环境：
# conda env create -f environment.yml && conda activate polydose

cargo build --release --manifest-path kwin/Cargo.toml
pip install -e .
```

内置示例包含 100 个 SNP，默认使用片段分型。[示例数据](examples/tiny_tetraploid/README.md)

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

从双端 FASTQ 列表（`samples.tsv`，含 `sample`、`fq1`、`fq2`）直接完成群体联合基因分型与 VCF 输出：

```bash
# 1. 可选：从已分相 VCF 提取面板和候选 SNP
polydose panel panel_phased.vcf.gz ref_panel

# 2. 一步完成 FASTQ -> kwin -> 分块群体 EM -> 多样本联合 VCF
polydose run --ref ref.fa --sites ref_panel.sites.tsv --panel ref_panel.panel.tsv \
  --samplesheet samples.tsv --work-dir work/ --out cohort.vcf.gz --ploidy 4 --threads 8

# 或分步运行（计数 -> 学习面板 -> 联合判型），支持无参考组装的 denovo 从头学习：
polydose count --ref ref.fa --sites sites.tsv --samplesheet samples.tsv --cache-dir work/cache --jobs 4 --kwin-threads 4
polydose learn --sites sites.tsv --samplesheet samples.tsv --cache-dir work/cache --mode denovo --k-founders 16 --out work/q.tsv --threads 8
polydose call --ref ref.fa --sites sites.tsv --samplesheet samples.tsv --cache-dir work/cache --q work/q.tsv --out cohort.vcf.gz --threads 8
```

输出 VCF 包含群体 `INFO`（`NS`、`DP`、`AC`、`AN`、`AF`、`DR2`）和逐样本 `FORMAT`（`GT:DS:GP:MP:AD:DP`）。

## 计划

- [x] 整理命令行工具（`polydose panel`、`count`、`learn`、`call`、`run`），支持 FASTQ 输入和联合 VCF 输出
- [x] 用更密的 SNP 集（全部已知 SNP，而不是子集）
- [x] 读段级发射：利用一条读段跨过多个 SNP 时携带的相位信息（原型：1× 精确率 0.661 → 0.727，2× 0.733 → 0.789，见 [docs/benchmark.zh-CN.md](docs/benchmark.zh-CN.md)）
- [ ] 全基因组大队列实测与六倍体、八倍体验证（已支持多染色体 `kwin` 及任意 `--ploidy` 参数）
- [ ] 更大的面板：按区域预选候选单倍型
- [ ] 在更多物种和面板上评测

## 相关工作

- **模型来源：** Li & Stephens 单倍型拷贝模型（2003）。二倍体低深度填充工具 QUILT、GLIMPSE2 基于同一思路。
- **多倍体单倍型 HMM：** MAPpoly、polyqtlR、PolyOrigin 需要 F1 或多亲本杂交群体的系谱。
- **逐位点剂量分型：** updog、polyRAD、fitPoly 逐个位点判定剂量。
- **k-mer 图分型：** varigraph。

## 引用

论文准备中。

## 许可证

MIT License，详见 [LICENSE](LICENSE)。

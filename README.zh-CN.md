# PolyDose

[English](README.md) · [使用教程](docs/workflow.zh-CN.md) · [MIT 许可证](LICENSE)

PolyDose 从低深度测序数据估计每个样本携带几份替代等位基因（ALT）。它利用相邻 SNP 和跨位点的读段片段进行推断。可以提供已分相的单倍型面板，也可以让软件从群体中学习单倍型。

二倍体用 `--ploidy 2`，同源四倍体用 `--ploidy 4`。测序深度 2× 和生物学倍性是两个量。不同倍性的样本请分开运行。

## 安装

准备 Python 3.10 或更新版本，以及带 Cargo 的稳定版 Rust。在独立 Python 环境中运行下列命令。

```sh
git clone https://github.com/forageseed/PolyDose.git
cd PolyDose
cargo build --locked --release --manifest-path kwin/Cargo.toml
cargo build --locked --release --manifest-path rust_hmm/Cargo.toml
python -m pip install -e .
polydose --version
```

FASTQ 计数器 `kwin` 和 Rust HMM 分别编译。可编辑安装会从源码目录找到它们。如果移动了产物，请用 `POLYDOSE_KWIN_BIN` 和 `POLYDOSE_HMM_LIB` 指定绝对路径。

## 跑通示例

进入仓库根目录运行。下方命令使用 Bash 的反斜杠续行语法。在 PowerShell 中请去掉行尾反斜杠并合成一行。

```sh
polydose run \
  --ref examples/tiny_tetraploid/ref.fa \
  --sites examples/tiny_tetraploid/sites.tsv \
  --panel examples/tiny_tetraploid/panel.tsv \
  --samplesheet examples/tiny_tetraploid/samples.tsv \
  --work-dir work_tiny --out work_tiny/cohort.vcf.gz \
  --ploidy 4 --em-mode fixed --threads 2 --jobs 1 --kwin-threads 2
```

输出应有 100 条 SNP 记录、4 个样本。[合成示例](examples/tiny_tetraploid/README.md)附有真实剂量表，可用来检查安装。

## 读懂结果

| VCF 字段 | 含义 |
| --- | --- |
| `GT` | 最大后验剂量对应的未分相基因型 |
| `DS` | ALT 拷贝数的后验均值 |
| `GP` | 从 0 到指定倍性的各剂量后验概率 |
| `MP` | 最大剂量后验概率 |
| `AD`、`DP` | REF 与 ALT 的观测计数及其总和 |

例如，二倍体的 `GP=0.1,0.7,0.2` 对应 `GT=0/1`、`DS=1.1`、`MP=0.7`。下游分析允许使用连续剂量时，可用 `DS` 保留不确定性。

[使用教程](docs/workflow.zh-CN.md)介绍已分相 VCF、无面板群体和已知缺失与插入断点三种流程。完整参数见 `polydose run --help`。

**作者** · Zhicheng Jia

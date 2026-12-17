# 用自己的样本分型

[快速上手](../README.zh-CN.md) · [English](workflow.md)

所有输入须采用同一参考组装和一致的染色体名称。准备制表符分隔的 `samples.tsv`，每个样本 ID 唯一，相对路径以样本表所在目录为起点。

```text
sample	fq1	fq2
A	reads/A_1.fq.gz	reads/A_2.fq.gz
B	reads/B_1.fq.gz	reads/B_2.fq.gz
```

下面的示例采用不同倍性，运行时请按样本实际倍性设置。更换参考、位点表或读段后，请使用新的工作目录。

## 1. 从已分相的 VCF 开始

把供体基因型转换成单倍型面板，再用固定面板给二倍体样本分型。

```sh
polydose panel donors.vcf.gz donors
polydose run --ref ref.fa --sites donors.sites.tsv --panel donors.panel.tsv \
  --samplesheet samples.tsv --ploidy 2 --em-mode fixed \
  --work-dir work_fixed --out fixed.vcf.gz --summary-json fixed.json
```

转换后得到四列 SNP 表（染色体、从 1 起算的位置、REF、ALT）和面板矩阵。VCF 声明 `FORMAT/PS` 时，转换程序还会记录相位块。请把相位块文件和面板放在一起。

## 2. 无面板时从群体学习

已有四列双等位 SNP 表时，直接执行第二条命令。需要从 FASTQ 发现候选 SNP 时，请准备 `samtools`、`bcftools` 和 `bwa-mem2` 或 `minimap2`。尽量选择有代表性的群体进行发现和学习。

```sh
polydose discover --ref ref.fa --samplesheet samples.tsv --out sites.tsv \
  --threads 4 --summary-txt discovery.txt
polydose run --ref ref.fa --sites sites.tsv --samplesheet samples.tsv \
  --ploidy 4 --em-mode denovo --work-dir work_denovo \
  --out denovo.vcf.gz --summary-json denovo.json
```

第一步生成候选 SNP 表。第二步学习创始单倍型，写入 `work_denovo/panel_learned.q.tsv`，随后对样本分型。默认学习阶段使用位点计数，分型阶段会利用可用的片段观测。可在汇总文件中核对 `fragment_samples`。

## 3. 联合分型已知缺失和插入

每条已分相单倍型准备一个 FASTA。第一条命令调用 `minimap2`，找到合格断点后才会生成两份 SV 表。默认最小长度为 50 bp。确认两份表都存在后再执行第二条命令。

```sh
polydose build-panel --ref ref.fa --haps h1.fa h2.fa h3.fa h4.fa --out asm
polydose run --ref ref.fa --sites asm.sites.tsv --panel asm.panel.tsv \
  --sv-sites asm.sv_sites.tsv --sv-panel asm.sv_panel.tsv --sv-em none \
  --samplesheet samples.tsv --ploidy 4 --em-mode fixed \
  --work-dir work_joint --out joint.vcf.gz --summary-json joint.json
```

`--sv-em none` 固定输入的携带概率，`unknown` 允许用群体数据学习缺失项。每个事件在同一染色体上都需要 SNP 锚点。VCF 报告给定缺失或插入等位基因的剂量。这个流程不估算绝对拷贝数，也不负责重复扩增分型或全基因组短 InDel 发现。

## 检查输出

```sh
polydose qc --vcf joint.vcf.gz --out joint.qc.vcf.gz --summary-dir qc
```

查看 `qc/qc_summary.tsv` 和 VCF 的深度及置信度字段。即使 `DP=0`，模型也可能依据连锁标记给出基因型。长任务可从第一次执行 `run` 时加入 `--resume`，中断后以相同参数重跑，复用已验证的分块。

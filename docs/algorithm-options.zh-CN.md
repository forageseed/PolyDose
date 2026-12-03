# 可选原生 HMM、大面板与结构变异分型参数

[English](algorithm-options.md) | **中文**

在源码目录中，可在 Windows 或 Linux 上用 Cargo 编译两个 Rust crate：

~~~sh
cargo build --locked --release --manifest-path kwin/Cargo.toml
cargo build --locked --release --manifest-path rust_hmm/Cargo.toml
~~~

当能够加载共享库时，命令行默认对精确 SNP 推断使用原生 Rust HMM。如果 Python 包安装位置不在源码检出目录内，可通过 `POLYDOSE_HMM_LIB` 指定动态库的绝对路径。可用 `--hmm-engine python` 强制使用 SciPy 实现，或用 `--hmm-engine rust` 要求必须成功加载原生库。需编译 ABI version 2 才能使用原生锚点后验输出。FASTQ SNP 计数器仍由独立的 `kwin` 可执行文件提供。

## 大面板与高倍体

当完整面板产生超过 15,000 个不同的多重集状态时，CLI 会按样本和窗口最多预选 16 条局部单倍型。可通过 `--max-panel-haps K` 指定上限，或设为 `0` 保留全部单倍型参与计算。筛选优先挑选无冗余且能共同解释读段计数的局部单倍型，并将原始面板列索引映射回局部状态空间。

若局部状态数仍超过 15,000，CLI 会切换为基于计数的束搜索（beam）HMM。默认最多保留 4,096 个活跃状态，并覆盖计算候选质量目标 0.999。可用 `--beam-max-states` 指定显式切换阈值与状态容量上限，用 `--beam-mass` 调整目标质量。候选扩展之外的质量做近似处理；保留下的活跃状态同时用于前向与后向平滑计算。

## 计数发射模型与高深度保护

使用 `--emission betabinom --emission-rho 0.05` 可开启过离散建模，设为 `0` 时等价于二项分布模型。`--ref-bias B` 将 ALT 优势比乘以 `B`，调整后的 ALT 期望比例为 *pB/(pB + 1 − p)*，因此小于 1 的值偏向参考等位基因。启用 `--estimate-emission` 时，`learn` 和 `call` 会在随机采样的掩码位点上用侧翼计数推断拷贝路径，从而估计群体级发射参数。

`--max-depth-ratio 2.0` 将有效深度封顶在单个样本有覆盖位点中位深度的 2 倍：保留原始 ALT 比例，并按封顶深度与原始深度之比衰减剂量特异性似然的对比度，以抑制潜在塌缩重复区读段的影响。VCF 中的 `AD` 和 `DP` 仍保留原始计数。

当存在片段观测（`.obs.npz`）时，精确 HMM 会继续用片段推断拷贝路径，并在计算逐位点剂量后验时应用所配置的计数似然。启用高深度保护时，会过滤掉落在超过该样本深度上限位点上的片段观测；同一片段上剩余的正常深度观测仍继续联合参与相位推断。在 `call` 中传 `--site-only` 或在 `run` 中传 `--no-obs` 可显式切回纯计数模式；beam HMM 目前也仅使用计数模式。

使用固定二值参考面板时，可在 `call` 或 `run` 上加 `--estimate-copy-mismatch`，在基于计数的 SNP 分型期间从被掩码的样本位点拟合单拷贝等位错配率。PolyDose 先掩码目标 SNP、用侧翼计数推断名义面板剂量，再对照该位点的观测读段拟合错配率；命令行传入的 `--theta` 作为初始侧翼模型，若采样数据没有可用面板行则直接回退到该初值。当设置 `--max-depth-ratio` 时，超过深度上限的位点不参与拟合；若同时启用 `--estimate-emission`，错配率拟合会一并使用估计出的等位偏好和过离散参数。

## DEL 与 INS 断点计数

在 `count` 或 `run` 中加入 `--sv-sites sv.tsv` 开启结构变异断点计数。表头必须包含 `chrom`、`pos`、`end`、`svtype`、`svlen`、`ref_left`、`ref_right` 与 `alt_junction`；三条序列字段分别为两侧各 15 bp 的 30 bp 窗口。可选 `id` 列用于提供唯一 VCF ID。`POS` 为 1-based REF 锚点碱基；对于 `DEL`，`END` 为最后一个被缺失碱基，对于 `INS`，`END` 等于 `POS`；`SVLEN` 对 `DEL` 为负值、对 `INS` 为正值。若不使用 FASTA 运行 `call`，可通过可选 `ref` 列提供锚点碱基；基于 FASTQ 的工作流会直接从 `--ref` 读取该碱基。

在 `run` 或 `call` 中传入 `--sv-panel carriers.tsv` 可提供 SV 载体概率矩阵：首列为 SV ID，其余各列以 SNP 面板中的单倍型名称命名，单元格取值为 `[0, 1]` 的概率或 `NA`。`--sv-em unknown` 仅学习缺失条目，`--sv-em all` 允许同时更新已知条目，`--sv-em none` 直接使用给定概率。每个 SV 由同一染色体上距 `POS` 最近的 SNP 提供拷贝状态后验（每条 SV 所在染色体需至少有一个 SNP）。精确 Rust 分型路径（含带片段观测的读段模式）直接返回这些锚点状态后验；SNP 核心窗口保持常规染色体切分，仅当单个窗口内唯一 SV 锚点数超过内存预算时才细分。计算中 `DEL` 的参考支持取左右两个参考断点平均，写回 VCF `AD` 时取整；`INS` 直接使用所提供断点的参考与替代支持。`DEL` 和 `INS` 记录与 SNP 按坐标顺序混排写入同一个 VCF。

`count` 会在 SNP 缓存旁写出 `<sample>.sv.counts.npz`；后续传入相同 SV 表和缓存目录时，`call` 可直接复用这些缓存文件。

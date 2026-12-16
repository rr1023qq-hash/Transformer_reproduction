# PyTorch 基线迁入与接口对照

当前团队分支接收 Multi30k 德语 → 英语的已验证 PyTorch 基线。模型部分按 `MODEL_INTERFACE.md` 的 Batch First 约定重组，方便 Encoder、Decoder 和注意力分别迁移。原实现基于 Victor Huang 的 MIT 项目，许可证在 `pytorch_baseline/LICENSE`，原始基准提交为 `132907dd272e2cc92e3c10e6c4e783a87ff8893d`。

## 代码位置

| 文件 | 职责 |
| --- | --- |
| `pytorch_baseline/models/embedding.py`、`positional_encoding.py` | 词嵌入、可选输入缩放、正弦位置编码 |
| `pytorch_baseline/models/attention.py`、`feed_forward.py` | 缩放点积、多头注意力与位置前馈网络 |
| `pytorch_baseline/models/encoder.py`、`decoder.py` | 分别处理源特征和目标特征，子层使用 Post-LN |
| `pytorch_baseline/models/transformer.py` | 封装编码、解码、掩码和目标投影 |
| `pytorch_baseline/models/translator.py`、`optim.py` | Beam Search 和原 Noam 调度 |
| `pytorch_baseline/preprocess.py`、`data_pipeline.py` | Multi30k 分词、词表、JSONL、PAD 批处理 |
| `pytorch_baseline/train.py`、`translate.py`、`evaluate.py` | 训练、推理和固定口径 BLEU 入口 |

## 调用约定

- 模型接收 `src[B,S]`、`tgt[B,T]`，并返回 `logits[B,T,V]`。训练和验证在计算损失前展开 `B,T` 两维。
- `Encoder.forward(x, src_mask=None)` 接收 `x[B,S,D]`，输出 `memory[B,S,D]`。`Decoder.forward(x, memory, tgt_mask=None, src_mask=None)` 输出 `[B,T,D]`。模型的 `encode` 和 `decode` 接收 ID 并负责原版嵌入、位置编码、输入 dropout 与输入 LayerNorm。
- Padding Mask 的形状为 `[B,1,L]`，Causal Mask 为 `[1,T,T]`。`True` 表示允许关注，注意力权重形状为 `[B,H,Lq,Lk]`。
- 保留实验 A 的权重键名、张量布局、输入缩放、双词表索引及原 Beam Search 计算。历史权重仍用 `configs/base_a.json` 对应的数据和词表。团队统一词表实验使用 `configs/base_shared_vocab.json`，把预处理输出写到独立目录后启用三处权重共享。

## 迁移验收

1. 用固定 Batch 比对词表索引、padding、mask、位置编码与注意力输出。
2. 在 eval 模式载入同一组权重，比对 `[B,T,V]` 的 logits。用模型的真实参数键映射权重，逐层记录矩阵需要转置的位置。
3. 用同一批 teacher forcing 输入对齐 PAD 排除、label smoothing、梯度及一次 Noam/Adam 更新。
4. 在固定 Beam Size 4、最大长度 100、`alpha=0.7` 的条件下对比生成 ID。实验 A 的历史译文存在 13 条未生成 EOS，保留为行为对照。

## 本地材料位置

| 资料 | 团队仓库中的位置 |
| --- | --- |
| 原始语料和处理语料 | `pytorch_baseline/data/{raw,processed}/` |
| 实验 A 最佳权重 | `pytorch_baseline/models/checkpoints/base-a/model.chkpt` |
| 原始训练记录 | `experiments/logs/base-a/` |
| 原始译文、推理记录、评分、错误分析 | `experiments/results/base-a/`，分析文件在 `analysis/` |
| 训练曲线 | `experiments/figures/base-a/` |
| 各阶段原报告 | `reports/original_reproduction/base-a/` |
| 迁入前源码、原项目配置与 Git 历史 | `reports/original_reproduction/source_snapshot/` |

原始记录按字节保存，包含历史路径的运行脚本以归档方式保留。新运行使用团队入口。`source_snapshot/transfer_manifest.json` 记录每个复制文件和 SHA-256，Git bundle 与原工作区记录在同一目录。团队协作仓库的 Git 历史和原项目的 Git 历史分别保留。

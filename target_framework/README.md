# Transformer 迁移到 Jittor

下文命令均在 `Transformer_reproduction/` 项目根目录执行。迁移实现复用原复现实验的 Multi30k 德语→英语数据和第 18 轮 Base-A 权重。

## 文件对应关系

| PyTorch 快照文件 | Jittor 文件 | 职责 |
| --- | --- | --- |
| `transformer/Modules.py` | `target_framework/models/modules.py` | 缩放点积注意力 |
| `transformer/SubLayers.py` | `target_framework/models/sublayers.py` | 多头注意力、前馈网络、残差连接和归一化 |
| `transformer/Layers.py` | `target_framework/models/layers.py` | Encoder Layer 和 Decoder Layer |
| `transformer/Models.py` | `target_framework/transformer.py` | 位置编码、Embedding、Encoder、Decoder 和整网 |

数据读取、训练和翻译的入口分别为 `data_pipeline.py`、`train.py` 和 `translate.py`。权重转换入口为 `checkpoints.py`，逐层比对入口为 `verify.py`。

## 安装

在 Python 3.11 的环境中运行：

```bash
python -m pip install -r target_framework/requirements.txt
```

首次导入 Jittor 会编译算子。Linux 和 WSL 需要 C++ 编译器及 Python 开发头文件。Windows 使用短且可写的编译缓存路径可降低 JIT 链接时出现长路径错误的概率。[Jittor 官方安装文档](https://cg.cs.tsinghua.edu.cn/jittor/download/)

## 使用原始 Base-A 权重翻译

转换和跨框架比对需要 PyTorch。以下命令使用 CPU 版 PyTorch。

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m target_framework.checkpoints
python -m target_framework.translate --output experiments/results/jittor/pred.tokenized.en.txt --limit 8
```

默认转换 `pytorch_baseline/models/checkpoints/base-a/model.chkpt`，生成 `target_framework/models/checkpoints/base-a/model.npz`。转换文件包含模型参数、兼容配置、轮次和词表指纹。Jittor 加载时会检查词表、参数形状和共享权重。

完整测试集 BLEU 的评估命令如下。默认测试划分为 `test_2016_flickr`，beam size 为 4，最大序列长度为 100，长度惩罚系数为 0.7。

```bash
python -m pip install sacremoses==0.1.1 sacrebleu==2.6.0
python -m target_framework.translate --output experiments/results/jittor/pred.tokenized.en.txt --bleu
```

BLEU 按原评估流程对预测做 Moses 去分词，按 JSONL 中的原始行号取英文参考句，并用 SacreBLEU 的 lowercase 和 `13a` 分词。

## 验证和训练

```bash
python -m unittest discover -s tests -p test_jittor_transformer.py -v
python -m target_framework.verify --examples 4
python -m target_framework.train --epochs 1 --batch-size 2 --d-model 32 --d-inner 64 --n-head 4 --n-layers 1 --max-train-batches 1 --max-val-batches 1
```

第一条命令检查掩码、因果性、PAD 行梯度、训练损失和权重读写。第二条使用真实 Base-A 权重，检查两边的模型参数量、掩码、每层注意力、Encoder/Decoder 隐藏状态、logits 和非 PAD 位置的 top-1 预测。第三条用真实 Multi30k 数据执行小模型的训练、验证和保存流程。完整 Base-A 配置可用 `python -m target_framework.train` 启动，已配置 Jittor CUDA 的环境可设置 `--device cuda`。

## 实测结果

使用第 18 轮 Base-A 权重和 `test_2016_flickr` 前 4 条样本比对。两边都有 49,187,840 个可训练参数，还原后的 logits 形状为 `[4, 19, 4556]`。

| CPU 环境 | Jittor | 非 PAD logits 最大绝对误差 | 全张量 logits 最大绝对误差 | 非 PAD top-1 一致数 |
| --- | --- | --- | --- | --- |
| Windows | 1.3.8.5 | 4.08 × 10⁻⁵ | 2.06 × 10⁻³ | 61 / 61 |
| WSL Ubuntu 24.04 | 1.3.11.0 | 3.17 × 10⁻⁵ | 3.33 × 10⁻⁴ | 61 / 61 |

PyTorch 对照版本为 2.9.1+cpu。比对脚本检查全张量的形状与有限值，按有效位置检查数值容差并记录全张量误差。六项单元测试在两个环境均通过。Windows 上的小模型使用真实数据完成 1 个训练批次和 1 个验证批次，保存了可加载的权重。

在 Windows 上用转换后的 Base-A 权重翻译前 32 条测试样本，分词译文与 PyTorch 基线逐行一致。这 32 条样本的 BLEU 为 24.665369。

## 接口与迁移细节

- 源序列和右移后的目标序列分别为 `[B, S]` 和 `[B, T]`。整网按团队接口返回 `[B, T, V]` logits。比对脚本将 PyTorch 快照的 `[B*T, V]` 输出还原到同一形状。
- 掩码中 `True` 表示允许关注。源 Padding Mask 为 `[B, 1, S]`，目标 Padding Mask 和 Causal Mask 合并为 `[B, T, T]`。整行屏蔽时输出零注意力权重。
- 模型沿用 Base-A 的 Post-LN、独立德语和英语词表、目标 Embedding 与输出投影权重共享，以及在 Embedding 上乘 `sqrt(d_model)` 的配置。PAD 行保留 checkpoint 中的数值，查表路径屏蔽该行梯度，共享输出投影仍可更新它。
- LayerNorm 按中心化后的数值计算方差，减小输入整体偏移较大时的舍入误差。位置表作为固定缓冲区保存和加载。
- 批处理读取原有 `metadata.json`、`vocab.json` 和 JSONL。训练用 `trg[:, :-1]` 预测 `trg[:, 1:]`，在 loss 和准确率中忽略 PAD。训练使用与原实现相同的 Adam 参数、Noam 学习率和 0.1 标签平滑。

## 完整 Base-A 实验（2026-12-23）

原实验 A 的全量训练与全量评估已完成。GPU 实验使用 WSL Ubuntu 24.04、RTX 5070 Ti Laptop、Jittor 2.0.0（官方源码提交 `d4582f6e7c7ad7f0ffa0e14b1baf198c63952f80`）和 CUDA 12.8.93。CPU 版本的依赖说明继续适用于之前的验证。GPU 环境请参考 [Jittor 官方安装说明](https://cg.cs.tsinghua.edu.cn/jittor/download/)，选择与显卡兼容的 CUDA 工具链。此次采用独立的 CUDA 12.8 编译器、运行库、cuBLAS 和 cuRAND，使用 Jittor 自带的注意力算子实现。

完整训练命令（在项目根目录执行）：

```bash
python -m target_framework.train --device cuda --epochs 20 --batch-size 64 --d-model 512 --d-inner 2048 --n-head 8 --n-layers 6 --warmup 4000 --dropout 0.1 --seed 1
```

训练从随机初始化开始，使用 29,000 条训练样本、1,014 条验证样本，每轮 454 个训练批次和 16 个验证批次。根据验证损失保存最佳权重。GPU 环境曾出现 `argmax` 返回非法索引及整数统计异常的问题，因此更新准确率统计为实际 logits 的 NumPy argmax 与非 PAD token 计数，前向、反向传播及参数更新仍使用 Jittor CUDA。

完整测试集的两个评估命令：

```bash
# 原 PyTorch 第 18 轮权重转换后的 Jittor 评估
python -m target_framework.checkpoints
python -m target_framework.translate --output experiments/results/jittor_base_a/converted_pred1000.en.txt --bleu

# 独立训练得到的 Jittor 最佳权重评估
python -m target_framework.translate --device cuda --checkpoint target_framework/models/checkpoints/jittor-trained/model.npz --output experiments/results/jittor_base_a/trained_pred1000.en.txt --bleu
```

完整实测结果：

| 模型或权重 | 测试样本 | BLEU |
| --- | ---: | ---: |
| 原 PyTorch Base-A（第 18 轮） | 1000 | 20.125638 |
| Jittor 使用原权重转换（CPU，1.3.8.5） | 1000 | 20.125638 |
| Jittor 独立训练 20 轮后最佳权重（第 17 轮，GPU，2.0.0） | 1000 | 22.491809 |

原权重转换后的 1000 条分词译文与 PyTorch 基线完全相同。独立训练共完成 9,080 个训练批次、320 个验证批次。第 20 轮训练损失为 2.626345，训练准确率为 58.2492%，验证损失为 2.337226，验证准确率为 53.9958%。最佳验证损失为第 17 轮的 2.276559。独立训练结果使用不同框架的随机初始化及算子实现，同一测试集得分用于本次实验对照。

完整记录见 [Jittor Base-A 迁移说明](../docs/migration_notes/jittor_base_a.md)，其中链接了训练日志、20 轮 CSV 指标、两份全量译文及结果汇总。


## 仓库数据与权重准备

按照团队的 Git 协作规范，完整训练数据集和大型模型权重通过组内原始复现材料及完整实验包获取。正式运行之前，请从组内原始 PyTorch 复现材料恢复以下文件：

- `pytorch_baseline/data/processed/metadata.json`、`vocab.json`、`train.jsonl`、`val.jsonl`、`test_2016_flickr.jsonl`。
- `pytorch_baseline/data/raw/test_2016_flickr.en.gz`，用于完整 BLEU 评价。
- `pytorch_baseline/models/checkpoints/base-a/model.chkpt`，用于同权重迁移与逐层比对。
- `reports/original_reproduction/source_snapshot/transformer/`，用于 PyTorch 数值对照。

原始 Multi30k 数据的固定提交、下载地址、文件指纹、分词设置见 [数据元信息](../experiments/results/jittor_base_a/dataset_metadata.json)。完整独立训练会自动产生 `target_framework/models/checkpoints/jittor-trained/model.npz`。已训练的第 17 轮 Jittor 权重也可从组内完整实验包获取，解压至该路径即可直接评估。两份权重的 SHA-256 见 [权重校验信息](../experiments/results/jittor_base_a/checkpoint_checksums.json)。

CPU 依赖版本由 `requirements.txt` 指定。完整 GPU 实验采用独立 Python 3.11 环境、Jittor 官方源码提交 `d4582f6e7c7ad7f0ffa0e14b1baf198c63952f80`、NumPy < 2 和 CUDA 12.8 工具链。可在支持的 Linux/WSL CUDA 环境中从 [Jittor 官方源码](https://github.com/Jittor/jittor/tree/d4582f6e7c7ad7f0ffa0e14b1baf198c63952f80) 安装该版本，再安装 `sacremoses==0.1.1` 与 `sacrebleu==2.6.0`。安装与 GPU 自检过程详见实验日志。

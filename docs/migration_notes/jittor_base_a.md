# Transformer Jittor 完整实验结果

## 1. 实验配置

本次使用同一份 Multi30k 德语到英语数据与原实验 A 的 Base-A Transformer 配置。

| 项目 | 配置 |
|---|---|
| 训练、验证、测试样本 | 29,000 / 1,014 / 1,000 |
| 模型维度 | d_model=512，d_inner=2048，6 层，8 个注意力头 |
| 训练轮数与批大小 | 20 epochs，batch size=64 |
| 优化器 | Adam，Noam 学习率，warmup=4000，标签平滑 0.1 |
| 随机种子与 Dropout | seed=1，dropout=0.1 |
| 独立训练环境 | RTX 5070 Ti Laptop GPU，WSL Ubuntu 24.04，Jittor 2.0.0，CUDA 12.8.93 |
| Jittor 源码提交 | d4582f6e7c7ad7f0ffa0e14b1baf198c63952f80 |

## 2. 全量翻译评估

三个结果均使用 `test_2016_flickr` 的完整 1,000 条样本，beam size=4，max length=100，SacreBLEU 2.6.0。

| 权重与框架 | 样本数 | BLEU |
|---|---:|---:|
| 原 PyTorch Base-A（第 18 轮） | 1000 | 20.125638 |
| 原权重转换至 Jittor（Windows CPU，Jittor 1.3.8.5） | 1000 | 20.125638 |
| Jittor 独立训练 20 轮，最佳第 17 轮权重（GPU） | 1000 | 22.491809 |

原权重转换后得到的分词译文与 PyTorch 基线逐行核对，1000/1000 条完全一致。独立训练的本次 BLEU 比原 PyTorch 基线高 2.366171 分。两次独立训练的随机初始化和算子实现存在差异，因此该得分差异反映本次实验结果。

## 3. 独立训练结果

完整训练从随机初始化开始，共执行 20 轮、9,080 个训练批次和 320 个验证批次。最终正式运行于 2026-12-23 17:20:45 开始，17:37:57 结束，训练与验证阶段累计 998.51 秒。

| 指标 | 第 1 轮 | 第 17 轮（最佳） | 第 20 轮 |
|---|---:|---:|---:|
| 训练损失 | 5.950909 | 2.758933 | 2.626345 |
| 训练准确率 | 20.1178% | 55.7910% | 58.2492% |
| 验证损失 | 4.088119 | 2.276559 | 2.337226 |
| 验证准确率 | 34.0028% | 52.3546% | 53.9958% |

以验证损失选择并保存最佳第 17 轮权重，实际权重文件为 `jittor_base_a_best.npz`（组内完整实验包）。全量翻译使用该权重并得到 BLEU 22.491809。

GPU 环境调试中，实际通过 CUDA SM120 自检、Jittor GPU 前向与梯度自检、完整规模 batch size=64 的训练冒烟验证。前期尝试的训练日志曾出现 GPU `argmax` 非法索引和准确率统计异常，修正为由实际 logits 在主机端使用 NumPy 计算 argmax 与非 PAD token 计数，随后从随机初始化重新执行正式的 20 轮训练。模型的参数更新、前向和反向仍全部由 Jittor CUDA 执行。

## 4. 结果文件索引

仓库目录：[训练与评估日志](../../experiments/logs/jittor_base_a/)、[指标及译文](../../experiments/results/jittor_base_a/)、[日志截图](../../experiments/figures/jittor_base_a/)。

日志公开版缩写了本机路径，保留原始行数及实验指标。完整原始数据、权重由组内实验包提供，校验和见 `checkpoint_checksums.json`。

- `training_base_a_20epochs.log` — 正式 20 轮完整训练的原始输出。
- `training_metrics_20epochs.csv` — 从正式训练日志提取的逐轮指标。
- `evaluation_1000.log`、`converted_base_a_pred1000.en.txt` — 原权重转换后的全量验证。
- `evaluation_trained_1000.log`、`trained_base_a_pred1000.en.txt` — 独立训练最佳权重的全量验证。
- `full_experiment_summary.json` — 已核对模型权重、完整训练轮次及翻译行数的汇总。
- `gpu_setup.log`、`gpu_probe.log`、`gpu_full_size_smoke.log` — CUDA 配置与 GPU 验证证据。
- `post_metric_fix_cpu_validation.log` — 修订后的代码重新通过 Jittor 1.3.11.0 CPU 同权重对照与全部 6 项单元测试。
- `preliminary_metric_anomaly.log`、`metric_diagnosis.log` — 前期指标异常及定位记录，正式结果采用修复后重新运行的训练日志。

## 5. 截图说明

截图源自实际运行日志回看，保留文件名和原始行号，个别本机路径作缩写。

| 编号 | 说明 |
|---|---|
| 01 | 原 PyTorch 权重转换后，Jittor 完成完整 1000 句评估，BLEU 20.125638。 |
| 02 | CUDA 12.8 本地编译工具链实际通过 SM120 内核自检。 |
| 03 | Jittor 2.0.0 识别 CUDA 设备，GPU 前向运算和梯度计算成功。 |
| 04 | 前期 GPU 准确率统计问题的实际日志，最终使用 NumPy 指标计算修复。 |
| 05 | 正式训练第 1–10 轮的训练和验证指标。 |
| 06 | 正式训练第 11–20 轮指标，完整训练结束并成功保存最佳权重。 |
| 07 | 独立训练所得最佳权重完成 1000 句测试集，BLEU 22.491809。 |

## 6. 运行入口

安装、权重转换、训练和翻译的可复现命令见 [迁移代码 README](../../target_framework/README.md)。

# 实验 A · Multi30k PyTorch 基线

| 项目 | 已完成实验 |
| --- | --- |
| 语料 | Multi30k Task 1 德语 → 英语，训练 29,000、验证 1,014、测试 1,000 对 |
| 词表 | 德语 5,374，英语 4,556。目标 Embedding 与输出投影共享，输入嵌入乘以 √512 |
| 训练 | 20 轮，9,080 次更新，Batch 64，FP32，种子 1 |
| 参数量 | 49,187,840 |
| 最佳轮 | 第 18 轮，内部 `epoch=17` |
| 验证指标 | NLL 2.244496，PPL 9.4357，token 准确率 55.86% |
| 测试 | SacreBLEU 20.125638，Beam Size 4、最大序列长度 100、长度惩罚 0.7 |
| 错误分析 | 156 条含 `<unk>`，共 500 个。13 条达到上限未生成 EOS，空译文 0 条 |

固定评估签名为 `nrefs:1|case:lc|eff:no|tok:13a|smooth:exp|version:2.6.0`。

最佳权重的 SHA-256 为 `16bb174cbfbd7d2de3f26bfe07093c33db0c4ce953d304535467960607afe96d`。词表映射的指纹为 `b7e9a9510315e5be77621b50c884e4f7a02c3d466818122405130130a97703e4`。

本地原始资料位置详见 [PyTorch 基线迁入记录](../../docs/migration_notes/pytorch_baseline.md)。本实验的分词、数据规模和解码协议按 Multi30k 复现记录。

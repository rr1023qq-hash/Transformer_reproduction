# Transformer 模块接口设计规范

## 1. 设计目的

本文档用于统一五名成员在 Transformer 复现项目中的模块接口、张量维度和调用关系。

所有成员必须按照本文档进行开发。

如需修改公共接口，必须提前与组长沟通。

## 2. 模型基本配置

采用 Transformer Base 结构。

| 参数 | 数值 |
|---|---:|
| d_model | 512 |
| num_heads | 8 |
| d_k | 64 |
| d_v | 64 |
| d_ff | 2048 |
| num_encoder_layers | 6 |
| num_decoder_layers | 6 |
| dropout | 0.1 |

## 3. 张量维度约定

统一采用 Batch First 格式。

| 符号 | 含义 |
|---|---|
| B | Batch Size |
| S | Source Sequence Length |
| T | Target Sequence Length |
| D | Model Dimension |
| H | Number of Attention Heads |
| V | Vocabulary Size |

核心维度：

- Token IDs：[B, L]
- Embedding：[B, L, 512]
- Attention：[B, H, L, 64]
- Encoder Output：[B, S, 512]
- Decoder Output：[B, T, 512]
- Output Logits：[B, T, V]

## 4. 模块接口

### 4.1 Embedding

文件：embedding.py

输入：
- token_ids：[B, L]

输出：
- embeddings：[B, L, 512]

要求：
- 使用统一词表。
- 词嵌入维度为512。
- 词嵌入缩放因子为 sqrt(512)。

### 4.2 Positional Encoding

文件：positional_encoding.py

输入：
- embeddings：[B, L, 512]

输出：
- embeddings：[B, L, 512]

要求：
- 采用原论文的正弦余弦位置编码。
- 输出维度保持不变。

### 4.3 Multi-Head Attention

文件：attention.py

建议接口：

```python
forward(query, key, value, mask=None)
```

输入：
- query：[B, Lq, 512]
- key：[B, Lk, 512]
- value：[B, Lk, 512]
- mask：可选注意力掩码

输出：
- output：[B, Lq, 512]
- attention_weights：[B, H, Lq, Lk]

内部计算：
1. Q、K、V线性映射。
2. 分割为8个注意力头。
3. 计算Scaled Dot-Product Attention。
4. 拼接多个注意力头。
5. 进行输出线性映射。

### 4.4 Feed Forward Network

文件：feed_forward.py

建议接口：

```python
forward(x)
```

输入：
- x：[B, L, 512]

输出：
- output：[B, L, 512]

结构：

Linear(512, 2048)
→ ReLU
→ Linear(2048, 512)

### 4.5 Encoder

文件：encoder.py

建议接口：

```python
forward(x, src_mask=None)
```

输入：
- x：[B, S, 512]
- src_mask：源序列Padding Mask

输出：
- memory：[B, S, 512]

结构：
- 6层Encoder Layer。
- 每层包含Multi-Head Self-Attention。
- 每层包含Feed Forward Network。
- 每个子层使用Residual Connection和Layer Normalization。

### 4.6 Decoder

文件：decoder.py

建议接口：

```python
forward(
    x,
    memory,
    tgt_mask=None,
    src_mask=None
)
```

输入：
- x：[B, T, 512]
- memory：[B, S, 512]
- tgt_mask：目标序列掩码
- src_mask：源序列Padding Mask

输出：
- output：[B, T, 512]

结构：
- 6层Decoder Layer。
- 每层包含Masked Multi-Head Self-Attention。
- 每层包含Encoder-Decoder Attention。
- 每层包含Feed Forward Network。
- 每个子层使用Residual Connection和Layer Normalization。

### 4.7 Transformer

文件：transformer.py

负责整合：
- Source Embedding
- Target Embedding
- Positional Encoding
- Encoder
- Decoder
- Output Projection

输入：
- src：[B, S]
- tgt：[B, T]

输出：
- logits：[B, T, V]

注意：
训练阶段的 tgt 应采用右移后的目标序列，即使用前面的目标Token预测下一个Token。

## 5. Mask约定

统一规定：

True 或 1 表示允许参与注意力计算。

False 或 0 表示屏蔽。

Padding Mask：
屏蔽填充位置。

Causal Mask：
屏蔽当前位置之后的未来Token。

注意：
不同框架的Mask广播方式可能不同，实际实现时必须确保最终Attention Score的掩码维度正确。

## 6. 残差连接与归一化

按照原论文采用Post-LN结构：

LayerNorm(x + Dropout(Sublayer(x)))

所有Encoder和Decoder子层保持一致。

## 7. 模块测试要求

每个成员完成模块后必须提供：

1. 模块代码。
2. 输入输出维度测试。
3. 随机输入测试。
4. NaN和Inf检查。
5. 必要的反向传播测试。
6. PyTorch与Jittor输出对比（适用于迁移模块）。

## 8. 公共接口修改

任何涉及以下内容的修改必须提前与组长沟通：

- 函数名称。
- 输入参数。
- 返回值。
- 张量维度。
- Mask定义。
- 模型超参数。

本文档作为项目统一接口约定。
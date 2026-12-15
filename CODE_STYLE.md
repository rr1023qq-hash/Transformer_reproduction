# 团队代码开发规范（CODE_STYLE）

## 1. 基本原则

本项目为《Attention Is All You Need》论文复现项目。

为保证五名成员编写的代码具有一致性、可读性和可维护性，所有成员必须遵守以下规范。

核心原则：

- 代码结构清晰，模块职责明确。
- 命名统一，避免随意命名。
- 核心计算必须有必要的注释。
- 涉及张量运算时，必须明确输入输出维度。
- 不随意修改其他成员负责的模块。
- 保证代码能够独立测试，并最终完成整体集成。

## 2. 文件与命名规范

### 2.1 文件命名

统一采用小写字母和下划线命名法（snake_case）。

正确示例：

- attention.py
- encoder.py
- decoder.py
- transformer.py
- train.py
- evaluate.py

禁止使用：

- Attention.py
- MyCode.py
- test1.py
- final_version.py

### 2.2 类命名

统一采用大驼峰命名法（PascalCase）。

例如：

```python
class MultiHeadAttention:
    pass

class TransformerEncoder:
    pass

class TransformerDecoder:
    pass
```

### 2.3 函数与变量命名

统一采用小写字母和下划线。

例如：

```python
def scaled_dot_product_attention():
    pass

def generate_padding_mask():
    pass

num_heads = 8
hidden_size = 512
```

## 3. 代码组织规范

每个模块应当尽量独立，避免将大量功能全部写在一个文件或函数中。

建议按照以下方式组织：

- attention.py：注意力机制相关计算。
- embedding.py：词嵌入及位置编码。
- encoder.py：Encoder及其内部结构。
- decoder.py：Decoder及其内部结构。
- transformer.py：完整Transformer模型。
- train.py：模型训练。
- evaluate.py：模型评估。

具体文件划分可根据最终实现适当调整，但需要提前与组长沟通。

## 4. 注释规范

### 4.1 函数注释

核心函数必须说明：

- 函数的作用。
- 输入参数。
- 返回结果。
- 必要的张量维度。

示例：

```python
def scaled_dot_product_attention(q, k, v, mask=None):
    """
    计算缩放点积注意力。

    Args:
        q: Query矩阵
        k: Key矩阵
        v: Value矩阵
        mask: 注意力掩码

    Returns:
        attention_output: 注意力输出
        attention_weights: 注意力权重
    """
```

### 4.2 张量维度注释

Transformer涉及大量矩阵运算，必须尽量注明关键张量的维度。

例如：

```python
# q: [batch_size, num_heads, seq_len, head_dim]
# k: [batch_size, num_heads, seq_len, head_dim]
# v: [batch_size, num_heads, seq_len, head_dim]

scores = q @ k.transpose(-2, -1)

# scores: [batch_size, num_heads, seq_len, seq_len]
```

特别注意：

不同模块之间传递张量时，必须明确约定维度顺序，不能仅凭个人习惯修改。

## 5. Transformer模块接口规范

为了保证各成员开发的模块能够顺利集成，必须统一以下基本约定。

### 5.1 Attention模块

输入：

- Query
- Key
- Value
- Attention Mask（可选）

输出：

- Attention Output
- Attention Weights（如有需要）

### 5.2 Encoder模块

输入：

- 源序列特征
- Padding Mask（如有需要）

输出：

- Encoder Hidden States

### 5.3 Decoder模块

输入：

- 目标序列特征
- Encoder Hidden States
- Target Mask
- Source Padding Mask

输出：

- Decoder Hidden States

具体接口、参数顺序及张量维度由组长统一确认，成员不得擅自修改公共接口。

## 6. 参数与配置规范

模型超参数尽量集中管理，不要在多个文件中重复写死。

例如：

```python
d_model = 512
num_heads = 8
num_encoder_layers = 6
num_decoder_layers = 6
d_ff = 2048
dropout = 0.1
```

实际参数以最终实验方案为准。

不同框架的配置应尽可能保持一致，方便开展对照实验。

## 7. 测试规范

每个成员完成自己的模块后，必须进行独立测试。

至少检查：

1. 输入数据是否符合预期。
2. 输出张量的维度是否正确。
3. 是否存在 NaN 或 Inf。
4. 是否能够正常反向传播（适用于训练模块）。
5. 是否能够处理合理的边界情况。
6. 与 PyTorch 对应模块的输出是否符合预期（适用于迁移模块）。

测试代码统一放在 tests/ 目录下。

## 8. 跨框架迁移规范

本项目需要将 PyTorch 实现迁移至 Jittor 或 MindSpore。

迁移时必须注意：

- 保持模型结构和计算逻辑一致。
- 尽量保持相同的输入数据及预处理方式。
- 注意不同框架的张量维度和算子接口差异。
- 注意 Attention Mask 的处理方式。
- 注意模型权重的加载和维度转换。
- 使用相同输入对比两个框架的输出。
- 记录关键修改及其原因。

不得仅通过修改导入语句的方式代替真正的框架迁移。

## 9. 代码质量要求

提交代码前必须检查：

- 是否能够正常运行。
- 是否存在明显的维度错误。
- 是否添加必要的注释。
- 是否存在重复或无用代码。
- 是否包含个人电脑的绝对路径。
- 是否误上传数据集、模型权重或敏感信息。

## 10. 其他约定

- 不随意修改其他成员负责的文件。
- 修改公共接口前必须与相关成员沟通。
- 不确定的技术问题及时在群内讨论。
- 不得提交未经测试的代码并声称已经完成。
- 所有成员对自己提交的代码负责。

本规范适用于本项目所有成员，自项目启动之日起执行。
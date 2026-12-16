# Transformer Reproduction

**论文名称：** Attention Is All You Need

**发表会议：** NeurIPS 2017

## 1. 项目简介

本项目旨在复现 Vaswani 等人于 2017 年提出的 Transformer 模型，并将其从 PyTorch 迁移至 Jittor 或 MindSpore 框架。

项目主要围绕 Transformer 的核心架构、原始代码复现、跨框架迁移和实验结果对比展开。

## 2. 项目目标

1. 阅读并理解原始论文。
2. 运行公开的 PyTorch 实现。
3. 分析 Transformer 的核心模块及其计算过程。
4. 将模型迁移至目标深度学习框架。
5. 对比迁移前后的模型输出及实验指标。
6. 分析实验结果和框架差异。

## 3. 项目技术路线

原始论文理解
↓
PyTorch 环境搭建
↓
原始代码复现
↓
Transformer 模块分析
↓
目标框架迁移
↓
模块测试与整体集成
↓
实验对比
↓
结果分析与报告撰写

## 4. 项目目录

```text
Transformer_reproduction/
│
├── configs/                  # 实验配置
├── pytorch_baseline/         # PyTorch原始实现
├── target_framework/         # 目标框架迁移实现
├── tests/                    # 模块测试
├── experiments/              # 实验记录与结果
├── docs/                     # 论文及技术文档
├── reports/                  # 实验报告
├── presentation/             # 答辩材料
│
├── CODE_STYLE.md             # 代码开发规范
├── CONTRIBUTING.md           # Git协作规范
├── README.md                 # 项目说明
└── requirements.txt          # Python依赖
```

## 5. 团队分工

| 成员 | 主要职责 |
|---|---|
| 组长 | 整体架构、代码集成、项目管理 |
| 成员A | PyTorch原代码复现 |
| 成员B | Encoder模块迁移 |
| 成员C | Decoder模块迁移 |
| 成员D | 训练、评估与实验分析 |

具体分工以小组最终确定的任务安排为准。

## 6. 开发规范

所有成员必须遵守：

- CODE_STYLE.md
- CONTRIBUTING.md

未经审核，不得直接向 main 分支提交代码。

## 7. 项目进度

- [x] GitHub仓库建立
- [x] 项目目录初始化
- [ ] 原论文精读
- [x] PyTorch 基线复现与团队仓库集成
- [ ] Encoder模块迁移
- [ ] Decoder模块迁移
- [ ] 完整模型集成
- [ ] 实验对比与分析
- [ ] 研究报告完成
- [ ] 答辩PPT完成

## 8. 最终成果

- PyTorch原代码复现记录
- 框架迁移运行记录
- 完整迁移代码
- 研究报告
- 答辩PPT

## 9. PyTorch 基线运行与交接

实验 A 已完成 Multi30k 德语 → 英语训练与评估。已验证的配置、指标与最佳权重指纹见 [实验 A 记录](reports/original_reproduction/pytorch_base_a.md)。模块位置、张量维度与本地材料路径见 [迁入记录](docs/migration_notes/pytorch_baseline.md)。

基线验证环境为 Python 3.10、PyTorch 2.11.0 和 CUDA 12.8。CUDA 机器可先使用对应的 PyTorch CUDA wheel，再安装仓库依赖。在仓库根目录执行命令，路径按仓库根目录解释。

```powershell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
```

如果当前 checkout 缺少语料，可以从官方固定版本下载并生成默认的双词表处理数据。已有迁入数据的工作区可直接加载 `pytorch_baseline/data/processed/`。

```powershell
python -m pytorch_baseline.preprocess --download
```

复用迁入的第 18 轮权重，或核对已保存的旧译文评分。

```powershell
python -m pytorch_baseline.translate --model pytorch_baseline/models/checkpoints/base-a/model.chkpt --beam-size 4 --max-seq-len 100 --output experiments/results/base-a-repro/pred.tokenized.en.txt
python -m pytorch_baseline.evaluate --predictions experiments/results/base-a/pred.detok.en.txt --references experiments/results/base-a/ref.en.txt
```

训练入口接受 JSON 配置，显式命令行参数优先。下面两个训练命令分别使用独立的运行目录和词表配置，适合需要重新训练时使用。

```powershell
# 按实验 A 的历史双词表配置重新训练。
python -m pytorch_baseline.train --config configs/base_a.json

# 按团队统一词表接口准备另一个实验。
python -m pytorch_baseline.preprocess --share-vocab --output-dir pytorch_baseline/data/processed-shared
python -m pytorch_baseline.train --config configs/base_shared_vocab.json
```

若要评分新生成的分词译文，可用 `evaluate --tokenized` 走实验 A 的英语去分词规则，需另有 Sacremoses 0.1.1。数据、权重和运行产物通过团队约定的本地目录交付，由 Git 忽略。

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
- [ ] PyTorch原代码复现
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
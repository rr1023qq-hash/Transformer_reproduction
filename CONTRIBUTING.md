# 团队Git协作规范（CONTRIBUTING）

## 1. 基本原则

本项目采用 Git + GitHub 进行多人协作。

为避免代码冲突、误操作和版本混乱，所有成员必须遵守以下约定。

核心原则：

- main 分支始终保持相对稳定。
- 每名成员通过独立分支开发。
- 禁止直接向 main 分支提交代码。
- 完成功能后通过 Pull Request 提交合并申请。
- 组长负责最终代码审核与合并。

## 2. 分支管理

### 2.1 主分支

main

用途：保存经过审核、可以正常运行的项目代码。

任何成员不得直接向 main 分支推送开发代码。

### 2.2 功能分支

统一采用：

feature/功能名称

例如：

- feature/pytorch-baseline
- feature/encoder
- feature/decoder
- feature/attention
- feature/experiment

每个人负责自己的开发分支。

## 3. 开发流程

### 第一步：同步主分支

开始开发前，先切换至 main 分支，并获取最新代码。

```bash
git checkout main
git pull origin main
```

### 第二步：创建个人开发分支

例如，负责 Encoder 的成员：

```bash
git checkout -b feature/encoder
```

### 第三步：编写代码

在自己的分支上完成开发。

不要直接修改其他成员负责的模块。

### 第四步：提交代码

先检查修改内容：

```bash
git status
```

添加需要提交的文件：

```bash
git add .
```

提交：

```bash
git commit -m "feat: implement transformer encoder"
```

### 第五步：推送至 GitHub

第一次推送：

```bash
git push -u origin feature/encoder
```

后续推送：

```bash
git push
```

### 第六步：发起 Pull Request

进入 GitHub 仓库。

点击 Compare & pull request，创建 Pull Request。

填写：

- 修改了什么内容。
- 解决了什么问题。
- 是否经过测试。
- 是否影响其他模块。

### 第七步：代码审核与合并

组长检查：

1. 代码是否符合规范。
2. 是否能够正常运行。
3. 是否影响已有模块。
4. 是否包含必要的测试。
5. 是否存在明显的错误。

审核通过后，由组长执行 Merge。

## 4. Commit提交规范

所有成员统一采用以下格式：

类型: 修改内容

允许的类型：

| 类型 | 含义 |
|---|---|
| feat | 新增功能 |
| fix | 修复错误 |
| docs | 修改文档 |
| test | 增加测试 |
| refactor | 重构代码 |
| exp | 实验相关修改 |
| chore | 环境及项目配置 |

正确示例：

```bash
git commit -m "feat: implement multi-head attention"

git commit -m "fix: correct attention mask"

git commit -m "test: add encoder unit tests"

git commit -m "docs: update migration notes"
```

禁止使用：

```text
更新
修改
最终版
完成了
修改了一下
```

提交信息必须能够反映实际修改内容。

## 5. 代码冲突处理

如果多人修改了相同文件：

1. 暂停直接合并。
2. 确认发生冲突的代码位置。
3. 与相关成员沟通。
4. 确定最终保留的实现。
5. 解决冲突后重新测试。
6. 再提交合并。

禁止在不了解代码含义的情况下直接删除冲突代码。

## 6. 文件管理规范

以下内容原则上不直接上传至 GitHub：

- 完整训练数据集。
- 大型模型权重。
- 临时缓存文件。
- Python缓存文件。
- 本地虚拟环境。
- 大型训练日志。

必要时在 README 中说明数据集和模型权重的获取方式。

## 7. 成员职责

组长：

- 管理仓库。
- 审核 Pull Request。
- 维护 main 分支。
- 负责整体代码集成。

其他成员：

- 负责自己的功能分支。
- 定期提交代码。
- 保证提交内容能够正常运行。
- 配合代码审核及问题修复。

## 8. 特别约定

1. 不允许未经沟通直接修改 main。
2. 不允许随意删除其他成员的代码。
3. 不允许将未经测试的代码合并至主分支。
4. 修改公共接口必须提前沟通。
5. 每次完成一个阶段性任务，应及时提交代码。
6. 发现问题及时通过 GitHub Issues 或团队群沟通。

本规范适用于本项目所有成员。
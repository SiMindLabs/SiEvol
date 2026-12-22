<p align="center"><img src="docs/assets/sievol.svg" width="80" alt="SiEvol"></p>
<h1 align="center">SiEvol</h1>
<p align="center"><strong>从经验中学习，在反馈中进化。</strong></p>
<p align="center">
  <a href="#快速开始">快速开始</a> · <a href="plugins/dsh/README.md">DSH 插件</a> · <a href="#文档">文档</a> · <a href="https://github.com/SiMindLabs/SiEvol/releases">版本发布</a> · <a href="README.md">English</a>
</p>

**SiEvol 帮助你从 Agent 的执行经历中找出值得学习的决策，将复核通过的工具调用转化为后训练数据。**

一次成功的任务可能经历多次失败。SiEvol 还原 Agent 在每一步掌握的信息，展示它如何应对失败，并在构造训练样本时排除当时尚不可见的结果。

## 核心能力

- **[决策轨迹重建](docs/trajectory.md)（Trajectory Reconstruction）** — 解析多步执行轨迹，定位决策并识别动作语义，关联工具请求与执行结果，重建决策前后的状态与上下文。
- **[决策价值评估](docs/evaluation.md)（Decision Value Assessment）** — 结合任务约束、执行反馈与后续观测，评估决策合理性，分析异常与恢复过程，识别具有潜在学习价值的决策。
- **[信用归因](docs/evaluation.md#提供判断依据)（Credit Assignment）** — 结合已知的动作依赖关系追踪多步恢复过程，将反馈关联到具体决策和工具请求，支持逐步复核各动作的贡献。
- **[奖励信号构建](sievol/evaluation.py)（Reward Signal Construction）** — 结合规则、模型评估与人工反馈，构建过程奖励和结果奖励候选。证据冲突时暂缓评分，支持用独立标注[检验步骤评分的可靠性](sievol/reliability.py)。
- **[后训练数据构造](docs/sft-next-tool-call.md)（Post-training Data Construction）** — 筛选值得学习的工具调用，构造 Next Tool Call 监督微调（SFT）样本，检查样本质量与数据授权，划分并验证训练集和评测集。

## 架构

```mermaid
flowchart LR
    A["当前会话"] --> C["决策轨迹"]
    B["导出记录"] --> C
    C --> D["决策复盘报告"]
    C --> E["样本复核"]
    F["请求证据、任务策略与授权"] --> E
    E --> G["SFT 样本"]
```

## 生态集成

[DeepSeek Harness（DSH）](plugins/dsh/README.md) 是 SiEvol 首个支持的 Agent 运行时。你可以通过插件复盘当前会话，也可以在本地分析导出的轨迹。

## 快速开始

### 离线分析轨迹

在仓库根目录使用 Python 3.10+ 运行自带示例。只需标准库，无需模型或 GPU。

```sh
python3 -m sievol.report examples/recovery.jsonl
```

四次调用都使用 Bash。复盘报告会区分每次调用的作用，标出值得复核的决策路径。

> 4 验证（异常） → 9 检查 → 14 修改 → 19 验证

运行 `python3 -m sievol examples/recovery.jsonl --decisions` 可查看结构化 JSON。

### 安装 DSH 插件

已验证环境为 DSH 0.3.0-rc.4、Node.js 24.22.3、pnpm 10.27.0 和带 SQLite 的 Python 3.10+。从 [v0.1.0 预览版](https://github.com/SiMindLabs/SiEvol/releases/tag/v0.1.0) 下载安装包和 `SHA256SUMS`，核对校验值后在下载目录运行以下命令。

```sh
dsh plugin --profile web add ./simindlabs-sievol-0.1.0.tgz
```

重启 DSH Web，执行一次包含工具调用的任务。输入 `/sievol` 复盘会话，输入 `/sievol check` 检查样本准入条件。导出需要逐条授权，样本可能包含敏感对话内容。

## 回放验证

SiEvol 已回放 [DeepSeek V4 Flash 在 Terminal-Bench 2.1 上的全部 88 条轨迹](https://huggingface.co/datasets/openguardrails/terminal-bench-2.1-deepseek-v4-flash-trajectories)，覆盖 **5,744 次决策**，其中 5,656 次为工具调用决策。该统计仅反映回放覆盖范围。

## 演进方向

SiEvol 的长期目标是实现 **Agent 自进化**，让模型通过真实执行反馈更新权重、持续提升能力。当前版本已支持数据集构造，尚未包含模型训练与部署。

1. 在更多任务和 Agent 运行时中验证轨迹回放的准确性。
2. 评测决策复核能否可靠地识别值得学习的样本。
3. 使用复核后的样本微调模型，在留出的任务上检验模型行为是否改善。

## 文档

[修复案例](docs/trajectory.md#从测试失败到修复验证) · [反馈与评估](docs/evaluation.md) · [数据集导出与复验](docs/sft-next-tool-call.md#划分导出与复验)

开发与测试请参阅[贡献指南](CONTRIBUTING.md)，如需私下报告安全问题，请参阅[安全指南](SECURITY.md)。

## 许可证

本仓库源码和 DSH 基础插件采用 [Apache-2.0](LICENSE) 许可证。

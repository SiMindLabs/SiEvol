<p align="center"><img src="docs/assets/sievol.svg" width="80" alt="SiEvol"></p>
<h1 align="center">SiEvol</h1>
<p align="center"><strong>从经验中学习，在反馈中进化。</strong></p>
<p align="center">
  <a href="#快速开始">快速开始</a> · <a href="#生态集成">DSH 与 Codex</a> · <a href="#文档">文档</a> · <a href="https://github.com/SiMindLabs/SiEvol/releases">版本发布</a> · <a href="README.md">English</a>
</p>

**SiEvol 是一个面向 AI Agent 自进化的经验学习引擎，帮助 Agent 从自身经历中学习。**

SiEvol 关注真实环境中状态难以重置、任务难以重复、缺少标准答案的学习场景。从单次经历中挖掘决策价值，进行多步决策的信用归因，提取学习信号，发现、积累和修正经验，并将有价值的经验转化为后训练数据，推动模型能力的持续内化与进化。

## 核心能力

- **[决策轨迹重建](docs/trajectory.md)（Trajectory Reconstruction）** — 解析多步执行轨迹，定位决策并识别动作语义，关联工具请求与执行结果，在有回放证据时重建决策前后的状态与上下文。
- **[决策价值评估](docs/evaluation.md)（Decision Value Assessment）** — 结合任务约束、执行反馈与后续观测，评估决策合理性，分析异常与恢复过程，识别具有潜在学习价值的决策。
- **[信用归因](docs/evaluation.md#提供判断依据)（Credit Assignment）** — 结合已知的动作依赖关系追踪多步恢复过程，将反馈关联到具体决策和工具请求，支持逐步复核各动作的贡献。
- **[奖励信号构建](sievol/evaluation.py)（Reward Signal Construction）** — 结合规则、模型评估与人工反馈，构建过程奖励和结果奖励候选。证据冲突时暂缓评分，支持用独立标注[检验步骤评分的可靠性](sievol/reliability.py)。
- **[后训练数据构造](docs/sft-next-tool-call.md)（Post-training Data Construction）** — 筛选值得学习的工具调用，构造 Next Tool Call 监督微调（SFT）样本，检查样本质量与数据授权，划分并验证训练集和评测集。

## 架构

```mermaid
flowchart LR
    A["DSH 会话"] --> C["统一决策轨迹"]
    B["Codex 会话记录"] --> C
    C --> D["决策复盘报告"]
    C -->|DSH| E["样本复核"]
    F["请求证据、任务策略与授权"] --> E
    E --> G["SFT 样本"]
```

## 生态集成

| 运行时 | 复盘入口 | 当前支持范围 |
| --- | --- | --- |
| [DeepSeek Harness](#安装-dsh-插件) | `/sievol` | 会话复盘、工具调用样本检查、人工复核和授权导出 |
| [Codex](#安装-codex-插件) | `sievol:review` 技能 | 只读复盘当前会话或指定的本地记录，核对工具返回、异常和后续动作 |

DSH 的一次决策可包含多个工具请求。Codex 按助手消息和工具请求逐项计数。返回后出现的动作可以帮助复盘，但仅凭先后顺序无法确认模型看到了该返回，也无法判断它对后续决策的贡献。

## 快速开始

### 离线分析轨迹

在仓库根目录使用 Python 3.10+ 运行自带示例。只需标准库，无需模型或 GPU。

```sh
python3 -m sievol.report examples/recovery.jsonl
```

四次调用都使用 Bash。复盘报告会区分每次调用的作用，标出值得复核的决策路径。

> 4 验证（异常） → 9 检查 → 14 修改 → 19 验证

运行 `python3 -m sievol examples/recovery.jsonl --decisions` 可查看结构化 JSON。

SiEvol 0.6.0 会标出复查时缺少的证据。示例中第 19 号决策的测试摘要显示通过，但没有退出码，因此还不能确认命令正常退出。多个请求同时发出时，[决策详情](docs/trajectory.md#逐步查看决策)会标明前后对应的请求块。异步任务也可以从最终返回反查原请求。

在 DSH 输入 `/sievol path` 查看路径，输入 `/sievol decision 14` 查看第 14 号决策。使用 Codex 的 `sievol:review` 技能时，可以说“查看决策路径”或“查看决策 14”。请用报告中的实际序号替换 14。

### 安装 DSH 插件

从 [npm](https://www.npmjs.com/package/@simindlabs/sievol) 安装到 DSH Web。终端版将 `web` 换为 `tui`。

```sh
dsh plugin --profile web add @simindlabs/sievol
```

重启 DSH，执行一次包含工具调用的任务。输入 `/sievol` 复盘会话，输入 `/sievol check` 检查样本准入条件。导出需要逐条授权，样本可能包含敏感对话内容。

已验证环境为 DSH 0.3.0-rc.4、Node.js 24.22.3、pnpm 10.27.0 和带 SQLite 的 Python 3.10+。使用 GitHub Releases 安装包或了解复核与导出步骤，请参阅 [DSH 插件指南](plugins/dsh/README.md)。

### 安装 Codex 插件

在终端添加 SiMindLabs 的 GitHub 插件市场并安装 SiEvol。无需自行构建或安装 DSH 的 npm 包。

```sh
codex plugin marketplace add SiMindLabs/SiEvol
codex plugin add sievol@simindlabs
```

打开新的 Codex 会话，选择 `sievol:review` 技能，输入“复盘当前会话”。如果插件无法唯一定位当前会话，或你想复盘历史会话，请指定本地记录的完整路径。

已在 Codex CLI 0.174.0 验证本地安装。读取 JSONL 需要 Python 3.10+，读取 `.jsonl.zst` 需要带 zstd 支持的 Python 3.14+。上述命令要求 GitHub 默认分支包含[市场索引](.agents/plugins/marketplace.json)和[插件包](plugins/codex/bundle)。在发布前测试本地版本，请参阅[贡献指南](CONTRIBUTING.md#codex-marketplace)。

也可以直接[离线分析 Codex 记录](docs/trajectory.md#codex-离线分析)。Codex 暂不支持样本准入、授权或导出。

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

<p align="center"><em>Love is SiEvol.</em></p>

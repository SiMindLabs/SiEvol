<p align="center"><img src="docs/assets/sievol.svg" width="80" alt=""></p>
<h1 align="center">SiEvol</h1>
<p align="center"><strong>从经验中学习，在反馈中进化。</strong></p>
<p align="center"><a href="README.md">English</a> · 简体中文</p>

**SiEvol 将 Agent 的执行轨迹转化为可复核的决策和训练数据。** 它帮助 Agent 开发者和后训练研究者判断，一次任务中有哪些决策值得模型学习。

SiEvol 的长期目标是实现 **Agent 自进化**，让模型通过真实执行反馈更新权重、持续提升能力。当前版本支持 **DeepSeek Harness（DSH）** 会话的离线分析和插件预览，可在本地处理执行轨迹，还原决策上下文，定位失败后的应对过程，并构造工具调用的监督微调（SFT）数据集。模型训练和部署尚未包含在当前版本中。

## 哪一步值得模型学习？

一次测试失败后，Agent 查看文件、修改代码，再次运行测试并通过。只保留最后的成功结果，会丢掉它如何排查问题的经验。把每一步都当成正例，又会让模型模仿未经验证的操作。

以[故障修复示例](examples/recovery.jsonl)为例，SiEvol 将这段经历拆成四次决策。

| 事件序号 | 发生了什么 | 这一步在样本中的作用 |
| --- | --- | --- |
| 4 | 运行测试，其中一项失败 | 失败结果属于下次决策前已知的信息 |
| **9** | **请求查看文件** | **经复核的工具名和参数构成这条样本的学习目标** |
| 14 | 修改文件 | 此时已经看到文件内容，应作为另一次决策单独判断 |
| 19 | 重新测试，九项全部通过 | 复测结果可用于事后评价，不能放进第 9 步的模型输入 |

四次决策都调用了 Bash。只看工具名，无法区分模型是在排查问题、修改文件，还是验证结果。

## 工作原理

```mermaid
flowchart TD
    A["DSH 会话导出"] --> B["还原决策前的历史"]
    B --> C["分析动作与异常后的应对过程"]
    C --> D["决策复盘报告"]
    C --> E["复核工具选择和参数"]
    F["独立请求记录 · 任务策略 · 人工反馈"] --> E
    E --> G["构造并验证 SFT 数据集"]
    G -.-> H["规划中 · 模型训练与评测"]
    H -.-> I["后续 Agent 执行"]
```

- **轨迹回放**还原每次模型输出前可见的历史和工具清单。通过独立记录，可以核对适配器实际发出的请求。
- **反馈评估**分别记录工具异常、步骤反馈和任务验收结果。复核人可以沿着重试和恢复过程，判断各步对结果的贡献。
- **样本构造**检查数据许可，隔离目标冲突的样本，将有关联的会话划入同一侧。导出内容包括提示上下文、工具定义和目标调用。

SiEvol 已成功回放 [DeepSeek V4 Flash 在 Terminal-Bench 2.1 上的全部 88 条轨迹](https://huggingface.co/datasets/openguardrails/terminal-bench-2.1-deepseek-v4-flash-trajectories)，共覆盖 5,744 次决策，其中 5,656 次为工具调用决策。

## 在 DSH 会话中试用插件

准备 DSH 0.3.0-rc.4、Node.js 24.22.3、pnpm 10.27.0 和带 SQLite 的 Python 3.10+。从 [v0.1.0 预览版](https://github.com/SiMindLabs/SiEvol/releases/tag/v0.1.0) 下载安装包和 `SHA256SUMS`，核对校验值后在下载目录运行以下命令。

```sh
dsh plugin --profile web add ./simindlabs-sievol-0.1.0.tgz
```

重启 DSH Web 后执行一次任务。输入 `/sievol` 复盘决策，输入 `/sievol check` 查看候选。插件会在供应商适配前计算请求摘要。导出需要明确的工具范围和单条授权。详见[命令指南](plugins/dsh/README.md)及[安装验证](docs/trajectory.md#dsh-插件安装验证)。

## 离线快速开始

在仓库根目录使用 Python 3.10+ 运行以下命令。第一个示例仅依赖标准库，无需启动模型或使用 GPU。

```sh
python3 -m sievol.report examples/recovery.jsonl
```

报告会标出 `4 → 9 → 14 → 19` 这段决策路径。运行 `python3 -m sievol examples/recovery.jsonl --decisions` 可查看结构化 JSON。

### 构造示例数据集

完整上下文回放需要 Node.js 24、npm 和 Make。首次安装需访问 npm 包源或使用完整缓存。

```sh
make dsh
python3 -m sievol.sft_dataset examples/sft/dataset.json
```

两个合成任务分别产生一条训练样本和一条评测样本。默认命令只打印摘要。要写入并复验数据集，请使用新目录。

```sh
python3 -m sievol.sft_dataset examples/sft/dataset.json --export local/demo
python3 -m sievol.sft_dataset examples/sft/dataset.json --verify local/demo
```

### 分析自己的会话

每个 JSONL 文件存放一个已获授权的 DSH 会话。建议将私有文件放在 Git 忽略的 `local/` 下，避开 `make dsh` 会重建的 `local/dsh/` 依赖目录。

```sh
python3 -m sievol.report local/session.jsonl
python3 -m sievol local/session.jsonl --bad-cases
```

SiEvol 离线读取日志，不执行其中的命令。只有会话文件也能进行分析。导出 SFT 样本还需独立请求证据、任务策略、数据许可和复核意见。预览和数据集可能包含敏感正文。

## 演进方向

1. 在更多任务和 Agent 运行时中验证轨迹回放的准确性。
2. 评测决策复核能否可靠地识别值得学习的样本。
3. 使用这些样本训练模型，在留出的任务上检验模型行为是否改善。

## 文档

- [决策轨迹与上下文回放](docs/trajectory.md)
- [反馈与评估](docs/evaluation.md)
- [SFT 样本复核与导出](docs/sft-next-tool-call.md)

开发验证还需安装 Git 和 Ruff。运行 `make release-check` 可在独立源码副本中执行测试并复验合成数据集。

## 许可证

本仓库源码和 DSH 基础插件采用 [Apache-2.0](LICENSE) 许可证。

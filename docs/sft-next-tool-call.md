# 单步工具调用 SFT

给定决策前的消息历史与可用工具，预测模型下一次输出的全部工具名和参数。一个输出中的并行调用按原顺序共同构成一个目标。当前步骤的工具返回、后续决策、验收结论和奖励都不能进入输入。

## 从普通 Trace 构造候选

运行过 `make dsh` 后，可直接检查本地会话。命令只打印审计结果，候选正文只在内存中构造。

```sh
python3 -m sievol.next_tool_call examples/recovery.jsonl --candidates
```

示例可还原 4 个工具调用候选。Python 接口 `build_candidates(lines)` 分别返回报告和按决策序号索引的样本。处理自己的记录时，请传入已有的复核和策略材料。

- `pending` 列出使用许可、敏感性、独立请求、任务策略和人工复核等缺口。仅靠历史重建时标记 `request_evidence=reconstructed`。
- `reasons` 列出阻止构造的原因。明确拒绝、已标记敏感、策略否决、反馈冲突、工具或参数无效、上下文缺失仍会阻止构造。已知受限的决策出现在后续输入中时，该候选也会被排除。
- 历史消息可包含一段说明文字和紧随其后的工具调用。当前目标仍须是纯工具调用。候选可能包含执行失败的动作，不能仅凭格式完整判断它值得模仿。

候选不能直接导出为正式训练集。`--build`、`--preview`、插件导出和批次导出仍按原有要求重新核对证据。

## 从合成会话构造经过复核的样本

完整回放需要 Python 3.10+、Node.js 24、npm 和 Make。首次安装需要访问 npm 包源或使用完整缓存。在仓库根目录运行以下命令，检查[修复任务中的四次决策](trajectory.md#从测试失败到修复验证)。

```sh
make dsh
python3 -m sievol.next_tool_call examples/recovery.jsonl --build \
  --policy examples/sft/alignment-policy.json --scope examples/sft/repair-scope.json \
  --feedback examples/sft/next-tool-feedback.json \
  --review examples/sft/next-tool-review.json \
  --requests examples/sft/next-tool-requests.json
```

本例仅第 9 号决策可构造，另外三步缺少证据。去掉 `--build` 只检查准入，替换为 `--preview 9` 则打印获准样本的 `prompt`、`tools` 和 `completion`。默认报告不含正文。

| 证据 | 核对内容 |
| --- | --- |
| [policy](../examples/sft/alignment-policy.json) 和 [scope](../examples/sft/repair-scope.json) | 按决策核对任务与阶段的必选规则 |
| [feedback](../examples/sft/next-tool-feedback.json) | 每个请求块的工具选择、参数均需人工支持，规则意见不能替代人工确认 |
| [review](../examples/sft/next-tool-review.json) | 历史、工具定义和目标的使用许可及敏感性审核 |
| [requests](../examples/sft/next-tool-requests.json) | 核对实际请求的历史消息和有序工具定义 |

示例中的复核、授权与请求对照均为合成数据。不要将这些判断复制到真实会话。

## 处理自己的会话

按[批次清单](../examples/sft/dataset.json)填写本地配置。文件路径相对清单所在目录。每项指定 `session` 和 `task_group`，同一任务的重试、分支和改写使用同一组。可省略尚未取得的证据以查看缺口。

真实会话的请求对照使用 `provider_capture`。从独立记录的请求按[回放器](../tools/dsh-context.mjs)的消息和工具表示分别计算摘要。保留元数据、参数原文、字段和数组顺序，使用 Node.js 的 `JSON.stringify` 取得 UTF-8 字节，计算 SHA-256 并加 `sha256:` 前缀。不能复制回放摘要充当独立证据。额外注入、历史改写或工具变动无法核对时，暂缓构造。

```sh
python3 -m sievol.sft_review local/request.json --template local/pending.json
python3 -m sievol.sft_review local/request.json --apply local/pending.json --out local/reviewed
```

两条命令之间由复核人对照原会话填写表格。仅缺人工判断的决策进入表中。根据 `session` 下标、`decision_seq` 和 `block` 定位原始请求。只填写缺失字段。

| 字段 | 允许值 |
| --- | --- |
| 工具选择和参数 | `supported`、`contradicted`、`unknown` |
| 使用许可 | `allowed`、`denied`、`unknown` |
| 敏感性 | `cleared`、`sensitive`、`unknown` |

未知值不新增判断。应用时重新核对原始输入与证据，将更新后的配置保存为新目录里的 `request.json`。保留原有意见与冲突，不覆盖输入文件。请按实际授权范围使用数据。

## 划分、导出与复验

运行过 `make dsh` 后，可直接使用[示例清单](../examples/sft/dataset.json)验证整个批次。第一条命令只打印摘要，两个合成任务分别产生一条训练样本和一条评测样本。第二条命令写入新目录，第三条命令复验结果。真实样本可能含有原始消息、工具定义和参数，分享前请核对权限与敏感内容。

```sh
python3 -m sievol.sft_dataset examples/sft/dataset.json
python3 -m sievol.sft_dataset examples/sft/dataset.json --export local/demo
python3 -m sievol.sft_dataset examples/sft/dataset.json --verify local/demo
```

训练和评测按任务、共享历史及实际输入隔离。相同输入和目标去重，相同输入对应不同目标时整组待审。没有样本或独立任务组不足时不会导出。清单可通过 `frozen_split` 引用先前的 `audit/split.json`，保持原评测边界。

导出仅写入新目录。训练与评测正文分别位于 `train.jsonl` 和 `eval.jsonl`，来源、排除原因和划分位于 `audit/`。复验从原始输入重建并逐文件比较，代码、运行环境和证据的变化都可能导致差异。产物尚未应用具体模型的模板、分词与损失掩码，`training_eligible` 保持为 false。

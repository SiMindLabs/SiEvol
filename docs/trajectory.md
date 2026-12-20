# 决策轨迹

一份会话对应一条轨迹。每次模型输出形成一个决策，即使它同时请求多个工具。工具启动与返回按轮次、步骤和调用 ID 关联，返回顺序可以不同。

## 输入与回放

每行一个 UTF-8 编码的 DSH SessionEvent，事件序号 `seq` 严格递增。基础分析允许序号缺口，完整回放要求从零开始且连续。部分独立 V3 会话可通过 DSH 官方转换库读取，前提是无继承历史，且转换保持事件数量、序号和类型。V3 转换和完整回放需要先运行 `make dsh`。

```sh
python3 -m sievol examples/recovery.jsonl --decisions
python3 -m sievol examples/recovery.jsonl --context
```

两种模式共用 [trajectory 契约](../sievol/trajectory.py)。基础分析只解析事件。完整回放在每次输出之前重建当时的可见历史与工具声明，报告保存坐标和摘要。回放结果与实际模型请求之间仍可能有适配器转换差异。

## 单步六元组

以[合成修复任务](../examples/recovery.jsonl)的第 9 号决策为例。

| 字段 | 含义 |
| --- | --- |
| `state` | 本次输出前可见的消息与工具引用，包括第 6 号失败结果 |
| `action` | 模型输出中的有序请求，这里是检查操作 |
| `observation` | 当前请求的直接执行证据，第 10 号启动和第 11 号返回 |
| `next_state` | 下一决策的状态引用，这里指向第 14 号决策 |
| `reward` | 可选的过程和结果分数，缺省为 null |
| `done` | 本轮进展或终止状态，这里为 continuing |

保留独立的 observation，可在上下文被压缩或执行中断时继续检查工具的原始返回。输入缺失、历史改写、越过轮次或不能确认结果先于下一步时，不推断连续关系。

## 如何定位证据

- `trace_id` 绑定统一换行后的会话内容。追加事件后要重新核对外部证据。
- `decision_seq` 对应模型输出的事件序号。`block` 是输出中从零开始的内容块下标，用于区分并行请求。
- `no_start_record` 表示缺启动证据，`not_started` 表示恢复记录明确未启动，`missing` 表示缺返回，`outcome_unknown` 表示无法恢复结果。未匹配的执行单列在 `unmatched_execution`。
- `tool_error` 和 `no_error_reported` 只描述工具层状态。Bash 的非零退出码、超时提示和测试摘要单独记录，同一决策的多个异常在复盘中只计一次。
- `action_types` 描述请求里的操作。复合命令可包含多种动作，无法据此确认各条件分支实际执行。路径关联和重试线索只用于[事后复核](evaluation.md)。

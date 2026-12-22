# 决策轨迹

一份会话对应一条轨迹。每次模型输出形成一个决策，即使它同时请求多个工具。工具启动与返回按轮次、步骤和调用 ID 关联，返回顺序可以不同。

## 输入与回放

每行一个 UTF-8 编码的 DSH SessionEvent，事件序号 `seq` 严格递增。基础分析允许序号缺口，完整回放要求从零开始且连续。部分独立 V3 会话可通过 DSH 官方转换库读取，前提是无继承历史，且转换保持事件数量、序号和类型。V3 转换和完整回放需要先运行 `make dsh`。

```sh
python3 -m sievol examples/recovery.jsonl --decisions
python3 -m sievol examples/recovery.jsonl --context
```

两种模式共用 [trajectory 契约](../sievol/trajectory.py)。基础分析只解析事件。完整回放在每次输出之前重建当时的可见历史与工具声明，报告保存坐标和摘要。回放结果与实际模型请求之间仍可能有适配器转换差异。

回放与会话测试使用 DSH `0.3.0-rc.4`。升级后运行 `make dsh` 刷新本地依赖。`make release-check` 在临时目录中用固定模型响应驱动 DSH，分别检查普通工具返回和工具抛出异常后的恢复过程，逐步对照请求历史、工具声明和回放结果。测试无需模型服务，不产生训练授权。

[DSH 插件](../plugins/dsh/README.md)通过当前会话的只读视图 `readEvents()` 读取命令执行前的事件。检查、复核和导出忽略末尾的命令回执，避免回执改变快照摘要。离线命令行只接受已导出的事件流，不能直接读取压缩文件或 SQLite 数据库。

[请求观察器](../plugins/dsh/capture.mjs)在模型调用时计算有序消息和工具定义的摘要。只有同一次尝试完成工具请求并提交模型消息后，才关联会话、决策序号和消息摘要。[样本检查](../sievol/next_tool_call.py)将这些摘要与独立回放的结果比对。核对点位于供应商适配器之前。

## 从测试失败到修复验证

在仓库根目录运行 `python3 -m sievol.report examples/recovery.jsonl`。[合成修复任务](../examples/recovery.jsonl)中的四次决策都调用了 Bash，命令和执行结果揭示了不同的意图。

| 模型输出事件 | 动作 | 复核第 9 号决策时如何使用 |
| --- | --- | --- |
| 4 | 运行测试，一项失败 | 失败结果已知，属于决策上下文 |
| 9 | 请求查看文件 | 经核对和授权后，将工具名和参数作为学习目标 |
| 14 | 修改文件 | 此时已看到文件内容，需单独评价 |
| 19 | 重新测试，九项通过 | 只用于事后复核，不能放进第 9 号决策的输入 |

复测通过能说明测试结果发生了变化，无法单独证明每一步都值得模仿。参见[如何核对第 9 号决策的训练样本](sft-next-tool-call.md#从合成会话构造样本)。

## 分析自己的会话

将已获授权的 DSH 会话分别保存为 JSONL 文件。建议放在 Git 忽略的 `local/` 下，避开 `make dsh` 会重建的 `local/dsh/`。以下命令只读取事件，不执行记录中的命令。

```sh
python3 -m sievol.report local/session.jsonl
python3 -m sievol local/session.jsonl --bad-cases
```

## 单步六元组

以修复任务中的第 9 号决策为例。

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

## DSH 插件安装验证

在仓库根目录使用与插件匹配的 Node.js 和 Python 运行以下命令。测试会创建独立的 DSH 配置目录，使用脚本模拟模型响应，不需要模型账号。

```sh
npm ci --prefix tests/dsh-live --ignore-scripts --no-audit --no-fund
npm install --prefix local/plugin-dev --ignore-scripts --no-audit --no-fund @deepseek-ai/dsh@0.3.0-rc.4
python3 tools/check_dsh_plugin.py
```

验证范围包括安装包文件清单、隔离安装、跨会话复核、许可撤销、策略否决、重复导出、正常任务和工具报错后的恢复任务。[跨平台工作流](../.github/workflows/dsh-plugin.yml)验证基础包。原生增强包另用 `--engine` 指定匹配的扩展文件，使用 `--fallback` 指定另一个 Python 版本验证降级。

### 准备 npm 预览包

在完成上面的依赖安装后运行以下命令。生成器只处理基础版，默认本地包、源码目录和带原生扩展的增强包均标记为私有。

```sh
python3 tools/check_dsh_plugin.py --candidate local/release/0.1.0
```

验证程序对同一个归档执行隔离安装、命令测试和 npm 离线模拟发布，再用 DSH 解析器核对插件索引与安装目标。输出包括安装包、`SHA256SUMS` 和 `index.template.json`。模板的发布时间留空，不能作为正式索引分发。命令不会上传任何文件。

公开 npm 包可被下载并解包，包含基础版 Python 和 JavaScript 源码。发布前需确认对外分发范围、许可条款、npm 组织权限及候选包摘要。建议首次使用 `preview` 标签。只发布已验收的基础版归档，避免在源码目录直接发布。

发布后将 npm 注册表中该包的完整元数据保存至本地，在同一源码及工具版本下追加 `--registry-file <文件>` 再运行上述命令。验证程序要求注册表中的包名、版本和 SHA-512 完整性摘要与归档匹配，再使用真实发布时间生成 `index.json`。若摘要不匹配，应核查原始发布归档。

DSH 的[自定义插件索引](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/user/guide/plugin-market.md)需要单独托管。发布索引后，用户需在 DSH 中开启自定义插件索引，并在 Discover 中添加索引地址。也可直接使用带版本号的 npm 包名安装。

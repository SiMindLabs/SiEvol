# 决策轨迹

一份会话对应一条轨迹。能确认模型输出边界时，每次输出形成一个决策，即使它同时请求多个工具。工具启动与返回按轮次、步骤和调用 ID 关联，返回顺序可以不同。

## 运行时适配契约

新运行时通过 [`TraceAdapter(source, decode)`](../sievol/adapter.py) 接入。只需提供来源名和事件解码器即可调用 `analyze_decisions`。可选的 `prepare` 负责格式转换，`replay` 负责还原决策前的可见上下文。[DSH 实现](../sievol/dsh.py)保留 V3 转换和 Node.js 回放。旧的 `sievol.dsh` 和 `sievol.dsh_context` 调用入口继续可用。

适配器调用 [`build_trajectory`](../sievol/decision.py) 构造轨迹。核心按统一换行计算原始会话的 `trace_id`，解码器须读完整份输入，依次交付下列事件。直接复用现有 Python 类型，无需生成中间文件。

| 事件 | 适配器提供的事实 |
| --- | --- |
| `Decision` | 一次模型输出及按原顺序排列的 `Request`。保留工具原名，缺少映射时语义为 `unknown` |
| `ToolAction` | 可独立确认的工具启动记录 |
| `ToolObservation` | 工具返回与执行状态。只有返回、缺少启动记录时显式使用 `result_only` |
| `HistoryBoundary` | 日志缺口、历史压缩或其他中断连续性的证据 |
| `TurnEnd` | 轮次结束及终止原因，不能据此推断任务成功 |

`seq` 是会话内递增的事件坐标。边界可与紧随其后的事件共用坐标。工具执行按 `(turn, step, call_id)` 匹配，允许并行请求逆序返回。一次输出内的 `block` 必须严格递增。无法确认步骤起点时使用 `StateRef(None)`，不得用相邻行猜测连续性。

核心负责构建六元组、关联前后状态和分析决策路径。`result_only` 保留返回坐标，启动坐标为空，执行证据不完整，不能据此连接下一步或通过样本准入。完整上下文回放与独立请求核对另行进行。

适配器可在 `Request` 和 `ToolAction` 上分别提供完整输入的临时比较键 `input_key`。只有请求与启动参数一致且存在返回，`path_analysis.executed_requests` 才会记录结果坐标、同参编号、测试可比性和显示缺失标记。DSH 按原始参数字符串精确比较。编号只供本次轨迹内同一轮、同一工具的请求比较，不导出参数或比较键。编号相同不保证两个决策之间的上下文连续，也不能证明修复有效。

`evidence.request_refs` 按请求顺序记录决策当时可以比较的输入、目标和方法编号。输入相同可用于核对原样重试。只有单一操作指向明确的绝对路径，且能识别程序时，才比较访问目标和方法。编号仅在同一会话、同一轮内有意义。缺失值不参与比较。DSH 与 Codex 都提供请求证据，是否实际执行、结果是否可见需要另行核对。

### 复用语义分析与回放

- 只有确认工具使用 Bash 语义时，才将命令交给 `bash_intent` 并用 `bash_match(args, command_field="cmd")` 生成比较键。保留完整参数，避免将不同工作目录的命令误判为同一次复测。DSH 继续使用 `command` 字段和原有规则标识。
- `analyze_context` 只接受与决策逐一对应的回放快照。没有回放能力时可显式设置 `report_unavailable=True` 获取基础报告。回放坐标越界或快照不完整时仍会报错。
- 单会话报告、批量报告、基准评测与步骤评分核验可通过 `adapter=` 传入适配器。当前插件和 SFT 样本导出仍依赖 DSH 的消息格式与请求证据。

## Codex 离线分析

在仓库根目录运行以下命令。将路径换成已获授权的 Codex rollout 文件。默认运行时仍为 DSH。普通 JSONL 只需 Python 3.10+，直接读取 `.jsonl.zst` 需要带 `compression.zstd` 的 Python 3.14+。

```sh
python3 -m sievol.report --runtime codex local/rollout.jsonl
python3 -m sievol --runtime codex local/rollout.jsonl --decisions
python3 -m sievol --runtime codex local/rollout.jsonl --bad-cases
python3 -m sievol --runtime codex local/rollout.jsonl --evaluate
```

- `seq` 为原文件行号减一。按 `response_item` 中的助手消息、函数调用和自定义工具调用逐项计数。独立的 `web_search_call`、`tool_search_call` 目前不计入上述请求。忽略镜像通知和推理正文，不从相邻记录推断单次模型调用的范围。
- 按轮次、调用类型和 `call_id` 关联请求与返回，允许逆序返回。遇到压缩或回滚时停止跨边界配对。缺少独立启动记录时保留 `result_only`，不补造 `next_state`。
- `exec_command` 使用受限的命令语义识别。优先采用与请求匹配的 `CommandExecution` 退出码。也可从 `exec_command` 或 `write_stdin` 返回开头的完整运行时标头提取退出码，不扫描正文。两者冲突时弃用该退出码。轮询时观察到的非零退出不代表轮询决策有误。
- 自定义工具使用自由文本时，`arguments_valid_json` 为 `null`，不触发 JSON 格式扣分。自定义 `exec` 的脚本按未知语义保留，不执行脚本，不把未关联的子命令结果归给外层调用。
- 该入口支持离线复盘和评估。也可[安装 Codex 插件](../README.zh-CN.md#安装-codex-插件)进行只读复盘。尚不支持 Codex 上下文完整回放、训练样本准入、授权或导出。

### 状态变化与目标进展

共享分析层将资源版本比较保存在 `path_analysis.state_changes`。版本变化本身不说明目标推进。`path_analysis.goal_progress` 单独比较同一目标下的完成标记，记录新增完成数、重新打开数和两个证据位置。

- `runtime` 对应运行时返回的位置。DSH 目标 ID 和目标内容须一致，版本倒退、同版本状态矛盾或输入版本冲突时不作判断。
- `agent` 对应 Agent 声明的位置。Codex 仅比较同一连续片段内相邻、步骤文本和顺序一致的计划声明。声明不表示工具已接受更新。
- 只新增完成项为 `progress`，只重新打开为 `regression`，两者同时出现为 `mixed`，完成标记不变为 `unchanged`。没有可比记录时不输出判断。报告不保存目标文本或比较用的摘要，不据此验收任务、分配信用或准入训练。

### 延迟返回

共享分析层用 `path_analysis.delayed_results` 关联同一轮、同一连续片段内的异步任务。适配器提供任务标识、查询是否只读以及返回是否为终态。报告只保留首次待处理返回、中间查询返回和最终返回的坐标，不输出任务标识。标识重复、查询重叠、中途输入、返回缺失或状态冲突时放弃关联。

异常复盘中的 `pending_result_seq` 指向最初的待处理返回，`first_later_output_seq` 仅表示异常返回后的首个可识别输出。两者均不证明决策责任，不改变原始观测、奖励或训练准入。

### 缺少启动记录时的多步复盘

共享分析层在存在 `result_only` 时输出 `path_analysis.review`，只保存坐标和关系类型。

- **事实**　`observed_order` 记录请求、返回和返回后首个可识别输出的位置。多个并行请求可以指向同一后续输出。按坐标串联可回顾多步顺序。
- **推断**　`hypotheses` 标记同一段内、先前请求已有返回且工具与完整参数相同的重复候选。当前 Codex 仅比较可识别的 shell 请求。是否出于重试目的仍需核对。
- **未知**　工具返回是否进入模型上下文、后续动作是否受其影响均保持未知。两类记录都不写入 `next_state`，不参与信用分配、评分或训练准入。

换轮、外部指令、中断、压缩、回滚、未配对返回和未纳入分析的独立工具调用都会截断复盘关联。

## DSH 输入与回放

每行一个 UTF-8 编码的 DSH SessionEvent，事件序号 `seq` 严格递增。基础分析允许序号缺口，完整回放要求从零开始且连续。部分独立 V3 会话可通过 DSH 官方转换库读取，前提是无继承历史，且转换保持事件数量、序号和类型。V3 转换和完整回放需要先运行 `make dsh`。

```sh
python3 -m sievol examples/recovery.jsonl --decisions
python3 -m sievol examples/recovery.jsonl --context
```

两种模式共用 [trajectory 契约](../sievol/trajectory.py)。基础分析只解析事件。完整回放在每次输出之前重建当时的可见历史与工具声明，报告保存坐标和摘要。回放结果与实际模型请求之间仍可能有适配器转换差异。

回放与会话测试使用 DSH `0.3.0-rc.4`。升级后运行 `make dsh` 刷新本地依赖。`make release-check` 在临时目录中用固定模型响应驱动 DSH，分别检查普通工具返回和工具抛出异常后的恢复过程，逐步对照请求历史、工具声明和回放结果。测试无需模型服务，不产生训练授权。

[DSH 插件](../plugins/dsh/README.md)通过当前会话的只读视图 `readEvents()` 读取命令执行前的事件。检查、复核和导出忽略末尾的命令回执，避免回执改变快照摘要。离线命令行只接受已导出的事件流，不能直接读取压缩文件或 SQLite 数据库。

[请求观察器](../plugins/dsh/capture.mjs)在模型调用时计算有序消息和工具定义的摘要。只有同一次尝试完成工具请求并提交模型消息后，才关联会话、决策序号和消息摘要。[样本检查](../sievol/next_tool_call.py)将这些摘要与独立回放的结果比对。核对点位于供应商适配器之前。

## 逐步查看决策

当前源码中的路径和详情共用同一套只读分析。决策序号来自原始记录，可以从 0 开始，也可能不连续。页码从 1 开始，每页最多 20 个决策或 20 个工具请求。

| 操作 | DSH | Codex 的 `sievol:review` 技能 | 离线报告参数 |
| --- | --- | --- | --- |
| 查看完整路径 | `/sievol path` | 查看决策路径 | `--path` |
| 进入下一页 | `/sievol path 2` | 查看决策路径第 2 页 | `--path --page 2` |
| 查看单步详情 | `/sievol decision 14` | 查看决策 14 | `--decision 14` |
| 查看该步更多请求 | `/sievol decision 14 2` | 查看决策 14 第 2 页 | `--decision 14 --page 2` |

在仓库根目录试用合成会话。

```sh
python3 -m sievol.report examples/recovery.jsonl --path
python3 -m sievol.report examples/recovery.jsonl --decision 14
```

详情按请求块匹配返回，显示前后各两步和相关复查。第 14 号决策请求了修改，随后第 19 号决策的测试摘要显示通过。第 14 号决策的返回缺少完整内容，仍需核对修改是否生效。时间顺序、资源版本变化、Agent 自报的目标进展都不能单独证明修复贡献。Codex 日志缺少启动记录时会提示这一限制。

相同请求再次执行时，报告分别核对每种异常。示例中复测摘要显示通过，但缺少复查退出码，因此只能确认测试摘要的变化。一次决策有多个请求时，详情会列出两端的请求块编号，方便对照乱序返回。异步任务也可以从查询到最终返回的决策查看原请求与复查请求的对照。

若安装包包含可选的增强分析，报告会在同一个复查片段中补充证据。上下文回放可核实时，能看到原异常是否出现在复查决策的输入里。缺少回放时只比较记录中的返回。中间的修改可以作为人工复核起点，多次修改、并行操作或执行证据不完整时，报告会提示判断受到哪些限制。复盘不会给这些操作打分或授权训练。

路径与详情只读取标准轨迹，不输出原始参数和返回正文，也不调用可选增强扩展。DSH 的 `/sievol review` 仍用于复核训练样本和管理许可。

## 从测试失败到修复验证

在仓库根目录运行 `python3 -m sievol.report examples/recovery.jsonl`。[合成修复任务](../examples/recovery.jsonl)中的四次决策都调用了 Bash，命令和执行结果揭示了不同的意图。

| 模型输出事件 | 动作 | 复核第 9 号决策时如何使用 |
| --- | --- | --- |
| 4 | 运行测试，一项失败 | 失败结果已知，属于决策上下文 |
| 9 | 请求查看文件 | 经核对和授权后，将工具名和参数作为学习目标 |
| 14 | 修改文件 | 此时已看到文件内容，需单独评价 |
| 19 | 重新测试，九项通过 | 只用于事后复核，不能放进第 9 号决策的输入 |

核对延迟复查时，先确认原请求与复查请求的工具、参数相同，且中间没有更早的同参请求。上下文回放还须证明原异常在紧接的决策和复查时都可见。中间的查看和修改动作各有独立坐标，不能当成复测。

带有请求级复查扩展的本地构建会在单会话报告中列出两条返回的序号和中间决策。一次决策可以包含多个请求，比较仅限标出的两条返回。若相同请求无法区分、执行记录缺失或上下文不连续，报告会说明原因。区间内的目标变化区分运行时记录和 Agent 自报，均需独立验收。没有上下文回放时只展示已记录的现象。基础版、路径浏览和样本准入不依赖该扩展。

可识别的 Shell 请求缺少完整显示内容时，观测会标记 `display_incomplete`。明确异常仍会保留。没有异常信号时，空白、截断或无法解析的输出记为“未知”。完整返回未触发异常规则，只能说明“未见异常”。要确认“测试由失败转为通过”，还需要两端可比的测试摘要，且没有与之冲突的退出状态。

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

验证范围包括安装包文件清单、Web 和 TUI 的独立安装、安装版本与文件内容核对、跨会话复核、许可撤销、策略否决、重复导出、正常任务和工具报错后的恢复任务。[跨平台工作流](../.github/workflows/dsh-plugin.yml)验证基础包。原生增强包另用 `--engine` 指定匹配的扩展文件，使用 `--fallback` 指定另一个 Python 版本验证降级。

### 准备 npm 预览包

在完成上面的依赖安装后运行以下命令。生成器只处理基础版，默认本地包、源码目录和带原生扩展的增强包均标记为私有。

```sh
python3 tools/check_dsh_plugin.py --candidate local/release/0.6.0
```

验证程序对同一个归档执行隔离安装、命令测试和 npm 离线模拟发布，再用 DSH 解析器核对插件索引与安装目标。输出包括安装包、`SHA256SUMS` 和 `index.template.json`。模板的发布时间留空，不能作为正式索引分发。命令不会上传任何文件。

公开 npm 包可被下载并解包，包含基础版 Python 和 JavaScript 源码。发布前需确认对外分发范围、许可条款、npm 组织权限及候选包摘要。建议首次使用 `preview` 标签。只发布已验收的基础版归档，避免在源码目录直接发布。

发布后将 npm 注册表中该包的完整元数据保存至本地，在同一源码及工具版本下追加 `--registry-file <文件>` 再运行上述命令。验证程序要求注册表中的包名、版本和 SHA-512 完整性摘要与归档匹配，再使用真实发布时间生成 `index.json`。若摘要不匹配，应核查原始发布归档。

DSH 的[自定义插件索引](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/user/guide/plugin-market.md)需要单独托管。发布索引后，用户需在 DSH 中开启自定义插件索引，并在 Discover 中添加索引地址。也可直接使用带版本号的 npm 包名安装。

## 离线读取 Codex 测试重试结果

在 Python 中把单个 Codex 会话的逐行输入传给 `sievol.codex_rechecks.read_rechecks(lines)`。它复用标准轨迹的异常复查关系，返回会话摘要、重试观测和未采用原因计数。只读插件不会自动调用这个入口。

当前支持重复执行同一 pytest 命令的情形，包括虚拟环境、`python -m pytest` 和 `uv run pytest`。两次测试之间需有已完成的源代码补丁，测试数量需一致，退出状态与测试报告需相符。记录包含上次错误类别、修改线索、重试位置与实际报告的通过或失败。命令原文、路径、补丁正文和用户消息不写入返回值。摘要和位置仍可能关联到本地活动，应按本地研究数据处理。

测试数量相同无法证明用例完全相同。区间内可能还有其他操作，不能把测试通过直接归功于某次改动。

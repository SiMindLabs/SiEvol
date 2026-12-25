# SiEvol for DeepSeek Harness · Preview

复盘 Agent 在哪里遇到问题、随后做了什么，再选出值得学习的工具调用。SiEvol 在 DSH 主机上运行，不会自动上传会话或启动训练。

**English quick start.** Run `dsh plugin --profile web add @simindlabs/sievol` for DSH Web (use `tui` for the terminal), restart DSH and run a task. Enter `/sievol` for a decision report or `/sievol check` for candidate tool calls. Command responses are in Chinese. Requires DSH 0.3.0-rc.4, a compatible Node.js runtime, pnpm and Python 3.10+ with SQLite.

Use `/sievol review 19` with your own decision number. Verify the original input, tools and arguments before granting local use. Set an explicit training scope, for example `/sievol policy allow read`. Only `/sievol export 19` writes a training example. The JSONL file contains the original context, tool definitions and target call. Revoking consent does not delete earlier exports. Use in a trusted personal session.

## 安装与卸载

适用于 DSH 0.3.0-rc.4。主机需安装 Node.js（^24.22.3 或 >=26.13.1）、pnpm（已验证 10.27.0）和带 SQLite 的 Python 3.10+。插件默认在 Windows 上调用 `python`，其他系统调用 `python3`。也可以在启动 DSH 前设置环境变量 `SIEVOL_PYTHON`，值为 Python 可执行文件的完整路径。

基础包不包含原生扩展。增强包需与操作系统、CPU 架构及 CPython 版本匹配。增强包已在 macOS arm64 上用 CPython 3.12 和 3.14 实测，Linux 和 Windows 仍待验证。基础版已通过 Linux、Windows 和 macOS 的脚本化安装与导出验证。若 Python 版本不匹配，复盘命令会提示并返回基础报告。

从 [npm](https://www.npmjs.com/package/@simindlabs/sievol) 安装到 DSH Web。

```sh
dsh plugin --profile web add @simindlabs/sievol
```

也可以从 [GitHub Releases](https://github.com/SiMindLabs/SiEvol/releases) 下载基础版安装包和 `SHA256SUMS`。核对 SHA-256 后，在下载目录执行以下命令。以下以 0.5.0 为例，文件名应与下载版本一致。

```sh
dsh plugin --profile web add ./simindlabs-sievol-0.5.0.tgz
```

如需自行构建，可在源码仓库根目录运行 `python3 plugins/dsh/pack.py`，然后进入 `local/plugins/`，将上面命令中的文件名换成本地生成的安装包名称。

安装后重启 DSH Web，在会话输入框中输入 `/sievol help`。终端版请将 profile 改为 `tui`。

卸载时运行 `dsh plugin --profile web remove @simindlabs/sievol` 并重启 DSH。卸载不会删除本地复核记录和已导出的样本。

## 会话命令

- `/sievol` 只读复盘当前会话。从 0.2.0 起也支持 `/sievol report`。报告分别统计决策、工具请求与返回，一次决策可以包含多个请求。包含兼容的本地增强扩展时还会检查延迟复查。
- `/sievol path` 分页查看完整路径。每页 20 步，`/sievol path 2` 查看第二页。
- `/sievol decision 14` 按报告序号只读查看请求、返回、前后决策和复查证据。单步超过 20 个请求时，用 `/sievol decision 14 2` 查看第二页。此操作不会更改样本许可。
- `/sievol check` 检查下一次工具调用的 SFT 样本准入条件，最多预览 5 条暂缓的决策。优先展示有明确测试通过信号且结构完整的决策，再展示其他完整调用、异常和证据缺失项。同一次决策的多个请求合并展示。输入仅统计决策前的消息，目标仅显示动作类型和请求数。执行结果只供复核，不作为训练输入或正确性判定。仅凭会话无法替代独立请求记录、任务策略、人工复核及数据许可。
- `/sievol policy allow read search` 将本会话允许的训练目标设为这两个工具。每次设置替换此前的列表。`/sievol policy` 查看列表，`/sievol policy clear` 清除列表。它不改变 Agent 执行工具的权限。
- `/sievol review 19` 核对单条候选，管理本地 SFT 使用许可。
- `/sievol export 19` 将符合条件的第 19 号决策写成一条本地 JSONL 样本。文件包含原始输入和目标内容。
- `/sievol help` 查看用法。

命令由用户触发。在远程 DSH 中，文件保存在 DSH 主机上。插件从当前会话读取命令执行前的事件，通过本机管道交给 Python，不执行记录中的工具或上传会话。DSH 会保留命令和摘要。插件不写出完整会话。仅显式执行导出命令时写入样本。单次快照上限为 64 MiB，Python 分析限时 60 秒。

## 从当前任务导出一条样本

先启用插件，再让 Agent 执行任务。在同一会话中运行 `/sievol check` 和 `/sievol review 19`。如果这一步调用的是 `read`，并且任务只允许学习该工具，输入 `/sievol policy allow read`。核对原始记录后按提示授权，再执行 `/sievol export 19`。普通单工具任务无需编辑配置文件。

插件在 DSH 的 `llm/stream` 事件中计算消息及工具声明的摘要，按调用尝试和已提交的模型消息关联。它只在内存中保留最近 4096 条调用的摘要与索引。打开单条复核时，匹配的摘要随记录保存在本地。重启前未复核的旧调用不能从会话反推证据。

自动核对使用 `dsh_runtime_capture`，适用于 DSH 原生的单步工具调用学习。它验证回放与 DSH 交给模型运行时的请求是否一致，不能证明供应商适配器最终发送的 HTTP 请求完全相同。多段纯文本系统提示按原顺序以空行连接。若需要供应商级核对，请使用下面的独立请求记录。

## 复核一条决策

1. 用 `/sievol check` 查看候选，再输入 `/sievol review 19`（将 19 换成决策序号）。仅查看不会改变已有许可。
2. 对照原会话核实当时的上下文、工具选择、参数和执行结果。摘要不展示原文。无法核实时请保留未授权状态。
3. 复制复核结果中的一条完整命令。选择 `approve` 表示确认工具与参数正确、输入、工具定义和目标无敏感内容，并许可本地 SFT 使用。选择 `deny` 拒绝使用，选择 `revoke` 清除之前的选择。确认码在 10 分钟内有效，使用一次或再次打开该条复核后失效。
4. 再次运行 `/sievol check` 查看更新。批准后仍需要独立请求记录和任务策略，复核本身不会触发导出或训练。已拒绝的决策可按原序号重新打开。

目前仅支持执行记录完整、结构检查通过的单请求决策。许可绑定当前会话、决策序号和截至工具结果的历史内容。多请求决策不整组授权。确认码用于防止误操作，同一会话的参与者可见，仅建议在个人可信环境使用。

设置策略或复核时在 `$DSH_HOME/.sievol/reviews.sqlite3`（未设置时为 `~/.sievol/reviews.sqlite3`）保存会话策略、请求与历史摘要值、序号、当前选择、待确认码及过期时间。数据库不保存消息正文或工具参数。

## 可选的外部证据与自定义策略

在个人可信环境中完成复核后，运行 `/sievol export 19`。如果缺少材料，命令会给出该会话快照的配置目录。目录位于 `$DSH_HOME/.sievol/evidence/<摘要>/`，未设置 `DSH_HOME` 时使用用户主目录。末尾的命令调用与回执不影响摘要，新增模型决策后需使用新的快照。

同一快照中，外部请求记录优先于实时摘要，外部策略与作用域优先于会话工具列表。外部文件不匹配时暂停导出。

- `requests.json` 使用 `sievol.request-checks`，来源必须为 `provider_capture`。每条记录包含 `decision_seq`、`snapshot_ref` 和 `tools_ref`。根据独立采集的请求，分别对 DSH 消息数组和有序工具定义数组按 Node.js 的 `JSON.stringify` 序列化，计算 UTF-8 字节的 SHA-256，加前缀 `sha256:`。需核实模型实际收到的请求与该表示一致。插件验证摘要一致性，无法证明文件来源。不要直接复制回放摘要。
- `policy.json` 使用 `sievol.policy`，根据实际任务指定必选规则。例如仅允许调用特定工具时，使用 `mode: required` 和 `evaluator: allowed_tools`，在 `params.names` 中给出允许的名称。
- `scope.json` 使用 `sievol.scope`，指定 `domain`、`task` 和覆盖快照内全部模型决策的 `stages`。每项包含 `decision_seq` 和 `stage`。请求记录与作用域的 `trace_id` 均为 `sha256:<摘要>`。仓库中的 `docs/sft-next-tool-call.md` 提供格式示例。

再次执行 `/sievol check` 核对准入状态。执行 `/sievol export 19` 时会重新验证证据与许可，成功后写入 `.sievol/exports/<摘要>-19.jsonl`，发布文件时需要文件系统支持硬链接，同名文件不会被覆盖。文件包含决策前的 `prompt`、有序的 `tools` 和单条 `completion`，不含本次工具结果或后续反馈。请妥善保管文件。撤销许可会阻止后续导出，已导出的文件需另行管理。

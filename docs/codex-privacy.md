# SiEvol Codex plugin privacy policy

This policy covers the read-only `sievol:review` skill and its local Python program. It covers neither the DeepSeek Harness plugin nor data you send separately to a support channel.

## What the program reads

When invoked, the program uses the current thread ID and Codex home directory to locate one local rollout by filename. If it cannot identify exactly one file, it stops. You can instead select a specific local JSONL or compressed JSONL file. Help does not open a rollout.

The program reads the selected file in memory. It can contain messages, personal information, code, file paths, commands, tool arguments, results and secrets. It uses event order, tool requests, returns and available exit codes to summarize actions, identify anomalies and flag possible repeats. Only review files you have permission to access.

## Who receives information

The Python program does not send session data to SiMindLabs or any network service. It returns a report to the calling application. The report includes counts, event positions, action categories, error signals and possible follow-ups. It omits raw messages, commands, arguments and tool output. A report can still reveal patterns of work or failure.

The host application can process the request, selected path, command and report as part of your conversation. Its model provider and workspace administrators may have access under the host's settings and policies. Local execution alone does not make the conversation private or offline.

## Retention and controls

The program processes the session for the duration of the command. It does not save a copy, keep a separate database, export training samples or start training. SiMindLabs receives no session records through this program and keeps none. The host controls retention of the original file, conversation and any command history.

You can decline a review, choose a different file or disable the plugin. Use the host's controls to manage existing records. Uninstalling the plugin does not erase them. If a report would expose sensitive information, use a synthetic example instead.

For privacy questions, [request a private contact](https://github.com/SiMindLabs/SiEvol/issues/new) without including personal information or logs. For vulnerabilities, follow the [security reporting guide](../SECURITY.md).

---

# SiEvol Codex 插件隐私说明

本说明适用于只读技能 `sievol:review` 及其本地 Python 程序。DeepSeek Harness 插件和你主动发送给支持渠道的资料不在本说明范围内。

## 读取内容与用途

运行复盘时，程序根据当前线程 ID 和 Codex 主目录查找会话文件名。无法唯一定位文件时会停止。你也可以指定一份本地 JSONL 或压缩 JSONL 文件。查看帮助不会打开会话。

程序在内存中读取选定的文件，其中可能包含消息、个人信息、代码、路径、命令、工具参数、执行结果和密钥。程序根据事件顺序、工具请求、返回和可用的退出码概括动作、定位异常并标记可能重复的请求。请只复盘你有权访问的文件。

## 信息接收方

本地 Python 程序不会将会话数据发送给 SiMindLabs 或其他网络服务。程序向调用它的应用返回报告，包含统计数字、事件位置、动作类别、异常信号和后续动作线索。报告省略原始消息、命令、参数和工具输出，但仍可能透露工作方式和遇到的问题。

宿主应用可能将你的请求、指定路径、调用命令和报告作为对话的一部分处理。模型服务商和工作区管理员能否访问这些内容，取决于宿主应用的设置与政策。本地执行不保证整段对话离线或保密。

## 保存期限与用户控制

程序仅在命令运行期间处理会话，不另存副本、不建立独立数据库、不导出训练样本，也不启动训练。SiMindLabs 不通过此程序接收或保存会话记录。原文件、对话和命令历史的保存期限由宿主应用管理。

你可以拒绝复盘、选择其他文件或停用插件。卸载插件不会清除已有记录，请通过宿主应用管理。如报告可能泄露敏感信息，请改用合成示例。

如有隐私问题，请通过 [GitHub 请求私下联系](https://github.com/SiMindLabs/SiEvol/issues/new)，不要在公开页面提交个人信息或日志。漏洞报告请参阅[安全指南](../SECURITY.md)。

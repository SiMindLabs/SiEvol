# 反馈与评估

先检查决策时可见的信息，再核对执行效果和任务验收。三者可以得出不同结论。例如，为定位缺陷而运行测试，出现失败可能正是预期的结果。

## 复核异常

```sh
python3 -m sievol.report examples/recovery.jsonl
python3 -m sievol examples/recovery.jsonl --bad-cases
python3 -m sievol examples/recovery.jsonl --evaluate
```

复盘给出决策路径和最多五个待核对片段。异常清单按工具结果列出异常信号、位置和已声明的原因。评估报告将整体验收、分项判断与局部核对分开。合成任务虽然有复测通过的摘要，缺少独立确认时仍会暂缓评分。

## 提供判断依据

- `--feedback` 读取绑定当前会话的 [feedback](../examples/sft/next-tool-feedback.json)。`task_checks` 记录独立验收，`decision_checks` 分别评价工具选择、参数、恢复操作或整步决策。缺少依据时使用 `unknown`。
- `--policy` 与 `--scope` 配套提供，按领域、任务和阶段选择规则。必选规则不通过时，应先核对适用范围和否决依据。
- `--dependencies` 和 `--attributions` 可补充已知依赖与归因。相邻操作本身不足以证明因果关系。
- `--review-steps` 生成不含任务结局的恢复步骤复核模板。评测留出标注应与参与评分的反馈分开保存。

```sh
python3 -m sievol examples/recovery.jsonl --evaluate --review-steps
python3 -m sievol examples/recovery.jsonl --evaluate \
  --feedback examples/sft/next-tool-feedback.json \
  --policy examples/sft/alignment-policy.json --scope examples/sft/repair-scope.json
```

第二条命令需要回放依赖。策略可限制某阶段允许的操作。数据用途许可由[样本构造流程](sft-next-tool-call.md)单独检查。

## 多任务对照

```sh
python3 -m sievol.report local/sessions --snapshot local/verification
```

目录模式读取当前层的 JSONL 文件。可选的 Terminal-Bench 验收快照目录需包含逐字节相同的会话副本和同名的二值结果文件。例如 `task.jsonl` 对应 `task.txt`，值为 0 或 1。输入不匹配时停止统计。省略快照时任务结局未知。

报告按会话对照有无执行异常及任务是否通过。可追踪的片段之间可能共享步骤。任务完成不能证明每个动作都正确，单步报错也不能作为整条轨迹的淘汰依据。

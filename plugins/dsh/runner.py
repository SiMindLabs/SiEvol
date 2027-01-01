"""Read one session from stdin. The DSH command log receives summaries only."""

from pathlib import Path
import sys


# These apply to every session-only check. Additional reasons are shown per step.
PENDING = {
    "request_unverified": "缺少独立请求核对",
    "policy_unconfigured": "未配置任务策略",
    "tool_selection_unreviewed": "工具选择待复核",
    "arguments_unreviewed": "参数待复核",
    "permission_unknown": "缺少使用许可",
    "sensitivity_unknown": "敏感性待复核",
}
ISSUES = {
    "policy_review": "任务策略待核对",
    "policy_veto": "任务策略不允许",
    "context_unavailable": "无法完整回放",
    "missing_context": "上下文不完整",
    "missing_step_boundary": "步骤边界缺失",
    "missing_tools": "缺少工具声明",
    "uncertain_tool_set": "工具集合不确定",
    "inconsistent_tool_mapping": "工具映射不一致",
    "mixed_target": "输出含非工具内容",
    "model_source_unknown": "模型来源未知",
    "start_arguments_mismatch": "请求与执行参数不同",
    "unsupported_parameters": "参数约束无法核验",
    "incomplete_execution": "执行记录不完整",
    "inconsistent_execution": "执行顺序异常",
    "unmatched_step_execution": "有未配对执行",
    "inconsistent_request": "请求记录不一致",
    "inconsistent_observation": "观测记录不一致",
}


def describe(item, *, status="暂缓"):
    from sievol.report import ACTIONS, SIGNALS

    record = item["record"]
    issues = [
        ISSUES.get(r, "证据待核对") for r in record["reasons"] if r not in PENDING
    ]
    signals = item["signals"]
    if "permission_unknown" not in record["reasons"] and not issues:
        rank, reason = (
            0,
            "人工复核已通过，" + "、".join(PENDING[r] for r in record["reasons"]),
        )
    elif issues:
        rank, reason = 3, "先核对记录：" + "、".join(issues)
    elif signals:
        rank, reason = 2, "复核异常原因，核对工具与参数是否合理"
    elif item["tests_passed"]:
        rank, reason = 0, "优先复核验证步骤，确认测试覆盖任务目标"
    else:
        rank, reason = 1, "调用记录完整，可复核工具选择与参数"

    outcome = [SIGNALS.get(s, "异常线索") for s in signals]
    if item["tests_passed"]:
        outcome.append("测试摘要显示通过")
    if any(
        r in record["reasons"]
        for r in (
            "incomplete_execution",
            "inconsistent_execution",
            "unmatched_step_execution",
            "inconsistent_observation",
        )
    ):
        outcome.append("执行结果待核实")
    blocks = record["blocks"]
    targets = [
        "、".join(ACTIONS.get(k, "用途待确认") for k in b["action_types"])
        or "用途待确认"
        for b in blocks[:3]
    ]
    count = item["message_count"]
    context = f"决策前 {count} 条消息" if count is not None else "上下文未知"
    target = " / ".join(targets) + (" …" if len(blocks) > 3 else "")
    return rank, (
        f"- 决策 {record['decision_seq']} · {status} · {reason}\n"
        f"  输入：{context}。目标：{len(blocks)} 次工具调用（{target}）。"
        f"执行：{'、'.join(outcome) or '未见异常信号'}。"
    )


def check_samples(result, candidates, bindings):
    counts = result["counts"]
    reasons = result["reason_counts"]
    output = [
        "SiEvol · 下一次工具调用 SFT 样本检查",
        f"可构造 {counts['ready']} 项，暂缓 {counts['withheld']} 项，排除 {counts['excluded']} 项。",
    ]
    if result["request_source"] == "dsh_runtime_capture":
        output.append("请求核对来源：DSH 实时调用（供应商适配前）。")
    if reasons.get("policy_unconfigured"):
        output.append("用 /sievol policy allow <工具名> 设置本会话训练范围。")
    for record in [r for r in result["records"] if r["status"] == "ready"][:5]:
        output.append(
            f"决策 {record['decision_seq']} 已准入。导出到本地请用 /sievol export {record['decision_seq']}。"
        )
    if candidates:
        reviewable = [
            item["record"]
            for item in candidates
            if item["record"]["decision_seq"] in bindings
            and not set(item["record"]["reasons"]) - PENDING.keys()
        ]
        verified = {
            row["decision_seq"]
            for row in reviewable
            if row["request_check_index"] is not None
        }
        if reviewable:
            output.append(
                f"可逐条复核的暂缓决策 {len(reviewable)} 项，其中已核对独立请求 {len(verified)} 项。"
            )
            if len(verified) < len(reviewable):
                output.append(
                    "缺少独立请求的决策即使获批也无法导出。仅靠会话回放无法补齐请求证据。"
                )

        def priority(item):
            rank, text = describe(item)
            matched = item["record"]["decision_seq"] in verified
            return (not matched, rank), text

        ranked = sorted(map(priority, candidates), key=lambda pair: pair[0])
        output.append(f"\n候选预览（{min(len(ranked), 5)} / {len(ranked)}）")
        output.extend(text for _, text in ranked[:5])
        output.append(
            "执行结果仅供复核。用 /sievol review <决策序号> 查看或更改许可。\n"
        )
    else:
        output.append("没有暂缓的工具调用候选。")
    for reason, label in {
        "no_tool_request": "未请求工具",
        "permission_denied": "已拒绝使用",
        **PENDING,
        **ISSUES,
        "interrupted": "决策中断",
        "undeclared_tool": "工具未声明",
        "invalid_arguments": "参数无效",
        "arguments_schema_mismatch": "参数不符合声明",
    }.items():
        if reasons.get(reason):
            output.append(f"- {label} · {reasons[reason]} 项")
    output.append("本次仅检查会话，未导出样本或授权训练。各原因可重叠。")
    return "\n".join(output)


if __name__ == "__main__":
    if sys.version_info < (3, 10):
        sys.exit(78)
    try:
        import sqlite3
    except ImportError:
        sys.exit(78)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from sievol.report import single_report

    if sys.argv[1] == "memory" and Path(__file__).with_name("memory.py").is_file():
        import memory
        import reviews

        try:
            print(memory.run(sys.stdin, PENDING))
        except reviews.CommandRejected as exc:
            print(exc)
            sys.exit(65)
        except Exception:
            print("经验操作失败，请检查工作区、会话和本地存储。")
            sys.exit(65)
    elif sys.argv[1] in ("path", "decision"):
        from sievol.decision_view import ViewError

        path = sys.argv[1] == "path"
        args = sys.argv[2:]
        decision = None if path else int(args.pop(0))
        try:
            print(
                single_report(
                    sys.stdin,
                    plugin=True,
                    path=path,
                    decision=decision,
                    page=int(args[0]) if args else None,
                )
            )
        except ViewError as exc:
            print(exc)
            sys.exit(65)
    elif sys.argv[1] == "report":
        import json
        import sysconfig

        manifest = Path(__file__).with_name("package.json")
        engine = json.loads(manifest.read_text(encoding="utf-8")).get("sievolEngine")
        print(single_report(sys.stdin, plugin=True))
        if engine and engine != "_engine" + sysconfig.get_config_var("EXT_SUFFIX"):
            print(
                "\n增强扩展与当前 Python 不匹配，已显示基础报告。可用 SIEVOL_PYTHON 指定匹配版本。"
            )
    else:
        import reviews

        try:
            print(
                reviews.run(
                    list(sys.stdin), sys.argv[1:], describe, PENDING, check_samples
                )
            )
        except reviews.CommandRejected as exc:
            print(exc)
            sys.exit(65)
        except (sqlite3.Error, OSError):
            print("本地存储不可用，请检查 DSH_HOME 路径和读写权限。")
            sys.exit(65)

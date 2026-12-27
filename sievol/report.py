"""Read-only Markdown decision report from an agent session or directory."""

import argparse
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
import json
from pathlib import Path
import sysconfig

from .adapter import open_trace, runtime_adapter
from .analysis import delayed_rechecks, inspection_findings, interval_findings
from .benchmark import verified_sessions
from .credit import assign_credit
from .dsh import DSH
from .dsh_context import analyze_context
from .trajectory import observation_signals, paired_requests
from .decision_view import (
    ACTIONS as ACTIONS,
    SIGNALS,
    action_label as _action,
    decision_view,
    goal_changes,
    navigation,
    recheck_signals,
    view_options,
)

FOLLOWUPS = {
    "retry": "重试",
    "inspection": "检查",
    "modification": "修改",
    "test_recheck": "复测",
    "other_check": "其他检查",
    "diagnosis_candidate": "可能在诊断",
    "adjustment_candidate": "可能调整了参数",
    "strategy_switch_candidate": "可能切换了策略",
    "repair_attempt": "尝试恢复",
    "readback": "回读",
}
OUTCOMES = {
    "recheck_passed": "复测摘要显示通过",
    "recheck_failed": "复测摘要仍显示失败",
    "loop_candidate": "检查是否在重复同一尝试",
    "text_match": "写入与回读文本一致，仍需对照任务目标",
    "text_mismatch": "写入与回读文本不一致，检查写入范围与后续变更",
    "attempt_failed": "恢复尝试也报错",
    "inspect_then_modify": "检查后进行了修改，核实修改是否与问题相关",
    "unverified": "恢复效果待核实",
    "modification": "核对修改依据和复测结果",
    "other_followup": "后续效果待核实",
    "retry_with_signal": "重试后仍有异常",
}


PATTERNS = {
    "recheck_passed": "复测摘要显示通过",
    "recheck_failed": "复测摘要显示失败",
    "loop_candidate": "疑似重复尝试",
    "retry_with_signal": "重试仍有异常",
    "inspect_then_modify": "先检查或诊断再修改",
    "modification": "包含修改请求",
    "other_followup": "其他后续操作",
    "attempt_failed": "恢复尝试报错",
    "unverified": "恢复结果未核实",
    "text_match": "写入与回读一致",
    "text_mismatch": "写入与回读不一致",
}


def _evidence(trace):
    """Count a decision once even if several observations have overlapping signals."""
    counts = Counter(
        decisions=len(trace["transitions"]), unmatched=len(trace["unmatched_execution"])
    )
    locations = {}
    anomalies = {}
    rows = {r["seq"]: r for r in trace["transitions"]}
    for seq, row in rows.items():
        pairs = paired_requests(row)
        if not pairs:
            continue
        counts["tools"] += 1
        counts["requests"] += len(pairs)
        if len(pairs) == 1 and pairs[0][0]["name"] == "bash":
            counts["one_bash"] += 1
        signals = set()
        for _, obs in pairs:
            if obs["seq"] is not None:
                locations[obs["seq"]] = seq
                counts["returned"] += 1
                if obs.get("shell", {}).get("exit_code") is not None:
                    counts["exit_codes"] += 1
                    if obs["shell"]["source"] == "codex_output_header":
                        counts["header_codes"] += 1
            signals.update(observation_signals(obs))
        if not row["quality"]["execution_complete"]:
            counts["incomplete"] += 1
        if signals:
            counts["anomalies"] += 1
            anomalies[seq] = "、".join(SIGNALS[k] for k in SIGNALS if k in signals)
            if row["next_state"]:
                counts["linked"] += 1
    return counts, locations, anomalies, rows


def _comparison(check):
    text = recheck_signals(check)
    if not check["new_signals"] and all(
        value == "unknown" for value in check["signal_changes"].values()
    ):
        text += "，是否为重试待核对"
    return text


def _highlights(trace, locations, anomalies, rows, reviews):
    """Show observed rechecks and repeats first. Do not turn them into labels."""
    covered = set()
    repeated = set()
    paths = trace["path_analysis"]
    for (start, _), text in reviews.items():
        covered.add(locations[start])
        yield text
    windows = assign_credit(trace, [])["windows"]
    detailed = {
        (w["anchor"]["result_seq"], w["steps"][-1]["result_seq"])
        for w in windows
        if w["pattern"] in ("recheck_passed", "recheck_failed")
    }
    gaps = {}
    for item in paths.get("anomaly_rechecks", []):
        pair = item["from_result_seq"], item["to_result_seq"]
        if pair in reviews:
            continue
        if pair in detailed:
            gaps[pair] = recheck_signals(item, gaps_only=True)
            continue
        start, end = item["from_decision_seq"], item["to_decision_seq"]
        covered.add(locations[item["from_result_seq"]])
        gap = item["intervening_outputs"]
        interval = f"（中间有 {gap} 次输出）" if gap else ""
        yield f"{start} → {end} 相同请求{interval}，{_comparison(item)}。"
    for link in paths.get("delayed_results", []):
        end = locations[link["terminal_result_seq"]]
        if end in anomalies and end not in covered:
            start = locations[link["pending_result_seq"]]
            covered.add(end)
            yield f"{start} 发起 → {end} 查询时返回异常。仅凭返回位置无法判断责任。"
    checked = {w["steps"][-1]["result_seq"] for w in windows}
    for link in trace["path_analysis"]["candidate_links"]:
        if (link["from_result_seq"], link["to_result_seq"]) in reviews:
            continue
        a, b = locations[link["from_result_seq"]], locations[link["to_result_seq"]]
        if link.get("no_progress_candidate") == "same_error":
            repeated.add(link["from_result_seq"])
            covered.add(a)
            yield f"{a} → {b} 重试后出现相同错误。检查重试前是否有条件变化。"
        if link.get("check") in ("text_match", "text_mismatch"):
            if link["to_result_seq"] not in checked:
                yield f"{a} 写入 → {b} 回读。{OUTCOMES[link['check']]}。"
    for window in sorted(
        windows,
        key=lambda w: w["pattern"] in ("other_followup", "modification", "unverified"),
    ):
        seq = window["anchor"]["decision_seq"]
        pair = window["anchor"]["result_seq"], window["steps"][-1]["result_seq"]
        if pair in reviews:
            continue
        if (
            window["anchor"]["result_seq"] in repeated
            and window["pattern"] == "attempt_failed"
        ):
            continue
        covered.add(seq)
        steps = [f"{seq} {anomalies[seq]}"]
        for item in window["steps"]:
            steps.append(f"{item['decision_seq']} {FOLLOWUPS[item['kind']]}")
        note = OUTCOMES[window["pattern"]]
        if gaps.get(pair):
            note += "，" + gaps[pair]
        if window.get("test_match") == "display_only":
            note += "，复测命令仅展示形式匹配"
        yield " → ".join(steps) + "。" + note + "。"
    review = trace["path_analysis"].get("review", {})
    for item in review.get("hypotheses", []):
        seq = locations[item["from_result_seq"]]
        if seq in anomalies and seq not in covered:
            covered.add(seq)
            target = item["to_decision_seq"]
            yield f"{seq} {anomalies[seq]}。{target} 再次请求同一工具和参数，是否为重试待核对。"
    for item in review.get("observed_order", []):
        seq = item["request_seq"]
        if seq in anomalies and seq not in covered:
            covered.add(seq)
            target = item["first_later_output_seq"]
            yield f"{seq} {anomalies[seq]}。返回后首个输出为 {target} {_action(rows[target])}，是否相关未知。"
    for seq, signals in anomalies.items():
        if seq in covered:
            continue
        link = rows[seq]["next_state"]
        if link:
            next_seq = link["decision_seq"]
            yield f"{seq} {signals} → {next_seq} {_action(rows[next_seq])}。核对下一步是否针对前述异常。"
        else:
            yield f"{seq} {signals}。未关联到连续的下一步，检查是否缺少记录或本轮已结束。"


def _overview(c, source):
    coverage = (
        f"{c['requests']:,} 个工具请求，已匹配 {c['returned']:,} 条返回，"
        f"{c['requests'] - c['returned']:,} 个请求未见返回。"
    )
    if source == "codex":
        exits = (
            f"可核对 {c['exit_codes']:,} 个命令退出码，其中 {c['exit_codes'] - c['header_codes']:,} 个来自结构化事件，"
            f"{c['header_codes']:,} 个来自返回头。发现 {c['anomalies']:,} 个异常信号。"
            if c["exit_codes"]
            else "没有可核对的命令退出码，无法据此判断执行是否成功。"
        )
        return (
            f"Codex 共 {c['decisions']:,} 个输出项。{coverage}另有 {c['unmatched']:,} 条返回未配对。"
            f"\n\n{exits}按助手消息和工具请求逐项计数，不能推算模型调用次数。"
            "缺少启动记录的返回仅供复核，未观察到异常不能证明成功。"
        )
    return (
        f"DSH 共 {c['decisions']:,} 次决策，其中 {c['tools']:,} 次请求工具。{coverage}"
        f"{c['anomalies']:,} 次决策出现异常信号，其中 {c['linked']:,} 次可定位连续的下一步。"
        f"\n\n执行记录不完整的工具决策有 {c['incomplete']:,} 次，另有 {c['unmatched']:,} 次执行未配对。"
    )


def session_report(trace, *, plugin=False):
    return _session_report(trace, plugin, {})


def _session_report(trace, plugin, reviews):
    counts, locations, anomalies, rows = _evidence(trace)
    if plugin and not rows and not counts["unmatched"]:
        return "当前会话还没有可复盘的模型决策。"
    lines = ["# SiEvol 决策复盘", "", _overview(counts, trace["source"])]
    paths = trace["path_analysis"]
    rechecks = paths.get("anomaly_rechecks", [])
    if rechecks:
        lines.extend(
            [
                "",
                f"发现 {len(rechecks):,} 组异常后的相同请求。前后返回的变化无法单独证明哪一步修复了问题。",
            ]
        )
    states = Counter(link["state"] for link in paths.get("state_changes", []))
    if states:
        lines.extend(
            [
                "",
                f"资源版本比较中，{states['changed']} 次变化，{states['unchanged']} 次未变。",
            ]
        )
    progress = paths.get("goal_progress", [])
    if progress:
        lines.extend(["", "目标完成标记变化（不代表任务已验收）"])
        for source, label in (("runtime", "运行时记录"), ("agent", "Agent 自报")):
            counts = Counter(e["direction"] for e in progress if e["source"] == source)
            if counts:
                lines.append(
                    f"- {label}的 {counts.total()} 次比较中，{counts['progress']} 次推进，"
                    f"{counts['regression']} 次回退，{counts['mixed']} 次有进有退，{counts['unchanged']} 次未变。"
                )
    delayed = paths.get("delayed_results", [])
    if delayed:
        lines.extend(
            ["", f"通过任务标识关联到 {len(delayed):,} 条延迟返回，关联仅供复核。"]
        )
    review = trace["path_analysis"].get("review")
    if review:
        ordered = len(review["observed_order"])
        repeats = len(review["hypotheses"])
        lines.extend(
            [
                "",
                f"复盘中有 {ordered:,} 条返回可定位后续输出，{repeats:,} 个重复请求候选。"
                "时序和参数相同不能证明因果关系，均不参与评分。",
            ]
        )
    runtime = " --runtime codex" if trace["source"] == "codex" else ""
    if rows:
        preview = []
        prior = None
        for i, (seq, row) in enumerate(rows.items()):
            if 8 <= i < len(rows) - 1:
                if i == 8:
                    preview.append(f"… 省略 {len(rows) - 9} 步 …")
                    prior = None
                continue
            if prior:
                preview.append(
                    "→" if prior["next_state"] == {"decision_seq": seq} else "⋯"
                )
            label = _action(row)
            if row["quality"]["interrupted"]:
                label += "（中断）"
            elif seq in anomalies:
                label += "（异常）"
            preview.append(f"{seq} {label}")
            prior = row
        lines.extend(["", "## 决策路径", "", " ".join(preview)])
        lines.extend(
            ["", navigation(trace, plugin, next(iter(anomalies), next(iter(rows))))]
        )
    lines.extend(["", "## 优先复核的片段", ""])
    examples = list(_highlights(trace, locations, anomalies, rows, reviews))
    limit = max(5, len(reviews))
    if examples:
        lines.extend("- " + text for text in examples[:limit])
        if len(examples) > limit:
            more = f"\n还有 {len(examples) - limit} 个片段。"
            if not plugin:
                more += f"用 `python3 -m sievol 文件路径{runtime} --decisions` 查看完整轨迹。"
            lines.append(more)
    else:
        lines.append("未发现可定位的异常或回读核对片段。")
    lines.extend(
        [
            "",
            ("序号为原文件行号减一。" if runtime else "序号对应模型输出事件。")
            + "动作描述来自请求，后续结果仅供复核。任务结局与单步正确性均需独立确认。",
        ]
    )
    return "\n".join(lines)


def _sessions(directory, snapshot, adapter):
    if snapshot is not None:
        for trace, record in verified_sessions(directory, snapshot, adapter=adapter):
            yield trace, record["outcome"]["value"], record["credit"]
        return
    paths = sorted([*directory.glob("*.jsonl"), *directory.glob("*.jsonl.zst")])
    if not paths:
        raise ValueError("no JSONL files to report")
    seen = set()
    for path in paths:
        with open_trace(path) as stream:
            trace = adapter.analyze_decisions(stream)
        if trace["trace_id"] in seen:
            raise ValueError("duplicate trace in report")
        seen.add(trace["trace_id"])
        yield trace, None, assign_credit(trace, [])


def batch_report(directory, snapshot=None, *, adapter=DSH):
    totals, groups = Counter(), Counter()
    patterns = Counter()
    for trace, outcome, credit in _sessions(directory, snapshot, adapter):
        totals["linked_sessions"] += bool(credit["windows"])
        patterns.update(credit["patterns"])
        counts, _, _, _ = _evidence(trace)
        totals.update(counts)
        groups[bool(counts["anomalies"]), outcome] += 1
    lines = [
        f"# SiEvol 多会话复盘 · {groups.total()} 份会话",
        "",
        _overview(totals, adapter.source),
    ]
    if totals["one_bash"]:
        lines.extend(
            [
                "",
                f"在 {totals['tools']:,} 次工具决策中，{totals['one_bash']:,} 次只请求了一次 Bash（{totals['one_bash'] / totals['tools']:.1%}）。工具名相同的请求仍需分别核对具体操作和参数。",
            ]
        )
    if patterns:
        lines.extend(
            [
                "",
                "## 异常后的操作",
                "",
                f"{totals['linked_sessions']} 份会话中识别出 {patterns.total()} 个可追踪片段。每个片段按一种模式统计，片段之间可能共享步骤。",
                "",
            ]
        )
        for pattern, count in sorted(
            patterns.items(), key=lambda item: (-item[1], item[0])
        ):
            lines.append(f"- {PATTERNS[pattern]} · {count}")
    if snapshot is None:
        lines.extend(["", "未提供独立验收快照，任务结局未知。"])
    else:
        lines.extend(
            [
                "",
                "## 执行异常与独立任务验收",
                "",
                "| 会话 | 通过 | 未通过 | 验收暂缓 |",
                "|---|---:|---:|---:|",
            ]
        )
        for flag, label in [(True, "出现异常"), (False, "未观察到异常")]:
            lines.append(
                f"| {label} | {groups[flag, 1]} | {groups[flag, -1]} | {groups[flag, None]} |"
            )
        passed = groups[True, 1] + groups[False, 1]
        fraction = (
            f"（占全部通过会话的 {groups[True, 1] / passed:.1%}）" if passed else ""
        )
        lines.extend(
            [
                "",
                f"若直接丢弃出现异常的会话，会丢掉 {groups[True, 1]} 份验收通过的记录{fraction}。若把未观察到异常的会话全部视为成功，会误收 {groups[False, -1]} 份未通过验收的记录。",
            ]
        )
    lines.extend(
        [
            "",
            "每次决策最多计一次异常。统计仅覆盖已配对结果中的工具报错、非零退出、超时线索和失败测试。任务验收不判定单步对错。",
        ]
    )
    return "\n".join(lines)


RECHECK_LABELS = {
    "anomaly_observed": "复查时仍有异常信号",
    "no_anomaly_observed": "复查未见异常信号，目标是否达成仍待核实",
    "test_failed_to_passed": "测试摘要由失败转为通过",
    "unknown": "复查结果不足以判断变化",
}


def _load_engine():
    # Only a build bundled inside this package can enable the optional analysis.
    path = Path(__file__).with_name("_engine" + sysconfig.get_config_var("EXT_SUFFIX"))
    if not path.is_file() or path.is_symlink():
        return None
    spec = spec_from_file_location(f"{__package__}._engine", path)
    if spec is None or spec.loader is None:
        raise ImportError("unavailable analysis engine")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    if type(module.API_VERSION) is not int or module.API_VERSION not in (1, 2, 3, 4, 5):
        raise ValueError("incompatible analysis engine")
    if module.API_VERSION >= 4 and not all(
        callable(getattr(module, key, None))
        for key in ("review_intervals", "inspect_requests")
    ):
        raise ValueError("incompatible analysis engine")
    if module.API_VERSION == 5 and not callable(
        getattr(module, "review_changes", None)
    ):
        raise ValueError("incompatible analysis engine")
    return module


CHANGE_LABELS = {
    "mixed_signals": "异常信号有变化，仍有异常需要核实",
    "parallel_requests": "存在并行请求或同一步的多个请求，无法分清各自的作用",
    "uncertain_execution": "中间请求报错或缺少完整执行证据",
    "multiple_changes": "中间有多次修改，无法单独判断哪次起了作用",
    "other_possible_effect": "还有其他操作可能改变了状态，无法单独判断一次修改的作用",
    "no_isolated_change": "未定位到可单独复核的修改请求",
}


GAP_LABELS = {
    "context_unavailable": "缺少上下文回放",
    "context_boundary": "决策上下文不连续",
    "overlapping_interval": "请求与返回区间重叠",
    "incomplete_execution": "区间内缺少完整执行记录",
    "hidden_anchor": "后续上下文中缺少最初的异常返回",
    "unverified_return": "无法确认后续决策看到了之前的返回",
    "missing_execution_proof": "缺少请求执行凭据",
    "ambiguous_siblings": "同一步中有无法区分的相同请求",
    "invalid_anchor": "无法定位起始异常",
    "different_request": "无法确认前后请求相同",
    "earlier_repeat": "区间内还有更早的相同请求",
}


def _review_lines(trace, findings, inspections):
    """Join validated evidence by both returns, never by decision or wording."""
    if not findings and not inspections:
        return {}
    rows = trace["transitions"]
    positions = {row["seq"]: i for i, row in enumerate(rows)}
    paths = trace["path_analysis"]
    checks = {
        (c["from_result_seq"], c["to_result_seq"]): c
        for c in paths.get("anomaly_rechecks", [])
    }
    goals = []
    if paths.get("goal_progress"):
        locations = {
            obs["seq"]: row["seq"]
            for row in rows
            for obs in row["observation"]
            if obs["seq"] is not None
        }
        goals = list(goal_changes(paths, locations))
    lines = {}
    blocked = set()
    for item in findings:
        first, last = item["decision_seq"], item["recheck_seq"]
        prefix = f"决策 {first} → {last}"
        start, end = pair = tuple(item["evidence"])
        check = checks.get(pair)
        if item.get("gap"):
            blocked.add(pair)
            lines[pair] = (
                f"{prefix} 的返回 {start} 和 {end} 暂不能核实。{GAP_LABELS[item['gap']]}。"
                f"仅按记录比较，{_comparison(check)}。"
            )
            continue
        outcome = item["outcome"]
        text = RECHECK_LABELS[outcome]
        if check:
            if outcome == "test_failed_to_passed":
                missing = recheck_signals(check, gaps_only=True)
                if missing:
                    text += "，" + missing
            else:
                text = _comparison(check)
                if (
                    outcome == "unknown"
                    and "unknown" not in check["signal_changes"].values()
                ):
                    text += "，返回证据不足以判断整体变化"
        text = f"{prefix} 同参复查。{text}。"
        if item["kind"] == "interval_review":
            middle = rows[positions[first] + 1 : positions[last]]
            steps = " → ".join(f"{row['seq']}（{_action(row)}）" for row in middle[:4])
            if len(middle) > 4:
                steps += f" …（共 {len(middle)} 步）"
            text += f"复查时的上下文包含原异常。仅比较返回 {start} 和 {end}。中间经过 {steps}。"
            local = [note for a, b, note in goals if first <= a < b <= last]
            if local:
                text += "".join(local[:2]) + "目标标记还需独立验收。"
        lines[pair] = text
    for item in inspections:
        start, *_, end = item["evidence"]
        pair = start, end
        if pair in blocked:
            continue
        check = checks[pair]
        if pair not in lines:
            lines[pair] = (
                f"决策 {check['from_decision_seq']} → {check['to_decision_seq']} 相同请求"
                f"（返回 {start}、{end}），{recheck_signals(check)}。"
            )
        if item["kind"] == "change_gap":
            lines[pair] += CHANGE_LABELS[item["gap"]] + "。"
        else:
            lines[pair] += (
                f"请复核决策 {item['decision_seq']} 的修改请求"
                f"（块 {item['block']}，返回 {item['evidence'][1]}），贡献尚未确定。"
            )
    return lines


def _single_report(stream, adapter, plugin):
    """Read once. Normalized review does not depend on runtime-specific replay."""
    unavailable = "\n\n增强分析不可用，已显示基础报告。"
    try:
        engine = _load_engine()
    except Exception:
        return (
            session_report(adapter.analyze_decisions(stream), plugin=plugin)
            + unavailable
        )
    if engine is None:
        return session_report(adapter.analyze_decisions(stream), plugin=plugin)
    extra = ""
    findings = []
    normalized = engine.API_VERSION in (3, 4, 5)
    if adapter.replay is not None and (normalized or adapter is DSH):
        source = list(stream)
        try:
            if normalized:
                trace = adapter.analyze_context(source, verify_source=True)
                if engine.API_VERSION >= 4:
                    findings = interval_findings(trace, engine.review_intervals(trace))
                else:
                    findings = delayed_rechecks(trace, engine.analyze(trace))
            else:
                # Legacy DSH-only extensions require the original replay events.
                with StringIO() as replay:
                    trace = analyze_context(
                        source, verify_source=True, replay_input=replay
                    )
                    replay.seek(0)
                    events = {
                        e["seq"]: e["data"]
                        for e in (json.loads(line) for line in replay if line.strip())
                        if "data" in e
                    }
                findings = delayed_rechecks(trace, engine.analyze(trace, events))
            findings = findings["findings"]
        except Exception:
            # Replay and engine diagnostics may contain raw user data.
            trace = adapter.analyze_decisions(source)
            extra = unavailable
    else:
        trace = adapter.analyze_decisions(stream)
        if engine.API_VERSION >= 4 and any(
            c["intervening_outputs"] > 0
            for c in trace["path_analysis"].get("anomaly_rechecks", [])
        ):
            extra = "\n\n缺少上下文回放，仅比较已记录的返回，无法核实中间决策看到了哪些结果。"
    inspections = []
    try:
        if engine.API_VERSION >= 2 and trace["path_analysis"].get("anomaly_rechecks"):
            gaps = engine.API_VERSION == 5
            records = (
                engine.review_changes(trace) if gaps else engine.inspect_requests(trace)
            )
            inspections = inspection_findings(trace, records, allow_gaps=gaps)[
                "findings"
            ]
        reviews = _review_lines(trace, findings, inspections)
    except Exception:
        return session_report(trace, plugin=plugin) + unavailable
    if inspections and extra == unavailable:
        extra = "\n\n上下文复查不可用，仅依据已记录的返回。"
    return _session_report(trace, plugin, reviews) + extra


def single_report(
    stream, *, adapter=DSH, plugin=False, path=False, decision=None, page=None
):
    if path or decision is not None or page is not None:
        if path == (decision is not None):
            raise ValueError("请选择决策路径或单条决策。")
        return decision_view(
            adapter.analyze_decisions(stream), decision, page, plugin=plugin
        )
    report = _single_report(stream, adapter, plugin)
    if not plugin:
        return report
    guidance = (
        "用 `/sievol check` 检查工具调用样本，或用 `/sievol help` 查看帮助。复盘不会授权或导出样本。"
        if adapter is DSH
        else "当前仅支持只读复盘。无法确认模型看到了哪些返回，不支持样本准入、授权或导出。"
    )
    return report + "\n\n## 使用范围\n\n" + guidance


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("source", type=Path, help="session JSONL or directory")
    parser.add_argument(
        "--snapshot", type=Path, help="paired Terminal-Bench verifier directory"
    )
    parser.add_argument("--runtime", choices=("dsh", "codex"), default="dsh")
    view_options(parser)
    args = parser.parse_args()
    adapter = runtime_adapter(args.runtime)
    try:
        if args.source.is_dir():
            if args.path or args.decision is not None or args.page is not None:
                parser.error("决策查看只支持单条会话。")
            print(batch_report(args.source, args.snapshot, adapter=adapter))
        elif args.snapshot:
            parser.error("--snapshot requires a session directory")
        else:
            with open_trace(args.source) as stream:
                print(
                    single_report(
                        stream,
                        adapter=adapter,
                        path=args.path,
                        decision=args.decision,
                        page=args.page,
                    )
                )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

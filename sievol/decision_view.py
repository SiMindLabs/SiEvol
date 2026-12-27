"""Read-only, paged navigation of normalized decisions without raw payloads."""

from .trajectory import observation_signals, paired_requests

PAGE_SIZE = 20

SIGNALS = {
    "nonzero_exit": "非零退出",
    "test_failed": "测试失败",
    "tool_error": "工具报错",
    "timeout": "超时线索",
}
ACTIONS = {
    "inspect": "检查",
    "diagnose": "诊断",
    "search": "搜索",
    "explore": "探索",
    "modify": "修改",
    "verify": "验证",
    "execute": "一般执行",
    "install": "安装",
    "build": "构建",
    "update_goal": "更新目标",
    "unknown": "用途待确认",
}


def _kinds(request):
    kinds = request["semantics"]["action_types"]
    return "、".join(ACTIONS.get(k, "用途待确认") for k in kinds) or "用途待确认"


def action_label(row):
    requests = row["action"]["requests"]
    if not requests:
        return "未请求工具"
    if len(requests) > 1:
        return f"{len(requests)} 个工具请求"
    return _kinds(requests[0])


class ViewError(ValueError):
    """A navigation error safe to show without session data."""


def view_options(parser):
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--path", action="store_true", help="Show the decision path")
    modes.add_argument(
        "--decision", type=int, metavar="N", help="Inspect a decision by event number"
    )
    parser.add_argument(
        "--page", type=int, help="Page of decisions or requests, starting at 1"
    )


def _command(trace, plugin, decision=None, page=None):
    if plugin and trace["source"] == "codex":
        item = "查看决策路径" if decision is None else f"查看决策 {decision}"
        return item + (f" 第 {page} 页" if page else "")
    prefix = "/sievol " if plugin else "--"
    mode = "path" if decision is None else f"decision {decision}"
    suffix = (f" {page}" if plugin else f" --page {page}") if page else ""
    return f"`{prefix}{mode}{suffix}`"


def navigation(trace, plugin, seq):
    return (
        f"完整路径 {_command(trace, plugin)} · 单步详情 {_command(trace, plugin, seq)}"
    )


def _status(obs):
    signals = observation_signals(obs)
    shell = obs.get("shell", {})
    if signals:
        status = "、".join(SIGNALS[s] for s in signals)
    elif obs["seq"] is None:
        return "缺少返回"
    elif obs.get("display_incomplete") or shell.get("clipped_hint"):
        status = "返回内容不完整"
    elif shell.get("test_summary") == "passed":
        status = "测试摘要显示通过"
    elif shell.get("exit_code") == 0:
        status = "退出码为 0"
    elif shell:
        status = "未见异常，缺少退出码"
    else:
        status = "已返回，效果待核实"
    if obs["status"] == "result_only":
        status += "，缺少启动记录"
    return status


def _summary(row):
    parts = list(dict.fromkeys(_status(o) for o in row["observation"]))
    if row["quality"]["interrupted"]:
        parts.insert(0, "决策中断")
    return f"{row['seq']} · {action_label(row)}" + (
        " · " + "；".join(parts) if parts else ""
    )


def recheck_signals(check, *, gaps_only=False):
    """Keep missing measurements separate from observed changes."""
    gaps = {
        "nonzero_exit": "复查缺少退出码",
        "test_failed": "复查缺少可比的测试结果",
        "tool_error": "无法核实工具是否仍报错",
        "timeout": "无法核实是否仍超时",
    }
    notes = []
    for key, change in check["signal_changes"].items():
        if change == "unknown":
            notes.append(gaps[key])
        elif not gaps_only:
            notes.append(
                SIGNALS[key] + ("再次出现" if change == "repeated" else "未再出现")
            )
    if not gaps_only:
        notes.extend("新增" + SIGNALS[key] for key in check["new_signals"])
    return "，".join(notes)


def _links(trace, seq, locations, rows):
    paths = trace["path_analysis"]
    pending = {
        link["terminal_result_seq"]: link["pending_result_seq"]
        for link in paths.get("delayed_results", [])
    }

    def request_block(decision, result):
        original = pending.get(result, result)
        return next(
            request["block"]
            for request, obs in paired_requests(rows[decision])
            if obs["seq"] == original
        )

    for check in paths.get("anomaly_rechecks", []):
        start, end = check["from_decision_seq"], check["to_decision_seq"]
        first, last = check["from_result_seq"], check["to_result_seq"]
        if not start <= seq <= end and seq not in (locations[first], locations[last]):
            continue
        scope = f"返回 {first}、{last}"
        if any(len(rows[d]["observation"]) > 1 for d in (start, end)):
            left = request_block(start, first)
            right = request_block(end, last)
            scope += f"，对应请求块 {left} → {right}"
        yield f"决策 {start} → {end} 同参复查（{scope}）。{recheck_signals(check)}。"
    for chain in paths.get("shell_chains", []):
        start = locations[chain["anchor_result_seq"]]
        decisions = [start] + [
            locations[step["result_seq"]] for step in chain["followups"]
        ]
        if len(decisions) > 1 and seq in decisions:
            text = " → ".join(f"{d} {action_label(rows[d])}" for d in decisions[:12])
            if len(decisions) > 12:
                text += f" … {decisions[-1]} {action_label(rows[decisions[-1]])}"
            note = {
                "recheck_passed": "复测摘要显示通过，仍需核实任务验收。",
                "recheck_failed": "复测仍然失败，请核对中间修改是否覆盖了失败条件。",
                "retry_with_signal": "重试后仍有异常，核对前提条件是否变化。",
            }.get(chain["outcome"], "核对后续操作是否针对原异常。")
            if chain.get("test_match") == "display_only":
                note += "复测命令仅展示形式匹配。"
            yield f"异常后的操作 · {text}。{note}"
    for link in paths.get("delayed_results", []):
        a, b = (
            locations[link["pending_result_seq"]],
            locations[link["terminal_result_seq"]],
        )
        if seq in (a, b):
            final = next(
                o
                for o in rows[b]["observation"]
                if o["seq"] == link["terminal_result_seq"]
            )
            yield f"决策 {a} 发起，决策 {b} 查询到最终返回。返回 {final['seq']} · {_status(final)}。"
    for link in paths.get("candidate_links", []):
        a, b = locations[link["from_result_seq"]], locations[link["to_result_seq"]]
        if seq not in (a, b):
            continue
        if link.get("check") in ("text_match", "text_mismatch"):
            match = "一致" if link["check"] == "text_match" else "不一致"
            yield f"决策 {a} 写入，决策 {b} 回读。文本{match}。"
        elif link.get("no_progress_candidate") == "same_error":
            yield f"决策 {a}、{b} 出现相同错误，核对重试前是否改变了条件。"
    for change in paths.get("state_changes", []):
        a, b = locations[change["from_result_seq"]], locations[change["to_result_seq"]]
        if min(a, b) <= seq <= max(a, b):
            label = "发生变化" if change["state"] == "changed" else "未变"
            yield f"决策 {a} 与 {b} 的观测之间，资源版本{label}。"
    for a, b, text in goal_changes(paths, locations):
        if seq in (a, b):
            yield text


def goal_changes(paths, locations):
    """Map both sources to decision coordinates without mixing their claims."""
    for goal in paths.get("goal_progress", []):
        a, b = goal["from_seq"], goal["to_seq"]
        label = "Agent 自报"
        if goal["source"] == "runtime":
            a, b = locations[a], locations[b]
            label = "运行时记录"
        yield (
            a,
            b,
            f"决策 {a} → {b}，{label}的目标标记新增完成 {goal['newly_completed']} 项，重新打开 {goal['reopened']} 项。",
        )


def decision_view(trace, decision, page, *, plugin=False):
    rows = trace["transitions"]
    if not rows:
        return "当前会话还没有可复盘的模型决策。"
    positions = {r["seq"]: i for i, r in enumerate(rows)}
    if decision is not None and decision not in positions:
        raise ViewError(
            f"未找到决策 {decision}。请从 {_command(trace, plugin)} 选择决策序号。"
        )
    index = positions.get(decision)
    items = rows if index is None else paired_requests(rows[index])
    pages = max(1, (len(items) + PAGE_SIZE - 1) // PAGE_SIZE)
    page = 1 if page is None else page
    if not 1 <= page <= pages:
        raise ViewError(f"页码超出范围，请选择 1 至 {pages}。")
    offset = (page - 1) * PAGE_SIZE
    subset = items[offset : offset + PAGE_SIZE]
    label = f"第 {page}/{pages} 页"
    if index is None:
        lines = [f"# 决策路径 · 共 {len(rows)} 步 · {label}", ""]
        lines.extend("- " + _summary(row) for row in subset)
        lines.extend(
            [
                "",
                f"查看详情 {_command(trace, plugin, subset[0]['seq'])}。序号来自会话记录，按记录顺序排列。",
            ]
        )
    else:
        row = rows[index]
        lines = [
            f"# 决策 {decision} · {action_label(row)}",
            "",
            f"## 请求与返回 · {label}",
            "",
        ]
        if not items:
            lines.append("本步没有请求工具。")
        for req, obs in subset:
            kinds = _kinds(req)
            result = f"返回 {obs['seq']} · " if obs["seq"] is not None else ""
            lines.append(f"- 块 {req['block']} · {kinds} · {result}{_status(obs)}")
        lines.extend(["", "## 前后决策（按记录顺序）", ""])
        for i in range(max(0, index - 2), min(len(rows), index + 3)):
            lines.append(("- **当前** " if i == index else "- ") + _summary(rows[i]))
        locations = {
            o["seq"]: r["seq"]
            for r in rows
            for o in r["observation"]
            if o["seq"] is not None
        }
        links = list(
            dict.fromkeys(
                _links(trace, decision, locations, {r["seq"]: r for r in rows})
            )
        )
        lines.extend(["", "## 复查与状态变化", ""])
        lines.extend("- " + text for text in links[:10])
        if len(links) > 10:
            lines.append(f"另有 {len(links) - 10} 条关联未展开。")
        if not links and not any(observation_signals(o) for _, o in subset):
            lines.append("没有可关联的复查或状态对照，无法判断本步是否推动了目标。")
        checked = {
            c["from_result_seq"]
            for c in trace["path_analysis"].get("anomaly_rechecks", [])
        }
        for _, obs in subset:
            if observation_signals(obs) and obs["seq"] not in checked:
                lines.append(
                    f"- 返回 {obs['seq']} 出现异常，未找到同参复查。请核对后续验证是否覆盖原问题。"
                )
        if row["quality"]["interrupted"]:
            lines.append("本步中断，无法确认执行是否完整。")
        lines.extend(
            [
                "",
                "返回和状态变化只供复核，无法单独确认修复贡献或任务完成。",
                f"返回路径 {_command(trace, plugin, page=index // PAGE_SIZE + 1)}",
            ]
        )
    controls = []
    for target, name in ((page - 1, "上一页"), (page + 1, "下一页")):
        if 1 <= target <= pages:
            controls.append(name + " " + _command(trace, plugin, decision, target))
    if controls:
        lines.extend(["", " · ".join(controls)])
    if trace["source"] == "codex":
        lines.extend(["", "只读复盘。无法确认模型看到了哪些返回。"])
    return "\n".join(lines)

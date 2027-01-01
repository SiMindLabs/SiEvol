"""Explicit, workspace-local draft commands for capable DSH builds only."""

import json
import os
import sqlite3
from pathlib import Path
import unicodedata

import reviews
from reviews import CommandRejected
from sievol.decision_view import decision_view
from sievol.dsh import analyze_decisions
from sievol.evidence import document_id
from sievol.report import _load_engine

HELP = """经验草稿仅保存在本机，不授权训练。
/sievol memory save <决策序号> <单行经验>  预览后确认保存
/sievol memory list [页码]  查看本工作区的草稿
/sievol memory show <编号>  显示正文，DSH 会把结果留在会话历史中
/sievol memory source <编号>  在原会话核对来源
/sievol memory delete <编号>  预览后确认删除"""


FEEDBACK_HELP = """
/sievol memory status <编号>  查看人工反馈、可信度与激活度
/sievol memory feedback <编号> <决策序号> support|challenge|unknown [used]  支持、反例或未知，实际采用才加 used
/sievol memory undo <编号>  撤回本会话的反馈
/sievol memory sleeping [页码]  查看休眠经验"""
LABELS = {"support": "支持", "challenge": "反例", "unknown": "未知", "undo": "撤回"}


def status(item):
    counts = item["feedback"]
    score = item["manual_score"]
    value = "未评分" if score is None else f"{score:.2f}"
    state = "休眠" if item["sleeping"] else "活跃"
    out = [
        f"人工反馈可信度 {value} · 激活度 {item['activation']:.1%} · {state}",
        f"支持 {counts['support']} · 反例 {counts['challenge']} · 未知 {counts['unknown']} · 明确采用 {item['used']}",
    ]
    if item["own"]:
        own = item["own"]
        out.append(
            f"本会话决策 {own['seq']} · {LABELS[own['verdict']]} · "
            + ("明确采用" if own["applied"] else "未标记采用")
        )
    return "\n".join(out)


def feedback(engine, path, task, item, data, stream):
    verdict = data["verdict"]
    seq = data.get("seq")
    used = data.get("used", False)
    trace = None
    if task == item["task"]:
        raise CommandRejected("请在其他会话提供反馈，来源会话不计分。")
    if verdict == "undo":
        if not item["own"]:
            raise CommandRejected("本会话没有可撤回的反馈。")
        text = "将撤回本会话对这条经验的反馈。"
    else:
        if item["own"]:
            raise CommandRejected(
                "本会话已反馈，请先用 /sievol memory undo " + data["id"] + " 撤回。"
            )
        trace = analyze_decisions(stream)
        if not trace["transitions"] or trace["transitions"][-1]["seq"] != seq:
            raise CommandRejected("未找到对应决策，请用 /sievol path 核对序号。")
        text = f"决策 {seq} · 人工反馈为{LABELS[verdict]} · " + (
            "明确采用" if used else "未标记采用"
        )
    if data["action"] == "preview-feedback":
        return f"经验 {data['id']} · {text}\n每个会话只计一次。首次记录反馈会升级本地库，旧版经验插件将无法读取。"
    try:
        engine.record_feedback(
            path, item["task"], item["key"], task, verdict, trace, seq, used
        )
    except (ValueError, sqlite3.IntegrityError):
        raise CommandRejected(
            "反馈与已有记录重复或冲突，请核对来源和本会话反馈。"
        ) from None
    updated = next(
        row for row in engine.draft_index(path, task) if row["key"] == item["key"]
    )
    return (
        ("已撤回反馈。" if verdict == "undo" else "已记录人工反馈。")
        + "\n"
        + status(updated)
    )


def location(cwd):
    if not cwd or not Path(cwd).is_absolute():
        raise CommandRejected("无法确认工作区。")
    workspace = Path(cwd).resolve(strict=True)
    if not workspace.is_dir():
        raise CommandRejected("工作区不可用。")
    identity = document_id(os.path.normcase(str(workspace)))[7:]
    folder = Path(os.environ.get("DSH_HOME") or Path.home()) / ".sievol"
    path = folder / ("memory-" + identity + ".sqlite3")
    if folder.is_symlink() or any(
        Path(str(path) + suffix).is_symlink()
        for suffix in ("", "-wal", "-shm", "-journal")
    ):
        raise CommandRejected("经验库路径不可用。")
    return path


LEARNING_HELP = """
/sievol memory candidates  查看本会话采用后反馈支持的待复核决策
/sievol memory export-used <编号>  导出本会话已获授权的采用决策
/sievol memory export <编号>  从原会话导出已获授权的工具调用 SFT 样本
/sievol memory progress <编号>  查看导出来源和各模型的人工评测
/sievol memory test <编号> <模型版本> <决策序号> blind|aided pass|fail|unknown  无提示或有提示
/sievol memory untest <编号>  撤回本会话评测
/sievol memory recall <关键词>  按需查找最多三条经验，含休眠经验"""


def candidates(entries, lines, pending):
    refs = [(item, (item["own"] or {}).get("candidate")) for item in entries]
    if not lines or not any(ref for _, ref in refs):
        return "本会话暂无可复核的采用决策。"
    _, rows = reviews.preview(lines)
    keys = reviews.bindings(lines, rows)
    eligible = {
        r["record"]["decision_seq"]: r["signals"]
        for r in rows
        if not set(r["record"]["reasons"]) - pending.keys()
    }
    found = {}
    prefixes = {}
    for item, ref in refs:
        if not ref:
            continue
        seq = ref["decision_seq"]
        if seq not in keys or seq not in eligible:
            continue
        if seq not in prefixes:
            prefixes[seq] = analyze_decisions(lines[: seq + 1])["trace_id"]
        if prefixes[seq] == ref["trace_id"]:
            found.setdefault(seq, []).append(item["key"][6:18])
    if not found:
        return "本会话暂无可复核的采用决策。"
    out = [
        f"人工标记采用且支持 · 共 {len(found)} 步，最多显示 10 步 · 仍需逐条授权和准入检查"
    ]
    for seq in sorted(found)[:10]:
        warning = " · 返回有异常，请核对动作是否有帮助" if eligible[seq] else ""
        out.append(
            f"决策 {seq} · 经验 {', '.join(found[seq])}{warning} · /sievol review {seq}"
        )
    return "\n".join(out)


def progress(engine, path, item):
    results = engine.probe_summary(path, item["task"], item["key"])
    out = ["人工评测 · 仅凭这些记录无法确认模型已内化经验。"]
    counts = reviews.linked_exports(item["key"])
    sources = f"原始经历 {counts['origin']} 条，后续采用 {counts['application']} 条"
    if counts["unknown"]:
        sources += f"，来源未知 {counts['unknown']} 条"
    out.append(f"关联导出记录 {sum(counts.values())} 条（{sources}）· 训练情况未知。")
    for model, groups in results.items():
        out.append(model)
        for mode, label in (("blind", "无提示"), ("aided", "有提示")):
            row = groups.get(mode, {})
            passed = row.get("pass", 0)
            total = passed + row.get("fail", 0)
            rate = f"{passed}/{total}" if total else "暂无"
            out.append(f"{label}通过 {rate} · 未知 {row.get('unknown', 0)}")
    if not results:
        out.append("暂无评测。")
    return "\n".join(out)


def probe(engine, path, task, item, data, stream):
    if item["task"] == task:
        raise CommandRejected("请在来源会话以外评测。")
    outcome = data["outcome"]
    model, mode, seq = data.get("model"), data.get("mode"), data.get("seq")
    trace = None
    text = "将撤回本会话的人工评测。"
    if outcome != "undo":
        trace = analyze_decisions(stream)
        if not trace["transitions"] or trace["transitions"][-1]["seq"] != seq:
            raise CommandRejected("未找到对应决策。")
        if mode == "blind" and item["own"] and item["own"]["applied"]:
            raise CommandRejected("已标记采用经验，请选择 aided。")
        label = (
            "无提示（请确认决策前模型未看到经验或相关提示）"
            if mode == "blind"
            else "有提示"
        )
        text = f"{model} · 决策 {seq} · {label} · {outcome}。首次写入会升级经验库，旧版插件无法读取。"
    if data["action"] == "preview-test":
        return f"经验 {data['id']} · {text}"
    try:
        changed = engine.record_probe(
            path, item["task"], item["key"], task, model, mode, outcome, trace, seq
        )
    except (ValueError, sqlite3.IntegrityError):
        raise CommandRejected(
            "评测来源重复或与已有记录冲突，请核对反馈和评测。"
        ) from None
    if not changed:
        raise CommandRejected("没有可撤回的评测。")
    return (
        ("已撤回评测。" if outcome == "undo" else "已记录评测。")
        + "\n"
        + progress(engine, path, item)
    )


def run(stream, pending):
    data = json.loads(next(stream))
    engine = _load_engine()
    if "drafts" not in getattr(engine, "CAPABILITIES", ()) or not all(
        callable(getattr(engine, name, None))
        for name in ("save_draft", "read_draft", "draft_index", "delete_draft")
    ):
        raise CommandRejected("当前扩展不支持经验草稿，请检查 Python 版本。")
    path = location(data["cwd"])
    task = document_id(["dsh", os.environ["SIEVOL_SESSION_ID"]])
    action = data["action"]
    if action in ("preview", "save"):
        idea = data["idea"].strip()
        if (
            not idea
            or len(idea) > 1000
            or any(unicodedata.category(c) in {"Cc", "Cf", "Zl", "Zp"} for c in idea)
        ):
            raise CommandRejected("请提供单行经验，限 1000 字，不能包含控制字符。")
        seq = data["seq"]
        trace = analyze_decisions(stream)
        if not trace["transitions"] or trace["transitions"][-1]["seq"] != seq:
            raise CommandRejected("未找到对应决策，请用 /sievol path 核对序号。")
        if action == "preview":
            return f"将保存决策 {seq} 的来源和你输入的 {len(idea)} 字经验。不会保存完整会话或授权训练。请勿写入敏感信息。"
        # The plugin runner serves one command in a dedicated process.
        if os.name == "posix":
            os.umask(0o077)
        path.parent.mkdir(mode=0o700, exist_ok=True)
        key = engine.save_draft(path, task, trace, seq, idea)
        return f"已保存经验草稿 {key[6:18]}，来源为决策 {seq}。用 /sievol memory 查看列表。"

    enabled = callable(getattr(engine, "record_feedback", None))
    if not enabled and (
        action in ("feedback", "preview-feedback", "status") or data.get("sleeping")
    ):
        raise CommandRejected("当前版本不支持人工反馈。")
    learning = all(
        callable(getattr(engine, name, None))
        for name in ("probe_summary", "record_probe", "recall_drafts")
    )
    if not learning and action in (
        "test",
        "preview-test",
        "progress",
        "recall",
        "export",
        "export-used",
        "candidates",
    ):
        raise CommandRejected("当前扩展不支持该经验操作。")
    if action == "recall":
        hits = engine.recall_drafts(path, task, data["query"]) if path.exists() else []
        if not hits:
            return "未找到匹配经验。"
        return "\n".join(
            ["按关键词匹配，用 /sievol memory show <编号> 查看正文。"]
            + [
                f"{e['key'][6:18]} · 决策 {e['seq']} · "
                + ("休眠" if e["sleeping"] else "活跃")
                for e in hits
            ]
        )
    entries = []
    if path.exists():
        entries = (
            engine.draft_index(path, task) if enabled else engine.draft_index(path)
        )
    if action == "candidates":
        return candidates(entries, list(stream), pending)
    if action == "list":
        total = len(entries)
        if enabled:
            entries = [
                entry for entry in entries if entry["sleeping"] == data["sleeping"]
            ]
            entries.sort(key=lambda e: e["activation"], reverse=True)
        page = data["page"]
        pages = max(1, (len(entries) + 9) // 10)
        if not 1 <= page <= pages:
            raise CommandRejected("页码超出范围。")
        out = [f"工作区经验草稿 {len(entries)} 条 · 第 {page}/{pages} 页"]
        if enabled and data["sleeping"]:
            out[0] = "休眠" + out[0]
        elif total > len(entries):
            out.append(f"另有 {total - len(entries)} 条休眠经验。")
        for item in entries[(page - 1) * 10 : page * 10]:
            scope = "当前会话" if item["task"] == task else "其他会话"
            out.append(
                f"{item['key'][6:18]} · {scope} · 决策 {item['seq']} · {item['length']} 字"
            )
        return "\n".join(
            out
            + [
                HELP
                + (FEEDBACK_HELP if enabled else "")
                + (LEARNING_HELP if learning else "")
            ]
        )
    matches = [item for item in entries if item["key"][6:18] == data["id"]]
    if len(matches) != 1:
        raise CommandRejected("当前工作区没有唯一匹配的草稿。")
    item = matches[0]
    key = item["key"]
    if action == "progress":
        return progress(engine, path, item)
    if action in ("test", "preview-test"):
        return probe(engine, path, task, item, data, stream)
    if action == "status":
        return status(item)
    if action in ("feedback", "preview-feedback"):
        return feedback(engine, path, task, item, data, stream)
    if action == "preview-delete":
        return f"将从本地经验库删除 {data['id']} 及关联人工反馈和评测，已导出样本及溯源记录会保留。已显示的正文仍可能留在 DSH 历史中。"
    if action == "delete":
        engine.delete_draft(path, item["task"], key)
        return "已删除本地经验草稿。"
    body = engine.read_draft(path, item["task"], key)
    if not body:
        raise CommandRejected("草稿不可用。")
    if action == "show":
        return f"经验草稿 · 决策 {item['seq']} · 未验证\n    " + body["idea"]
    if action == "export-used":
        ref = (item["own"] or {}).get("candidate")
        if not ref:
            raise CommandRejected("缺少本会话明确采用且支持的反馈，或与失败评测冲突。")
    elif action not in ("source", "export") or item["task"] != task:
        raise CommandRejected("请在保存这条经验的原会话中核对来源。")
    else:
        ref = body["source_refs"][0]
    seq = ref["decision_seq"]
    lines = list(stream)
    prefix = analyze_decisions(lines[: seq + 1])
    if prefix["trace_id"] != ref["trace_id"]:
        raise CommandRejected("原始记录已改变或不完整，无法核对来源。")
    if action in ("export", "export-used"):
        result = reviews.run(
            [json.dumps(data["captures"]), *lines],
            ["export", str(seq)],
            None,
            pending,
            None,
            experience=(
                key,
                ref["trace_id"],
                "application" if action == "export-used" else "origin",
            ),
        )
        return result + f"\n来源经验 {data['id']}，未将草稿正文加入样本。"
    return decision_view(analyze_decisions(lines), seq, 1, plugin=True)

"""Local, single-decision consent. Never trust review text in a session log."""

from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import time
import tempfile

from sievol.evidence import read_evidence
from sievol.next_tool_call import build, preview
from sievol.sft_review import ASPECTS, merge_review


class CommandRejected(Exception):
    """Only deliberately public, body-free messages may reach DSH."""


def bindings(lines, candidates):
    # Append-only sessions grow with every command. Bind the complete prefix
    # through the tool result, including all prior context and the model request.
    ends = {}
    for item in candidates:
        record = item["record"]
        if len(record["blocks"]) == 1:
            end = record["blocks"][0]["result_seq"]
            if end is not None:
                ends.setdefault(end, []).append(record["decision_seq"])
    digest = hashlib.sha256()
    keys = {}
    for line in lines:
        digest.update(line.encode())
        for seq in ends.get(json.loads(line)["seq"], []):
            keys[seq] = digest.hexdigest()
    return keys


def database_path():
    home = os.environ.get("DSH_HOME")
    folder = (Path(home) if home else Path.home()) / ".sievol"
    path = folder / "reviews.sqlite3"
    if folder.is_symlink() or path.is_symlink():
        raise CommandRejected("本地复核目录或数据库是符号链接，请核对 DSH_HOME。")
    return path


def database(path):
    path.parent.mkdir(mode=0o700, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("""CREATE TABLE IF NOT EXISTS reviews (
        session TEXT, seq INTEGER, binding TEXT, verdict TEXT,
        token TEXT, expires INTEGER, PRIMARY KEY(session, seq))""")
    db.execute(
        "CREATE TABLE IF NOT EXISTS tool_policy (session TEXT PRIMARY KEY, names TEXT NOT NULL)"
    )
    db.execute("""CREATE TABLE IF NOT EXISTS requests (
        session TEXT, seq INTEGER, binding TEXT, snapshot TEXT, tools TEXT,
        PRIMARY KEY(session, seq))""")
    return db


def linked_exports(draft):
    """Count recorded exports only. Files may have been moved or removed."""
    counts = {"origin": 0, "application": 0, "unknown": 0}
    path = database_path()
    if not path.exists():
        return counts
    with closing(
        sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True)
    ) as db:
        columns = {row[1] for row in db.execute("PRAGMA table_info(sample_sources)")}
        if not columns:
            return counts
        # Older builds only supported exports from the original decision.
        field = "relation" if "relation" in columns else "'origin'"
        for relation, count in db.execute(
            f"SELECT {field}, count(*) FROM sample_sources WHERE draft=? GROUP BY 1",
            (draft,),
        ):
            counts[relation if relation in counts else "unknown"] += count
    return counts


def review(db, session, keys, candidates, args, describe, pending, lines):
    seq = int(args[0])
    item = next((i for i in candidates if i["record"]["decision_seq"] == seq), None)
    if not item:
        raise CommandRejected("该序号没有可复核的工具调用候选，请查看 /sievol check。")
    record = item["record"]
    if len(record["blocks"]) != 1:
        raise CommandRejected("该决策包含多个请求，暂不支持整组授权。")
    if seq not in keys or set(record["reasons"]) - pending.keys():
        raise CommandRejected("该决策的证据不完整或不一致，暂不支持授权。")
    key = keys[seq]
    db.execute("BEGIN IMMEDIATE")
    now = int(time.time())
    if len(args) == 1:
        code = secrets.token_hex(6)
        db.execute(
            """INSERT INTO reviews VALUES (?,?,?,NULL,?,?)
            ON CONFLICT(session, seq) DO UPDATE SET
            verdict=CASE WHEN binding=excluded.binding THEN verdict END,
            binding=excluded.binding, token=excluded.token, expires=excluded.expires""",
            (session, seq, key, code, now + 600),
        )
        verdict = db.execute(
            "SELECT verdict FROM reviews WHERE session=? AND seq=?", (session, seq)
        ).fetchone()[0]
        state = {"approve": "已允许", "deny": "已拒绝", None: "未授权"}[verdict]
        hint = []
        if not allowed_tools(db, session):
            message = json.loads(lines[seq])["data"]["message"]
            name = message["content"][record["blocks"][0]["block"]]["name"]
            if re.fullmatch(r"[a-zA-Z0-9_.:-]{1,100}", name):
                hint.append(
                    f"若本会话只允许该工具作为训练目标，可用 /sievol policy allow {name}"
                )
        return "\n".join(
            [
                describe(item, status="原始候选")[1],
                f"使用许可：{state}。请在原会话核对决策 {seq}、执行 {record['blocks'][0]['start_seq']} 和结果 {record['blocks'][0]['result_seq']}。",
                "仅在确认工具选择和参数正确、输入、工具定义与目标均无敏感内容且有权允许本地 SFT 使用时批准。不确定请勿批准。",
                *hint,
                f"允许 /sievol review {seq} approve {code}",
                f"拒绝 /sievol review {seq} deny {code}",
                f"撤销选择 /sievol review {seq} revoke {code}",
                "确认码单次有效，10 分钟后过期。批准后仍须独立请求核对和任务策略检查。",
            ]
        )
    action, code = args[1:]
    changed = db.execute(
        """UPDATE reviews SET verdict=?, token=NULL, expires=NULL
        WHERE session=? AND seq=? AND binding=? AND token=? AND expires>?""",
        (None if action == "revoke" else action, session, seq, key, code, now),
    )
    if not changed.rowcount:
        raise CommandRejected(f"确认码无效或已过期，请重新执行 /sievol review {seq}。")
    message = {
        "approve": "人工复核已通过，已允许本地 SFT 使用。请用 /sievol check 核对剩余准入条件",
        "deny": "已拒绝使用，该候选已排除",
        "revoke": "已撤销选择，恢复未授权状态",
    }[action]
    return f"决策 {seq} · {message}。未导出样本或启动训练。"


def configure(path, session, args):
    with closing(database(path)) as db, db:
        if args == ["clear"]:
            db.execute("DELETE FROM tool_policy WHERE session=?", (session,))
        elif args:
            names = list(dict.fromkeys(args[1:]))
            db.execute(
                "INSERT OR REPLACE INTO tool_policy VALUES (?,?)",
                (session, json.dumps(names)),
            )
        names = allowed_tools(db, session)
    if not names:
        return "未设置会话策略。用 /sievol policy allow read search 指定允许作为训练目标的工具。"
    return (
        "本会话允许作为训练目标的工具："
        + "、".join(names)
        + "。仅限单次调用，仍须逐条人工授权。自定义策略优先。"
    )


def allowed_tools(db, session):
    result = db.execute(
        "SELECT names FROM tool_policy WHERE session=?", (session,)
    ).fetchone()
    return json.loads(result[0]) if result else []


def session_rules(report, names):
    context = dict(domain="agent", task="next_tool_call")
    rules = [
        dict(
            id="approved_tools",
            **context,
            stage="*",
            dimension="tools",
            mode="required",
            evaluator="allowed_tools",
            params=dict(names=names),
        ),
        dict(
            id="single_call",
            **context,
            stage="*",
            dimension="count",
            mode="required",
            evaluator="max_requests",
            params=dict(limit=1),
        ),
    ]
    return dict(
        policy=dict(schema="sievol.policy", rules=rules),
        scope=dict(
            schema="sievol.scope",
            trace_id=report["trace_id"],
            **context,
            stages=[
                dict(decision_seq=r["decision_seq"], stage="decision")
                for r in report["records"]
            ],
        ),
    )


def run(lines, args, describe, pending, render, *, experience=None):
    mode, *args = args
    session = hashlib.sha256(os.environ["SIEVOL_SESSION_ID"].encode()).hexdigest()
    path = database_path()
    if mode == "policy":
        return configure(path, session, args)
    captures = {record["decision_seq"]: record for record in json.loads(lines.pop(0))}
    report, candidates = preview(lines)
    keys = bindings(lines, candidates)
    if mode == "review":
        with closing(database(path)) as db, db:
            result = review(
                db, session, keys, candidates, args, describe, pending, lines
            )
            seq = int(args[0])
            if len(args) == 1 and seq in captures and seq in keys:
                record = captures[seq]
                db.execute(
                    "INSERT OR REPLACE INTO requests VALUES (?,?,?,?,?)",
                    (
                        session,
                        seq,
                        keys[seq],
                        record["snapshot_ref"],
                        record["tools_ref"],
                    ),
                )
            return result
    saved = {}
    names = []
    if path.exists():
        with closing(database(path)) as db, db:
            names = allowed_tools(db, session)
            for seq, key, snapshot, tools in db.execute(
                "SELECT seq, binding, snapshot, tools FROM requests WHERE session=?",
                (session,),
            ):
                if keys.get(seq) == key:
                    captures.setdefault(
                        seq,
                        dict(decision_seq=seq, snapshot_ref=snapshot, tools_ref=tools),
                    )
            saved = {
                seq: verdict
                for seq, key, verdict in db.execute(
                    "SELECT seq, binding, verdict FROM reviews WHERE session=? AND verdict IS NOT NULL",
                    (session,),
                )
                if keys.get(seq) == key
            }
    evidence = {}
    for item in candidates:
        record = item["record"]
        seq = record["decision_seq"]
        if seq not in saved or set(record["reasons"]) - pending.keys():
            continue
        approved = saved[seq] == "approve"
        merge_review(
            evidence,
            dict(
                trace_id=report["trace_id"],
                decision_seq=seq,
                access=dict(
                    permission="allowed" if approved else "denied",
                    sensitivity="cleared" if approved else "unknown",
                ),
                blocks=[
                    dict(
                        block=record["blocks"][0]["block"],
                        answers=dict.fromkeys(ASPECTS, "supported"),
                    )
                ]
                if approved
                else [],
            ),
        )
    digest = report["trace_id"].removeprefix("sha256:")
    folder = path.parent / "evidence" / digest
    try:
        evidence.update(load_evidence(folder))
        if captures and "requests" not in evidence:
            evidence["requests"] = dict(
                schema="sievol.request-checks",
                trace_id=report["trace_id"],
                source="dsh_runtime_capture",
                records=list(captures.values()),
            )
        local_policy = names if "policy" not in evidence else []
        if local_policy:
            evidence.update(session_rules(report, local_policy))
        if mode == "export":
            seq = int(args[0])
            if saved.get(seq) != "approve" or not any(
                r["decision_seq"] == seq and r["permission"] == "allowed"
                for r in evidence.get("review", {}).get("reviews", [])
            ):
                raise CommandRejected(
                    f"未导出。请先用 /sievol review {seq} 核对并授权该条单请求决策。"
                )
            return export_one(
                lines,
                evidence,
                path,
                session,
                keys[seq],
                seq,
                digest,
                local_policy,
                experience=experience,
            )
        if evidence:
            report, candidates = preview(lines, **evidence)
    except (ValueError, KeyError, TypeError, OSError, RecursionError):
        action = "未导出" if mode == "export" else "检查失败"
        raise CommandRejected(
            f"{action}。请核对 .sievol/evidence/{digest}/ 的请求证据、策略与会话是否匹配。"
        )
    return render(report, candidates, keys)


def load_evidence(folder):
    evidence = {}
    for name in ("requests", "policy", "scope"):
        path = folder / (name + ".json")
        if path.exists():
            evidence[name] = read_evidence(path)
    if (
        "requests" in evidence
        and evidence["requests"].get("source") != "provider_capture"
    ):
        raise ValueError("provider evidence required")
    if ("policy" in evidence) != ("scope" in evidence):
        raise ValueError("incomplete task policy")
    return evidence


def export_one(
    lines, evidence, path, session, key, seq, digest, local_policy, *, experience=None
):
    missing = []
    if not any(
        r["decision_seq"] == seq
        for r in evidence.get("requests", {}).get("records", [])
    ):
        missing.append(
            "独立请求记录 requests.json（旧会话无法补采，请在启用插件后重新执行任务）"
        )
    if "policy" not in evidence:
        missing.append(
            "任务策略（用 /sievol policy allow <工具名> 设置，或提供 policy.json 和 scope.json）"
        )
    if missing:
        raise CommandRejected(
            "未导出。请补充"
            + "、".join(missing)
            + f"。\n配置目录 .sievol/evidence/{digest}/（相对 DSH_HOME，未设置时相对用户主目录）"
        )
    # Limit both construction and serialization to this decision.
    evidence["review"]["reviews"] = [
        r for r in evidence["review"]["reviews"] if r["decision_seq"] == seq
    ]
    audit, samples = build(lines, **evidence)
    if seq not in samples:
        record = next(r for r in audit["records"] if r["decision_seq"] == seq)
        raise CommandRejected(
            "未导出。准入或样本构造未通过：" + "、".join(record["reasons"])
        )
    target = path.parent / "exports"
    target.mkdir(mode=0o700, exist_ok=True)
    if target.is_symlink():
        raise CommandRejected("导出目录是符号链接，未写入样本。")
    destination = target / f"{digest}-{seq}.jsonl"
    # Serialize publication with consent changes. Never replace an existing file.
    with closing(database(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if local_policy and allowed_tools(db, session) != local_policy:
            raise CommandRejected("会话策略已变化，未导出。")
        if not db.execute(
            "SELECT 1 FROM reviews WHERE session=? AND seq=? AND binding=? AND verdict='approve'",
            (session, seq, key),
        ).fetchone():
            raise CommandRejected("许可已变化，未导出。")
        temp = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=target, mode="w", encoding="utf-8", delete=False
            ) as out:
                temp = Path(out.name)
                json.dump(samples[seq], out, ensure_ascii=False, allow_nan=False)
                out.write("\n")
            if experience:
                db.execute("""CREATE TABLE IF NOT EXISTS sample_sources(
                    draft TEXT NOT NULL, prefix TEXT NOT NULL, snapshot TEXT NOT NULL,
                    seq INTEGER NOT NULL, sample_sha256 TEXT NOT NULL,
                    PRIMARY KEY(draft,snapshot,seq))""")
                if "relation" not in {
                    column[1]
                    for column in db.execute("PRAGMA table_info(sample_sources)")
                }:
                    db.execute(
                        "ALTER TABLE sample_sources ADD COLUMN relation TEXT NOT NULL DEFAULT 'origin'"
                    )
                db.execute(
                    "INSERT OR REPLACE INTO sample_sources(draft,prefix,snapshot,seq,sample_sha256,relation) VALUES(?,?,?,?,?,?)",
                    (
                        *experience[:2],
                        digest,
                        seq,
                        hashlib.sha256(temp.read_bytes()).hexdigest(),
                        experience[2],
                    ),
                )
            os.link(temp, destination)
        except FileExistsError:
            raise CommandRejected(
                f"文件已存在，未覆盖。位置 .sievol/exports/{destination.name}（相对 DSH_HOME，未设置时相对用户主目录）"
            )
        except OSError:
            raise CommandRejected("未导出。请检查本地导出目录权限和硬链接支持。")
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
    return f"已导出决策 {seq} 的 1 条 SFT 样本，包含历史消息、工具定义和目标调用。\n位置 .sievol/exports/{destination.name}（相对 DSH_HOME，未设置时相对用户主目录）"

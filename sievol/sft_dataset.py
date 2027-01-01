"""Prepare, export or reproduce a local next-tool-call SFT dataset."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import tempfile

from .evidence import document_id, read_evidence
from .next_tool_call import SPEC, build
from .sft_partition import partition

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ("feedback", "review", "policy", "scope", "requests")


def _valid_text(value):
    return isinstance(value, str) and bool(value) and value == value.strip()


def read_request(path):
    config = read_evidence(path)
    if (
        set(config) - {"frozen_split"} != {"schema", "seed", "eval_percent", "sessions"}
        or config["schema"] != "sievol.next-tool-call-request"
        or type(config["seed"]) is not int
        or type(config["eval_percent"]) is not int
        or not 0 < config["eval_percent"] < 100
        or not isinstance(config["sessions"], list)
        or not config["sessions"]
        or ("frozen_split" in config and not _valid_text(config["frozen_split"]))
    ):
        raise ValueError("invalid next-tool-call dataset configuration")
    frozen = (
        read_evidence(path.parent / config["frozen_split"])
        if "frozen_split" in config
        else None
    )
    return config, frozen


def read_sessions(path, config):
    for i, entry in enumerate(config["sessions"]):
        if (
            not isinstance(entry, dict)
            or set(entry) - set(EVIDENCE) != {"session", "task_group"}
            or not all(_valid_text(v) for v in entry.values())
        ):
            raise ValueError(f"invalid session at index {i}")
        evidence = {
            k: read_evidence(path.parent / entry[k]) for k in EVIDENCE if k in entry
        }
        yield i, path.parent / entry["session"], evidence


def _read_batch(path):
    config, frozen = read_request(path)
    sources, records, samples = {}, {}, {}
    for i, session, evidence in read_sessions(path, config):
        entry = config["sessions"][i]
        with session.open(encoding="utf-8") as stream:
            report, rows = build(stream, include_histories=True, **evidence)
        trace = report["trace_id"]
        if trace in sources:
            raise ValueError("duplicate trace_id in dataset request")
        sources[trace] = dict(
            task=document_id(entry["task_group"]),
            histories=report["history_keys"],
            evidence_ids=report["evidence_ids"],
            request_source=report["request_source"],
        )
        for record in report["records"]:
            key = trace, record["decision_seq"]
            records[key] = record
            if record["status"] == "built":
                samples[key] = rows[key[1]]
    return config, frozen, sources, records, samples


def _sha(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _versions():
    code = sorted((ROOT / "sievol").glob("*.py")) + sorted(
        (ROOT / "tools").glob("*.mjs")
    )
    packages = ROOT / "local/dsh/node_modules/@deepseek-ai"
    return dict(
        code_id=document_id({p.name: _sha(p.read_bytes()) for p in code}),
        python=platform.python_version(),
        node=subprocess.check_output(["node", "--version"], text=True).strip(),
        dsh={
            p.parent.name: read_evidence(p)["version"]
            for p in sorted(packages.glob("*/package.json"))
        },
    )


def _encode(value):
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


def _outputs(sources, records, samples, split, sides, rejected, *, audit_field=None):
    lineage, exclusions = [], []
    files = {}
    distributions = {}
    seen = set()
    for side, keys in sides.items():
        rows = []
        tools = Counter()
        actions = Counter()
        reviews = Counter()
        for line, key in enumerate(keys, 1):
            trace, seq = key
            row, sample = records[key], samples[key]
            encoded = _encode(sample)
            decoded = json.loads(encoded)
            if (
                document_id(decoded) != row["sample_ref"]
                or split["sources"][trace]["side"] != side
            ):
                raise ValueError("sample content or split mismatch")
            input_ref = document_id([decoded["prompt"], decoded["tools"]])
            if input_ref in seen:
                raise ValueError("duplicate model input after partition")
            seen.add(input_ref)
            calls = decoded["completion"][0]["tool_calls"]
            if len(calls) != len(row["blocks"]):
                raise ValueError("incomplete target group")
            # Reports expose distribution by digest, never tool names or arguments.
            tools.update(document_id(c["function"]["name"]) for c in calls)
            for block in row["blocks"]:
                actions.update(block["action_types"] or ["unknown"])
                for aspect, indices in block["support_indices"].items():
                    reviews[aspect] += len(indices)
            rows.append(encoded)
            lineage.append(
                dict(
                    file=side + ".jsonl",
                    line=line,
                    trace_id=trace,
                    decision_seq=seq,
                    task_group_ref=sources[trace]["task"],
                    input_ref=row["input_ref"],
                    blocks=row["blocks"],
                    request_check_index=row["request_check_index"],
                    gate=row["gate"],
                    supervision="completion.tool_calls",
                    sample_ref=row["sample_ref"],
                    sample_id=document_id([SPEC, trace, seq, row["sample_ref"]]),
                )
            )
        files[side + ".jsonl"] = b"".join(rows)
        distributions[side] = dict(
            tasks=len({sources[t]["task"] for t, _ in keys}),
            requests=sum(tools.values()),
            tool_counts=dict(tools),
            action_counts=dict(actions),
            supporting_human_reviews=dict(reviews),
        )
    for key, record in sorted(records.items()):
        if key in rejected:
            reasons = [rejected[key]]
            status = "excluded" if reasons == ["duplicate_candidate"] else "withheld"
        elif record["status"] != "built":
            status, reasons = record["status"], record["reasons"]
        else:
            continue
        exclusions.append(
            dict(trace_id=key[0], decision_seq=key[1], status=status, reasons=reasons)
        )
    if len(lineage) + len(exclusions) != len(records):
        raise ValueError("decision accounting mismatch")
    if audit_field:
        name, field = audit_field
        for entries in (lineage, exclusions):
            for item in entries:
                item[name] = records[item["trace_id"], item["decision_seq"]][field]
    files["audit/lineage.jsonl"] = b"".join(map(_encode, lineage))
    files["audit/exclusions.jsonl"] = b"".join(map(_encode, exclusions))
    files["audit/split.json"] = _encode(split)
    counts = dict(
        sessions=len(sources),
        tasks=len({s["task"] for s in sources.values()}),
        decisions=len(records),
        built=len(samples),
        train=len(sides["train"]),
        eval=len(sides["eval"]),
        withheld=sum(e["status"] == "withheld" for e in exclusions),
        excluded=sum(e["status"] == "excluded" for e in exclusions),
    )
    status = (
        "split"
        if all(sides.values())
        else "no_samples"
        if not lineage
        else "insufficient_groups"
    )
    checks = dict(
        status=status,
        counts=counts,
        reasons=dict(Counter(r for e in exclusions for r in e["reasons"])),
        distributions=distributions,
        model_adapter="unverified",
        training_eligible=False,
    )
    files["audit/checks.json"] = _encode(checks)
    return checks, files


def prepare(path):
    """Rebuild all evidence and return the audit plus sensitive in-memory file bytes."""
    config, frozen, sources, records, samples = _read_batch(path)
    seed, percent = config["seed"], config["eval_percent"]
    split, sides, rejected = partition(sources, samples, seed, percent, frozen)
    checks, files = _outputs(sources, records, samples, split, sides, rejected)
    return _finalize(
        "sievol.next-tool-call-dataset",
        config,
        frozen,
        sources,
        split,
        checks,
        files,
        _versions(),
    )


def _finalize(schema, config, frozen, sources, split, checks, files, versions):
    manifest = dict(
        schema=schema,
        spec=SPEC,
        seed=config["seed"],
        eval_percent=config["eval_percent"],
        split_id=split["split_id"],
        frozen_split_id=frozen["split_id"] if frozen else None,
        sources={
            t: {k: v for k, v in src.items() if k != "histories"}
            for t, src in sources.items()
        },
        versions=versions,
        counts=checks["counts"],
        status=checks["status"],
        model_adapter=checks["model_adapter"],
        training_eligible=False,
        files={name: _sha(data) for name, data in files.items()},
    )
    manifest["dataset_id"] = document_id(manifest)
    files["manifest.json"] = _encode(manifest)
    return dict(
        checks, dataset_id=manifest["dataset_id"], split_id=split["split_id"]
    ), files


def _verify(directory, files):
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("expected dataset directory")
    expected = set(files) | {"audit"}
    if {p.relative_to(directory).as_posix() for p in directory.rglob("*")} != expected:
        raise ValueError("unexpected or missing dataset entries")
    if (directory / "audit").is_symlink():
        raise ValueError("invalid audit directory")
    for name, expected_bytes in files.items():
        p = directory / name
        if p.is_symlink() or not p.is_file() or p.read_bytes() != expected_bytes:
            raise ValueError(f"dataset verification failed for {name}")


def _publish(directory, files):
    if directory.exists() or directory.is_symlink():
        raise ValueError("output already exists")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir(mode=0o700)
        (stage / "audit").mkdir(mode=0o700)
        for name, data in files.items():
            (stage / name).write_bytes(data)
        _verify(stage, files)
        if directory.exists() or directory.is_symlink():
            raise ValueError("output already exists")
        stage.rename(directory)


def run(path, *, export=None, verify=None):
    if export is not None and verify is not None:
        raise ValueError("choose one output mode")
    report, files = prepare(path)
    if _export_or_verify(report, files, export, verify):
        report["verification"] = "passed"
    return report


def _export_or_verify(report, files, export, verify):
    if export is None and verify is None:
        return False
    if report["status"] != "split":
        raise ValueError("independent nonempty train and eval sets required")
    if export is not None:
        _publish(export, files)
    else:
        _verify(verify, files)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("request", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--export", type=Path, help="publish neutral rows to a new local directory"
    )
    modes.add_argument(
        "--verify", type=Path, help="rebuild from sources and check the entire dataset"
    )
    args = parser.parse_args()
    try:
        report = run(args.request, export=args.export, verify=args.verify)
    except (OSError, ValueError, RecursionError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()

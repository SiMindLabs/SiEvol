"""Pair offline Terminal-Bench exports with binary verifier files from one snapshot."""

from collections import Counter
import hashlib
import io

from .credit import summarize_credit
from .dsh import DSH
from .evaluation import evaluate
from .evidence import document_id
from .feedback import with_feedback


def _load(path, snapshot, adapter):
    source = path.read_bytes()
    if source != (snapshot / path.name).read_bytes():
        raise ValueError("snapshot mismatch")
    raw = (snapshot / path.with_suffix(".txt").name).read_bytes()
    value = raw.strip()
    if value not in (b"0", b"1"):
        raise ValueError("not a binary verifier result")
    report = adapter.analyze_decisions(
        io.StringIO(source.decode("utf-8"), newline=None)
    )
    feedback = {
        "schema": "sievol.feedback",
        "trace_id": report["trace_id"],
        "decision_checks": [],
        "task_checks": [
            dict(kind="test_suite", status="passed" if value == b"1" else "failed")
        ],
    }
    result = evaluate(with_feedback(report, feedback))
    return report, dict(
        trace_id=report["trace_id"],
        feedback=feedback,
        verifier_id="sha256:" + hashlib.sha256(raw).hexdigest(),
        outcome=result["outcome"],
        process=result["process"],
        credit=result["credit"],
        anomalies=result["counts"]["anomalies"],
        displayed_tests=dict(Counter(t["status"] for t in result["test_reports"])),
    )


def verified_sessions(directory, snapshot, *, adapter=DSH):
    """The caller supplies a trusted pair export. Never pair by task name alone."""
    if not directory.is_dir() or not snapshot.is_dir() or directory.samefile(snapshot):
        raise ValueError("use distinct trace and verification directories")
    paths = sorted(directory.glob("*.jsonl"))
    if not paths:
        raise ValueError("no JSONL files to evaluate")
    seen = set()
    for i, path in enumerate(paths):
        try:
            report, record = _load(path, snapshot, adapter)
        except (OSError, ValueError) as exc:
            raise ValueError(
                f"invalid or missing trace/verifier pair at index {i}: {exc}"
            ) from None
        if record["trace_id"] in seen:
            raise ValueError(f"duplicate trace at index {i}")
        seen.add(record["trace_id"])
        yield report, record


def benchmark(directory, snapshot, *, adapter=DSH):
    records = [
        record for _, record in verified_sessions(directory, snapshot, adapter=adapter)
    ]
    records.sort(key=lambda row: row["trace_id"])
    counts = Counter(positive=0, negative=0, withheld=0, process_scores=0)
    for record in records:
        counts[
            {1: "positive", -1: "negative", None: "withheld"}[
                record["outcome"]["value"]
            ]
        ] += 1
        counts["process_scores"] += sum(
            item["value"] is not None for item in record["process"]
        )
    return dict(
        schema="sievol.benchmark",
        sessions=len(records),
        counts=dict(counts),
        batch_id=document_id(records),
        records=records,
        credit_summary=summarize_credit(records),
        training_eligible=False,
    )

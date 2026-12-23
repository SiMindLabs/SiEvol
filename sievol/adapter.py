"""Bind a runtime decoder and optional context replay to the shared trajectory."""

from collections.abc import Callable, Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from io import StringIO

from .decision import ExecutionEvent, build_trajectory
from .trajectory import Trajectory


@dataclass(frozen=True)
class TraceAdapter:
    source: str
    decode: Callable[[Iterable[str]], Iterable[ExecutionEvent]]
    prepare: Callable[[Iterable[str]], Iterable[str]] = iter
    replay: Callable[..., list[dict] | None] | None = None

    def analyze_decisions(self, lines, *, replay_input=None) -> Trajectory:
        def prepared(original):
            for line in self.prepare(original):
                if replay_input is not None:
                    replay_input.write(line.rstrip("\r\n") + "\n")
                yield line

        return build_trajectory(
            lines,
            source=self.source,
            decode=lambda stream: self.decode(prepared(stream)),
        )

    def analyze_context(
        self,
        lines,
        *,
        report_unavailable=False,
        split_keys=False,
        replay_input=None,
        verify_source=False,
    ) -> Trajectory:
        if self.replay is None:
            if not report_unavailable:
                raise ValueError(f"{self.source} context replay unavailable")
            return self.analyze_decisions(lines, replay_input=replay_input)

        # Decode and replay exactly the same snapshot, even for a growing log.
        with StringIO() as stream:
            report = self.analyze_decisions(lines, replay_input=stream)
            source = stream.getvalue()
        if replay_input is not None:
            replay_input.write(source)
        snapshots = self.replay(
            source, split_keys=split_keys, verify_source=verify_source
        )
        if snapshots is None:
            if report_unavailable:
                return report
            raise ValueError(
                f"{self.source.upper()} replay failed: incomplete or unsupported session"
            )
        _attach_context(report, snapshots)
        return report

    def analyze_for_policy(self, lines, policy, *, replay_input=None):
        rules = policy.get("rules") if isinstance(policy, dict) else None
        if isinstance(rules, list) and any(
            isinstance(rule, dict) and rule.get("evaluator") == "objective_alignment"
            for rule in rules
        ):
            return self.analyze_context(
                lines, report_unavailable=True, replay_input=replay_input
            )
        return self.analyze_decisions(lines, replay_input=replay_input)


def _attach_context(report, snapshots):
    """Validate every decision boundary before exposing replayed state."""
    rows = report["transitions"]
    if not isinstance(snapshots, list) or len(snapshots) != len(rows):
        raise ValueError("replay decision count mismatch")
    state_fields = (
        "messages",
        "header_seq",
        "snapshot_ref",
        "tools_ref",
        "tool_count",
        "tool_scope",
    )
    fields = {"before_seq", "declared_tool_indices", *state_fields}
    for row, snapshot in zip(rows, snapshots):
        if not isinstance(snapshot, dict) or not fields <= snapshot.keys():
            raise ValueError("incomplete replay snapshot")
        seq = row["seq"]
        indices = snapshot["declared_tool_indices"]
        header = snapshot["header_seq"]
        messages = snapshot["messages"]
        count = snapshot["tool_count"]
        if (
            type(snapshot["before_seq"]) is not int
            or snapshot["before_seq"] != seq
            or not isinstance(indices, list)
            or len(indices) != len(row["action"]["requests"])
            or (count is not None and (type(count) is not int or count < 0))
            or any(
                i is not None
                and (type(i) is not int or count is None or not 0 <= i < count)
                for i in indices
            )
            or not isinstance(messages, list)
            or any(
                not isinstance(m, dict)
                or set(m) != {"seq", "role"}
                or not isinstance(m["role"], str)
                or type(m["seq"]) is not int
                or not 0 <= m["seq"] < seq
                for m in messages
            )
            or (
                header is not None
                and (type(header) is not int or not 0 <= header < seq)
            )
        ):
            raise ValueError("invalid context boundary")
    # Copy only pre-decision state. Selected tools are retrospective evidence.
    for row, snapshot in zip(rows, snapshots):
        row["evidence"]["declared_tool_indices"] = snapshot["declared_tool_indices"]
        state = row["state"]
        for key in (*state_fields, "history_key", "tools_key"):
            if key in snapshot:
                state[key] = snapshot[key]
        state["visibility"] = "replayed"
    report["context_replayed"] = True


def runtime_adapter(name):
    """Keep the Codex reader out of the standalone DSH plugin bundle."""
    if name == "codex":
        from .codex import CODEX

        return CODEX
    if name == "dsh":
        from .dsh import DSH

        return DSH
    raise ValueError("unknown runtime")


@contextmanager
def open_trace(path):
    if path.suffix == ".zst":
        try:
            from compression import zstd
        except ImportError:
            raise ValueError(
                "decompress .zst first or use Python 3.14+ with zstd"
            ) from None
        try:
            with zstd.open(path, "rt", encoding="utf-8") as stream:
                yield stream
        except (zstd.ZstdError, EOFError):
            raise ValueError("Invalid or incomplete Zstandard trace.") from None
    else:
        with path.open(encoding="utf-8") as stream:
            yield stream

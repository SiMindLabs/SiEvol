"""The source-neutral decision contract. One transition per model output."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Literal, TypedDict

from .shell_result import ShellEvidence

SCHEMA = "sievol.trajectory"
Done = Literal["continuing", "completed", "error", "truncated", "unknown"]


class State(TypedDict):
    before_seq: int
    step_start_seq: int | None
    visibility: Literal["unknown", "unverified", "replayed"]
    messages: list[dict]
    header_seq: int | None
    snapshot_ref: str | None
    tool_scope: str
    tools_ref: str | None
    tool_count: int | None
    training_eligible: bool


class _OptionalObservation(TypedDict, total=False):
    display_incomplete: bool
    shell: ShellEvidence


class Observation(_OptionalObservation):
    block: int
    start_seq: int | None
    seq: int | None
    status: str


class Action(TypedDict):
    type: Literal["message", "tool_calls"]
    requests: list[dict]


class RewardSignal(TypedDict):
    index: int
    block: int | None
    source: Literal["rule", "human_review", "environment", "reward_model"]
    value: int | float


class Reward(TypedDict):
    process: list[RewardSignal]
    outcome: list[RewardSignal]


class StateLink(TypedDict):
    decision_seq: int


class Metadata(TypedDict):
    turn: int
    step: int
    model_ref: str | None
    policy_ref: str | None


class RequestRef(TypedDict):
    input_ref: int | None
    target_ref: int | None
    method_ref: int | None
    shell_command: bool


class _RequestEvidence(TypedDict, total=False):
    request_refs: list[RequestRef]


class Evidence(_RequestEvidence):
    declared_tool_indices: list[int | None]
    turn_end_seq: int | None
    turn_end_reason: str | None


class Quality(TypedDict):
    interrupted: bool
    execution_complete: bool | None


class Transition(TypedDict):
    seq: int
    state: State
    action: Action
    observation: list[Observation]
    next_state: StateLink | None
    reward: Reward | None
    done: Done
    metadata: Metadata
    evidence: Evidence
    quality: Quality


class Trajectory(TypedDict):
    schema: str
    source: str
    trace_id: str
    context_replayed: bool
    transitions: list[Transition]
    counts: dict
    task_outcome: str
    feedback: dict
    unmatched_execution: list[dict]
    path_analysis: dict


@dataclass(frozen=True)
class TurnEnd:
    seq: int
    turn: int
    step: int | None
    status: Done
    reason: str
    contiguous: bool


def paired_requests(row: Transition):
    """Resolve by block, never by completion order or relative array position."""
    requests = row["action"]["requests"]
    for items in (requests, row["observation"]):
        if any(
            type(item.get("block")) is not int or item["block"] < 0 for item in items
        ):
            raise ValueError("invalid request or observation block")
    observed = {obs["block"]: obs for obs in row["observation"]}
    blocks = {request["block"] for request in requests}
    if (
        len(observed) != len(row["observation"])
        or len(blocks) != len(requests)
        or blocks != observed.keys()
    ):
        raise ValueError("unpaired request and observation blocks")
    return [(r, observed[r["block"]]) for r in requests]


def link_transitions(
    rows: list[Transition], cuts: list[int], endings: dict[int, TurnEnd]
):
    """Reference the next state only across an observed step. Cuts are sorted event positions."""
    for i, row in enumerate(rows):
        seq = row["seq"]
        meta = row["metadata"]
        quality = row["quality"]
        end = endings.get(seq)
        if end is not None:
            if (
                end.contiguous
                and end.step == meta["step"]
                and bisect_right(cuts, seq) == bisect_left(cuts, end.seq)
            ):
                row["done"] = end.status
                row["evidence"]["turn_end_seq"] = end.seq
                row["evidence"]["turn_end_reason"] = end.reason
            continue
        if i + 1 == len(rows):
            continue
        following = rows[i + 1]
        target = following["metadata"]
        boundary = following["state"]["step_start_seq"]
        if (
            meta["turn"] != target["turn"]
            or meta["step"] + 1 != target["step"]
            or row["state"]["step_start_seq"] is None
            or boundary is None
            or boundary <= seq
            or quality["interrupted"]
            or quality["execution_complete"] is False
            or bisect_right(cuts, seq) != bisect_right(cuts, following["seq"])
            or any(obs["seq"] >= boundary for obs in row["observation"])
        ):
            continue
        row["next_state"] = {"decision_seq": following["seq"]}
        row["done"] = "continuing"


def observation_signals(obs: Observation) -> tuple[str, ...]:
    """Observable anomalies only. A nonzero exit can be expected."""
    shell = obs.get("shell", {})
    signals = []
    if obs["status"] == "tool_error":
        signals.append("tool_error")
    if shell.get("exit_code"):
        signals.append("nonzero_exit")
    if shell.get("timeout_hint"):
        signals.append("timeout")
    if shell.get("test_summary") == "failed":
        signals.append("test_failed")
    return tuple(signals)

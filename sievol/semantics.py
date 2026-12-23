"""Source-neutral annotations for requested actions, never permission decisions."""

from dataclasses import dataclass

from .resources import Resource


@dataclass(frozen=True)
class MatchKey:
    """Transient equality keys from an adapter. No digest is exported."""

    target: bytes | None
    arguments: bytes
    expected_lines: bytes | None = None
    partial_read: bool = False
    inputs: tuple[Resource, ...] = ()
    mutates: bool = False
    snapshot_kind: str | None = None
    opaque: bool = False
    test_key: bytes | None = None
    is_shell: bool = False


@dataclass(frozen=True)
class FileHint:
    command_index: int
    access: str
    rule: str
    absolute: bool
    identity: bytes


@dataclass(frozen=True)
class ActionPart:
    kind: str
    rule: str
    command_index: int | None
    connector: str | None = None


@dataclass(frozen=True)
class Intent:
    operation: str
    role: str
    potential_effect: str
    rule: str
    parts: tuple[ActionPart, ...] = ()
    files: tuple[FileHint, ...] = ()
    program_key: bytes | None = None


UNMAPPED_TOOL = Intent("unknown", "unknown", "unknown", "unmapped_tool")


@dataclass(frozen=True)
class Attempt:
    name: str
    operation: str
    key: MatchKey
    result_seq: int
    status: str


def annotate(
    intent: Intent, name: str, key: MatchKey | None, prior: Attempt | None
) -> dict:
    """Only use request evidence and an unambiguous, already observed attempt."""
    # Requested operations and retrospective recovery hypotheses are independent.
    base = {"read": "inspect", "write": "modify"}.get(
        intent.operation, intent.operation
    )
    if intent.operation == "execute" and intent.role == "verify":
        base = "verify"
    parts = intent.parts or (ActionPart(base, intent.rule, None),)
    result = {
        "operation": intent.operation,
        "action_types": list(dict.fromkeys(part.kind for part in parts)),
        "action_evidence": [
            {
                "type": part.kind,
                "rule": part.rule,
                "command_index": part.command_index,
                "connector": part.connector,
            }
            for part in parts
        ],
        "file_hints": [
            dict(
                command_index=f.command_index,
                access=f.access,
                rule=f.rule,
                absolute=f.absolute,
            )
            for f in intent.files
        ],
        "role": intent.role,
        "potential_effect": intent.potential_effect,
        "recovery_strategy": "unknown",
        "rule": intent.rule,
        "prior_result_seq": None,
    }
    if (
        key is None
        or key.target is None
        or prior is None
        or prior.key.target != key.target
    ):
        return result

    if prior.status == "tool_error" and prior.operation == intent.operation:
        if prior.name != name and intent.operation == "write":
            result.update(
                role="repair",
                recovery_strategy="switch_tool_candidate",
                rule="different_writer_after_error",
            )
        elif prior.name != name:
            return result
        elif prior.key.arguments == key.arguments:
            result.update(
                recovery_strategy="retry_candidate", rule="same_request_after_error"
            )
        elif intent.operation == "write":
            result.update(
                role="repair",
                recovery_strategy="repair_candidate",
                rule="changed_write_after_error",
            )
        else:
            return result
    elif (
        prior.status == "no_error_reported"
        and prior.operation == "write"
        and intent.operation == "read"
    ):
        result.update(role="verify", rule="read_after_write")
    else:
        return result
    result["prior_result_seq"] = prior.result_seq
    return result

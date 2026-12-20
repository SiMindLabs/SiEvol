"""Aggregate offline diagnostics for raw DSH exports without approval or labels."""

from collections import Counter

from .evaluation import evaluate
from .candidates import tool_selection_candidates
from .checks import check_context, check_declared_tools
from .dsh import DshConversionError, DshRuntimeUnavailable
from .dsh_context import analyze_context
from .evidence import document_id
from .trajectory import paired_requests


def _rate(numerator, denominator):
    return round(numerator / denominator, 6) if denominator else None


def audit(path):
    """Count unique exports only. No filenames, messages, command text or tool names."""
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    if not files:
        raise ValueError("no JSONL files to audit")
    case_count = 0
    proposals = Counter(
        process_scores=0, outcome_scores=0, local_checks=0, test_reports=0
    )
    scopes = Counter()
    case_signals, case_hints = Counter(), Counter()
    seen = set()
    done = Counter()
    linked = 0
    bash_types = Counter()
    responses, outcomes = Counter(), Counter()
    loops = followed = 0
    exits, summaries, displays = Counter(), Counter(), Counter()
    timeouts = clipped = nonzero_without_tool_error = 0
    accesses, file_links = Counter(), Counter()
    with_files = with_absolute = 0
    bash = Counter(requests=0, specific_only=0, mixed=0, generic_only=0, unknown=0)
    failures, excluded, inputs = Counter(), Counter(), Counter()
    counts = Counter(
        files=len(files),
        sessions=0,
        replayed_sessions=0,
        duplicate_files=0,
        decisions=0,
        tool_decisions=0,
        replayed_contexts=0,
        declared_choices=0,
        requests=0,
        matched_starts=0,
        starts=0,
        unmatched=0,
        known_operations=0,
        completed_requests=0,
        tool_errors=0,
        structural_matches=0,
    )
    for file in files:
        try:
            with file.open(encoding="utf-8") as stream:
                report = analyze_context(
                    stream, report_unavailable=True, split_keys=True
                )
        except (OSError, UnicodeError):
            failures["unreadable"] += 1
            continue
        except DshRuntimeUnavailable:
            raise
        except DshConversionError:
            failures["v3_conversion"] += 1
            continue
        except ValueError:
            failures["invalid_session"] += 1
            continue
        if report["trace_id"] in seen:
            counts["duplicate_files"] += 1
            continue
        seen.add(report["trace_id"])
        counts["sessions"] += 1
        counts["replayed_sessions"] += report["context_replayed"]
        counts.update(report["counts"])
        assessment = evaluate(report)
        summary = assessment["case_counts"]
        for key in proposals:
            proposals[key] += assessment["counts"][key]
        case_count += summary["cases"]
        scopes.update(summary["scopes"])
        case_signals.update(summary["signals"])
        case_hints.update(summary["hints"])
        for chain in report["path_analysis"]["shell_chains"]:
            outcomes[chain["outcome"]] += 1
            followed += bool(chain["followups"])
            loops += chain["consecutive_count"] == 3
            responses.update(item["kind"] for item in chain["followups"])
        for link in report["path_analysis"]["file_hint_links"]:
            if "same_request_display" in link:
                displays[link["same_request_display"]] += 1
            file_links[link["from"]["access"] + "_to_" + link["to"]["access"]] += 1
        manifest = tool_selection_candidates(report)
        for row, rejection in zip(
            report["transitions"], manifest["excluded"], strict=True
        ):
            done[row["done"]] += 1
            linked += row["next_state"] is not None
            reasons = rejection["reasons"]
            excluded.update(reasons)
            if not row["action"]["requests"]:
                continue
            counts["tool_decisions"] += 1
            counts["replayed_contexts"] += not check_context(row)
            counts["declared_choices"] += not check_declared_tools(row)
            for action, observation in paired_requests(row):
                status = observation["status"]
                if action["name"] == "bash":
                    shell = observation.get("shell", {})
                    code = shell.get("exit_code")
                    exits[
                        "unknown"
                        if code is None
                        else "zero"
                        if code == 0
                        else "nonzero"
                    ] += 1
                    nonzero_without_tool_error += (
                        bool(code) and status == "no_error_reported"
                    )
                    timeouts += shell.get("timeout_hint", False)
                    clipped += shell.get("clipped_hint", False)
                    summaries[shell.get("test_summary", "unknown")] += 1
                    types = action["semantics"]["action_types"]
                    hints = action["semantics"]["file_hints"]
                    with_files += bool(hints)
                    with_absolute += any(h["absolute"] for h in hints)
                    accesses.update(h["access"] for h in hints)
                    bash_types.update(types)
                    bash["requests"] += 1
                    if "unknown" in types:
                        bash["unknown"] += 1
                    elif types == ["execute"]:
                        bash["generic_only"] += 1
                    elif "execute" in types:
                        bash["mixed"] += 1
                    else:
                        bash["specific_only"] += 1
                counts["completed_requests"] += status in (
                    "tool_error",
                    "no_error_reported",
                )
                counts["tool_errors"] += status == "tool_error"
                counts["known_operations"] += (
                    action["semantics"]["operation"] != "unknown"
                )
            # Review absence is expected in an unlabeled audit. Keep its actual
            # exclusion reasons, and count structural coverage separately.
            if set(reasons) == {
                "permission_unknown",
                "sensitivity_unknown",
                "selection_unreviewed",
            }:
                counts["structural_matches"] += 1
                state = row["state"]
                inputs[state["history_key"], state["tools_key"]] += 1
    counts["repeated_inputs"] = sum(n - 1 for n in inputs.values())
    return {
        "schema": "sievol.dsh-audit",
        "accepted_exports_id": document_id(sorted(seen)),
        "counts": dict(counts),
        "transition_summary": {"done": dict(done), "linked_next_states": linked},
        "reward_proposals": dict(proposals),
        "bad_cases": dict(
            cases=case_count,
            scopes=dict(scopes),
            signals=dict(case_signals),
            hints=dict(case_hints),
        ),
        "bash_chains": dict(
            anchors=sum(outcomes.values()),
            with_followups=followed,
            loop_runs=loops,
            responses=dict(responses),
            outcomes=dict(outcomes),
        ),
        "bash_observations": dict(
            exit_markers=dict(exits),
            nonzero_without_tool_error=nonzero_without_tool_error,
            timeout_hints=timeouts,
            clipped_hints=clipped,
            test_summaries=dict(summaries),
            same_request_displays=dict(displays),
        ),
        "bash_file_hints": {
            "requests": with_files,
            "requests_with_absolute": with_absolute,
            "operands": dict(accesses),
            "adjacent_links": dict(file_links),
        },
        "bash_actions": {
            **bash,
            "type_counts": dict(sorted(bash_types.items())),
            "specific_rate": _rate(
                bash["specific_only"] + bash["mixed"], bash["requests"]
            ),
        },
        "rates": {
            "request_start": _rate(counts["matched_starts"], counts["requests"]),
            "request_completion": _rate(
                counts["completed_requests"], counts["requests"]
            ),
            "operation_mapping": _rate(counts["known_operations"], counts["requests"]),
            "context_replay": _rate(
                counts["replayed_contexts"], counts["tool_decisions"]
            ),
            "structural_match": _rate(
                counts["structural_matches"], counts["tool_decisions"]
            ),
        },
        "file_failures": dict(failures),
        "exclusion_reasons": dict(excluded),
        "training_eligible": False,
    }

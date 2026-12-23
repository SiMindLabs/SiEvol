import argparse
import json
from pathlib import Path

from .adapter import open_trace, runtime_adapter
from .audit import audit
from .bad_cases import bad_cases
from .benchmark import benchmark
from .credit import review_packet
from .candidates import tool_selection_candidates
from .dsh import analyze
from .evaluation import evaluate
from .evidence import read_evidence
from .feedback import with_feedback
from .paths import with_dependencies
from .sft_split import split_from_file


def main():
    parser = argparse.ArgumentParser(
        description="Inspect agent traces and DSH SFT candidates"
    )
    parser.add_argument(
        "session",
        type=Path,
        help="session JSONL, --audit directory or --sft-split request JSON",
    )
    parser.add_argument("--runtime", choices=("dsh", "codex"), default="dsh")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--benchmark",
        type=Path,
        metavar="SNAPSHOT",
        help="evaluate a directory against matching trace copies and binary verifier files",
    )
    mode.add_argument(
        "--audit",
        action="store_true",
        help="aggregate unlabeled replay and coverage checks for one file or directory",
    )
    mode.add_argument(
        "--decisions",
        action="store_true",
        help="group requests by model output",
    )
    mode.add_argument(
        "--sft-candidates",
        action="store_true",
        help="replay and audit tool-selection candidates without exporting messages",
    )
    mode.add_argument(
        "--sft-split",
        action="store_true",
        help="replay a batch and split tool-selection candidates by task group",
    )
    mode.add_argument(
        "--context",
        action="store_true",
        help="replay decision contexts with the optional DSH runtime",
    )
    mode.add_argument(
        "--evaluate",
        action="store_true",
        help="propose evidence-backed process and outcome rewards offline",
    )
    parser.add_argument(
        "--judge", type=Path, help="offline judge results for --evaluate"
    )
    mode.add_argument(
        "--bad-cases",
        action="store_true",
        help="review anomalies, declared causes and rejected decisions",
    )
    parser.add_argument(
        "--attributions",
        type=Path,
        help="trace-bound cause reviews for --bad-cases or --evaluate",
    )
    parser.add_argument(
        "--review",
        type=Path,
        help="permission and sensitivity checks for --sft-candidates",
    )
    parser.add_argument(
        "--dependencies",
        type=Path,
        help="optional trace-bound dependencies for --decisions, --context, --bad-cases or --evaluate",
    )
    parser.add_argument(
        "--feedback",
        type=Path,
        help="independent checks for --decisions, --context, --evaluate, --bad-cases or --sft-candidates",
    )
    parser.add_argument(
        "--review-steps",
        action="store_true",
        help="emit unscored recovery review templates for --benchmark or --evaluate",
    )
    parser.add_argument("--policy", type=Path, help="domain rules for --evaluate")
    parser.add_argument(
        "--scope", type=Path, help="trace-bound task and stage assignments for --policy"
    )
    args = parser.parse_args()
    if bool(args.policy) != bool(args.scope) or (
        args.policy and (not args.evaluate or args.review_steps)
    ):
        parser.error(
            "--policy and --scope require each other and --evaluate without --review-steps"
        )
    if args.review_steps and not (args.evaluate or args.benchmark):
        parser.error("--review-steps requires --evaluate or --benchmark")
    if args.judge and not args.evaluate:
        parser.error("--judge requires --evaluate")
    adapter = runtime_adapter(args.runtime)
    if args.runtime == "codex" and (
        args.audit or args.sft_split or args.sft_candidates or args.context
    ):
        parser.error("Codex supports offline decision analysis without replay or SFT")
    decisions = (
        args.decisions or args.bad_cases or args.evaluate or args.runtime == "codex"
    )
    basic = not decisions and not args.context
    if args.attributions and not (args.bad_cases or args.evaluate):
        parser.error("--attributions requires --bad-cases or --evaluate")
    if args.dependencies and basic:
        parser.error(
            "--dependencies requires --decisions or --context, --bad-cases or --evaluate"
        )
    if args.feedback and basic and not args.sft_candidates:
        parser.error(
            "--feedback requires --decisions, --context, --evaluate, --bad-cases or --sft-candidates"
        )
    if args.review and not args.sft_candidates:
        parser.error("--review requires --sft-candidates")
    try:
        if args.benchmark:
            batch = benchmark(args.session, args.benchmark, adapter=adapter)
            if args.review_steps:
                batch = [
                    review_packet(r) for r in batch["records"] if r["credit"]["windows"]
                ]
            print(json.dumps(batch, indent=2))
            return
        if args.audit:
            print(json.dumps(audit(args.session), indent=2))
            return
        if args.sft_split:
            print(json.dumps(split_from_file(args.session), indent=2))
            return
        policy = read_evidence(args.policy) if args.policy else None
        with open_trace(args.session) as stream:
            if args.evaluate:
                report = adapter.analyze_for_policy(stream, policy)
            elif args.sft_candidates:
                report = adapter.analyze_context(stream, report_unavailable=True)
            elif args.context:
                report = adapter.analyze_context(stream)
            elif decisions:
                report = adapter.analyze_decisions(stream)
            else:
                report = analyze(stream)
        if args.dependencies:
            document = read_evidence(args.dependencies)
            report = with_dependencies(report, document)
        if args.feedback:
            report = with_feedback(report, read_evidence(args.feedback))
        attributions = read_evidence(args.attributions) if args.attributions else None
        if args.evaluate:
            report = evaluate(
                report,
                attributions=attributions,
                policy=policy,
                scope=read_evidence(args.scope) if args.scope else None,
                judge=read_evidence(args.judge) if args.judge else None,
            )
            if args.review_steps:
                report = review_packet(report)
        elif args.bad_cases:
            report = bad_cases(report, attributions)
        if args.sft_candidates:
            review = read_evidence(args.review) if args.review else None
            report = tool_selection_candidates(report, review)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

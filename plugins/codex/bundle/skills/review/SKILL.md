---
name: review
description: Review the current Codex session's tool requests, anomalies and follow-up evidence locally when the user requests a SiEvol trajectory review.
---

Run `python3 -I "<absolute directory containing this SKILL.md>/review.pyz"` with
the path resolved from this skill's location. Do not change working directories.
For help, run with `--help` only and explain how to review the current thread
or one selected rollout. For sample checks, approval or export requests, explain
that Codex only supports read-only review. Do not run a review in those cases.

Use no arguments for the current thread. Only when the user explicitly selects
a different local Codex rollout, append `--` and its shell-quoted absolute path.

Use the resulting report alone. Do not read or quote raw logs, search for a
different session, upload files, install dependencies or retry failed tools.
If the report is unavailable, explain the error and stop. Python 3.10+ is
required and compressed rollouts need Python 3.14+ with zstd support.

Summarize in the user's language. Keep the report order. Summarize coverage
(requests, matched and missing returns), the decision path, up to three review
points with event coordinates, and capability limits. If no command exit codes
are available, say so. Identify unverified links. Execution
errors alone do not establish poor decisions, and later requests do not prove
causation or training eligibility.

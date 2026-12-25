---
name: review
description: Review the current Codex session's tool requests, anomalies and follow-up evidence locally when the user requests a SiEvol trajectory review.
---

Run `python3 -I -X utf8 "<absolute directory containing this SKILL.md>/review.pyz"` with
the path resolved from this skill's location. On Windows, use `python` as the
interpreter. Do not change working directories.
For help, run with `--help` only and explain how to review the current thread
or one selected rollout. For sample checks, approval or export requests, explain
that Codex only supports read-only review. Do not run a review in those cases.

Use no arguments for a summary of the current thread. For the decision path,
pass `--path`. To inspect a decision by its event number, pass `--decision N`.
For either view, add `--page P` when a page is requested. Use decimal integers
only. Keep the event numbers, evidence gaps and navigation in these views.
If the user requests the whole path, follow the page numbers through the last
page. Only when the user explicitly selects a different local rollout, append `--` and its shell-quoted absolute path.

Use the resulting report alone. Do not read or quote raw logs, search for a
different session, upload files, install dependencies or retry failed tools.
If the report is unavailable, explain the error and stop. Python 3.10+ is
required and compressed rollouts need Python 3.14+ with zstd support.

Reply in the user's language. Keep the report order. For a summary, include coverage
(requests, matched and missing returns), the decision path, up to three review
points with event coordinates, and capability limits. If no command exit codes
are available, say so. Identify unverified links. Execution
errors alone do not establish poor decisions, and later requests do not prove
causation or training eligibility.

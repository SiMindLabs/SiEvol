<p align="center"><img src="docs/assets/sievol.svg" width="80" alt="SiEvol"></p>
<h1 align="center">SiEvol</h1>
<p align="center"><strong>Learning from experience. Evolving through feedback.</strong></p>
<p align="center">
  <a href="#quick-start">Quick start</a> · <a href="#integrations">DSH &amp; Codex</a> · <a href="#documentation">Documentation</a> · <a href="https://github.com/SiMindLabs/SiEvol/releases">Releases</a> · <a href="README.zh-CN.md">简体中文</a>
</p>

**SiEvol is an experience-based learning engine that helps AI agents evolve by learning from their own actions and the feedback they receive.**

SiEvol focuses on real-world tasks where resetting the environment or repeating a task is difficult and there may be no single right answer. From a single execution trace, SiEvol identifies decisions worth learning from, assigns credit across steps, and extracts learning signals. The goal is to build and refine lessons as feedback accumulates, then turn the most useful ones into post-training data so models can internalize what they learn.

## Core features

- **[Trajectory Reconstruction](docs/trajectory.md)** — Locate decisions in multi-step traces, identify what each action does, match tool requests to results, and reconstruct context where replay evidence is available.
- **[Decision Value Assessment](docs/evaluation.md)** — Use task constraints, execution feedback, and later observations to assess decisions, examine failures and recovery attempts, and identify actions worth learning from.
- **[Credit Assignment](docs/evaluation.md#提供判断依据)** — Trace recovery across multiple steps using known action dependencies. Link feedback to individual decisions and tool requests so reviewers can assess each action’s contribution.
- **[Reward Signal Construction](sievol/evaluation.py)** — Combine rules, model judgments, and human feedback to propose process and outcome rewards. SiEvol withholds scores when evidence conflicts and can [check step scores against independent annotations](sievol/reliability.py).
- **[Post-training Data Construction](docs/sft-next-tool-call.md)** — Select tool calls for Next Tool Call supervised fine-tuning (SFT), check sample quality and permissions, and build and verify training and evaluation splits.

## Architecture

```mermaid
flowchart LR
    A["DSH session"] --> C["Shared decision trajectory"]
    B["Codex rollout"] --> C
    C --> D["Decision report"]
    C -->|DSH| E["Sample review"]
    F["Request evidence, policy and consent"] --> E
    E --> G["SFT examples"]
```

## Integrations

| Runtime | Review entry point | Supported workflow |
| --- | --- | --- |
| [DeepSeek Harness](#install-the-dsh-plugin) | `/sievol` | Review a session, check tool-call samples, and approve individual examples for export. |
| [Codex](#install-the-codex-plugin) | `sievol:review` skill | Review the current thread or a selected local rollout. Inspect tool results, anomalies and subsequent actions in read-only mode. |

One DSH decision can include multiple tool requests. Codex counts assistant messages and tool requests separately. Event order alone cannot establish whether the model saw a tool result or how it influenced a later decision.

## Quick start

### Analyze a trace offline

From the repository root, run the bundled example with Python 3.10+. It needs only the standard library.

```sh
python3 -m sievol.report examples/recovery.jsonl
```

All four calls use Bash. The report distinguishes their roles and highlights the sequence for review.

> 4 Test (failed) → 9 Inspect → 14 Edit → 19 Retest

The report is in Chinese. For structured JSON, run `python3 -m sievol examples/recovery.jsonl --decisions`.

SiEvol 0.6.0 flags missing evidence when a request runs again. In this example, decision 19 reports passing tests but omits the exit code, so a clean exit remains unconfirmed. For parallel requests, [decision details](docs/trajectory.md#逐步查看决策) identify the matching request blocks. For asynchronous tasks, you can trace the final result back to the original request.

In DSH, use `/sievol path` to list decisions and `/sievol decision 14` to inspect one. With the Codex `sievol:review` skill, ask for the decision path or the details of decision 14. Replace 14 with an event number from the report.

### Install the DSH plugin

Install from [npm](https://www.npmjs.com/package/@simindlabs/sievol) into DSH Web. For the terminal profile, replace `web` with `tui`.

```sh
dsh plugin --profile web add @simindlabs/sievol
```

Restart DSH and run a task that uses a tool. Enter `/sievol` to review the session or `/sievol check` to check sample eligibility. Export requires individual approval and may include sensitive conversation content.

Tested with DSH 0.3.0-rc.4, Node.js 24.22.3, pnpm 10.27.0 and Python 3.10+ with SQLite. See the [DSH plugin guide](plugins/dsh/README.md) for the GitHub Releases archive, review steps and export controls.

### Install the Codex plugin

Add the SiMindLabs marketplace from GitHub and install SiEvol in your terminal. No build or DSH npm package is required.

```sh
codex plugin marketplace add SiMindLabs/SiEvol
codex plugin add sievol@simindlabs
```

Open a new Codex session, select the `sievol:review` skill and ask it to review the current thread. If the plugin cannot identify a unique thread, or you want to review an earlier session, provide the full path to the local rollout.

Local installation was tested with Codex CLI 0.174.0. Use Python 3.10+ for JSONL or Python 3.14+ with zstd support for `.jsonl.zst`. The commands require the [marketplace index](.agents/plugins/marketplace.json) and [plugin bundle](plugins/codex/bundle) on the default GitHub branch. For local testing before publication, see [Contributing](CONTRIBUTING.md#codex-marketplace).

You can also [analyze a Codex rollout offline](docs/trajectory.md#codex-离线分析). Sample checks, authorization and export are unavailable in Codex.

## Validation

SiEvol replayed **88 of 88** [DeepSeek V4 Flash trajectories on Terminal-Bench 2.1](https://huggingface.co/datasets/openguardrails/terminal-bench-2.1-deepseek-v4-flash-trajectories), covering **5,744 decisions** including 5,656 tool-call decisions. These counts measure replay coverage only.

## Roadmap

Our goal is **agent self-evolution** through model weight updates grounded in execution feedback. The current release ends at dataset construction.

1. Validate replay across more tasks and agent runtimes.
2. Measure how reliably review identifies useful decisions.
3. Fine-tune models on reviewed examples and evaluate behavior on held-out tasks.

## Documentation

[Recovery walkthrough](docs/trajectory.md#从测试失败到修复验证) · [Feedback and evaluation](docs/evaluation.md) · [Dataset export and verification](docs/sft-next-tool-call.md#划分导出与复验)

Detailed guides are in Chinese. See [Contributing](CONTRIBUTING.md) for development checks and [Security](SECURITY.md) for private reporting.

## License

The source in this repository and the basic DSH plugin are licensed under [Apache-2.0](LICENSE).

<p align="center"><em>Love is SiEvol.</em></p>

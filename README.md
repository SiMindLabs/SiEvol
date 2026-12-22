<p align="center"><img src="docs/assets/sievol.svg" width="80" alt="SiEvol"></p>
<h1 align="center">SiEvol</h1>
<p align="center"><strong>Learning from experience. Evolving through feedback.</strong></p>
<p align="center">
  <a href="#quick-start">Quick start</a> · <a href="plugins/dsh/README.md">DSH plugin</a> · <a href="#documentation">Documentation</a> · <a href="https://github.com/SiMindLabs/SiEvol/releases">Releases</a> · <a href="README.zh-CN.md">简体中文</a>
</p>

**SiEvol helps you identify which agent decisions are worth learning from and turn reviewed tool calls into post-training data.**

An agent can finish a task after several failed attempts. SiEvol reconstructs what the agent knew at each step, shows how it responded to failures, and keeps later outcomes out of training inputs.

## Core features

- **[Trajectory Reconstruction](docs/trajectory.md)** — Locate decisions in multi-step traces, identify what each action does, match tool requests to results, and reconstruct the context before and after each decision.
- **[Decision Value Assessment](docs/evaluation.md)** — Use task constraints, execution feedback, and later observations to assess decisions, examine failures and recovery attempts, and identify actions worth learning from.
- **[Credit Assignment](docs/evaluation.md#提供判断依据)** — Trace recovery across multiple steps using known action dependencies. Link feedback to individual decisions and tool requests so reviewers can assess each action’s contribution.
- **[Reward Signal Construction](sievol/evaluation.py)** — Combine rules, model judgments, and human feedback to propose process and outcome rewards. SiEvol withholds scores when evidence conflicts and can [check step scores against independent annotations](sievol/reliability.py).
- **[Post-training Data Construction](docs/sft-next-tool-call.md)** — Select tool calls for Next Tool Call supervised fine-tuning (SFT), check sample quality and permissions, and build and verify training and evaluation splits.

## Architecture

```mermaid
flowchart LR
    A["Live session"] --> C["Decision trajectory"]
    B["Session export"] --> C
    C --> D["Decision report"]
    C --> E["Sample review"]
    F["Request evidence, policy and consent"] --> E
    E --> G["SFT examples"]
```

## Integrations

[DeepSeek Harness (DSH)](plugins/dsh/README.md) is the first agent runtime SiEvol supports. Review a live session through the plugin or analyze an exported trace locally.

## Quick start

### Analyze a trace offline

From the repository root, run the bundled example with Python 3.10+. It needs only the standard library.

```sh
python3 -m sievol.report examples/recovery.jsonl
```

All four calls use Bash. The report distinguishes their roles and highlights the sequence for review.

> 4 Test (failed) → 9 Inspect → 14 Edit → 19 Retest

The report is in Chinese. For structured JSON, run `python3 -m sievol examples/recovery.jsonl --decisions`.

### Install the DSH plugin

Tested with DSH 0.3.0-rc.4, Node.js 24.22.3, pnpm 10.27.0 and Python 3.10+ with SQLite. Download the archive and `SHA256SUMS` from [v0.1.0 Preview](https://github.com/SiMindLabs/SiEvol/releases/tag/v0.1.0), verify the checksum, then run this in the download directory.

```sh
dsh plugin --profile web add ./simindlabs-sievol-0.1.0.tgz
```

Restart DSH Web and run a task that uses a tool. Enter `/sievol` to review the session or `/sievol check` to inspect sample eligibility. Export requires explicit approval and may include sensitive conversation content.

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

<p align="center"><img src="docs/assets/sievol.svg" width="80" alt=""></p>
<h1 align="center">SiEvol</h1>
<p align="center"><strong>Learning from experience. Evolving through feedback.</strong></p>
<p align="center">English · <a href="README.zh-CN.md">简体中文</a></p>

**SiEvol turns agent execution traces into reviewable decisions and training data.** It helps agent developers and post-training researchers decide which actions from a run are worth teaching a model.

SiEvol’s long-term goal is **agent self-evolution** through model weight updates grounded in real execution feedback. SiEvol works locally with exported **DeepSeek Harness (DSH)** sessions and offers a preview plugin for live sessions. It reconstructs decision context, surfaces recovery attempts, and builds supervised fine-tuning (SFT) datasets for tool calls. Model training and deployment are outside this release.

## What should the model learn?

An agent runs a failing test, inspects a file, edits it, and runs the test again. Keeping only the final success loses the decision to investigate. Copying every step assumes each action was useful.

The [recovery example](examples/recovery.jsonl) shows how SiEvol separates the evidence.

| Event | What happened | How SiEvol uses it |
| --- | --- | --- |
| 4 | The agent runs tests. One fails. | The failure is visible before the next decision. |
| **9** | **The agent requests a file inspection.** | **The reviewed tool name and arguments form the SFT target.** |
| 14 | The agent edits the file. | The edit is a separate decision with new context. |
| 19 | The agent reruns the tests. All nine pass. | The result helps reviewers assess the sequence. It stays out of the input at event 9. |

All four decisions use Bash. Learning the tool name alone would miss the difference between inspecting, editing, and verifying.

## How it works

```mermaid
flowchart TD
    A["DSH session export"] --> B["Reconstruct decision history"]
    B --> C["Trace actions and recovery attempts"]
    C --> D["Decision report"]
    C --> E["Review tool calls and arguments"]
    F["Request capture · Policy · Human feedback"] --> E
    E --> G["Build and verify SFT datasets"]
    G -.-> H["Planned · Model training and evaluation"]
    H -.-> I["Future agent runs"]
```

- **Replay** reconstructs the history and available tools before each model output. Independent request records let you check what the adapter sent.
- **Evaluation** distinguishes tool errors, step-level feedback, and task outcomes. Reviewers can inspect retries and recovery attempts before assigning credit.
- **Dataset construction** checks permissions, isolates conflicting targets, and keeps related sessions in the same split. Exported rows contain the prompt, tool definitions, and target calls.

SiEvol replayed all 88 [Terminal-Bench 2.1 trajectories from DeepSeek V4 Flash](https://huggingface.co/datasets/openguardrails/terminal-bench-2.1-deepseek-v4-flash-trajectories), covering 5,744 decisions, including 5,656 tool-call decisions.

## Try the DSH plugin locally

Requires DSH 0.3.0-rc.4, Node.js 24.22.3, pnpm 10.27.0 and Python 3.10+ with SQLite. Download the plugin and `SHA256SUMS` from [v0.1.0 Preview](https://github.com/SiMindLabs/SiEvol/releases/tag/v0.1.0). Verify the checksum and run this command in the download directory.

```sh
dsh plugin --profile web add ./simindlabs-sievol-0.1.0.tgz
```

Restart DSH Web and run a task. Use `/sievol` to review the session and `/sievol check` to inspect candidate tool calls. The plugin hashes requests before provider-specific processing. Export requires an explicit tool policy and individual consent. See the [command guide](plugins/dsh/README.md) and [installation tests](docs/trajectory.md#dsh-插件安装验证).

## Offline quick start

Run from the repository root with Python 3.10+. The first example uses only the standard library and requires no model or GPU.

```sh
python3 -m sievol.report examples/recovery.jsonl
```

The report is currently in Chinese. Look for the sequence `4 → 9 → 14 → 19`. For structured JSON, run `python3 -m sievol examples/recovery.jsonl --decisions`.

### Build a sample dataset

Full context replay requires Node.js 24, npm, and Make. The first install needs access to the npm registry or a populated cache.

```sh
make dsh
python3 -m sievol.sft_dataset examples/sft/dataset.json
```

The two synthetic tasks yield one training example and one evaluation example. The command prints a summary. To write and verify the dataset, use a new output directory.

```sh
python3 -m sievol.sft_dataset examples/sft/dataset.json --export local/demo
python3 -m sievol.sft_dataset examples/sft/dataset.json --verify local/demo
```

### Inspect your own session

Save one authorized DSH export per JSONL file. Keep private files under the Git-ignored `local/` directory, outside `local/dsh/`, which `make dsh` rebuilds.

```sh
python3 -m sievol.report local/session.jsonl
python3 -m sievol local/session.jsonl --bad-cases
```

SiEvol reads logs offline without executing recorded commands. A session alone supports analysis. SFT export also requires independent request evidence, task policy, permission, and review. Previews and datasets can contain sensitive text.

## Roadmap

1. Extend replay validation across more tasks and agent runtimes.
2. Measure how well decision reviews identify useful training examples.
3. Train and evaluate models on held-out tasks to test whether learned behavior improves.

## Documentation

Detailed guides are currently in Chinese. Start with [decision trajectories](docs/trajectory.md), [feedback and evaluation](docs/evaluation.md), or [SFT review and export](docs/sft-next-tool-call.md).

For development, install Git and Ruff alongside the replay dependencies. Run `make release-check` to test a clean source snapshot and reproduce the synthetic dataset.

## License

The source in this repository and the basic DSH plugin are licensed under [Apache-2.0](LICENSE).

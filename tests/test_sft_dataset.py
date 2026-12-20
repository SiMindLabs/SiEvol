"""Full-call dataset checks, frozen group isolation and controlled publication."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from sievol.evidence import document_id
from sievol.sft_checks import validate_projection
from sievol.sft_dataset import run, prepare
from sievol.sft_partition import partition
from sievol.sft_sample import compose

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples/sft"


def sample(prompt, argument="a", description="inspect"):
    return dict(
        prompt=[dict(role="user", content=prompt)],
        tools=[dict(name="read", description=description)],
        completion=[
            dict(role="assistant", tool_calls=[dict(name="read", arguments=argument)])
        ],
    )


class ProjectionTests(unittest.TestCase):
    def test_recheck_approved_history_tools_target_and_parallel_order(self):
        calls = [
            dict(
                type="tool-call",
                id=str(i),
                name="read",
                arguments=json.dumps(dict(x=i)),
            )
            for i in range(2)
        ]
        tools = [dict(name="read", description="read", parameters=dict(type="object"))]
        history = [
            dict(role="user", content=[dict(type="text", text="inspect")]),
            dict(role="assistant", content=calls),
        ]
        for i in (1, 0):
            history.append(
                dict(
                    role="tool",
                    toolCallId=str(i),
                    content=[dict(type="text", text=str(i))],
                )
            )
        row = compose(history, tools, calls)
        validate_projection(row, history, tools, calls)
        for change in (
            lambda r: r.update(reward=1),
            lambda r: r["prompt"][0].update(content="future"),
            lambda r: r["prompt"][2].update(tool_call_id="call_0"),
            lambda r: r["tools"][0]["function"].update(description="changed"),
            lambda r: r["completion"][0]["tool_calls"].reverse(),
            lambda r: r["completion"][0]["tool_calls"].pop(),
            lambda r: r["completion"][0]["tool_calls"][0]["function"].update(
                arguments="{}"
            ),
        ):
            changed = deepcopy(row)
            change(changed)
            with self.assertRaises(ValueError):
                validate_projection(changed, history, tools, calls)


class PartitionTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b, self.c, self.d = [document_id(t) for t in "abcd"]
        self.sources = {
            t: dict(
                task=document_id("task" + t), histories=[document_id("history" + t)]
            )
            for t in (self.a, self.b, self.c, self.d)
        }
        self.rows = {(t, 9): sample(t) for t in self.sources}

    def split(self, frozen=None):
        return partition(self.sources, self.rows, 42, 20, frozen)

    def test_same_tool_distinct_arguments_quarantine_all_copies(self):
        self.rows[self.a, 9] = sample("shared")
        self.rows[self.b, 9] = sample("shared")
        self.rows[self.c, 9] = sample("shared", "different")
        _, sides, rejections = self.split()
        self.assertEqual(
            rejections,
            {(t, 9): "conflicting_targets" for t in (self.a, self.b, self.c)},
        )
        self.assertEqual(sides, dict(train=[(self.d, 9)], eval=[]))

    def test_same_input_same_target_keep_first_even_if_read_backwards(self):
        self.rows[self.a, 9] = self.rows[self.b, 9]
        split, sides, rejected = self.split()
        self.assertEqual(rejected, {(max(self.a, self.b), 9): "duplicate_candidate"})
        self.rows = dict(reversed(self.rows.items()))
        self.assertEqual(self.split(), (split, sides, rejected))

    def test_transitive_histories_tasks_and_different_tool_definitions(self):
        a, b, c, d = self.a, self.b, self.c, self.d
        self.rows[a, 9] = sample("same")
        self.rows[b, 9] = sample("same", description="changed")
        self.sources[c]["task"] = self.sources[b]["task"]
        self.sources[d]["histories"].append(self.sources[c]["histories"][0])
        split, sides, rejected = self.split()
        self.assertFalse(rejected)
        self.assertEqual(len(sides["train"]), 4)
        self.assertEqual(set(x["side"] for x in split["sources"].values()), {"train"})

    def test_frozen_holdout_blocks_new_related_sources_even_when_absent(self):
        frozen, sides, _ = self.split()
        held, seq = sides["eval"][0]
        row = self.rows.pop((held, seq))
        self.sources.pop(held)
        new = document_id("new")
        self.sources[new] = dict(task=document_id("other"), histories=[])
        self.rows[new, 4] = row
        lock, allocated, rejected = self.split(frozen)
        self.assertEqual(rejected, {(new, 4): "frozen_eval_overlap"})
        self.assertEqual(allocated["train"], sides["train"])
        self.assertEqual(lock, frozen)
        self.assertFalse(allocated["eval"])

    def test_reject_relabelled_trace_and_broken_locks(self):
        lock, _, _ = self.split()
        self.sources[self.b]["task"] = document_id("changed")
        with self.assertRaisesRegex(ValueError, "changed task"):
            self.split(lock)
        lock["split_id"] = "stale"
        with self.assertRaisesRegex(ValueError, "invalid frozen split"):
            self.split(lock)


@unittest.skipUnless(
    shutil.which("node")
    and (ROOT / "local/dsh/node_modules/@deepseek-ai/dsh-session-store").is_dir(),
    "optional DSH packages unavailable",
)
class ExportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "dataset"
        self.request = self.root / "request.json"
        self.config = json.loads((EX / "dataset.json").read_text())
        for entry in self.config["sessions"]:
            for k, v in entry.items():
                if k != "task_group":
                    entry[k] = Path(v).name
                    shutil.copy(EX / v, self.root / entry[k])
        self.save()

    def save(self):
        self.request.write_text(json.dumps(self.config))

    def test_publication_reproduces_under_reordering_and_traces_every_row(self):
        dry = run(self.request)
        self.assertFalse(self.out.exists())
        self.assertEqual(
            dry["counts"],
            dict(
                sessions=2,
                tasks=2,
                decisions=6,
                built=2,
                train=1,
                eval=1,
                withheld=3,
                excluded=1,
            ),
        )
        self.assertFalse(dry["training_eligible"])
        exported = run(self.request, export=self.out)
        self.config["sessions"].reverse()
        self.save()
        self.assertEqual(run(self.request, verify=self.out), exported)
        manifest = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(manifest["dataset_id"], dry["dataset_id"])
        self.assertEqual(len(manifest["files"]), 6)
        audit = (self.out / "audit/lineage.jsonl").read_text()
        self.assertEqual(len(audit.splitlines()), 2)
        for line in audit.splitlines():
            item = json.loads(line)
            data = (self.out / item["file"]).read_text().splitlines()[item["line"] - 1]
            sample = json.loads(data)
            self.assertEqual(set(sample), {"prompt", "tools", "completion"})
            self.assertEqual(document_id(sample), item["sample_ref"])
            self.assertIn(item["trace_id"], manifest["sources"])
        for marker in (
            "private.py",
            "pytest",
            "Inspect example",
            "inspect-file",
            "bash",
        ):
            self.assertNotIn(marker, audit + json.dumps(dry) + json.dumps(manifest))
        self.assertEqual(
            len((self.out / "audit/exclusions.jsonl").read_text().splitlines()), 4
        )
        self.config.update(seed=700, frozen_split="dataset/audit/split.json")
        self.save()
        report, files = prepare(self.request)
        self.assertEqual(report["split_id"], dry["split_id"])
        for name in ("train.jsonl", "eval.jsonl"):
            self.assertEqual(files[name], (self.out / name).read_bytes())

    def test_tampering_or_existing_directory_never_overwritten(self):
        run(self.request, export=self.out)
        p = self.out / "train.jsonl"
        p.write_text("tampered")
        with self.assertRaisesRegex(ValueError, "verification failed"):
            run(self.request, verify=self.out)
        with self.assertRaisesRegex(ValueError, "already exists"):
            run(self.request, export=self.out)
        self.assertEqual(p.read_text(), "tampered")

    def test_failure_during_readback_leaves_no_partial_output(self):
        before = set(self.root.iterdir())
        with patch(
            "sievol.sft_dataset._verify", side_effect=ValueError("readback failed")
        ):
            with self.assertRaisesRegex(ValueError, "readback failed"):
                run(self.request, export=self.out)
        self.assertEqual(set(self.root.iterdir()), before)

    def test_zero_rows_or_single_group_cannot_publish(self):
        self.config["sessions"] = self.config["sessions"][:1]
        self.save()
        self.assertEqual(run(self.request)["status"], "insufficient_groups")
        with self.assertRaises(ValueError):
            run(self.request, export=self.out)
        del self.config["sessions"][0]["review"]
        self.save()
        self.assertEqual(run(self.request)["status"], "no_samples")
        with self.assertRaises(ValueError):
            run(self.request, export=self.out)
        self.assertFalse(self.out.exists())

    def test_duplicate_trace_or_wrong_evidence_aborts_batch(self):
        self.config["sessions"][1] = deepcopy(self.config["sessions"][0])
        self.save()
        with self.assertRaisesRegex(ValueError, "duplicate trace"):
            run(self.request, export=self.out)
        self.config["sessions"][1]["feedback"] = "next-tool-feedback.json"
        self.save()
        with self.assertRaisesRegex(ValueError, "trace_id mismatch"):
            run(self.request, export=self.out)
        self.assertFalse(self.out.exists())

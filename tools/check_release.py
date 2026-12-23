"""Test a clean source snapshot without installing anything in the working tree."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def snapshot(dest):
    listing = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=ROOT,
    )
    paths = [Path(os.fsdecode(p)) for p in listing.split(b"\0") if p]
    for path in paths:
        src = ROOT / path
        if (
            path.parts[0] in {"local", "artifacts", "data", "dataset", "models"}
            or "node_modules" in path.parts
            or ".sievol" in path.parts
            or path.suffix.lower()
            in {".so", ".pyd", ".dylib", ".tgz", ".sqlite", ".sqlite3"}
            or path.match("*.sqlite*-wal")
            or path.match("*.sqlite*-shm")
            or path.match("*.sqlite*-journal")
            or path.name == ".env"
            or path.name.startswith(".env.")
            or (
                path.suffix == ".jsonl"
                and path.parent
                not in {Path("examples"), Path("examples/sft"), Path("tests/fixtures")}
            )
            or src.is_symlink()
            or not src.is_file()
            or not src.resolve().is_relative_to(ROOT)
        ):
            raise SystemExit(f"Review source entry before testing: {path}")
        (dest / path.parent).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest / path)
    print(f"Testing {len(paths)} Git-visible working files in isolation", flush=True)


def check(dest):
    env = os.environ.copy()
    for name in ("PYTHONPATH", "NODE_PATH"):
        env.pop(name, None)
    env["PYTHONNOUSERSITE"] = "1"

    def run(*args, capture=False):
        return subprocess.run(
            args,
            cwd=dest,
            env=env,
            check=True,
            stdout=subprocess.PIPE if capture else None,
        ).stdout

    def dataset(*args):
        return json.loads(
            run(
                sys.executable,
                "-m",
                "sievol.sft_dataset",
                "examples/sft/dataset.json",
                *args,
                capture=True,
            )
        )

    # This command must work without the optional Node runtime.
    run(
        sys.executable,
        "-m",
        "sievol",
        "examples/recovery.jsonl",
        "--decisions",
        capture=True,
    )
    run("make", "dsh")
    # A saved log alone cannot exercise the current DSH session provider.
    run(
        "npm",
        "ci",
        "--prefix",
        "tests/dsh-live",
        "--ignore-scripts",
        "--no-audit",
        "--no-fund",
    )
    for flags in ((), ("--error-case",)):
        output = run("node", "tests/dsh-live/offline.mjs", *flags, capture=True)
        directory = Path(os.fsdecode(output.splitlines()[0]))
        events = (directory / "session.jsonl").read_text(encoding="utf-8").splitlines()
        errors = [
            event["data"]["message"].get("isError", False)
            for event in map(json.loads, events)
            if event["type"] == "tool/result"
        ]
        comparison = json.loads(
            run("node", "tests/dsh-live/compare.mjs", directory, capture=True)
        )
        if (
            errors != [bool(flags), False, False]
            or comparison["matched"] != 4
            or comparison["limits"]
        ):
            raise SystemExit("Unexpected DSH session or replay mismatch")
    print("DSH replay matches both scripted sessions", flush=True)
    targets = ("sievol", "tests", "tools", "plugins/dsh", "plugins/codex")
    run("ruff", "check", *targets)
    run("ruff", "format", "--check", *targets)
    run(
        sys.executable,
        "-c",
        """
import unittest
suite = unittest.defaultTestLoader.discover("tests")
result = unittest.TextTestRunner().run(suite)
if not result.testsRun or not result.wasSuccessful() or result.skipped:
    raise SystemExit("Release check requires a complete test run without skips")
""",
    )
    initial = dataset()
    exported = dataset("--export", "local/demo")
    verified = dataset("--verify", "local/demo")
    if (
        exported != verified
        or exported != dict(initial, verification="passed")
        or initial["training_eligible"] is not False
        or initial["counts"]["train"] != 1
        or initial["counts"]["eval"] != 1
    ):
        raise SystemExit("Unexpected synthetic dataset result")
    print("Synthetic export and reconstruction match", verified["dataset_id"])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="sievol-check-") as tmp:
        dest = Path(tmp) / "source"
        snapshot(dest)
        check(dest)

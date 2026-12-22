"""Exercise a packed plugin in a clean DSH profile, without using a live provider."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def check(host, engine=None, fallback=None):
    cli = host.resolve() / "node_modules/@deepseek-ai/dsh/lib/bin.js"
    with tempfile.TemporaryDirectory(prefix="SiEvol install ") as tmp:
        temp = Path(tmp)
        env = os.environ.copy()
        for key in ("NODE_PATH", "PYTHONPATH", "SIEVOL_PLUGIN_ENTRY"):
            env.pop(key, None)
        env.update(DSH_HOME=tmp, DSH_NO_UPDATE_CHECK="1", SIEVOL_PYTHON=sys.executable)

        def run(*args):
            subprocess.run(args, cwd=ROOT, env=env, check=True)

        run(
            sys.executable,
            "plugins/dsh/pack.py",
            "--output",
            tmp,
            *(["--engine", engine.resolve()] if engine else []),
        )
        (archive,) = temp.glob("*.tgz")
        with tarfile.open(archive) as bundle:
            manifest = json.load(bundle.extractfile("package/package.json"))
            expected = {
                "package/" + name
                for name in (
                    "index.mjs",
                    "capture.mjs",
                    "runner.py",
                    "reviews.py",
                    "cordis.patch.yml",
                )
            }
            expected.update(
                {
                    "package/package.json",
                    "package/README.md",
                    "package/tools/dsh-context.mjs",
                }
            )
            expected.update(
                "package/sievol/" + name
                for name in (ROOT / "plugins/dsh/modules.txt")
                .read_text(encoding="utf-8")
                .splitlines()
            )
            if engine:
                expected.add("package/sievol/" + engine.name)
                if (
                    manifest.get("os") != [sys.platform]
                    or manifest.get("sievolEngine") != engine.name
                ):
                    raise ValueError("missing native package restrictions")
            elif {"os", "cpu", "sievolEngine"} & manifest.keys():
                raise ValueError("unexpected platform restriction in basic package")
            if sorted(bundle.getnames()) != sorted(expected) or not all(
                f.isfile() for f in bundle
            ):
                raise ValueError("unexpected plugin archive members")
        run("node", cli, "plugin", "--profile", "web", "add", archive)
        installed = temp / "profiles/web/node_modules/@simindlabs/sievol"
        if (installed / "index.mjs").read_bytes() != (
            ROOT / "plugins/dsh/index.mjs"
        ).read_bytes():
            raise ValueError("stale plugin installation")
        test = ("node", "tests/dsh-plugin.mjs", host.resolve(), installed)
        run(*test, *(["--enhanced"] if engine else []))
        env["SIEVOL_PLUGIN_ENTRY"] = str(installed / "index.mjs")
        for flags in ((), ("--error-case",)):
            run("node", "tests/dsh-live/offline.mjs", "--plugin-test", *flags)
        if fallback:
            env["SIEVOL_PYTHON"] = str(fallback)
            run(*test, "--fallback")
        print("Verified", sys.platform, sys.version.split()[0], archive.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=Path, default=ROOT / "local/plugin-dev")
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--fallback", type=Path)
    args = parser.parse_args()
    if args.fallback and not args.engine:
        parser.error("--fallback requires --engine")
    check(args.host, args.engine, args.fallback)

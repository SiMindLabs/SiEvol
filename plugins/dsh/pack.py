"""Pack a self-contained Python source tree with the DSH command entry point."""

import argparse
import json
import platform
import sys
from pathlib import Path
import shutil
import subprocess
import sysconfig
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def pack(destination, engine=None, *, candidate=False):
    if candidate and engine:
        raise ValueError("only the basic package may be a public candidate")
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for name in (
            "package.json",
            "index.mjs",
            "capture.mjs",
            "cordis.patch.yml",
            "runner.py",
            "reviews.py",
            "README.md",
        ):
            shutil.copyfile(HERE / name, stage / name)
        shutil.copyfile(ROOT / "docs/assets/sievol.svg", stage / "icon.svg")
        (stage / "locale").mkdir()
        for lang in ("en", "zh"):
            name = f"locale/{lang}.json"
            shutil.copyfile(HERE / name, stage / name)
        manifest = stage / "package.json"
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
        shutil.copyfile(ROOT / "LICENSE", stage / "LICENSE")
        if engine:
            # The repository license covers the source, not a separately supplied binary.
            metadata.pop("license")
        if candidate:
            metadata.pop("private")
            metadata["publishConfig"] = dict(
                access="public", tag="preview", registry="https://registry.npmjs.org/"
            )
        (stage / "sievol").mkdir()
        for name in (HERE / "modules.txt").read_text(encoding="utf-8").splitlines():
            source = ROOT / "sievol" / name
            if source.name != name or source.suffix != ".py" or source.is_symlink():
                raise ValueError("expected a public Python module")
            shutil.copyfile(source, stage / "sievol" / name)
        if engine:
            if engine.is_symlink() or not engine.is_file():
                raise ValueError("expected a native engine file")
            if engine.name != "_engine" + sysconfig.get_config_var("EXT_SUFFIX"):
                raise ValueError(
                    "expected the local Python extension for this platform"
                )
            shutil.copyfile(engine, stage / "sievol" / engine.name)
            # macOS extension suffixes do not identify CPU architecture.
            optional = subprocess.check_output(
                [
                    sys.executable,
                    "-I",
                    "-S",
                    "-B",
                    "-c",
                    "import sys; sys.path.insert(0, '.'); from sievol.report import _load_engine; "
                    "engine = _load_engine(); assert callable(engine.analyze); "
                    "print('drafts' in getattr(engine, 'CAPABILITIES', ()) and all(callable(getattr(engine, k, None)) for k in ('save_draft', 'read_draft', 'draft_index', 'delete_draft')))",
                ],
                cwd=stage,
            )
            if optional.strip() == b"True":
                metadata["sievolDrafts"] = True
                shutil.copyfile(HERE / "memory.py", stage / "memory.py")
                metadata["files"].append("memory.py")
            cpu = {
                "x86_64": "x64",
                "amd64": "x64",
                "aarch64": "arm64",
                "arm64": "arm64",
            }[platform.machine().lower()]
            metadata.update(os=[sys.platform], cpu=[cpu], sievolEngine=engine.name)
        manifest.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        (stage / "tools").mkdir()
        shutil.copyfile(ROOT / "tools/dsh-context.mjs", stage / "tools/dsh-context.mjs")
        subprocess.run(
            [
                shutil.which("npm") or "npm",
                "pack",
                "--ignore-scripts",
                "--silent",
                "--pack-destination",
                destination,
            ],
            cwd=stage,
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "local/plugins")
    parser.add_argument("--engine", type=Path)
    parser.add_argument(
        "--candidate",
        action="store_true",
        help="stage a basic npm preview for validation only",
    )
    args = parser.parse_args()
    if args.candidate and args.output == ROOT / "local/plugins":
        parser.error("set --output to a separate candidate directory")
    output = args.output
    if args.engine and output == ROOT / "local/plugins":
        output = (
            output
            / f"{sys.platform}-{platform.machine()}-{sys.implementation.cache_tag}"
        )
    pack(output, args.engine, candidate=args.candidate)

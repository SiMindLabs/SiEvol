"""Build the self-contained Codex review skill from public sources only."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CATALOG = Path(".agents/plugins/marketplace.json")
PLUGIN = Path("plugins/codex/bundle")
PROGRAM = PLUGIN / "skills/review/review.pyz"


def _sources():
    modules = (HERE.parent / "dsh/modules.txt").read_text(encoding="utf-8").splitlines()
    sources = {"__main__.py": HERE / "review.py", "LICENSE": ROOT / "LICENSE"}
    for name in [*modules, "codex.py"]:
        src = ROOT / "sievol" / name
        if src.parent != ROOT / "sievol" or src.suffix != ".py":
            raise ValueError("Invalid module path")
        sources[f"sievol/{name}"] = src
    contents = {}
    for name, src in sources.items():
        if src.is_symlink() or not src.resolve().is_relative_to(ROOT):
            raise ValueError("Unexpected source outside the checkout")
        contents[name] = src.read_text(encoding="utf-8").encode("utf-8")
    return contents


def package():
    return _archive(_sources())


def _archive(contents):
    """Keep timestamps and platform bits independent of the checkout."""
    output = BytesIO()
    with ZipFile(output, "w") as archive:
        for name, data in sorted(contents.items()):
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data)
    return output.getvalue()


def submission(destination):
    """Create a review ZIP locally. Never upload or change the Git marketplace."""
    manifest = ".codex-plugin/plugin.json"
    skill = "skills/review/SKILL.md"
    metadata = json.loads((ROOT / PLUGIN / manifest).read_text(encoding="utf-8"))
    interface = json.loads((HERE / "directory.json").read_text(encoding="utf-8"))
    metadata.update(
        author={"name": "SiMindLabs", "url": "https://github.com/SiMindLabs"},
        license="Apache-2.0",
        requires_local_executor=True,
        interface=interface,
    )
    # Python can run a directory containing __main__.py. Ship readable sources
    # without a nested archive and suppress bytecode writes on the user's disk.
    instructions = (ROOT / PLUGIN / skill).read_text(encoding="utf-8")
    if instructions.count("review.pyz") != 1 or instructions.count("python3 -I ") != 1:
        raise ValueError("Check the skill entry point before building the submission")
    instructions = instructions.replace("review.pyz", "scripts").replace(
        "python3 -I ", "python3 -I -B "
    )
    files = {
        manifest: (json.dumps(metadata, indent=2) + "\n").encode(),
        skill: instructions.encode(),
        "assets/sievol.svg": (ROOT / "docs/assets/sievol.svg").read_bytes(),
    }
    source = _sources()
    if _archive(source) != (ROOT / PROGRAM).read_bytes():
        raise ValueError("Refresh the marketplace bundle before submission")
    for name, data in source.items():
        key = name if name == "LICENSE" else f"skills/review/scripts/{name}"
        files[key] = data
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / f"sievol-{metadata['version']}-desktop.zip"
    path.write_bytes(_archive(files))
    return path


def build(destination):
    """Build a standalone test marketplace with the same layout as the Git source."""
    for path in (
        CATALOG,
        PLUGIN / ".codex-plugin/plugin.json",
        PLUGIN / "skills/review/SKILL.md",
    ):
        (destination / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, destination / path)
    (destination / PROGRAM).write_bytes(package())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--submission",
        action="store_true",
        help="Build a local desktop directory submission ZIP",
    )
    mode.add_argument(
        "--refresh", action="store_true", help="Rebuild the repository's review.pyz"
    )
    args = parser.parse_args()
    if args.submission:
        print(submission(ROOT / "local/directory"))
    elif args.refresh:
        (ROOT / PROGRAM).write_bytes(package())
        print(PROGRAM)
    else:
        local = ROOT / "local"
        local.mkdir(exist_ok=True)
        destination = Path(tempfile.mkdtemp(prefix="codex-marketplace-", dir=local))
        build(destination)
        print(destination)

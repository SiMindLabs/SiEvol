"""Build the self-contained Codex review skill from public sources only."""

import argparse
from io import BytesIO
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CATALOG = Path(".agents/plugins/marketplace.json")
PLUGIN = Path("plugins/codex/bundle")
PROGRAM = PLUGIN / "skills/review/review.pyz"


def package():
    """Keep timestamps, platform bits and line endings independent of the checkout."""
    modules = (HERE.parent / "dsh/modules.txt").read_text(encoding="utf-8").splitlines()
    sources = {"__main__.py": HERE / "review.py", "LICENSE": ROOT / "LICENSE"}
    for name in [*modules, "codex.py"]:
        src = ROOT / "sievol" / name
        if src.parent != ROOT / "sievol" or src.suffix != ".py":
            raise ValueError("Invalid module path")
        sources[f"sievol/{name}"] = src
    output = BytesIO()
    with ZipFile(output, "w") as archive:
        for name, src in sorted(sources.items()):
            if src.is_symlink() or not src.resolve().is_relative_to(ROOT):
                raise ValueError("Unexpected source outside the checkout")
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, src.read_text(encoding="utf-8").encode("utf-8"))
    return output.getvalue()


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
    parser.add_argument(
        "--refresh", action="store_true", help="Rebuild the repository's review.pyz"
    )
    if parser.parse_args().refresh:
        (ROOT / PROGRAM).write_bytes(package())
        print(PROGRAM)
    else:
        local = ROOT / "local"
        local.mkdir(exist_ok=True)
        destination = Path(tempfile.mkdtemp(prefix="codex-marketplace-", dir=local))
        build(destination)
        print(destination)

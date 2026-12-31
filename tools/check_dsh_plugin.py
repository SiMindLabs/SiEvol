"""Exercise a packed plugin in a clean DSH profile, without using a live provider."""

import argparse
import base64
import hashlib
import shutil
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def verify_archive(archive, engine=None, candidate=False):
    """Check the final file list and package restrictions before installation."""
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
                "package/LICENSE",
                "package/icon.svg",
                "package/locale/en.json",
                "package/locale/zh.json",
                "package/tools/dsh-context.mjs",
            }
        )
        expected.update(
            "package/sievol/" + name
            for name in (ROOT / "plugins/dsh/modules.txt")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        if candidate:
            if manifest.get("private") is not None or manifest.get("publishConfig") != {
                "access": "public",
                "tag": "preview",
                "registry": "https://registry.npmjs.org/",
            }:
                raise ValueError("invalid npm preview settings")
        elif manifest.get("private") is not True:
            raise ValueError("non-release packages must be private")
        if engine:
            expected.add("package/sievol/" + engine.name)
            if manifest.get("sievolDrafts") is True:
                expected.add("package/memory.py")
            if (
                manifest.get("os") != [sys.platform]
                or manifest.get("sievolEngine") != engine.name
                or bundle.extractfile("package/sievol/" + engine.name).read()
                != engine.read_bytes()
            ):
                raise ValueError("missing native package restrictions")
        elif {"os", "cpu", "sievolEngine", "sievolDrafts"} & manifest.keys():
            raise ValueError("unexpected platform restriction in basic package")
        if sorted(bundle.getnames()) != sorted(expected) or not all(
            f.isfile() for f in bundle
        ):
            raise ValueError("unexpected plugin archive members")
        if manifest.get("license") != (None if engine else "Apache-2.0"):
            raise ValueError("incorrect package license")
        if (
            bundle.extractfile("package/LICENSE").read()
            != (ROOT / "LICENSE").read_bytes()
        ):
            raise ValueError("packaged license differs from repository")
    return manifest, expected


def check(
    host,
    engine=None,
    fallback=None,
    candidate=None,
    registry_file=None,
    *,
    archive=None,
):
    cli = host.resolve() / "node_modules/@deepseek-ai/dsh/lib/bin.js"
    with tempfile.TemporaryDirectory(prefix="SiEvol install ") as tmp:
        temp = Path(tmp)
        env = os.environ.copy()
        for key in ("NODE_PATH", "PYTHONPATH", "SIEVOL_PLUGIN_ENTRY"):
            env.pop(key, None)
        env.update(DSH_HOME=tmp, DSH_NO_UPDATE_CHECK="1", SIEVOL_PYTHON=sys.executable)

        def run(*args, capture=False):
            return subprocess.run(
                args,
                cwd=ROOT,
                env=env,
                check=True,
                stdout=subprocess.PIPE if capture else None,
            ).stdout

        if archive is None:
            run(
                sys.executable,
                "plugins/dsh/pack.py",
                "--output",
                tmp,
                *(["--engine", engine.resolve()] if engine else []),
                *(["--candidate"] if candidate else []),
            )
            (archive,) = temp.glob("*.tgz")
        else:
            if candidate or registry_file:
                raise ValueError("cannot use an existing archive for a public preview")
            archive = archive.resolve()
        manifest, expected = verify_archive(archive, engine, candidate)
        for profile in ("tui", "web"):
            run("node", cli, "plugin", "--profile", profile, "add", archive)
            installed = temp / "profiles" / profile / "node_modules/@simindlabs/sievol"
            package = json.loads((installed / "package.json").read_bytes())
            if package["version"] != manifest["version"]:
                raise ValueError(f"stale {profile} plugin version")
            with tarfile.open(archive) as bundle:
                for name in expected - {"package/package.json"}:
                    path = installed / name.removeprefix("package/")
                    if path.read_bytes() != bundle.extractfile(name).read():
                        raise ValueError(f"stale {profile} plugin file: {name}")
            test = ("node", "tests/dsh-plugin.mjs", host.resolve(), installed)
            run(*test, *(["--enhanced"] if engine else []))
        env["SIEVOL_PLUGIN_ENTRY"] = str(installed / "index.mjs")
        for flags in ((), ("--error-case",)):
            run("node", "tests/dsh-live/offline.mjs", "--plugin-test", *flags)
        if fallback:
            env["SIEVOL_PYTHON"] = str(fallback)
            run(*test, "--fallback")
        if candidate:
            details = json.loads(
                run(
                    shutil.which("npm") or "npm",
                    "publish",
                    "--dry-run",
                    "--offline",
                    "--ignore-scripts",
                    "--json",
                    "--access",
                    "public",
                    "--tag",
                    "preview",
                    archive,
                    capture=True,
                )
            )
            # Newer npm versions key the dry-run report by package name.
            details = details.get(manifest["name"], details)
            payload = archive.read_bytes()
            integrity = (
                "sha512-" + base64.b64encode(hashlib.sha512(payload).digest()).decode()
            )
            if (
                details["name"] != manifest["name"]
                or details["version"] != manifest["version"]
                or details["integrity"] != integrity
                or details["filename"] != archive.name
            ):
                raise ValueError("npm preview does not match the tested archive")
            listing = run(
                "node",
                "tools/dsh-market.mjs",
                host.resolve(),
                installed,
                integrity,
                *([registry_file.resolve()] if registry_file else []),
                capture=True,
            )
            candidate.mkdir(parents=True, exist_ok=True)
            (candidate / archive.name).write_bytes(payload)
            (candidate / "SHA256SUMS").write_text(
                hashlib.sha256(payload).hexdigest() + "  " + archive.name + "\n",
                encoding="ascii",
            )
            (
                candidate / ("index.json" if registry_file else "index.template.json")
            ).write_bytes(listing)
            print("Checked npm preview and DSH index:", candidate)
        print("Verified", sys.platform, sys.version.split()[0], archive.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=Path, default=ROOT / "local/plugin-dev")
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--fallback", type=Path)
    parser.add_argument(
        "--candidate",
        type=Path,
        help="save the verified basic preview and index template in this directory",
    )
    parser.add_argument(
        "--registry-file",
        type=Path,
        help="npm registry metadata for a published candidate",
    )
    args = parser.parse_args()
    if args.engine and args.candidate:
        parser.error("enhanced builds cannot be npm candidates")
    if args.registry_file and not args.candidate:
        parser.error("--registry-file requires --candidate")
    if args.fallback and not args.engine:
        parser.error("--fallback requires --engine")
    check(args.host, args.engine, args.fallback, args.candidate, args.registry_file)

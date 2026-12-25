"""Exercise the packaged skill in isolation without using personal Codex data."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from xml.etree import ElementTree
from zipfile import ZipFile

from plugins.codex.pack import CATALOG, PLUGIN, PROGRAM, ROOT, build, submission


class CodexPluginTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="codex plugin ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        build(self.root)
        self.plugin = self.root / PLUGIN
        self.program = self.root / PROGRAM
        self.thread = "01234567-1234-1234-1234-0123456789ab"
        self.home = self.root / "home"
        self.session = (
            self.home / "sessions/2026/01/01" / f"rollout-test-{self.thread}.jsonl"
        )
        self.session.parent.mkdir(parents=True)
        events = [
            dict(
                type="function_call",
                name="exec_command",
                arguments='{"cmd":"echo private"}',
            ),
            dict(type="function_call_output", output="private"),
        ]
        self.session.write_text(
            "".join(
                json.dumps(dict(type="response_item", payload=dict(call_id="a", **e)))
                + "\n"
                for e in events
            )
        )

    def invoke(self, *args, thread=None):
        env = dict(
            os.environ,
            CODEX_HOME=str(self.home),
            CODEX_THREAD_ID=self.thread if thread is None else thread,
        )
        return subprocess.run(
            [sys.executable, "-I", "-X", "utf8", self.program, *args],
            cwd=self.home,
            env=env,
            capture_output=True,
            encoding="utf-8",
            timeout=15,
        )

    def test_plugin_versions_match(self):
        codex = json.loads((self.plugin / ".codex-plugin/plugin.json").read_bytes())
        dsh = json.loads((ROOT / "plugins/dsh/package.json").read_bytes())
        self.assertEqual(codex["version"], dsh["version"])

    def test_git_marketplace_matches_public_sources(self):
        catalog = json.loads((ROOT / CATALOG).read_text(encoding="utf-8"))
        self.assertEqual(catalog["name"], "simindlabs")
        entry = next(p for p in catalog["plugins"] if p["name"] == "sievol")
        self.assertEqual(
            entry["source"], {"source": "local", "path": "./plugins/codex/bundle"}
        )
        self.assertEqual(entry["policy"]["installation"], "AVAILABLE")
        self.assertEqual(
            sha256((ROOT / PROGRAM).read_bytes()).hexdigest(),
            sha256(self.program.read_bytes()).hexdigest(),
            "Run python3 plugins/codex/pack.py --refresh after changing bundled sources.",
        )
        expected = {
            ".codex-plugin/plugin.json",
            "skills/review/SKILL.md",
            "skills/review/review.pyz",
        }
        self.assertEqual(
            {
                p.relative_to(ROOT / PLUGIN).as_posix()
                for p in (ROOT / PLUGIN).rglob("*")
                if p.is_file() and p.name != ".DS_Store"
            },
            expected,
        )

    def test_installed_layout_and_report(self):
        entry = json.loads((self.root / CATALOG).read_text())["plugins"][0]
        self.assertEqual(self.root / entry["source"]["path"], self.plugin)
        self.assertEqual(
            json.loads((self.plugin / ".codex-plugin/plugin.json").read_text())["name"],
            entry["name"],
        )
        self.assertTrue(self.program.with_name("SKILL.md").is_file())
        with ZipFile(self.program) as archive:
            self.assertTrue(
                all(
                    n in {"__main__.py", "LICENSE"}
                    or (n.startswith("sievol/") and n.endswith(".py"))
                    for n in archive.namelist()
                )
            )
        instructions = self.program.with_name("SKILL.md").read_text(encoding="utf-8")
        self.assertIn("python3 -I -X utf8 ", instructions)
        self.assertIn("On Windows, use `python`", instructions)
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("已匹配 1 条返回", result.stdout)
        self.assertIn("没有可核对的命令退出码", result.stdout)
        self.assertIn("不支持样本准入、授权或导出", result.stdout)
        self.assertNotIn("/sievol check", result.stdout)
        self.assertNotIn("private", result.stdout)
        self.assertEqual(
            self.invoke("--", self.session, thread="").stdout, result.stdout
        )

    def test_desktop_submission_runs_the_public_sources(self):
        archive = submission(self.root / "directory")
        extracted = self.root / "unpacked"
        with ZipFile(archive) as package, ZipFile(self.program) as public:
            manifest = json.loads(package.read(".codex-plugin/plugin.json"))
            self.assertIs(manifest["requires_local_executor"], True)
            self.assertEqual(manifest["name"], "sievol")
            self.assertNotIn("mcpServers", manifest)
            interface = manifest["interface"]
            self.assertEqual(manifest["author"]["name"], interface["developerName"])
            self.assertLessEqual(len(interface["shortDescription"]), 30)
            self.assertTrue(
                interface["privacyPolicyURL"].endswith("/docs/codex-privacy.md")
            )
            self.assertTrue((ROOT / "docs/codex-privacy.md").is_file())
            for field in ("logo", "composerIcon"):
                icon = package.read(interface[field].removeprefix("./"))
                _, _, w, h = map(
                    float, ElementTree.fromstring(icon).attrib["viewBox"].split()
                )
                self.assertEqual(w, h)
                self.assertGreaterEqual(w, 48)
            expected = {
                ".codex-plugin/plugin.json",
                "assets/sievol.svg",
                "skills/review/SKILL.md",
            }
            for name in public.namelist():
                key = name if name == "LICENSE" else "skills/review/scripts/" + name
                expected.add(key)
                self.assertEqual(package.read(key), public.read(name))
            self.assertCountEqual(package.namelist(), expected)
            package.extractall(extracted)
        skill = extracted / "skills/review"
        self.assertIn(
            "python3 -I -B -X utf8", (skill / "SKILL.md").read_text(encoding="utf-8")
        )
        reference = self.invoke()
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-X", "utf8", skill / "scripts", self.session],
            cwd=self.home,
            encoding="utf-8",
            capture_output=True,
            timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, reference.stdout)
        self.assertNotIn("private", result.stdout)
        self.assertFalse(list(extracted.rglob("*.pyc")))

    def test_read_only_path_and_detail(self):
        text = self.invoke("--path").stdout
        self.assertIn("查看决策 0", text)
        result = self.invoke("--decision", "0", "--", self.session)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("缺少启动记录", result.stdout)
        self.assertNotIn("private", result.stdout)
        self.assertNotIn("/sievol", result.stdout)
        for args in [
            ("--decision", "1"),
            ("--page", "2"),
            ("--path", "--page", "0"),
            ("--decision", "0", "--path"),
        ]:
            result = self.invoke(*args)
            self.assertEqual(result.returncode, 2)
            self.assertNotIn("Traceback", result.stderr)

    def test_help_does_not_need_a_session(self):
        result = self.invoke("--help", thread="")
        self.assertEqual(result.returncode, 0)
        self.assertIn("Read-only review", result.stdout)

    def test_unmatched_request_is_not_a_success(self):
        self.session.write_text(self.session.read_text().splitlines()[0])
        report = self.invoke().stdout
        self.assertIn("已匹配 0 条返回，1 个请求未见返回", report)
        self.assertNotIn("发现 0 个异常信号", report)

    def test_empty_session(self):
        self.session.write_text(json.dumps(dict(type="session_meta", payload={})))
        report = self.invoke().stdout
        self.assertIn("还没有可复盘", report)
        self.assertNotIn("## 决策路径", report)

    def test_no_fallback_or_guessing(self):
        for thread in ("", "*", self.thread[::-1]):
            self.assertEqual(self.invoke(thread=thread).returncode, 2)
        duplicate = self.session.with_name(f"rollout-other-{self.thread}.jsonl")
        duplicate.write_text(self.session.read_text())
        self.assertEqual(self.invoke().returncode, 2)
        self.assertEqual(self.invoke(self.session).returncode, 0)
        self.assertEqual(self.invoke(self.home).returncode, 2)

    def test_compressed_rollout_fails_without_exposing_input_or_stack(self):
        path = self.session.with_suffix(".jsonl.zst")
        path.write_bytes(b"private invalid data")
        result = self.invoke(path)
        self.assertEqual(result.returncode, 2)
        self.assertFalse(result.stdout)
        self.assertNotIn("Traceback", result.stderr)
        self.assertNotIn("private", result.stderr)
        try:
            from compression import zstd
        except ImportError:
            self.assertIn("Python 3.14+", result.stderr)
            return
        self.assertIn("Invalid or incomplete", result.stderr)
        compressed = zstd.compress(self.session.read_bytes())
        path.write_bytes(compressed)
        self.assertEqual(self.invoke(path).stdout, self.invoke(self.session).stdout)
        path.write_bytes(compressed[:-1])
        result = self.invoke(path)
        self.assertEqual(result.returncode, 2)
        self.assertFalse(result.stdout)
        self.assertNotIn("Traceback", result.stderr)

    def test_corrupt_rollout_does_not_print_input(self):
        self.session.write_text("private")
        result = self.invoke()
        self.assertEqual(result.returncode, 2)
        self.assertNotIn("private", result.stderr)
        self.assertFalse(result.stdout)

"""Static hints from a restricted Bash grammar. Never expand or run user input."""

import ast
import hashlib
import re
import shlex
import warnings

from .evidence import digest
from .semantics import ActionPart, FileHint, Intent, MatchKey

# Keep quoted words separate from shell operators. Unsupported control flow
# invalidates the parse rather than turning arbitrary script text into commands.
_TOKEN = re.compile(
    r"""(?P<space>[ \t\r]+)|(?P<comment>\#[^\n]*)"""
    r"""|(?P<op>&&|\|\||\||;|\n)"""
    r"""|(?P<redirect>2>&1|[12]?>>?|<<-?|<)"""
    r"""|(?P<word>(?:[^\s'"\\&|;<>()`]+|'[^']*'|"(?:[^"\\]|\\.)*"|\\[^\n])+)"""
)
_ASSIGN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
_CONNECTOR = {
    "&&": "on_success",
    "||": "on_failure",
    "|": "pipe",
    ";": "sequence",
    "\n": "sequence",
}
_PYTHON = re.compile(r"python(?:3(?:\.\d+)?)?")
_CONTROL = {
    "if",
    "then",
    "else",
    "elif",
    "fi",
    "while",
    "until",
    "for",
    "do",
    "done",
    "case",
    "esac",
    "function",
    "{",
    "}",
    "!",
}


def _commands(text):
    """Yield argv, stdout redirection, optional stdin body and pipeline position."""
    pos = 0
    argv = []
    redirect = delimiter = body = None
    writes = strip_tabs = False
    redirects = []
    connector = "entry"
    while pos < len(text):
        match = _TOKEN.match(text, pos)
        if not match:
            raise ValueError
        pos = match.end()
        token, kind = match.group(), match.lastgroup
        if kind in ("space", "comment"):
            continue
        if kind == "redirect":
            if (
                redirect
                or (token == "2>&1" and not argv)
                or (delimiter and token.startswith("<"))
            ):
                raise ValueError
            if token != "2>&1":
                redirect = token
            continue
        if kind == "word":
            if "$(" in token or "`" in token or "\n" in token:
                raise ValueError
            word = shlex.split(token)[0] if any(c in token for c in "'\"\\") else token
            if redirect:
                if redirect.startswith("<<"):
                    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", word):
                        raise ValueError
                    delimiter, strip_tabs = word, redirect == "<<-"
                elif (
                    ">" in redirect
                    and word != "/dev/null"
                    and not redirect.startswith("2")
                ):
                    writes = True
                    redirects.append(("write", "bash.redirect", word))
                elif redirect == "<":
                    redirects.append(("read", "bash.stdin", word))
                redirect = None
            elif not argv and _ASSIGN.match(word):
                continue
            else:
                if not argv and (word in _CONTROL or "$" in word):
                    raise ValueError
                argv.append(word)
            continue
        if redirect:
            raise ValueError
        if not argv:
            if token == "\n" and not delimiter and not writes:
                continue
            raise ValueError
        if delimiter:
            if token != "\n":
                raise ValueError
            start = pos
            while pos < len(text):
                end = text.find("\n", pos)
                end = len(text) if end < 0 else end
                line = text[pos:end]
                if (line.lstrip("\t") if strip_tabs else line) == delimiter:
                    body = text[start:pos]
                    pos = end + 1
                    break
                pos = end + 1
            else:
                raise ValueError
        yield argv, writes, body, connector, redirects
        redirects = []
        argv, writes, delimiter, body = [], False, None, None
        connector = _CONNECTOR[token]
    if redirect or delimiter or (connector not in ("entry", "sequence") and not argv):
        raise ValueError
    if argv:
        yield argv, writes, None, connector, redirects


def _python_signals(code, files):
    """Only inspect syntax. A call site or assertion does not establish an outcome."""
    if not code or len(code) > 32768:
        return []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        return []
    signals = []
    pending = [tree]
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        pending.extend(reversed(list(ast.iter_child_nodes(node))))
        if isinstance(node, ast.Assert):
            signals.append(("verify", "python.assert"))
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if isinstance(fn, ast.Attribute):
            obj = fn.value
            if (
                fn.attr in ("write_text", "write_bytes", "read_text", "read_bytes")
                and isinstance(obj, ast.Call)
                and isinstance(obj.func, ast.Name)
                and obj.func.id == "Path"
                and len(obj.args) == 1
                and isinstance(obj.args[0], ast.Constant)
            ):
                files.append(
                    (
                        "write" if fn.attr.startswith("write") else "read",
                        "python.path",
                        obj.args[0].value,
                    )
                )
            if fn.attr in ("write_text", "write_bytes"):
                signals.append(("modify", "python.path_write"))
            if fn.attr in ("read_text", "read_bytes"):
                signals.append(("inspect", "python.path_read"))
        if isinstance(fn, ast.Name) and fn.id == "open" and node.args:
            mode = (
                node.args[1]
                if len(node.args) > 1
                else next((kw.value for kw in node.keywords if kw.arg == "mode"), None)
            )
            if isinstance(node.args[0], ast.Starred) or any(
                kw.arg is None for kw in node.keywords
            ):
                continue
            if mode is None:
                mode = ast.Constant(value="r")
            if isinstance(mode, ast.Constant) and isinstance(mode.value, str):
                if re.fullmatch(r"[rwax][bt]?\+?|[rwax]\+[bt]", mode.value):
                    if mode.value.startswith("r") or "+" in mode.value:
                        signals.append(("inspect", "python.open_read"))
                        if isinstance(node.args[0], ast.Constant):
                            files.append(("read", "python.open", node.args[0].value))
                    if not mode.value.startswith("r") or "+" in mode.value:
                        signals.append(("modify", "python.open_write"))
                        if isinstance(node.args[0], ast.Constant):
                            files.append(("write", "python.open", node.args[0].value))
    return list(dict.fromkeys(signals))


def _operands(cmd, args):
    """Only handle known operand positions, never guess from arbitrary strings."""
    if args[:1] == ["--"]:
        args = args[1:]
    if cmd in ("cat", "wc", "stat", "nl", "head", "tail"):
        if cmd in ("head", "tail") and args:
            if re.fullmatch(r"-[0-9]+", args[0]):
                args = args[1:]
            elif len(args) > 1 and args[0] in ("-n", "-c") and args[1].isdigit():
                args = args[2:]
        if not any(a.startswith("-") for a in args):
            for a in args:
                yield "read", "bash.file_input", a
    elif (
        cmd == "sed"
        and len(args) == 3
        and args[0] == "-n"
        and re.fullmatch(r"[0-9]+(?:,[0-9$]+)?p", args[1])
    ):
        yield "read", "bash.sed_range", args[2]
    elif cmd == "touch" and len(args) == 1:
        yield "write", "bash.touch", args[0]
    elif cmd == "cp" and len(args) == 2 and not any(a.startswith("-") for a in args):
        yield "read", "bash.copy_source", args[0]
        yield "destination", "bash.copy_target", args[1]
    elif _PYTHON.fullmatch(cmd) and args and args[0].endswith(".py"):
        yield "run", "python.script", args[0]


def _file_hints(index, files):
    for access, rule, path in files:
        if (
            not isinstance(path, str)
            or not re.fullmatch(r"[a-zA-Z0-9_./+@ -]{1,1024}", path)
            or path.startswith(("-", "/dev/", "/proc/", "/sys/"))
            or path.endswith("/")
            or "//" in path
            or ".." in path.split("/")
            or "." in path.split("/")[1:]
            or path == "."
        ):
            continue
        yield FileHint(
            index,
            access,
            rule,
            path.startswith("/"),
            hashlib.sha256(path.encode()).digest(),
        )


def _classify(argv, writes, body, piped, files):
    # Only unwrap literal, well understood prefixes. Never descend into eval or bash -c.
    if len(argv) >= 3 and argv[0] == "timeout" and re.fullmatch(r"\d+[smhd]?", argv[1]):
        argv = argv[2:]
    cmd, *args = argv
    sub = args[0] if args else ""
    files.extend(_operands(cmd, args))
    if cmd == "cd":
        return []
    if sub in ("--version", "--help") and cmd in (
        "pytest",
        "ruff",
        "gcc",
        "clang",
        "make",
        "cmake",
        "pip",
        "npm",
        "cargo",
        "go",
    ):
        return [("inspect", "bash.help")]
    if cmd in ("ls", "pwd", "tree", "which", "whoami", "uname", "df", "du") or (
        cmd == "command" and sub == "-v"
    ):
        return [("explore", "bash.environment")]
    if cmd == "find":
        if set(args).intersection({"-exec", "-execdir", "-ok", "-okdir"}):
            return [("execute", "bash.find_exec")]
        if "-delete" in args:
            return [("modify", "bash.find_delete")]
        return [("search", "bash.find")]
    if cmd in ("rg", "grep", "egrep", "fgrep", "fd", "ag") or (
        cmd == "git" and sub == "grep"
    ):
        return [("search", "bash.search")]
    if cmd in ("sed", "perl") and any(
        re.match(r"^-[a-zA-Z]*i|^--in-place", a) for a in args
    ):
        return [("modify", "bash.in_place")]
    if cmd in ("head", "tail", "wc", "sort", "uniq", "cut", "tr", "nl") and piped:
        return []
    if cmd in (
        "cat",
        "head",
        "tail",
        "wc",
        "nl",
        "file",
        "stat",
        "less",
        "strings",
        "readlink",
    ) or (cmd == "sed" and "-n" in args):
        if cmd == "cat" and (body is not None or (writes and not args)):
            return [] if writes else [("execute", "bash.literal_input")]
        return [("inspect", "bash.inspect")]
    if cmd in (
        "cp",
        "mv",
        "rm",
        "mkdir",
        "rmdir",
        "touch",
        "ln",
        "chmod",
        "chown",
        "tee",
        "patch",
        "apply_patch",
    ):
        return [("modify", "bash.filesystem")]
    if cmd == "git" and sub in ("diff", "status", "show", "log", "ls-files", "blame"):
        return [("inspect", "bash.git_inspect")]
    if cmd in (
        "ps",
        "lsof",
        "strace",
        "gdb",
        "lldb",
        "journalctl",
        "dmesg",
        "ss",
        "free",
    ):
        return [("diagnose", "bash.diagnostic")]
    if cmd == "ruff" and sub == "format" and "--check" not in args:
        return [("modify", "bash.format")]
    if (
        cmd in ("pytest", "ctest", "tox", "mypy", "eslint")
        or (cmd == "ruff" and sub in ("check", "format"))
        or (
            cmd in ("npm", "yarn", "pnpm", "cargo", "go", "make")
            and sub in ("test", "check", "lint")
        )
        or (cmd == "npm" and args[:2] in (["run", "test"], ["run", "lint"]))
    ):
        return [("verify", "bash.check")]
    if cmd in (
        "pip",
        "pip3",
        "apt",
        "apt-get",
        "yum",
        "dnf",
        "npm",
        "yarn",
        "pnpm",
    ) and sub in ("install", "add", "ci"):
        return [("install", "bash.install")]
    if cmd in (
        "gcc",
        "g++",
        "cc",
        "clang",
        "clang++",
        "cmake",
        "make",
        "ninja",
        "javac",
    ) or (
        cmd in ("cargo", "go", "npm", "yarn", "pnpm")
        and (sub == "build" or args[:2] == ["run", "build"])
    ):
        return [("build", "bash.build")]
    if _PYTHON.fullmatch(cmd):
        if sub == "-m" and len(args) > 1:
            if args[1] in ("pytest", "unittest", "compileall", "py_compile"):
                return [("verify", "python.check")]
            if args[1:3] == ["pip", "install"]:
                return [("install", "python.install")]
        code = body if sub in ("", "-") else None
        if sub == "-c" and len(args) > 1:
            code = args[1]
        return _python_signals(code, files) or [("execute", "bash.python")]
    if writes and cmd in ("echo", "printf"):
        return []
    return [("execute", "bash.other")]


def bash_match(args, *, command_field="command"):
    """Preserve all execution options when comparing commands and test scopes."""
    command = args.get(command_field)
    if not isinstance(command, str):
        return None
    test_key = None
    if comparable_test(command):
        # Only the trailing display count can differ, never the test selectors.
        normalized = re.sub(
            r"\|[ \t]*tail[ \t]+-(?:n[ \t]+)?[0-9]+[ \t]*\Z", "|tail", command
        )
        test_key = digest({**args, command_field: normalized})
    return MatchKey(None, digest(args), opaque=True, test_key=test_key, is_shell=True)


def bash_intent(command, *, rule_prefix="bash"):
    parts = []
    hints = []
    program_key = None
    try:
        if not isinstance(command, str) or len(command) > 65536 or "\0" in command:
            raise ValueError
        for index, (argv, writes, body, connector, files) in enumerate(
            _commands(command)
        ):
            if index >= 128:
                raise ValueError
            # Keep only equality evidence for a single literal executable.
            program_key = (
                hashlib.sha256(argv[0].encode("utf-8", "surrogatepass")).digest()
                if index == 0 and re.fullmatch(r"[a-zA-Z0-9_./+-]+", argv[0])
                else None
            )
            signals = _classify(argv, writes, body, connector == "pipe", files)
            hints.extend(_file_hints(index, files))
            if len(hints) > 128:
                raise ValueError
            if writes:
                signals.append(("modify", "bash.redirect"))
            parts.extend(
                ActionPart(kind, rule, index, connector) for kind, rule in signals
            )
    except ValueError:
        hints = []
        program_key = None
        parts = [ActionPart("unknown", "bash.unsupported", None)]
    if not parts:
        parts = [ActionPart("execute", "bash.other", None)]
    kinds = {part.kind for part in parts}
    role = "execute"
    if kinds == {"unknown"}:
        role = "unknown"
    elif kinds <= {"explore", "inspect", "search"}:
        role = "explore"
    elif kinds == {"verify"}:
        role = "verify"
    elif kinds == {"diagnose"}:
        role = "diagnose"
    rule = f"{rule_prefix}.test_command" if role == "verify" else f"{rule_prefix}.shell"
    return Intent(
        "execute", role, "unknown", rule, tuple(parts), tuple(hints), program_key
    )


def requests_pytest(command):
    """Only accept a literal runner, never a mention in arguments or file text."""
    if not isinstance(command, str) or len(command) > 65536 or "pytest" not in command:
        return False
    found = False
    try:
        for index, (argv, *_) in enumerate(_commands(command)):
            if index >= 128:
                return False
            if (
                len(argv) >= 3
                and argv[0] == "timeout"
                and re.fullmatch(r"[0-9]+[smhd]?", argv[1])
            ):
                argv = argv[2:]
            if argv[0] == "pytest" or (
                _PYTHON.fullmatch(argv[0]) and argv[1:3] == ["-m", "pytest"]
            ):
                found = True
    except ValueError:
        return False
    return found


def comparable_test(command):
    """One literal pytest invocation, optionally scoped by cd and filtered by tail."""
    if not isinstance(command, str) or len(command) > 65536 or "pytest" not in command:
        return False
    if any(ch in command.replace("2>&1", "") for ch in "<>$#\\"):
        return False
    try:
        parts = []
        for argv, writes, body, connector, files in _commands(command):
            if len(parts) >= 3 or writes or body is not None or files:
                return False
            parts.append((argv, connector))
    except ValueError:
        return False
    if not parts:
        return False
    argv, connector = parts.pop(0)
    if argv[0] == "cd":
        if len(argv) != 2 or not parts:
            return False
        argv, connector = parts.pop(0)
        if connector != "on_success":
            return False
    if not (
        argv[0] == "pytest"
        or (_PYTHON.fullmatch(argv[0]) and argv[1:3] == ["-m", "pytest"])
    ):
        return False
    if not parts:
        return True
    tail, connector = parts[0]
    return (
        len(parts) == 1
        and connector == "pipe"
        and tail[0] == "tail"
        and (
            len(tail) == 1
            or (len(tail) == 2 and re.fullmatch(r"-[0-9]+", tail[1]) is not None)
            or (len(tail) == 3 and tail[1] == "-n" and tail[2].isdigit())
        )
    )

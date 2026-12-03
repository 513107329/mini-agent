"""执行白名单内的 shell 命令：超时、输出截断，非零退出码也返回 stdout/stderr。

ls / cat / grep 用 Python 实现：不依赖外部可执行文件，通配符由 Python 展开，跨平台一致。
python / git 通过 subprocess 调用本机程序。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import glob
from pathlib import Path
import re
import shlex
import subprocess
from typing import Any, Callable
from dotenv import load_dotenv

# from tools.tool import (
#     BaseTool,
#     ToolMetadata,
#     ToolParameter,
#     ToolParameterType,
# )
# from utils.file import ask_for_dangerous_operation, ask_yes_no, resolve_in_project

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROTECTED_SHELL_COMMANDS = ["ls", "cat", "grep", "python", "git"]
# 拼接/重定向符号一律拒绝，避免借白名单命令串接其它命令
FORBIDDEN_TOKENS = (";", "&", "|", "`", "$(", ">", "<", "\n")
SHELL_TIMEOUT_SECONDS = 60
MAX_OUTPUT_CHARS = 10 * 1024

CommandResult = tuple[int, str, str]  # (退出码, stdout, stderr)


def _truncate(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    return text[:MAX_OUTPUT_CHARS] + "\n...（输出过长，已截断）"


def _format_result(returncode: int, stdout: str, stderr: str) -> str:
    # 非零退出码属于正常结果：把退出码和两路输出一起交给模型判断
    return (
        f"退出码: {returncode}\n"
        f"[stdout]\n{_truncate(stdout)}\n"
        f"[stderr]\n{_truncate(stderr)}"
    )


def _inside_project(path: str) -> Path:
    """解析为项目内路径（不要求存在）；越界则抛出 ValueError。"""
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    resolved = candidate.resolve()
    if not resolved.is_relative_to(PROJECT_ROOT):
        raise ValueError(f"路径不在项目目录内: {path}")
    return resolved


def _expand(arg: str) -> list[str]:
    """展开通配符（相对项目根目录）；没有匹配时保留原文，由后续步骤报错。"""
    if any(ch in arg for ch in "*?["):
        matches = sorted(glob.glob(arg, root_dir=PROJECT_ROOT, recursive=True))
        return matches or [arg]
    return [arg]


def _is_option(arg: str) -> bool:
    return arg.startswith("-") and len(arg) > 1


def _ls(args: list[str]) -> CommandResult:
    long_fmt = any(_is_option(a) and "l" in a[1:] for a in args)
    raw_targets = [a for a in args if not _is_option(a)] or ["."]

    out: list[str] = []
    errs: list[str] = []
    returncode = 0
    for target in (t for raw in raw_targets for t in _expand(raw)):
        try:
            path = _inside_project(target)
        except ValueError as e:
            errs.append(f"ls: {e}")
            returncode = 2
            continue
        if not path.exists():
            errs.append(f"ls: 无法访问 '{target}': 没有那个文件或目录")
            returncode = 2
            continue

        if path.is_dir():
            entries = sorted(path.iterdir(), key=lambda p: p.name.lower())
            pairs = [(p.name, p) for p in entries]
        else:
            pairs = [(target, path)]

        for display, entry in pairs:
            name = display + ("/" if entry.is_dir() else "")
            if long_fmt:
                kind = "d" if entry.is_dir() else "-"
                out.append(f"{kind} {entry.stat().st_size:>10} {name}")
            else:
                out.append(name)

    return returncode, "\n".join(out), "\n".join(errs)


def _cat(args: list[str]) -> CommandResult:
    raw_targets = [a for a in args if not _is_option(a)]
    if not raw_targets:
        return 1, "", "cat: 缺少文件参数"

    out: list[str] = []
    errs: list[str] = []
    returncode = 0
    for target in (t for raw in raw_targets for t in _expand(raw)):
        try:
            path = _inside_project(target)
            if not path.is_file():
                raise ValueError("不是文件或不存在")
            out.append(path.read_text(encoding="utf-8", errors="replace"))
        except (ValueError, OSError) as e:
            errs.append(f"cat: {target}: {e}")
            returncode = 1
    return returncode, "".join(out), "\n".join(errs)


def _grep(args: list[str]) -> CommandResult:
    opts = "".join(a[1:] for a in args if _is_option(a))
    positional = [a for a in args if not _is_option(a)]
    if not positional:
        return 2, "", "grep: 缺少 pattern"

    pattern_text, raw_files = positional[0], positional[1:]
    try:
        regex = re.compile(pattern_text, re.IGNORECASE if "i" in opts else 0)
    except re.error as e:
        return 2, "", f"grep: 无效的正则: {e}"

    recursive = "r" in opts
    show_lineno = "n" in opts

    targets = [t for raw in raw_files for t in _expand(raw)]
    if not targets:
        if not recursive:
            return 2, "", "grep: 缺少文件参数"
        targets = ["."]

    matches: list[str] = []
    errs: list[str] = []
    for target in targets:
        try:
            path = _inside_project(target)
        except ValueError as e:
            errs.append(f"grep: {e}")
            continue

        if path.is_dir():
            if not recursive:
                errs.append(f"grep: {target}: 是一个目录")
                continue
            candidates = sorted(path.rglob("*"))
        elif path.is_file():
            candidates = [path]
        else:
            errs.append(f"grep: {target}: 没有那个文件或目录")
            continue

        for file_path in candidates:
            if not file_path.is_file():
                continue
            # rglob 可能经过符号链接跳到项目外，逐个文件再校验一次
            if not file_path.resolve().is_relative_to(PROJECT_ROOT):
                continue
            rel = file_path.relative_to(PROJECT_ROOT).as_posix()
            try:
                lines = file_path.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()
            except OSError as e:
                errs.append(f"grep: {rel}: {e}")
                continue
            for idx, line in enumerate(lines, 1):
                if regex.search(line):
                    prefix = f"{rel}:{idx}:" if show_lineno else f"{rel}:"
                    matches.append(prefix + line)

    if errs:
        return 2, "\n".join(matches), "\n".join(errs)
    return (0 if matches else 1), "\n".join(matches), ""


BUILTIN_COMMANDS: dict[str, Callable[[list[str]], CommandResult]] = {
    "ls": _ls,
    "cat": _cat,
    "grep": _grep,
}


def run_shell(cmd: str) -> str:
    if not cmd or not cmd.strip():
        raise ValueError("命令不能为空")

    for token in FORBIDDEN_TOKENS:
        if token in cmd:
            raise ValueError(f"命令包含不允许的符号 {token!r}，请只执行单条命令")

    try:
        argv = shlex.split(cmd)
    except ValueError as e:
        raise ValueError(f"命令解析失败: {e}")

    name, args = argv[0], argv[1:]
    if name not in PROTECTED_SHELL_COMMANDS:
        raise ValueError(f"命令 {name} 不在白名单内")

    if name in BUILTIN_COMMANDS:
        returncode, stdout, stderr = BUILTIN_COMMANDS[name](args)
        return _format_result(returncode, stdout, stderr)

    try:
        result = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=PROJECT_ROOT,
            timeout=SHELL_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return f"命令执行超时（>{SHELL_TIMEOUT_SECONDS}s），已终止"
    except FileNotFoundError:
        return f"命令 {name} 不存在"

    return _format_result(result.returncode, result.stdout, result.stderr)


# @dataclass
# class RunShellTool(BaseTool):
#     """执行 shell 命令。"""

#     meta: ToolMetadata = field(
#         default_factory=lambda: ToolMetadata(
#             name="run_shell",
#             version="1.0.0",
#             description=(
#                 "执行 shell 命令，并返回给用户执行结果。"
#                 "何时用：希望执行某个 shell 命令时使用，白名单命令（如 ls / cat / grep / python / git status），按 shlex.split 后的第一个 token 判断。"
#                 "何时不用：命令不在白名单内，或命令不在项目目录内时不使用。拒绝 ;、&&、|、反引号、$() 等拼接符号。"
#                 "出错时：命令不存在时，告知用户命令不存在；命令超时时，告知用户已终止。"
#             ),
#             category="info",
#             require_auth=False,
#             rate_limit=50,
#             dangerous=True,
#             timeout_seconds=60,
#             cost_per_use=0,
#         )
#     )
#     parameters: list[ToolParameter] = field(
#         default_factory=lambda: [
#             ToolParameter(
#                 name="cmd",
#                 type=ToolParameterType.STRING,
#                 description="""
#                 shell 命令，如「ls -l」;
#                 只接受白名单命令（如 ls / cat / grep / python / git status）,按 shlex.split 后的第一个 token 判断；
#                 拒绝 `;`、`&&`、`|`、反引号、`$()` 等拼接，或者拆开逐段检查""",
#                 required=True,
#             )
#         ]
#     )

#     def confirm(self, args: dict[str, Any]) -> bool:
#         # 先校验，再提问：路径越界、是目录等情况直接报错，不让用户白答一次
#         self._validate_required(args)
#         cmd = args["cmd"]
#         return ask_yes_no(f"确认是否执行 {cmd} 命令？")

#     def execute(self, args: dict[str, Any]) -> str:
#         return run_shell(
#             cmd=args["cmd"],
#         )


if __name__ == "__main__":
    # print(run_shell("lsa -l"))
    print(run_shell("python -c 'print(\"Hello, world!\")'"))

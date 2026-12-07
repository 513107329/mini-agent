"""向项目内已存在的文件写入内容：写入前展示目标与内容预览，由用户确认。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from dotenv import load_dotenv

from tools.tool import (
    BaseTool,
    ToolMetadata,
    ToolParameter,
    ToolParameterType,
)
from utils.file import ask_yes_no, resolve_in_project

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREVIEW_CHARS = 200


def write_file(path: str, content: str) -> str:
    target = resolve_in_project(PROJECT_ROOT, path, must_exist=False)
    created = not target.exists()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    rel = target.relative_to(PROJECT_ROOT).as_posix()
    return f"文件已新建并写入: {rel}" if created else f"文件写入成功: {rel}"


def _preview(content: str) -> str:
    if len(content) <= PREVIEW_CHARS:
        return content
    return content[:PREVIEW_CHARS] + f"...（共 {len(content)} 字符，已截断预览）"


@dataclass
class WriteFileTool(BaseTool):
    """向项目内文件写入内容。"""

    meta: ToolMetadata = field(
        default_factory=lambda: ToolMetadata(
            name="write_file",
            version="1.0.0",
            description=(
                "向项目内文件写入内容，并返回给用户写入成功还是失败。文件不存在时会新建（所在目录不存在时一并创建），已存在则整体覆盖。"
                "何时用：希望向当前项目某个文件写入内容时使用。"
                "何时不用：当路径不在项目目录内，或路径指向一个目录时不使用。"
                "出错时：写入失败时，告知用户写入错误，并询问用户是否重试。用户拒绝确认时，告知用户已取消，不要重复尝试。"
            ),
            category="action",
            require_auth=False,
            rate_limit=50,
            dangerous=True,
            timeout_seconds=60,
            cost_per_use=100,
        )
    )
    parameters: list[ToolParameter] = field(
        default_factory=lambda: [
            ToolParameter(
                name="path",
                type=ToolParameterType.STRING,
                description="文件路径，相对项目根目录，如「README.md」或「tools/tool.py」。不能指向项目外的文件。",
                required=True,
            ),
            ToolParameter(
                name="content",
                type=ToolParameterType.STRING,
                description="写入内容，如「Hello, world!」",
                required=True,
            ),
        ]
    )

    def _validate_required(self, args: dict[str, Any]) -> None:
        # content 允许是空字符串（如新建空文件），因此不沿用基类“空字符串视为缺失”的规则
        if not str(args.get("path") or "").strip():
            raise ValueError("缺少必填参数: path")
        if not isinstance(args.get("content"), str):
            raise ValueError("缺少必填参数: content")

    def confirm(self, args: dict[str, Any]) -> bool:
        # 先校验，再提问：路径越界、是目录等情况直接报错，不让用户白答一次
        self._validate_required(args)
        target = resolve_in_project(PROJECT_ROOT, args["path"], must_exist=False)
        content = args["content"]
        rel = target.relative_to(PROJECT_ROOT).as_posix()

        if target.exists():
            status = f"原内容: {target.stat().st_size} 字节，写入后将被整体覆盖"
        else:
            status = "文件不存在，将新建（所在目录不存在时一并创建）"

        print(
            "\n[写入确认]\n"
            f"  文件: {rel}\n"
            f"  {status}\n"
            f"  新内容: {len(content)} 字符\n"
            f"  预览:\n"
            + "\n".join(f"    {line}" for line in _preview(content).splitlines())
        )
        return ask_yes_no("确认写入吗？")

    def execute(self, args: dict[str, Any]) -> str:
        return write_file(
            path=args["path"],
            content=args["content"],
        )


if __name__ == "__main__":
    print(write_file("README.md", "Hello, world!"))
    print(write_file("../../../../../README.md", "Hello, world!"))

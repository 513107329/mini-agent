"""读取项目内文件：路径必须存在，且位于项目根目录之下。"""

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
from utils.file import resolve_in_project

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def read_file(path: str, offset: int, limit: int) -> str:
    if offset < 0:
        raise ValueError("offset 不能为负数")
    if limit <= 0:
        raise ValueError("limit 必须大于 0")

    target = resolve_in_project(PROJECT_ROOT, path)
    text = target.read_text(encoding="utf-8")
    return text[offset : offset + limit]


@dataclass
class ReadFileTool(BaseTool):
    """读取项目内文件的一段内容（按字符偏移与长度截取）。"""

    meta: ToolMetadata = field(
        default_factory=lambda: ToolMetadata(
            name="read_file",
            version="1.0.0",
            description=(
                "读取当前项目内文件的内容，并返回给用户。"
                "何时用：希望读取某个文件内容或者统计文件字数的时候使用"
                "何时不用：文件不存在，或路径不在项目目录内时不使用。"
                "出错时：文件不存在时，查找是否有相近的文件名，并告知用户是否要操作该文件。"
            ),
            category="action",
            require_auth=False,
            rate_limit=50,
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
                name="offset",
                type=ToolParameterType.INTEGER,
                description="偏移量，如100，表示从第100个字符开始读取",
                required=True,
            ),
            ToolParameter(
                name="limit",
                type=ToolParameterType.INTEGER,
                description="限制一次性读取字符数量，如100",
                required=True,
            ),
        ]
    )

    def execute(self, args: dict[str, Any]) -> str:
        return read_file(
            path=args["path"],
            offset=args["offset"],
            limit=args["limit"],
        )


if __name__ == "__main__":
    print(read_file("README.md", 0, 100))

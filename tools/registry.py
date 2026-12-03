"""工具注册入口：在这里集中注册所有工具，避免 tools/tool.py 与具体工具互相导入。"""

import os

from tools.tool import BaseTool, ToolRegistry
from tools.calculator import CalculatorTool
from tools.get_weather import GetWeatherTool
from tools.read_file import ReadFileTool
from tools.run_shell import RunShellTool
from tools.write_file import WriteFileTool
from tools.fake_tools import FAKE_TOOL_CLASSES

# 真实核心工具（共 5 个，前 3 个为 D3/D4 核心基础工具）
REAL_TOOL_CLASSES: list[type[BaseTool]] = [
    CalculatorTool,
    GetWeatherTool,
    ReadFileTool,
    WriteFileTool,
    RunShellTool,
]

# 全量工具（5 个真实工具 + 10 个干扰假工具 = 15 个）
ALL_TOOL_CLASSES: list[type[BaseTool]] = REAL_TOOL_CLASSES + FAKE_TOOL_CLASSES


def build_tool_registry(count: int | None = None) -> ToolRegistry:
    """按数量构建工具注册表，方便 D5 做 3 / 8 / 15 个工具的选择准确率对照实验。

    Args:
        count: 注册工具数量。None 表示默认仅注册全部 5 个真实工具；
               传 3 / 8 / 15 时按顺序切片注册对应数量的工具。
    """
    registry = ToolRegistry()
    if count is None:
        selected = REAL_TOOL_CLASSES
    else:
        selected = ALL_TOOL_CLASSES[:count]

    for tool_cls in selected:
        registry.register_tool(tool_cls)
    return registry


# 默认导出实例：若未设置 MINI_AGENT_TOOL_COUNT，则默认只注册 5 个真实工具
_env_count = os.getenv("MINI_AGENT_TOOL_COUNT")
toolRegistry = build_tool_registry(int(_env_count) if _env_count else None)

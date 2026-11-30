from abc import abstractmethod, ABC
from curses import meta
import asyncio
from datetime import datetime
from dataclasses import dataclass
from typing import Any, Callable, Union, Optional

from tools.calculator import CALCULATOR_TOOL_SCHEMA, calculator
from tools.get_weather import GET_WEATHER_TOOL_SCHEMA, get_weather


@dataclass
class ToolResultMeta:
    """
    工具执行额外信息
    """

    execute_time: Union[int, float]


@dataclass
class ToolMetadata:
    name: str  # 工具名
    version: str  # 工具版本
    description: str  # 工具介绍
    category: str  # 工具类型

    require_auth: bool = False  # 是否需要认证
    rate_limit: Optional[int] = None  # 限流次数
    timeout_seconds: int = 30  # 超时时间
    cost_per_use: float = 0.0  # 每次调用花多少钱
    memory_limit_mb: int = 512  # 内存限制
    sandboxed: bool = False
    dangerous: bool = False


ToolParameterType = Any


@dataclass
class ToolParameter:
    name: str
    type: ToolParameterType
    description: str
    reqiured: bool
    default: Any = None
    enum: Optional[list[Any]] = None
    min_value: Optional[Union[int, float]] = None
    max_value: Optional[Union[int, float]] = None
    pattern: Optional[str] = None


@dataclass
class ToolResult:
    """
    工具执行结果
    """

    ok: bool
    content: str | None
    err: str | None
    meta: ToolResultMeta


@dataclass
class BaseTool(ABC):
    """
    基础的Tool模型
    """

    meta: ToolMetadata

    @abstractmethod
    def run(self, kwargs) -> ToolResult:
        pass


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, BaseTool] = {}
        self._instances: dict[str, Any] = {}

    @property
    def tools(self) -> list[Callable]:
        return [tool.func for tool in self.tool_list]

    @property
    def tool_schemas(self) -> list[dict[str, Any]]:
        return [tool.schema for tool in self.tool_list]

    def register_tool(self, tool: Tool):
        self.tool_list.append(tool)

    def get_tool(self, name: str) -> Tool | None:
        for tool in self.tool_list:
            if tool.name == name:
                return tool


toolRegistry = ToolRegistry()
toolRegistry.register_tool(
    Tool(name="calculator", func=calculator, schema=CALCULATOR_TOOL_SCHEMA)
)
toolRegistry.register_tool(
    Tool(name="get_weather", func=get_weather, schema=GET_WEATHER_TOOL_SCHEMA)
)

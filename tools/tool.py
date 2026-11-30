from abc import abstractmethod, ABC
from curses import meta
import asyncio
from datetime import datetime
from dataclasses import dataclass
from typing import Any, Callable, Union, Optional

from tools.calculator import CALCULATOR_TOOL_SCHEMA, CalculatorTool, calculator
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

    def get_schema(self) -> dict[str, Any]:
        required = []
        properties = {}
        for param in  self.parameters:
            prop = {
                "type": param.type,
                "description": param.description
            }

            if param.reqiured:
                required.append(param.name)

            if param.enum:
                prop["enum"] = param.enum
            if param.min_value is not None:
                prop["min_value"] = param.min_value
            if param.max_value is not None:
                prop["max_value"] = param.max_value
            if param.default is not None:
                prop["default"] = param.default

            properties[param.name] = prop

        return {
            "type": "function",
            "function": {
                "name": self.meta.name,
                "description": self.meta.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                }
            }
        }


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, BaseTool] = {}
        self._instances: dict[str, Any] = {}

    def register_tool(self, tool: BaseTool):
        
    def get_tool(self, name: str) -> BaseTool | None:
        return self._instances[name] | None


toolRegistry = ToolRegistry()
toolRegistry.register_tool(CalculatorTool)
toolRegistry.register_tool(
    Tool(name="get_weather", func=get_weather, schema=GET_WEATHER_TOOL_SCHEMA)
)

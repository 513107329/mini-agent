from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
import re
from sqlite3 import paramstyle
from typing import Any, Literal, Optional, Union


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


ToolParameterType = Enum(
    "ToolParameterType", ["STRING", "NUMBER", "INTEGER", "BOOLEAN", "ARRAY", "OBJECT"]
)


@dataclass
class ToolParameter:
    name: str
    type: ToolParameterType
    description: str
    required: bool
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
    parameters: list[ToolParameter] = field(default_factory=list)

    @abstractmethod
    def run(self, args: dict[str, Any]) -> ToolResult:
        pass

    def _correct_parameters(self, args: dict[str, Any]) -> dict[str, Any]:
        out = dict(args)
        spec = {p.name: p for p in self.parameters}
        for name, param in spec.items():
            if name not in out:
                continue
            value = out[name]
            if param.type == ToolParameterType.INTEGER:
                if isinstance(value, float) and value.is_integer():
                    out[name] = int(value)
                elif isinstance(value, str) and value.strip().isdigit():
                    out[name] = int(value.strip())
            
            if param.type == ToolParameterType.BOOLEAN:
                if isinstance(value, str):
                    value = value.strip().lower()
                if value in ["true", "1", "yes", "y", "t", "on"]:
                    out[name] = True
                elif value in ["false", "0", "no", "n", "f", "off"]:
                    out[name] = False
            
            if param.min_value is not None and value < param.min_value:
                out[name] = param.min_value

            if param.max_value is not None and value > param.max_value:
                out[name] = param.max_value

            if param.pattern is not None and not re.match(param.pattern, value):
                out[name] = value
                
            if param.enum and value not in param.enum:
                out[name] = value

        return out

    def get_schema(self) -> dict[str, Any]:
        required = []
        properties = {}
        for param in self.parameters:
            prop = {"type": param.type, "description": param.description}

            if param.required:
                required.append(param.name)

            if param.enum:
                prop["enum"] = param.enum
            if param.min_value is not None:
                prop["minimum"] = param.min_value
            if param.max_value is not None:
                prop["maximum"] = param.max_value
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
                },
            },
        }


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, type[BaseTool]] = {}
        self._instances: dict[str, BaseTool] = {}
        self._categories: dict[str, list[str]] = {}

    def register_tool(self, tool: type[BaseTool], override: bool = False):
        temp_instance = tool()
        metadata = temp_instance.meta

        if metadata.name in self._tools and not override:
            raise ValueError(f"Tool {metadata.name} already registered")

        self._tools[metadata.name] = tool
        self._instances[metadata.name] = temp_instance

        if metadata.category not in self._categories:
            self._categories[metadata.category] = []
        self._categories[metadata.category].append(metadata.name)

    def get_tool(self, name: str) -> BaseTool | None:
        if name not in self._tools:
            return None
        if name not in self._instances:
            self._instances[name] = self._tools[name]()
        return self._instances[name]

    @property
    def tool_schemas(self) -> list[dict[str, Any]]:
        return [instance.get_schema() for instance in self._instances.values()]

    def get_tool_schema(self, name: str) -> dict[str, Any]:
        return self.get_tool(name).get_schema()

    def get_tool_categories(self) -> list[str]:
        return list(self._categories.keys())

    def get_tool_category_tools(self, category: str) -> list[str]:
        return self._categories[category]


from tools.calculator import CalculatorTool
from tools.get_weather import GetWeatherTool

toolRegistry = ToolRegistry()
toolRegistry.register_tool(CalculatorTool)
toolRegistry.register_tool(GetWeatherTool)

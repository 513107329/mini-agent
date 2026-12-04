from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import re
from typing import Any, Optional, Union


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
    "TOOLParameterType",
    {
        "STRING": "string",
        "NUMBER": "number",
        "INTEGER": "integer",
        "BOOLEAN": "boolean",
        "ARRAY": "array",
        "OBJECT": "object",
    },
    type=str,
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
    error: str | None
    meta: ToolResultMeta

ResponseFormatType = Enum(
    "ResponseFormatType",
    {
        "DETAILED": "detailed",
        "CONCISE": "concise",
    },
    type=str,
)

# 各工具可复用的 response_format 参数定义
RESPONSE_FORMAT_PARAMETER = ToolParameter(
    name="response_format",
    type=ToolParameterType.STRING,
    description=(
        "返回给模型的详细程度。"
        "concise：只返回关键字段，省 token；"
        "detailed：返回更完整的有用字段（仍不是原始 API JSON）。"
        "默认 concise。"
    ),
    required=False,
    default=ResponseFormatType.CONCISE.value,
    enum=[ResponseFormatType.CONCISE.value, ResponseFormatType.DETAILED.value],
)


@dataclass
class BaseTool(ABC):
    """
    基础的Tool模型。

    子类只实现 execute()；run() 统一做参数校正、必填校验、计时和结果包装。
    """

    meta: ToolMetadata
    parameters: list[ToolParameter] = field(default_factory=list)

    def run(self, args: dict[str, Any]) -> ToolResult:
        corrected, ignored = self._correct_parameters(args)
        tip = (
            f"（提示：已忽略未知参数 {', '.join(ignored)}）" if ignored else ""
        )
        pre = datetime.now()
        try:
            self._validate_required(corrected)
            content = self.execute(corrected)
            elapsed = (datetime.now() - pre).total_seconds()
            return ToolResult(
                ok=True,
                content=f"{content}{tip}",
                error=None,
                meta=ToolResultMeta(execute_time=elapsed),
            )
        except Exception as e:
            elapsed = (datetime.now() - pre).total_seconds()
            return ToolResult(
                ok=False,
                content=None,
                error=f"{e}{tip}",
                meta=ToolResultMeta(execute_time=elapsed),
            )

    @abstractmethod
    def execute(self, args: dict[str, Any]) -> str:
        """子类实现真正的工具逻辑，成功返回文本，失败抛异常。"""

    def confirm(self, args: dict[str, Any]) -> bool:
        """
        执行前的人工确认。在调用线程（主线程）中运行，不占用工具超时时间。
        默认无需确认；需要确认的工具覆盖此方法。
        """
        return True

    def _validate_required(self, args: dict[str, Any]) -> None:
        missing = []
        for param in self.parameters:
            if not param.required:
                continue
            value = args.get(param.name)
            if value is None or (isinstance(value, str) and not value.strip()):
                missing.append(param.name)
        if missing:
            raise ValueError(f"缺少必填参数: {', '.join(missing)}")

    def _correct_parameters(
        self, args: dict[str, Any]
    ) -> tuple[dict[str, Any], list[str]]:
        """类型转换 + 越界截断；未知参数剔除并返回忽略列表。"""
        spec = {p.name: p for p in self.parameters}
        ignored_args = [name for name in args if name not in spec]
        out: dict[str, Any] = {
            name: value for name, value in args.items() if name in spec
        }

        def _as_number(raw: Any) -> float | None:
            if isinstance(raw, bool):
                return None
            if isinstance(raw, (int, float)):
                return float(raw)
            if isinstance(raw, str):
                text = raw.strip()
                try:
                    return float(text)
                except ValueError:
                    return None
            return None

        for name, param in spec.items():
            if name not in out:
                if param.default is not None:
                    out[name] = param.default
                continue
            value = out[name]

            if param.type == ToolParameterType.INTEGER:
                num = _as_number(value)
                if num is not None and float(num).is_integer():
                    out[name] = int(num)

            elif param.type == ToolParameterType.NUMBER:
                num = _as_number(value)
                if num is not None:
                    out[name] = float(num)

            elif param.type == ToolParameterType.BOOLEAN:
                if isinstance(value, str):
                    lowered = value.strip().lower()
                    if lowered in ["true", "1", "yes", "y", "t", "on"]:
                        out[name] = True
                    elif lowered in ["false", "0", "no", "n", "f", "off"]:
                        out[name] = False

            coerced = out[name]
            if isinstance(coerced, (int, float)) and not isinstance(coerced, bool):
                if param.min_value is not None and coerced < param.min_value:
                    out[name] = param.min_value
                if param.max_value is not None and coerced > param.max_value:
                    out[name] = param.max_value

            if param.pattern is not None and isinstance(out[name], str):
                if not re.match(param.pattern, out[name]):
                    pass  # 留给工具层报错，这里不强行改写非法字符串

            if param.enum and out[name] not in param.enum:
                pass

        return out, ignored_args

    def get_schema(self) -> dict[str, Any]:
        required = []
        properties = {}
        for param in self.parameters:
            type_value = (
                param.type.value if isinstance(param.type, Enum) else param.type
            )
            prop = {"type": type_value, "description": param.description}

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

    def filter_tool_schemas(
        self, categories: list[str] | None = None
    ) -> list[dict[str, Any]]:
        """按类别过滤工具 schema；categories 为 None 或为空时返回全量工具。"""
        if not categories:
            return [instance.get_schema() for instance in self._instances.values()]
        return [
            instance.get_schema()
            for instance in self._instances.values()
            if instance.meta.category in categories
        ]

    @property
    def tool_schemas(self) -> list[dict[str, Any]]:
        return [instance.get_schema() for instance in self._instances.values()]

    def get_tool_schema(self, name: str) -> dict[str, Any]:
        return self.get_tool(name).get_schema()

    def get_tool_categories(self) -> list[str]:
        return list(self._categories.keys())

    def get_tool_category_tools(self, category: str) -> list[str]:
        return self._categories[category]

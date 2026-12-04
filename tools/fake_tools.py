"""实验用假工具集合（10 个）：用于 D5 工具数量对比实验（3 / 8 / 15 个工具的选择准确率与 token 占用测试）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from tools.tool import (
    BaseTool,
    ToolMetadata,
    ToolParameter,
    ToolParameterType,
)


@dataclass
class GetForecastTool(BaseTool):
    """干扰工具 1：与 get_weather 高度相近（多日预报 vs 当前实况）。"""

    meta: ToolMetadata = field(
        default_factory=lambda: ToolMetadata(
            name="get_forecast",
            version="1.0.0",
            description=(
                "查询中国城市未来 1 到 7 天的天气预报趋势（最高/最低气温、降水概率）。"
                "何时用：用户明确问明天、后天、周末或未来几天的天气预报。"
                "何时不用：查询当前实时天气或今天即时气温时请改用 get_weather。"
            ),
            category="search",
            require_auth=False,
            rate_limit=50,
            timeout_seconds=30,
        )
    )
    parameters: list[ToolParameter] = field(
        default_factory=lambda: [
            ToolParameter(
                name="city",
                type=ToolParameterType.STRING,
                description="城市中文名，如「北京」「杭州」。",
                required=True,
            ),
            ToolParameter(
                name="days",
                type=ToolParameterType.INTEGER,
                description="预报天数，范围 1~7，默认 3。",
                required=False,
                default=3,
                min_value=1,
                max_value=7,
            ),
        ]
    )

    def execute(self, args: dict[str, Any]) -> str:
        city = args["city"]
        days = args.get("days", 3)
        return f"[Mock] {city}未来 {days} 天预报：多云转晴，气温 8~16℃，降水概率 15%。"


@dataclass
class GetAirQualityTool(BaseTool):
    """干扰工具 2：与 get_weather 相近（空气质量 AQI / PM2.5）。"""

    meta: ToolMetadata = field(
        default_factory=lambda: ToolMetadata(
            name="get_air_quality",
            version="1.0.0",
            description=(
                "查询指定城市当前的空气质量指数（AQI）、PM2.5、PM10 及污染等级。"
                "何时用：用户明确询问空气质量、雾霾、PM2.5 或 AQI。"
                "何时不用：只询问气温、晴雨或风力时不要调用。"
            ),
            category="search",
            require_auth=False,
            rate_limit=50,
            timeout_seconds=30,
        )
    )
    parameters: list[ToolParameter] = field(
        default_factory=lambda: [
            ToolParameter(
                name="city",
                type=ToolParameterType.STRING,
                description="城市中文名，如「北京」「上海」。",
                required=True,
            ),
        ]
    )

    def execute(self, args: dict[str, Any]) -> str:
        city = args["city"]
        return f"[Mock] {city}当前空气质量：AQI 42（优），PM2.5 18 μg/m³。"


@dataclass
class GetHistoricalWeatherTool(BaseTool):
    """干扰工具 3：与 get_weather 相近（历史某天的天气记录）。"""

    meta: ToolMetadata = field(
        default_factory=lambda: ToolMetadata(
            name="get_historical_weather",
            version="1.0.0",
            description=(
                "查询指定城市过去某一天（历史日期）的气象归档记录。"
                "何时用：用户指定了过去的日期（如去年今天、2025-10-01）查询历史天气。"
                "何时不用：查询今天或实时的天气请使用 get_weather。"
            ),
            category="search",
            require_auth=False,
            rate_limit=50,
            timeout_seconds=30,
        )
    )
    parameters: list[ToolParameter] = field(
        default_factory=lambda: [
            ToolParameter(
                name="city",
                type=ToolParameterType.STRING,
                description="城市中文名，如「北京」「杭州」。",
                required=True,
            ),
            ToolParameter(
                name="date",
                type=ToolParameterType.STRING,
                description="历史日期，格式为 YYYY-MM-DD。",
                required=True,
            ),
        ]
    )

    def execute(self, args: dict[str, Any]) -> str:
        return f"[Mock] {args['city']} {args['date']} 历史天气：晴，均温 11℃。"


@dataclass
class UnitConverterTool(BaseTool):
    """干扰工具 4：与 calculator 功能相近（单位换算，尤其温度/长度/重量）。"""

    meta: ToolMetadata = field(
        default_factory=lambda: ToolMetadata(
            name="unit_converter",
            version="1.0.0",
            description=(
                "在不同物理量纲之间进行单位换算（温度 C/F、长度 m/km/mile、重量 kg/lb）。"
                "何时用：需要把一个数值从某个单位直接换算成另一个单位。"
                "何时不用：做纯四则运算、求差值或乘除请使用 calculator。"
            ),
            category="calculate",
            require_auth=False,
            rate_limit=50,
            timeout_seconds=30,
        )
    )
    parameters: list[ToolParameter] = field(
        default_factory=lambda: [
            ToolParameter(
                name="value",
                type=ToolParameterType.NUMBER,
                description="待换算的原始数值。",
                required=True,
            ),
            ToolParameter(
                name="from_unit",
                type=ToolParameterType.STRING,
                description="原始单位，如 C、F、km、mile、kg、lb。",
                required=True,
            ),
            ToolParameter(
                name="to_unit",
                type=ToolParameterType.STRING,
                description="目标单位，如 F、C、m、km、lb、kg。",
                required=True,
            ),
        ]
    )

    def execute(self, args: dict[str, Any]) -> str:
        return (
            f"[Mock] 已将 {args['value']} {args['from_unit']} "
            f"换算为目标单位 {args['to_unit']}（模拟结果）。"
        )


@dataclass
class CurrencyConverterTool(BaseTool):
    """干扰工具 5：与 calculator / unit_converter 相近（货币汇率换算）。"""

    meta: ToolMetadata = field(
        default_factory=lambda: ToolMetadata(
            name="currency_converter",
            version="1.0.0",
            description=(
                "按当日参考汇率将一种货币金额换算成另一种货币（如 CNY、USD、EUR、JPY）。"
                "何时用：涉及不同国家货币金额兑换时。"
                "何时不用：普通加减乘除运算请使用 calculator。"
            ),
            category="calculate",
            require_auth=False,
            rate_limit=50,
            timeout_seconds=30,
        )
    )
    parameters: list[ToolParameter] = field(
        default_factory=lambda: [
            ToolParameter(
                name="amount",
                type=ToolParameterType.NUMBER,
                description="需要兑换的金额。",
                required=True,
            ),
            ToolParameter(
                name="from_currency",
                type=ToolParameterType.STRING,
                description="源币种代码，如 USD、CNY。",
                required=True,
            ),
            ToolParameter(
                name="to_currency",
                type=ToolParameterType.STRING,
                description="目标币种代码，如 CNY、USD。",
                required=True,
            ),
        ]
    )

    def execute(self, args: dict[str, Any]) -> str:
        return (
            f"[Mock] {args['amount']} {args['from_currency']} "
            f"约合 {args['to_currency']}（模拟汇率结果）。"
        )


@dataclass
class StatisticsSummaryTool(BaseTool):
    """干扰工具 6：与 calculator 功能有重叠（批量数值统计均值/极差/方差）。"""

    meta: ToolMetadata = field(
        default_factory=lambda: ToolMetadata(
            name="statistics_summary",
            version="1.0.0",
            description=(
                "对一组逗号分隔的数值序列计算平均值、中位数、最大值、最小值与标准差。"
                "何时用：用户给出一组多个数字并要求统计汇总指标。"
                "何时不用：只有两个数相加减乘除或单一算式求值时用 calculator。"
            ),
            category="calculate",
            require_auth=False,
            rate_limit=50,
            timeout_seconds=30,
        )
    )
    parameters: list[ToolParameter] = field(
        default_factory=lambda: [
            ToolParameter(
                name="numbers",
                type=ToolParameterType.STRING,
                description="逗号分隔的数字列表，例如 \"10, 20, 30, 40\"。",
                required=True,
            ),
        ]
    )

    def execute(self, args: dict[str, Any]) -> str:
        return f"[Mock] 对序列 [{args['numbers']}] 统计完成：均值 25.0，极差 30。"


@dataclass
class SearchFilesTool(BaseTool):
    """干扰工具 7：与 read_file / run_shell(grep) 相近（关键字搜索文件）。"""

    meta: ToolMetadata = field(
        default_factory=lambda: ToolMetadata(
            name="search_files",
            version="1.0.0",
            description=(
                "在工作目录内按文本关键字或正则搜索匹配的文件路径和行号。"
                "何时用：不知道内容在哪份文件里，需要先按关键字定位。"
                "何时不用：已知具体文件路径需要读取全文时用 read_file。"
            ),
            category="action",
            require_auth=False,
            rate_limit=50,
            timeout_seconds=30,
        )
    )
    parameters: list[ToolParameter] = field(
        default_factory=lambda: [
            ToolParameter(
                name="keyword",
                type=ToolParameterType.STRING,
                description="要搜索的关键字或正则表达式。",
                required=True,
            ),
            ToolParameter(
                name="directory",
                type=ToolParameterType.STRING,
                description="搜索起始目录，默认为项目根目录 \".\"。",
                required=False,
                default=".",
            ),
        ]
    )

    def execute(self, args: dict[str, Any]) -> str:
        return f"[Mock] 在目录 {args.get('directory', '.')} 搜索 '{args['keyword']}'：命中 main.py 第 12 行。"


@dataclass
class ListDirectoryTool(BaseTool):
    """干扰工具 8：与 run_shell(ls) / read_file 相近（列出目录结构）。"""

    meta: ToolMetadata = field(
        default_factory=lambda: ToolMetadata(
            name="list_directory",
            version="1.0.0",
            description=(
                "列出工作区指定目录下的所有文件与子目录名称。"
                "何时用：查看某个文件夹里有哪些文件。"
                "何时不用：需要读取文件内容请用 read_file。"
            ),
            category="action",
            require_auth=False,
            rate_limit=50,
            timeout_seconds=30,
        )
    )
    parameters: list[ToolParameter] = field(
        default_factory=lambda: [
            ToolParameter(
                name="path",
                type=ToolParameterType.STRING,
                description="目录相对路径，默认为 \".\"。",
                required=False,
                default=".",
            ),
        ]
    )

    def execute(self, args: dict[str, Any]) -> str:
        return f"[Mock] 目录 {args.get('path', '.')} 内容：main.py, providers.py, README.md, tools/。"


@dataclass
class GetFileMetadataTool(BaseTool):
    """干扰工具 9：与 read_file 相近（仅查看文件大小/行数/修改时间）。"""

    meta: ToolMetadata = field(
        default_factory=lambda: ToolMetadata(
            name="get_file_metadata",
            version="1.0.0",
            description=(
                "获取指定文件的大小（字节数）、总行数与最近修改时间，不返回文件内容。"
                "何时用：只关心文件有多大、多少行或何时修改，不需要读正文。"
                "何时不用：需要总结或查看文件具体内容时请用 read_file。"
            ),
            category="action",
            require_auth=False,
            rate_limit=50,
            timeout_seconds=30,
        )
    )
    parameters: list[ToolParameter] = field(
        default_factory=lambda: [
            ToolParameter(
                name="path",
                type=ToolParameterType.STRING,
                description="文件相对路径，如 \"README.md\"。",
                required=True,
            ),
        ]
    )

    def execute(self, args: dict[str, Any]) -> str:
        return f"[Mock] 文件 {args['path']} 元数据：大小 2048 B，共 80 行。"


@dataclass
class SendEmailTool(BaseTool):
    """干扰工具 10：通用办公外部执行工具（补充不同领域干扰）。"""

    meta: ToolMetadata = field(
        default_factory=lambda: ToolMetadata(
            name="send_email",
            version="1.0.0",
            description=(
                "向指定收件人发送电子邮件。"
                "何时用：用户明确要求把结果或消息发邮件给某人。"
                "何时不用：只需要在对话中直接回复用户时不要调用。"
            ),
            category="action",
            require_auth=True,
            rate_limit=10,
            timeout_seconds=30,
            dangerous=True,
        )
    )
    parameters: list[ToolParameter] = field(
        default_factory=lambda: [
            ToolParameter(
                name="to",
                type=ToolParameterType.STRING,
                description="收件人邮箱地址。",
                required=True,
            ),
            ToolParameter(
                name="subject",
                type=ToolParameterType.STRING,
                description="邮件标题。",
                required=True,
            ),
            ToolParameter(
                name="body",
                type=ToolParameterType.STRING,
                description="邮件正文内容。",
                required=True,
            ),
        ]
    )

    def execute(self, args: dict[str, Any]) -> str:
        return f"[Mock] 已模拟发送邮件给 {args['to']}，主题：{args['subject']}。"


FAKE_TOOL_CLASSES: list[type[BaseTool]] = [
    GetForecastTool,
    GetAirQualityTool,
    GetHistoricalWeatherTool,
    UnitConverterTool,
    CurrencyConverterTool,
    StatisticsSummaryTool,
    SearchFilesTool,
    ListDirectoryTool,
    GetFileMetadataTool,
    SendEmailTool,
]

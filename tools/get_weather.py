"""天气工具：只把对模型有用的字段回传，支持 response_format=concise|detailed。"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any
import urllib.request
import os
from dotenv import load_dotenv

from tools.tool import (
    RESPONSE_FORMAT_PARAMETER,
    BaseTool,
    ResponseFormatType,
    ToolMetadata,
    ToolParameter,
    ToolParameterType,
)

load_dotenv()


def fetch_weather_fields(city: str, key: str) -> dict[str, Any]:
    """调用高德接口，只抽取模型需要的字段（不回传原始大 JSON）。"""
    encoded_city = urllib.request.quote(city)
    request = urllib.request.Request(
        f"https://restapi.amap.com/v3/weather/weatherInfo?city={encoded_city}&key={key}"
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        raw_data = response.read().decode("utf-8")
        result = json.loads(raw_data)

    if result.get("status") != "1":
        raise ValueError(
            f"天气查询失败：{result.get('info', '未知错误')}。"
            "请检查城市名是否为常用中文名（如「北京」），或稍后重试。"
        )

    lives = result.get("lives") or []
    if not lives:
        raise ValueError(
            f"未查询到「{city}」的实况天气。请换用标准城市名后重试，不要编造气温。"
        )

    live = lives[0]
    return {
        "city": live.get("city") or city,
        "province": live.get("province") or "",
        "weather": live.get("weather") or "未知",
        "temperature_c": live.get("temperature") or "未知",
        "wind_direction": live.get("winddirection") or "未知",
        "wind_power": live.get("windpower") or "未知",
        "humidity_percent": live.get("humidity") or "未知",
        "report_time": live.get("reporttime") or "未知",
        # 下列字段 detailed 才展示；仍来自实况，不是整包 API
        "adcode": live.get("adcode") or "",
    }


def format_weather_for_model(
    fields: dict[str, Any], response_format: str = "concise"
) -> str:
    """按 concise / detailed 生成给模型看的短文本，避免塞原始 JSON。"""
    city = fields.get("city", "") or ""
    province = fields.get("province", "") or ""
    if province and city and province not in city and city not in province:
        location = f"{province}{city}"
    else:
        location = city or province
    weather = fields.get("weather", "未知")
    temp = fields.get("temperature_c", "未知")
    report_time = fields.get("report_time", "未知")

    if response_format == ResponseFormatType.DETAILED.value:
        return (
            f"【{location}】实况（{report_time}）\n"
            f"- 天气：{weather}\n"
            f"- 气温：{temp}℃\n"
            f"- 风向：{fields.get('wind_direction', '未知')}\n"
            f"- 风力：{fields.get('wind_power', '未知')}级\n"
            f"- 湿度：{fields.get('humidity_percent', '未知')}%\n"
            f"- adcode：{fields.get('adcode', '')}"
        )

    # concise：只留回答用户最需要的字段
    return f"{location}：{weather}，{temp}℃（更新于 {report_time}）"


def get_weather(city: str, response_format: str = "concise") -> str:
    if not city or not str(city).strip():
        raise ValueError('缺少必填参数 city，请传入城市中文名，如 "北京"')

    amap_key = os.getenv("AMAP_KEY")
    if not amap_key:
        raise ValueError("AMAP_KEY 未配置，无法查询天气")

    fmt = (response_format or ResponseFormatType.CONCISE.value).strip().lower()
    if fmt not in {
        ResponseFormatType.CONCISE.value,
        ResponseFormatType.DETAILED.value,
    }:
        fmt = ResponseFormatType.CONCISE.value

    fields = fetch_weather_fields(city=str(city).strip(), key=amap_key)
    return format_weather_for_model(fields, response_format=fmt)


@dataclass
class GetWeatherTool(BaseTool):
    """查询城市实时天气；返回值按 response_format 裁剪，不回传 API 原始 JSON。"""

    meta: ToolMetadata = field(
        default_factory=lambda: ToolMetadata(
            name="get_weather",
            version="1.1.0",
            description=(
                "查询中国城市的当前/今日实时天气（高德实况）。"
                "何时用：用户问某城市现在或今天的天气、气温、风力、湿度。"
                "何时不用：历史天气、多日预报、空气质量、未给出城市时不要猜测。"
                "返回已精简：默认 concise 只含地点/天气/气温；detailed 额外含风向风力湿度等。"
                "温度单位为摄氏度℃。示例：city=\"北京\"，response_format=\"concise\"。"
            ),
            category="search",
            require_auth=False,
            rate_limit=50,
            timeout_seconds=60,
            cost_per_use=100,
        )
    )
    parameters: list[ToolParameter] = field(
        default_factory=lambda: [
            ToolParameter(
                name="city",
                type=ToolParameterType.STRING,
                description=(
                    "城市中文名，如「北京」「上海」「杭州」。"
                    "不要传拼音或过细到区县街道的地址。"
                ),
                required=True,
            ),
            RESPONSE_FORMAT_PARAMETER,
        ]
    )

    def execute(self, args: dict[str, Any]) -> str:
        return get_weather(
            city=args["city"],
            response_format=args.get(
                "response_format", ResponseFormatType.CONCISE.value
            ),
        )


if __name__ == "__main__":
    print(get_weather("北京", response_format="concise"))
    print(get_weather("北京", response_format="detailed"))

from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import BaseModel, Field, field_validator


DEFAULT_CRITERIA = [
    "completeness",
    "correctness",
    "clarity",
]

CRITERIA_HINTS = {
    "completeness": "是否覆盖问题的所有方面",
    "correctness": "信息是否准确",
    "clarity": "表达是否清楚",
    "citation_coverage": "引用是否充分",
    "source_quality": "信息源质量",
    "efficiency": "效率是否合理",
    "readability": "可读性",
    "edge_cases": "边界情况处理",
}


@dataclass
class ReflectionConfig:
    """Reflection 配置：评估轮数、阈值（百分制 7 分）、标准、开关。"""

    enabled: bool = True
    max_retries: int = 2  # 评估轮数；重生成最多 max_retries - 1 次
    confidence_threshold: float = 7.0  # 0~10 分，默认 7 分达标
    criteria: list[str] = field(default_factory=lambda: list(DEFAULT_CRITERIA))
    min_response_chars: int = 80  # 确定性护栏：过短不得高分


class CriticOutput(BaseModel):
    """Critic 结构化输出：{score, issues, suggestion}。"""

    score: float = Field(..., description="综合得分，0~10")
    issues: list[str] = Field(default_factory=list, description="具体问题列表")
    suggestion: str = Field(default="", description="可执行的改进建议")

    @field_validator("score", mode="before")
    @classmethod
    def _coerce_score(cls, value: object) -> float:
        try:
            score = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 0.0
        # 兼容误输出 0~1 的模型：自动放大到 0~10
        if 0.0 <= score <= 1.0:
            score *= 10.0
        return max(0.0, min(10.0, score))

    @field_validator("issues", mode="before")
    @classmethod
    def _coerce_issues(cls, value: object) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            text = value.strip()
            return [text] if text else []
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        return [str(value).strip()] if str(value).strip() else []

    @field_validator("suggestion", mode="before")
    @classmethod
    def _coerce_suggestion(cls, value: object) -> str:
        if value is None:
            return ""
        return str(value).strip()

    @property
    def feedback(self) -> str:
        if self.issues:
            text = "问题：" + "；".join(self.issues)
            if self.suggestion:
                text += f"。改进建议：{self.suggestion}"
            return text
        return self.suggestion or "请提高回答质量。"


def build_evaluation_prompt(
    query: str,
    response: str,
    criteria: list[str],
    threshold: float,
) -> str:
    criteria_lines = []
    for name in criteria:
        hint = CRITERIA_HINTS.get(name, name)
        criteria_lines.append(f"- {name}: {hint}")
    criteria_block = "\n".join(criteria_lines) or "- completeness: 是否覆盖所有方面"

    return f"""你是 Critic。评估以下回答的质量。

问题: {query}
回答: {response}

评估标准：
{criteria_block}

要求：
1. score 使用 0~10 分制（10 分为满分）
2. 综合以上标准给出总分 score
3. 如果 score < {threshold:.1f}，issues 与 suggestion 必须具体、可执行
4. issues 写清「缺什么 / 错什么」，不要只写「质量不好」
5. 只返回 JSON，字段只能是 score / issues / suggestion

输出 JSON:
{{
  "score": 7.5,
  "issues": ["缺少对 XX 的说明", "YY 表述不准确"],
  "suggestion": "请补充...；并修正..."
}}
"""


REGENERATE_PROMPT = """重要：之前的回答需要改进。

用户问题：
{query}

之前的回答（需要改进）：
{response}

反馈：
{feedback}

请根据反馈改进回答。要求：
1. 针对反馈逐项改进，不要重复同样的缺陷
2. 保留原回答中正确且有用的部分
3. 直接输出改进后的纯文本回答，不要 markdown 解释，不要写入文件
"""

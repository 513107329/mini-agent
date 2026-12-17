from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


DEFAULT_CRITERIA = [
    "completeness",  # 是否覆盖问题的所有方面
    "correctness",  # 信息是否准确
    "clarity",  # 表达是否清楚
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
    """对齐文章 ReflectionConfig：评估次数、阈值、标准、开关。"""

    enabled: bool = True
    max_retries: int = 2  # 评估轮数；重生成最多 max_retries - 1 次
    confidence_threshold: float = 0.7
    criteria: list[str] = field(default_factory=lambda: list(DEFAULT_CRITERIA))
    min_response_chars: int = 80  # 确定性护栏：过短不得高分


@dataclass
class EvaluateResult:
    score: float
    criteria_scores: dict[str, float] = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)
    suggestion: str = ""
    feedback: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvaluateResult:
        raw_score = data.get("score", data.get("overall_score", 0.0))
        try:
            score = float(raw_score)
        except (TypeError, ValueError):
            score = 0.0
        score = max(0.0, min(1.0, score))

        criteria_scores: dict[str, float] = {}
        for key, value in (data.get("criteria_scores") or {}).items():
            try:
                criteria_scores[str(key)] = max(0.0, min(1.0, float(value)))
            except (TypeError, ValueError):
                continue

        issues = [str(x) for x in (data.get("issues") or []) if str(x).strip()]
        suggestion = str(
            data.get("suggestion") or data.get("feedback") or ""
        ).strip()
        feedback = suggestion
        if issues:
            feedback = "问题：" + "；".join(issues)
            if suggestion:
                feedback += f"。改进建议：{suggestion}"

        return cls(
            score=score,
            criteria_scores=criteria_scores,
            issues=issues,
            suggestion=suggestion,
            feedback=feedback,
        )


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

    return f"""评估以下回答的质量。

问题: {query}
回答: {response}

评估标准：
{criteria_block}

要求：
1. 对每个标准打分 0.0-1.0，再给出加权平均分 score
2. 如果总分低于 {threshold:.2f}，必须给出具体、可执行的改进建议
3. issues 要条目化，写清「缺什么 / 错什么」，不要只写「质量不好」
4. suggestion 要告诉下一步该怎么改

只返回 JSON：
{{
  "score": 0.75,
  "criteria_scores": {{"completeness": 0.8, "correctness": 0.6, "clarity": 0.6}},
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

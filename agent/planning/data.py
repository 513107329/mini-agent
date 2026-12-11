from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass
class DecompsitionInput:
    query: str
    available_tools: list[str]


Mode = Literal["simple", "standard", "complex"]
ExecutionStrategy = Literal["sequential", "parallel", "dag"]
Priority = Literal["high", "medium", "low"]
StepStatus = Literal["pending", "running", "done", "failed", "skipped"]


@dataclass
class BoundarySpec:
    in_scope: list[str] = field(default_factory=list)
    out_of_scope: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Any) -> BoundarySpec:
        if isinstance(data, BoundarySpec):
            return data
        if not isinstance(data, dict):
            return cls()
        return cls(
            in_scope=list(data.get("in_scope") or []),
            out_of_scope=list(data.get("out_of_scope") or []),
        )


@dataclass
class Subtask:
    id: str
    description: str
    dependencies: list[str] = field(default_factory=list)
    consumes: list[str] = field(default_factory=list)
    produces: list[str] = field(default_factory=list)
    suggested_tools: list[str] = field(default_factory=list)
    suggested_persona: str = ""
    boundaries: list[BoundarySpec] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Subtask:
        boundaries_raw = data.get("boundaries") or []
        boundaries = [
            BoundarySpec.from_dict(item)
            for item in boundaries_raw
            if isinstance(item, (dict, BoundarySpec))
        ]
        return cls(
            id=str(data.get("id") or "").strip() or "unnamed",
            description=str(data.get("description") or "").strip(),
            dependencies=[str(x) for x in (data.get("dependencies") or [])],
            consumes=[str(x) for x in (data.get("consumes") or [])],
            produces=[str(x) for x in (data.get("produces") or [])],
            suggested_tools=[str(x) for x in (data.get("suggested_tools") or [])],
            suggested_persona=str(
                data.get("suggested_persona")
                or data.get("suggested_Personal")
                or ""
            ),
            boundaries=boundaries,
        )


@dataclass
class DecompsitionResult:
    mode: Mode
    complexity_score: float
    subtasks: list[Subtask]
    execution_strategy: ExecutionStrategy

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DecompsitionResult:
        mode = data.get("mode") or "standard"
        if mode not in ("simple", "standard", "complex"):
            mode = "standard"
        strategy = data.get("execution_strategy") or "sequential"
        if strategy not in ("sequential", "parallel", "dag"):
            strategy = "sequential"
        subtasks = [
            Subtask.from_dict(item)
            for item in (data.get("subtasks") or [])
            if isinstance(item, dict)
        ]
        try:
            score = float(data.get("complexity_score") or 0.5)
        except (TypeError, ValueError):
            score = 0.5
        return cls(
            mode=mode,
            complexity_score=max(0.0, min(1.0, score)),
            subtasks=subtasks,
            execution_strategy=strategy,
        )


@dataclass
class CoverageEvaluationInput:
    query: str
    current_synthesis: str
    covered_areas: list[str]
    iteration: int
    max_iterations: int


@dataclass
class GenerateSubquery:
    id: str
    description: str
    target_gap: str
    priority: Priority = "medium"
    suggested_tools: list[str] = field(default_factory=list)
    suggested_persona: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GenerateSubquery:
        priority = data.get("priority") or "medium"
        if priority not in ("high", "medium", "low"):
            priority = "medium"
        return cls(
            id=str(data.get("id") or "").strip() or "subquery",
            description=str(data.get("description") or "").strip(),
            target_gap=str(data.get("target_gap") or "").strip(),
            priority=priority,
            suggested_tools=[str(x) for x in (data.get("suggested_tools") or [])],
            suggested_persona=str(
                data.get("suggested_persona")
                or data.get("suggested_Personal")
                or ""
            ),
        )


@dataclass
class CoverageEvaluationResult:
    overall_coverage: float
    critical_gaps: list[str]
    optional_gaps: list[str]
    should_continue: bool
    recommendations: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CoverageEvaluationResult:
        try:
            coverage = float(data.get("overall_coverage") or 0.0)
        except (TypeError, ValueError):
            coverage = 0.0
        return cls(
            overall_coverage=max(0.0, min(1.0, coverage)),
            critical_gaps=[str(x) for x in (data.get("critical_gaps") or [])],
            optional_gaps=[str(x) for x in (data.get("optional_gaps") or [])],
            should_continue=bool(data.get("should_continue")),
            recommendations=str(data.get("recommendations") or ""),
        )


PLANNING_COVERAGE_PROMPT = """
你是一个任务覆盖评估器。根据用户目标与当前已完成结果，评估覆盖情况。

## 目标
1. 评估整体覆盖率（0~1）
2. 列出关键缺口 / 可选缺口
3. 判断是否还需要继续补缺
4. 给出简短规划建议

用户查询：
{query}

当前综合结果：
{current_synthesis}

计划概览：
{plan_overview}

只返回 JSON：
{{
    "overall_coverage": 0.0,
    "critical_gaps": ["..."],
    "optional_gaps": ["..."],
    "should_continue": false,
    "recommendations": "..."
}}
"""

PLANNING_DECOMPOSITION_PROMPT = """
你是一个任务分解器。把用户查询拆成可执行子任务。

## 目标
1. 输出 3~7 个子任务
2. 标明 dependencies（依赖的其他子任务 id）
3. 标明 consumes / produces
4. 给出 execution_strategy：sequential / parallel / dag
5. 复杂度 0.0~1.0；mode：simple / standard / complex
6. suggested_tools 只写确有必要的工具名

用户查询：
{query}

只返回 JSON：
{{
    "mode": "standard",
    "complexity_score": 0.5,
    "subtasks": [
        {{
            "id": "task_1",
            "description": "...",
            "dependencies": [],
            "consumes": [],
            "produces": ["..."],
            "suggested_tools": [],
            "suggested_persona": "",
            "boundaries": []
        }}
    ],
    "execution_strategy": "sequential"
}}
"""

PLANNING_SUBTASK_EXECUTION_PROMPT = """
你是一个子任务执行器。只完成当前子任务，不要跑题到整个大报告。

总目标：
{goal}

计划概览：
{plan_overview}

当前子任务：
{subtask}

依赖产物（仅上游相关摘要，不是完整历史）：
{dependency_context}

要求：
1. 需要工具时调用工具
2. 最终只返回 JSON：{{"result": "本子任务的结论摘要"}}
3. result 写清楚结论，不要贴大量原始材料，字数在1500字以内
"""

PLANNING_GENERATE_SUBQUERY_PROMPT = """
你是一个研究查询生成器。针对关键缺口生成补充子查询。

## 目标
1. 直接对准 CRITICAL 缺口
2. 避免与已有计划重复
3. 最多生成 {max_subqueries} 条

CRITICAL 缺口：
{critical_gaps}

用户查询：
{query}

计划概览：
{plan_overview}

只返回 JSON：
{{
    "subqueries": [
        {{
            "id": "gap_1",
            "description": "...",
            "target_gap": "...",
            "priority": "high",
            "suggested_tools": [],
            "suggested_persona": ""
        }}
    ]
}}
"""

PLANNING_SUBQUERY_EXECUTION_PROMPT = """
你是一个子查询执行器。只解决当前补充查询。

总目标：
{goal}

当前子查询：
{subquery}

已有相关摘要：
{dependency_context}

要求：
1. 需要工具时调用工具
2. 最终只返回 JSON：{{"result": "本子查询的结论摘要"}}
3. result 写清楚结论，不要贴大量原始材料，字数在1500字以内
"""

PLANNING_SYNTHESIS_PROMPT = """
你是一个任务总结器。根据各步骤摘要，综合成对用户目标的回答。

用户查询：
{goal}

各步骤摘要：
{subtask_results}

要求：
1. 只基于给定摘要，不要编造未提供的事实
2. 结构清晰，可直接交付
3. 只返回 JSON：{{"result": "最终综合回答"}}
"""

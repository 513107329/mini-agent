from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agent.planning.data import ExecutionStrategy, Mode, StepStatus, Subtask


@dataclass
class Artifact:
    id: str
    step_id: str
    summary: str
    content: str
    kind: str = "subtask"


@dataclass
class StepRecord:
    step_id: str
    description: str
    status: StepStatus = "pending"
    dependencies: list[str] = field(default_factory=list)
    summary: str = ""
    artifact_id: str | None = None
    error: str | None = None
    kind: str = "subtask"
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class ContextStore:
    """Planning 模式的单一事实源：计划状态 + 产物，不靠复制完整 messages。"""

    goal: str
    mode: Mode = "standard"
    strategy: ExecutionStrategy = "sequential"
    complexity_score: float = 0.5
    steps: dict[str, StepRecord] = field(default_factory=dict)
    artifacts: dict[str, Artifact] = field(default_factory=dict)
    covered_areas: list[str] = field(default_factory=list)
    iteration: int = 0
    _artifact_seq: int = 0

    def load_subtasks(self, subtasks: list[Subtask]) -> None:
        for subtask in subtasks:
            if subtask.id in self.steps:
                continue
            self.steps[subtask.id] = StepRecord(
                step_id=subtask.id,
                description=subtask.description,
                dependencies=list(subtask.dependencies),
                kind="subtask",
                raw={
                    "consumes": subtask.consumes,
                    "produces": subtask.produces,
                    "suggested_tools": subtask.suggested_tools,
                    "suggested_persona": subtask.suggested_persona,
                },
            )

    def add_gap_steps(
        self,
        items: list[tuple[str, str, list[str]]],
    ) -> list[str]:
        """添加补缺步骤。items: (id, description, dependencies)"""
        created: list[str] = []
        for step_id, description, deps in items:
            unique_id = step_id
            suffix = 1
            while unique_id in self.steps:
                unique_id = f"{step_id}_{suffix}"
                suffix += 1
            self.steps[unique_id] = StepRecord(
                step_id=unique_id,
                description=description,
                dependencies=list(deps),
                kind="subquery",
            )
            created.append(unique_id)
        return created

    def plan_overview(self) -> str:
        if not self.steps:
            return "(暂无计划)"
        lines = [
            f"- [{step.status}] {step.step_id}: {step.description}"
            + (f" <- {step.dependencies}" if step.dependencies else "")
            for step in self.steps.values()
        ]
        return "\n".join(lines)

    def dependency_view(self, step_id: str, max_chars: int = 1200) -> str:
        step = self.steps.get(step_id)
        if step is None:
            return "(无此步骤)"
        if not step.dependencies:
            return "(无上游依赖)"

        chunks: list[str] = []
        for dep_id in step.dependencies:
            dep = self.steps.get(dep_id)
            if dep is None:
                chunks.append(f"### {dep_id}\n(缺失)")
                continue
            summary = dep.summary or "(尚无摘要)"
            if len(summary) > max_chars:
                summary = summary[:max_chars] + "...(已截断)"
            chunks.append(
                f"### {dep_id} [{dep.status}]\n{summary}"
            )
        return "\n\n".join(chunks)

    def all_summaries(self, max_chars_per_step: int = 1500) -> str:
        chunks: list[str] = []
        for step in self.steps.values():
            if step.status != "done":
                continue
            summary = step.summary or "(空)"
            if len(summary) > max_chars_per_step:
                summary = summary[:max_chars_per_step] + "...(已截断)"
            chunks.append(f"### {step.step_id}\n{summary}")
        return "\n\n".join(chunks) if chunks else "(尚无已完成步骤)"

    def mark_running(self, step_id: str) -> None:
        self.steps[step_id].status = "running"
        self.steps[step_id].error = None

    def mark_done(self, step_id: str, content: str, summary: str | None = None) -> None:
        self._artifact_seq += 1
        artifact_id = f"art_{self._artifact_seq}"
        text = (summary or content).strip()
        short = text if len(text) <= 400 else text[:400] + "..."
        self.artifacts[artifact_id] = Artifact(
            id=artifact_id,
            step_id=step_id,
            summary=short,
            content=content,
            kind=self.steps[step_id].kind,
        )
        step = self.steps[step_id]
        step.status = "done"
        step.summary = short
        step.artifact_id = artifact_id
        step.error = None
        if short and short not in self.covered_areas:
            self.covered_areas.append(f"{step_id}: {short[:80]}")

    def mark_failed(self, step_id: str, error: str) -> None:
        step = self.steps[step_id]
        step.status = "failed"
        step.error = error
        step.summary = f"失败: {error}"

    def pending_ready(self) -> list[StepRecord]:
        ready: list[StepRecord] = []
        for step in self.steps.values():
            if step.status != "pending":
                continue
            deps_ok = all(
                self.steps.get(dep_id) is not None
                and self.steps[dep_id].status == "done"
                for dep_id in step.dependencies
            )
            # 依赖失败则本步无法推进
            deps_blocked = any(
                self.steps.get(dep_id) is not None
                and self.steps[dep_id].status == "failed"
                for dep_id in step.dependencies
            )
            if deps_blocked:
                step.status = "skipped"
                step.error = "上游依赖失败"
                continue
            if deps_ok:
                ready.append(step)
        return ready

    def has_pending(self) -> bool:
        return any(step.status == "pending" for step in self.steps.values())

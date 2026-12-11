from dataclasses import dataclass, field
from typing import Literal
from agent.planning.data import ExecutionStrategy, GenerateSubquery, Mode, Subtask

StepStatus = Literal["pending", "running", "completed", "failed", "skipped"]
StepKind = Literal["subtask", "subquery"]


@dataclass
class StepRecord:
    step_id: str
    description: str
    dependencies: list[str]
    status: StepStatus
    kind: StepKind
    summary: str | None = None
    error: str | None = None


@dataclass
class ContextStore:
    goal: str
    mode: Mode = field(default="standard")
    strategy: ExecutionStrategy = field(default="sequential")
    complexity_score: float = field(default=0.5)
    steps: dict[str, StepRecord] = field(default_factory=dict)

    def load_subtasks(self, subtasks: list[Subtask]):
        for subtask in subtasks:
            if subtask.id in self.steps:
                continue
            self.steps[subtask.id] = StepRecord(
                step_id=subtask.id,
                description=subtask.description,
                dependencies=list(subtask.dependencies),
                status="pending",
                kind="subtask",
            )
            
    def add_gap_steps(self, subqueries: list[GenerateSubquery], done_ids: list[str]) -> list[str]:
        created: list[str] = []
        for subquery in subqueries:
            unique_id = subquery.id
            suffix = 1
            if unique_id in self.steps:
                unique_id = f"{subquery.id}_{suffix}"
                suffix += 1
            self.steps[unique_id] = StepRecord(
                step_id=unique_id,
                description=subquery.description,
                dependencies=list(done_ids),
                status="pending",
                kind="subquery",
            )
            created.append(unique_id)
        return created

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
            chunks.append(f"### {dep_id} [{dep.status}]\n{summary}")
        return "\n\n".join(chunks)

    def plan_overview(self) -> str:
        if not self.steps:
            return "(暂无计划)"
        lines = [
            f"- [{step.status}] {step.step_id}: {step.description}"
            + (f" <- {step.dependencies}" if step.dependencies else "")
            for step in self.steps.values()
        ]
        return "\n".join(lines)

    def mark_running(self, step_id: str) -> None:
        self.steps[step_id].status = "running"
        self.steps[step_id].error = None

    def mark_done(self, step_id: str, content: str, summary: str | None = None) -> None:
        self.steps[step_id].status = "completed"
        self.steps[step_id].summary = summary or content
        self.steps[step_id].error = None

    def mark_failed(self, step_id: str, error: str) -> None:
        self.steps[step_id].status = "failed"
        self.steps[step_id].error = error

    def pending_ready(self) -> list[StepRecord]:
        ready: list[StepRecord] = []
        for step in self.steps.values():
            
            if step.status != "pending":
                continue

            deps_ok = all(
                self.steps.get(dep_id) is not None
                and self.steps[dep_id].status == "completed"
                for dep_id in step.dependencies
            )

            dep_blocked = any(
                self.steps.get(dep_id) is not None
                and self.steps[dep_id].status == "failed"
                for dep_id in step.dependencies
            )

            if deps_ok:
                ready.append(step)
            if dep_blocked:
                step.status = "skipped"
                step.error = "上游依赖失败"
                continue

        return ready

    def all_summaries(self, max_chars_per_step: int = 1500) -> str:
        chunks: list[str] = []
        for step in self.steps.values():
            if step.status != "completed":
                continue
            summary = step.summary or "(空)"
            if len(summary) > max_chars_per_step:
                summary = summary[:max_chars_per_step] + "...(已截断)"
            chunks.append(f"### {step.step_id}\n{summary}")
        return "\n\n".join(chunks) if chunks else "(尚无已完成步骤)"

    @property
    def has_pending(self) -> bool:
        return any(step.status == "pending" for step in self.steps.values())

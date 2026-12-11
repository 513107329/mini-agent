from dataclasses import asdict
import json
import re
from unittest import result
from agent.planning.data import (
    PLANNING_COVERAGE_PROMPT,
    PLANNING_DECOMPOSITION_PROMPT,
    PLANNING_SUBQUERY_EXECUTION_PROMPT,
    PLANNING_SUBTASK_EXECUTION_PROMPT,
    PLANNING_SYNTHESIS_PROMPT,
    CoverageEvaluationResult,
    DecompsitionResult,
    GenerateSubquery,
    Subtask,
)
from agent.planning.store import ContextStore, StepRecord
from agent.react import ReactLoop
from main import StopReason


def extract_json(text: str) -> dict:
    text = (text or "").strip()
    if not text:
        raise ValueError("模型返回为空，无法解析 JSON")
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start >= 0 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"无法从模型输出解析 JSON: {text[:200]!r}")


class Planning:
    def __init__(
        self,
        verbose: bool = False,
        provider: str = "deepseek",
        failover: str = "deepseek",
        max_iter: int = 3,
        max_retry: int = 3,
        no_stream: bool = True,
        enable_routing: bool = True,
        coverage_threshold: float = 0.8,
        max_gap_subqueries: int = 3,
    ):
        self.verbose = verbose
        self.max_iter = max_iter
        self.max_retry = max_retry
        self.no_stream = no_stream
        self.provider = provider
        self.failover = failover
        self.enable_routing = enable_routing
        self.coverage_threshold = coverage_threshold
        self.max_gap_subqueries = max_gap_subqueries
        self.context_store: ContextStore | None = None
        self.iter = 0

        self._planner = ReactLoop(
            failover=failover,
            max_iter=max_iter,
            max_retry=max_retry,
            no_stream=no_stream,
            enable_routing=enable_routing,
            provider=provider,
            verbose=verbose,
        )

    def _log(self, message: str) -> None:
        if self.verbose:
            print(message)

    def _ask_json(self, prompt: str) -> dict:
        response = self._planner.provider.chat(
            messages=[
                {
                    "role": "system",
                    "content": "你只返回合法 JSON 对象，不要 markdown，不要额外解释。",
                },
                {"role": "user", "content": prompt},
            ],
            tools=None,
            temperature=0.2,
        )

        data = extract_json(response.content or "")
        if not isinstance(data, dict):
            raise ValueError(f"期望 JSON 对象，实际得到: {type(data).__name__}")
        return data

    def _run_agent(self, prompt: str, time_s: float = 60.0) -> str:
        agent = ReactLoop(
            failover=self.failover,
            max_iter=self.max_iter,
            max_retry=self.max_retry,
            no_stream=self.no_stream,
            enable_routing=self.enable_routing,
            provider=self.provider,
            verbose=self.verbose,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "你是会使用工具的执行助手。"
                        "完成当前步骤后，最终回答必须是 JSON："
                        '{"result":"..."}。'
                    ),
                }
            ],
        )
        reason, content = agent.run(prompt, time_s)
        if reason != StopReason.COMPLETED:
            raise RuntimeError(f"步骤执行未完成 [{reason.value}]: {content}")
        data = extract_json(content or "")
        if isinstance(data, dict) and "result" in data:
            return str(data["result"])
        return content

    def _decompose_task(self, query: str) -> list[Subtask]:
        prompt = PLANNING_DECOMPOSITION_PROMPT.format(query=query)
        data = self._ask_json(prompt)
        decompose_result = DecompsitionResult.from_dict(data)
        if not decompose_result.subtasks:
            raise ValueError("任务分解未返回任何子任务")
        return decompose_result

    def _execute_ready_steps(
        self, subtask_map: dict[str, Subtask], subquery_map: dict[str, GenerateSubquery]
    ):
        guard = 0
        while (
            self.context_store.has_pending
            and guard < len(self.context_store.steps) + 5
        ):
            guard += 1
            ready = self.context_store.pending_ready()

            if not ready:
                for step in self.context_store.steps.values():
                    if step.status == "pending":
                        self.context_store.mark_failed(
                            step.step_id, "依赖无法满足或存在环"
                        )
                break

            for step in ready:
                self.context_store.mark_running(step.step_id)
                self._log(f"[Plan] 执行步骤 {step.step_id}：{step.description}")
                try:
                    if step.kind == "subquery":
                        subquery = subquery_map.get(step.step_id)
                        if subquery is None:
                            subquery = GenerateSubquery(
                                id=step.step_id,
                                description=step.description,
                                target_gap=step.description,
                            )

                        result = self.execute_subquery(subquery)
                    else:
                        subtask = subtask_map.get(step.step_id)
                        if subtask is None:
                            subtask = Subtask(
                                id=step.step_id,
                                description=step.description,
                                dependencies=list(step.dependencies),
                            )
                        result = self.execute_subtask(subtask)
                    self.context_store.mark_done(step.step_id, result)
                    self._log(
                        f"[Plan] 完成 {step.step_id}: {self.context_store.steps[step.step_id].summary}"
                    )
                except Exception as e:
                    self.context_store.mark_failed(step.step_id, str(e))
                    self._log(f"[Plan] 失败 {step.step_id}: {e}")

    def execute_subtask(self, subTask: Subtask):
        goal = self.context_store.goal
        plan_overview = self.context_store.plan_overview()
        dependency_context = self.context_store.dependency_view(subTask.id)
        prompt = PLANNING_SUBTASK_EXECUTION_PROMPT.format(
            goal=goal,
            plan_overview=plan_overview,
            dependency_context=dependency_context,
            subtask=json.dumps(asdict(subTask), ensure_ascii=False, indent=2),
        )
        content = self._run_agent(prompt=prompt, time_s=60.0)
        return content

    def execute_subquery(self, subquery: GenerateSubquery):
        done_ids = [
            step.step_id
            for step in self.context_store.steps.values()
            if step.status == "completed"
        ]
        if subquery.id in self.context_store.steps:
            self.context_store.steps[subquery.id].dependencies = done_ids
            dependencies_context = self.context_store.dependency_view(subquery.id)
        else:
            dependencies_context = self.context_store.all_summaries()

        goal = self.context_store.goal
        plan_overview = self.context_store.plan_overview()

        prompt = PLANNING_SUBQUERY_EXECUTION_PROMPT.format(
            goal=goal,
            dependencies_view=dependencies_context,
            plan_overview=plan_overview,
            subquery=json.dumps(asdict(subquery), ensure_ascii=False, indent=2),
        )
        content = self._run_agent(prompt=prompt, time_s=60.0)
        return content

    def generate_subquery(
        self, critical_gaps: list[str], max_gap_subqueries: int
    ) -> list[GenerateSubquery]:
        prompt = PLANNING_SUBQUERY_EXECUTION_PROMPT.format(
            goal=self.context_store.goal,
            critical_gaps=json.dumps(critical_gaps, ensure_ascii=False, indent=2),
            max_gap_subqueries=max_gap_subqueries,
        )
        content = self._ask_json(prompt=prompt)
        return content

    def _evaluate_coverage(self, draft: str):
        prompt = PLANNING_COVERAGE_PROMPT.format(
            query=self.context_store.goal,
            current_synthesis=draft,
            plan_overview=self.context_store.plan_overview(),
        )
        content = self._ask_json(prompt=prompt)
        return CoverageEvaluationResult.from_dict(content)

    def _synthesize(self):
        subtask_results = self.context_store.all_summaries()
        prompt = PLANNING_SYNTHESIS_PROMPT.format(
            goal=self.context_store.goal,
            subtask_results=subtask_results,
        )
        content = self._ask_json(prompt=prompt)
        return str(content["result"])

    def run(self, query: str):
        query = (query or "").strip()
        if not query:
            raise ValueError("query is required")
        store: ContextStore = ContextStore(goal=query)
        subtask_map: dict[str, Subtask] = {}
        subquery_map: dict[str, GenerateSubquery] = {}
        self.context_store = store
        decompose_result = self._decompose_task(query)
        self._log(
            f"分解为 {len(decompose_result.subtasks)} 个子任务: 策略：{decompose_result.execution_strategy} 模式：{decompose_result.mode} 复杂度：{decompose_result.complexity_score}"
        )
        subtask_map = {subtask.id: subtask for subtask in decompose_result.subtasks}
        store.mode = decompose_result.mode
        store.strategy = decompose_result.execution_strategy
        store.complexity_score = decompose_result.complexity_score
        store.load_subtasks(decompose_result.subtasks)

        final_answer = ""

        while self.iter < self.max_iter:
            self._log(f"迭代 {self.iter + 1} 开始")
            self.iter += 1
            self._execute_ready_steps(subtask_map, subquery_map)

            try:
                draft = self._synthesize()
            except Exception as e:
                draft = self.context_store.all_summaries()
                self._log(f"迭代 {self.iter + 1} 合成失败， 回退摘要：{e}")

            coverage = self._evaluate_coverage(draft)
            if (
                not coverage.should_continue
                or not coverage.critical_gaps
                or coverage.overall_coverage >= self.coverage_threshold
            ):
                self._log(f"迭代 {self.iter + 1} 覆盖评估通过， 结束")
                break

            subqueries = self.generate_subquery(
                coverage.critical_gaps, self.max_gap_subqueries
            )

            if not subqueries:
                self._log(f"迭代 {self.iter + 1} 没有生成子查询， 结束")
                break

            done_ids = [
                step.step_id
                for step in self.context_store.steps.values()
                if step.status == "completed"
            ]

            created = store.add_gap_steps(subqueries, done_ids)

            for item, new_id in zip(subqueries, created):
                item.id = new_id
                subquery_map[new_id] = item
            self._log(f"[Plan] 新增补缺步骤: {created}")

            final_answer = draft

        if not final_answer:
            final_answer = self._synthesize()

        return final_answer


if __name__ == "__main__":
    planning = Planning(verbose=True)
    planning.run(query="研究 OpenAI 写一份竞争分析报告")

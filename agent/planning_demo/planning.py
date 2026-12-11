from __future__ import annotations

import json
import re
from dataclasses import asdict
from typing import Any

from agent.planning.data import (
    PLANNING_COVERAGE_PROMPT,
    PLANNING_DECOMPOSITION_PROMPT,
    PLANNING_GENERATE_SUBQUERY_PROMPT,
    PLANNING_SUBQUERY_EXECUTION_PROMPT,
    PLANNING_SUBTASK_EXECUTION_PROMPT,
    PLANNING_SYNTHESIS_PROMPT,
    CoverageEvaluationResult,
    DecompsitionResult,
    GenerateSubquery,
    Subtask,
)
from agent.planning.store import ContextStore
from agent.react import ReactLoop
from agent.types import StopReason


def extract_json(text: str) -> Any:
    """从模型输出中提取 JSON（容忍 markdown 代码块与前后废话）。"""
    raw = (text or "").strip()
    if not raw:
        raise ValueError("模型返回为空，无法解析 JSON")

    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw, re.IGNORECASE)
    if fence:
        raw = fence.group(1).strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    for opener, closer in (("{", "}"), ("[", "]")):
        start = raw.find(opener)
        end = raw.rfind(closer)
        if start >= 0 and end > start:
            try:
                return json.loads(raw[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"无法从模型输出解析 JSON: {text[:200]!r}")


class PlanningLoop:
    """
    Planning 模式：
    - ContextStore 维护计划/产物（单一事实源）
    - 每步 LLM 只拿投影视图（goal + 概览 + 当前步骤 + 依赖摘要）
    - 结构化步骤（分解/覆盖/综合）走无工具 chat
    - 执行步骤走独立 ReactLoop（可调用工具），不继承完整对话历史
    """

    def __init__(
        self,
        *,
        provider: str | None = "deepseek",
        failover: str | None = None,
        max_iter: int = 3,
        max_retry: int = 3,
        enable_routing: bool = True,
        max_gap_subqueries: int = 3,
        verbose: bool = False,
        no_stream: bool = True,
        coverage_threshold: float = 0.85,
    ):
        self.max_iter = max_iter
        self.max_retry = max_retry
        self.enable_routing = enable_routing
        self.max_gap_subqueries = max_gap_subqueries
        self.verbose = verbose
        self.no_stream = no_stream
        self.coverage_threshold = coverage_threshold
        self.provider_name = provider
        self.failover = failover

        # 结构化调用共用一个 worker 的 provider；执行步骤每次新建 ReactLoop
        self._planner = ReactLoop(
            provider=provider,
            failover=failover,
            max_retry=max_retry,
            verbose=verbose,
            no_stream=True,
            enable_routing=enable_routing,
            max_iter=4,
        )
        self.store: ContextStore | None = None

    def _log(self, message: str) -> None:
        if self.verbose:
            print(message)

    def _ask_json(self, prompt: str) -> dict[str, Any]:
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

    def _run_agent(self, prompt: str, timeout_s: float = 120.0) -> str:
        loop = ReactLoop(
            provider=self.provider_name,
            failover=self.failover,
            max_retry=self.max_retry,
            verbose=self.verbose,
            no_stream=self.no_stream,
            enable_routing=True,
            max_iter=8,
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
        reason, content = loop.run(prompt, timeout_s=timeout_s)
        if reason != StopReason.COMPLETED:
            raise RuntimeError(f"步骤执行未完成 [{reason.value}]: {content}")
        data = extract_json(content)
        if isinstance(data, dict) and "result" in data:
            return str(data["result"])
        return content

    def decompose_query(self, query: str) -> DecompsitionResult:
        data = self._ask_json(PLANNING_DECOMPOSITION_PROMPT.format(query=query))
        result = DecompsitionResult.from_dict(data)
        if not result.subtasks:
            raise ValueError("任务分解未返回任何子任务")
        return result

    def execute_subtask(self, store: ContextStore, subtask: Subtask) -> str:
        prompt = PLANNING_SUBTASK_EXECUTION_PROMPT.format(
            goal=store.goal,
            plan_overview=store.plan_overview(),
            subtask=json.dumps(asdict(subtask), ensure_ascii=False, indent=2),
            dependency_context=store.dependency_view(subtask.id),
        )
        return self._run_agent(prompt)

    def execute_subquery(self, store: ContextStore, subquery: GenerateSubquery) -> str:
        # 补缺步骤默认依赖所有已完成步骤的摘要视图
        done_ids = [
            step.step_id for step in store.steps.values() if step.status == "done"
        ]
        # 临时借用 dependency_view：构造一个虚拟依赖列表
        if subquery.id in store.steps:
            store.steps[subquery.id].dependencies = done_ids
            dependency_context = store.dependency_view(subquery.id)
        else:
            dependency_context = store.all_summaries()

        prompt = PLANNING_SUBQUERY_EXECUTION_PROMPT.format(
            goal=store.goal,
            subquery=json.dumps(asdict(subquery), ensure_ascii=False, indent=2),
            dependency_context=dependency_context,
        )
        return self._run_agent(prompt)

    def generate_subqueries(
        self,
        store: ContextStore,
        critical_gaps: list[str],
        max_subqueries: int,
    ) -> list[GenerateSubquery]:
        if not critical_gaps:
            return []
        data = self._ask_json(
            PLANNING_GENERATE_SUBQUERY_PROMPT.format(
                query=store.goal,
                critical_gaps="\n".join(f"- {gap}" for gap in critical_gaps),
                max_subqueries=max_subqueries,
                plan_overview=store.plan_overview(),
            )
        )
        items = data.get("subqueries") or []
        return [
            GenerateSubquery.from_dict(item)
            for item in items
            if isinstance(item, dict)
        ][:max_subqueries]

    def evaluate_coverage(self, store: ContextStore) -> CoverageEvaluationResult:
        data = self._ask_json(
            PLANNING_COVERAGE_PROMPT.format(
                query=store.goal,
                current_synthesis=store.all_summaries(),
                covered_areas="\n".join(f"- {x}" for x in store.covered_areas)
                or "(无)",
                plan_overview=store.plan_overview(),
            )
        )
        return CoverageEvaluationResult.from_dict(data)

    def synthesize(self, store: ContextStore) -> str:
        data = self._ask_json(
            PLANNING_SYNTHESIS_PROMPT.format(
                goal=store.goal,
                subtask_results=store.all_summaries(),
            )
        )
        return str(data.get("result") or "").strip()

    def _execute_ready_steps(
        self,
        store: ContextStore,
        subtask_map: dict[str, Subtask],
        subquery_map: dict[str, GenerateSubquery],
    ) -> None:
        """按依赖就绪顺序执行；同批 ready 的步骤串行跑（避免打爆限流）。"""
        guard = 0
        while store.has_pending() and guard < len(store.steps) + 5:
            guard += 1
            ready = store.pending_ready()
            if not ready:
                # 剩下的 pending 可能存在环或悬空依赖
                for step in store.steps.values():
                    if step.status == "pending":
                        store.mark_failed(step.step_id, "依赖无法满足或存在环")
                break

            for step in ready:
                store.mark_running(step.step_id)
                self._log(f"[Plan] 执行步骤 {step.step_id}: {step.description}")
                try:
                    if step.kind == "subquery":
                        subquery = subquery_map.get(step.step_id)
                        if subquery is None:
                            subquery = GenerateSubquery(
                                id=step.step_id,
                                description=step.description,
                                target_gap=step.description,
                            )
                        result = self.execute_subquery(store, subquery)
                    else:
                        subtask = subtask_map.get(step.step_id)
                        if subtask is None:
                            subtask = Subtask(
                                id=step.step_id,
                                description=step.description,
                                dependencies=list(step.dependencies),
                            )
                        result = self.execute_subtask(store, subtask)
                    store.mark_done(step.step_id, result)
                    self._log(f"[Plan] 完成 {step.step_id}: {store.steps[step.step_id].summary}")
                except Exception as e:
                    store.mark_failed(step.step_id, str(e))
                    self._log(f"[Plan] 失败 {step.step_id}: {e}")

    def run(self, query: str) -> str:
        query = (query or "").strip()
        if not query:
            raise ValueError("query 不能为空")

        store = ContextStore(goal=query)
        self.store = store
        subtask_map: dict[str, Subtask] = {}
        subquery_map: dict[str, GenerateSubquery] = {}

        self._log(f"[Plan] 分解任务: {query}")
        decomposition = self.decompose_query(query)
        store.mode = decomposition.mode
        store.strategy = decomposition.execution_strategy
        store.complexity_score = decomposition.complexity_score
        store.load_subtasks(decomposition.subtasks)
        subtask_map.update({item.id: item for item in decomposition.subtasks})
        self._log(
            f"[Plan] mode={store.mode} strategy={store.strategy} "
            f"score={store.complexity_score}\n{store.plan_overview()}"
        )

        final_answer = ""
        for iteration in range(1, self.max_iter + 1):
            store.iteration = iteration
            self._log(f"[Plan] ===== 第 {iteration}/{self.max_iter} 轮 =====")

            self._execute_ready_steps(store, subtask_map, subquery_map)

            try:
                draft = self.synthesize(store)
            except Exception as e:
                draft = store.all_summaries()
                self._log(f"[Plan] 综合失败，回退摘要: {e}")

            coverage = self.evaluate_coverage(store)
            self._log(
                f"[Plan] 覆盖率={coverage.overall_coverage:.2f} "
                f"continue={coverage.should_continue} "
                f"critical={coverage.critical_gaps}"
            )

            final_answer = draft
            enough = coverage.overall_coverage >= self.coverage_threshold
            if enough or not coverage.should_continue or not coverage.critical_gaps:
                break
            if iteration >= self.max_iter:
                break

            gaps = self.generate_subqueries(
                store,
                coverage.critical_gaps,
                self.max_gap_subqueries,
            )
            if not gaps:
                self._log("[Plan] 未生成补缺子查询，结束")
                break

            done_ids = [
                step.step_id for step in store.steps.values() if step.status == "done"
            ]
            created = store.add_gap_steps(
                [
                    (item.id, item.description, list(done_ids))
                    for item in gaps
                ]
            )
            for item, new_id in zip(gaps, created):
                # 若 id 被改写，同步映射
                item.id = new_id
                subquery_map[new_id] = item
            self._log(f"[Plan] 新增补缺步骤: {created}")

        if not final_answer:
            final_answer = self.synthesize(store)
        return final_answer


if __name__ == "__main__":
    planning_loop = PlanningLoop(verbose=True, no_stream=True, max_iter=2)
    answer = planning_loop.run(query="研究 OpenAI 写一份竞争分析报告")
    print("\n===== 最终回答 =====\n")
    print(answer)

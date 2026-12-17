from __future__ import annotations

from agent.react import ReactLoop
from agent.reflection.data import (
    EvaluateResult,
    ReflectionConfig,
    REGENERATE_PROMPT,
    build_evaluation_prompt,
)
from agent.types import StopReason
from utils.run_logger import RunLogger
from utils.util import extract_json


class ReflectionAgent:
    """
    Reflection 模式：
    生成 → 评估 →（不达标且仍有重试额度）带反馈重生成 → 再评估
    max_retries 表示评估轮数；重生成最多 max_retries - 1 次。
    Reflection 失败时优雅降级，返回当前最好结果。
    """

    def __init__(
        self,
        verbose: bool = False,
        provider: str = "deepseek",
        failover: str | None = None,
        max_retry: int = 2,
        no_stream: bool = True,
        max_iter: int = 10,
        enable_routing: bool = True,
        coverage_threshold: float = 0.7,
        enabled: bool = True,
        criteria: list[str] | None = None,
        config: ReflectionConfig | None = None,
    ):
        self.name = "ReflectionAgent"
        self.verbose = verbose
        self._logger = RunLogger()

        if config is None:
            kwargs = {
                "enabled": enabled,
                "max_retries": max(1, max_retry),
                "confidence_threshold": coverage_threshold,
            }
            if criteria is not None:
                kwargs["criteria"] = list(criteria)
            config = ReflectionConfig(**kwargs)
        self.config = config

        self._executor = ReactLoop(
            logger=self._logger,
            max_iter=max_iter,
            provider=provider,
            failover=failover,
            max_retry=1,
            no_stream=no_stream,
            enable_routing=enable_routing,
            verbose=verbose,
        )
        # 评估复用同一 provider，但只走无工具 chat，避免路由/工具成本
        self._eval_provider = self._executor.provider

        self.result: str | None = None
        self.last_score: float = 0.0
        self.last_eval: EvaluateResult | None = None

    def _log(self, message: str) -> None:
        if self.verbose:
            print(message)

    def _apply_guards(self, response: str, evaluation: EvaluateResult) -> EvaluateResult:
        """确定性护栏：防止明显不合理的高分。"""
        text = (response or "").strip()
        if (
            len(text) < self.config.min_response_chars
            and evaluation.score > 0.8
        ):
            evaluation.score = min(evaluation.score, 0.5)
            issue = (
                f"回答过短（{len(text)} < {self.config.min_response_chars} 字符），"
                "不应给出高分"
            )
            if issue not in evaluation.issues:
                evaluation.issues.append(issue)
            if not evaluation.suggestion:
                evaluation.suggestion = "请补充更多具体内容、论据或结构完整的段落。"
            evaluation.feedback = (
                "问题："
                + "；".join(evaluation.issues)
                + f"。改进建议：{evaluation.suggestion}"
            )
            self._log(f"[Reflection] 护栏触发：短回答高分，score→{evaluation.score}")
        return evaluation

    def evaluate(self, query: str, response: str) -> EvaluateResult:
        prompt = build_evaluation_prompt(
            query=query,
            response=response,
            criteria=self.config.criteria,
            threshold=self.config.confidence_threshold,
        )
        self._logger.log(
            "llm_request",
            phase="reflection_evaluate",
            turn=0,
            provider=getattr(self._eval_provider.config, "name", ""),
            model=getattr(self._eval_provider.config, "model_name", ""),
            message_count=2,
        )
        chat_result = self._eval_provider.chat(
            messages=[
                {
                    "role": "system",
                    "content": "你是严格的质量评估器。只返回合法 JSON，不要 markdown。",
                },
                {"role": "user", "content": prompt},
            ],
            tools=None,
            temperature=0.0,
        )
        data = extract_json(chat_result.content or "")
        evaluation = EvaluateResult.from_dict(data)
        evaluation = self._apply_guards(response, evaluation)
        self._logger.log(
            "llm_response",
            phase="reflection_evaluate",
            turn=0,
            provider=getattr(self._eval_provider.config, "name", ""),
            score=evaluation.score,
            issues=evaluation.issues,
        )
        return evaluation

    def regenerate(self, query: str, response: str, evaluation: EvaluateResult) -> str:
        feedback = evaluation.feedback or evaluation.suggestion or "请提高回答质量。"
        prompt = REGENERATE_PROMPT.format(
            query=query,
            response=response,
            feedback=feedback,
        )
        status, content = self._executor.run(prompt)
        if status != StopReason.COMPLETED:
            raise RuntimeError(f"重生成失败 [{status.value}]: {content}")
        return content

    def run(self, query: str) -> str:
        query = (query or "").strip()
        if not query:
            raise ValueError("query 不能为空")

        status, initial = self._executor.run(query)
        if status != StopReason.COMPLETED:
            # 初始生成失败无法降级，只能抛出
            raise RuntimeError(f"初始生成失败 [{status.value}]: {initial}")

        self.result = initial
        self.last_score = 0.0
        self.last_eval = None

        if not self.config.enabled:
            self._log("[Reflection] 已关闭，直接返回初稿")
            return self.result

        for eval_round in range(self.config.max_retries):
            self._log(
                f"[Reflection] 评估轮次 {eval_round + 1}/{self.config.max_retries}"
            )
            try:
                evaluation = self.evaluate(query, self.result)
            except Exception as e:
                self._log(f"[Reflection] 评估失败，返回当前结果: {e}")
                break

            self.last_eval = evaluation
            self.last_score = evaluation.score
            self._log(
                f"[Reflection] score={evaluation.score:.2f} "
                f"threshold={self.config.confidence_threshold:.2f} "
                f"issues={evaluation.issues}"
            )

            if evaluation.score >= self.config.confidence_threshold:
                self._log("[Reflection] 已达标，结束")
                break

            # 最后一轮评估不通过：不再重生成，返回当前最好结果
            if eval_round >= self.config.max_retries - 1:
                self._log("[Reflection] 已达最大评估次数，返回当前结果")
                break

            try:
                improved = self.regenerate(query, self.result, evaluation)
                if improved and improved.strip():
                    self.result = improved
                    self._log("[Reflection] 已根据反馈重生成")
                else:
                    self._log("[Reflection] 重生成结果为空，保留原结果")
            except Exception as e:
                self._log(f"[Reflection] 重生成失败，返回当前结果: {e}")
                break

        return self.result or initial


if __name__ == "__main__":
    agent = ReflectionAgent(verbose=True, max_retry=2)
    print(agent.run("请帮我生成一个200字的文章，主题是人工智能"))

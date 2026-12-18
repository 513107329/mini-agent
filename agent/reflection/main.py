from __future__ import annotations

from dataclasses import dataclass

from pydantic import ValidationError

from agent.react import ReactLoop
from agent.reflection.data import (
    CriticOutput,
    ReflectionConfig,
    REGENERATE_PROMPT,
    build_evaluation_prompt,
)
from agent.types import StopReason
from utils.run_logger import RunLogger
from utils.util import extract_json


@dataclass
class ReflectionRunResult:
    """单次运行：质量分 + 任务 token。"""

    text: str
    score: float
    tokens: int
    reflection_enabled: bool


class ReflectionAgent:
    """
    Reflection 模式：
    生成 → Critic 评估 →（不达标且仍有重试额度）带反馈重生成 → 再评估
    Critic 输出 {score, issues, suggestion}，pydantic 解析；阈值默认 7 分（0~10）。
    max_retries 表示评估轮数；重生成最多 max_retries - 1 次。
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
        coverage_threshold: float = 7.0,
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
        self._eval_provider = self._executor.provider

        self.result: str | None = None
        self.last_score: float = 0.0
        self.last_eval: CriticOutput | None = None
        self.total_tokens: int = 0

    def _log(self, message: str) -> None:
        if self.verbose:
            print(message)

    def _token_snapshot(self) -> int:
        return int(self._eval_provider.usage_tracker.total.total_token)

    def _apply_guards(self, response: str, critic: CriticOutput) -> CriticOutput:
        """确定性护栏：过短回答不得高分（>8）。"""
        text = (response or "").strip()
        if len(text) < self.config.min_response_chars and critic.score > 8.0:
            issue = (
                f"回答过短（{len(text)} < {self.config.min_response_chars} 字符），"
                "不应给出高分"
            )
            issues = list(critic.issues)
            if issue not in issues:
                issues.append(issue)
            suggestion = critic.suggestion or "请补充更多具体内容、论据或结构完整的段落。"
            critic = CriticOutput(
                score=min(critic.score, 5.0),
                issues=issues,
                suggestion=suggestion,
            )
            self._log(f"[Reflection] 护栏触发：短回答高分，score→{critic.score}")
        return critic

    def evaluate(self, query: str, response: str) -> CriticOutput:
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
                    "content": (
                        "你是 Critic。只返回 JSON 对象，字段必须是 "
                        "score / issues / suggestion。score 为 0~10 分。"
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            tools=None,
            temperature=0.0,
        )
        raw = extract_json(chat_result.content or "")
        try:
            critic = CriticOutput.model_validate(raw)
        except ValidationError as e:
            raise ValueError(f"Critic 输出不符合 schema: {e}") from e

        critic = self._apply_guards(response, critic)
        self._logger.log(
            "llm_response",
            phase="reflection_evaluate",
            turn=0,
            provider=getattr(self._eval_provider.config, "name", ""),
            score=critic.score,
            issues=critic.issues,
            suggestion=critic.suggestion,
        )
        return critic

    def regenerate(self, query: str, response: str, critic: CriticOutput) -> str:
        prompt = REGENERATE_PROMPT.format(
            query=query,
            response=response,
            feedback=critic.feedback,
        )
        status, content = self._executor.run(prompt)
        if status != StopReason.COMPLETED:
            raise RuntimeError(f"重生成失败 [{status.value}]: {content}")
        return content

    def run(self, query: str) -> str:
        return self.run_with_metrics(query).text

    def run_with_metrics(self, query: str) -> ReflectionRunResult:
        """
        跑一次任务并返回 text / score / tokens。
        tokens = 产出答案所消耗的 token（开启 Reflection 时含评估与重生成）。
        关闭 Reflection 时，额外的打分 Critic 不计入 tokens。
        """
        query = (query or "").strip()
        if not query:
            raise ValueError("query 不能为空")

        start_tokens = self._token_snapshot()
        self.result = None
        self.last_score = 0.0
        self.last_eval = None
        self.total_tokens = 0

        status, initial = self._executor.run(query)
        if status != StopReason.COMPLETED:
            raise RuntimeError(f"初始生成失败 [{status.value}]: {initial}")
        self.result = initial

        if not self.config.enabled:
            self._log("[Reflection] 已关闭：只计生成 token，再用 Critic 量一次质量")
            tokens_after_gen = self._token_snapshot() - start_tokens
            try:
                critic = self.evaluate(query, self.result)
                self.last_eval = critic
                self.last_score = critic.score
            except Exception as e:
                self._log(f"[Reflection] 关闭模式下质量评分失败: {e}")
                self.last_score = 0.0
            self.total_tokens = tokens_after_gen
            return ReflectionRunResult(
                text=self.result,
                score=self.last_score,
                tokens=self.total_tokens,
                reflection_enabled=False,
            )

        for eval_round in range(self.config.max_retries):
            self._log(
                f"[Reflection] 评估轮次 {eval_round + 1}/{self.config.max_retries}"
            )
            try:
                critic = self.evaluate(query, self.result)
            except Exception as e:
                self._log(f"[Reflection] 评估失败，返回当前结果: {e}")
                break

            self.last_eval = critic
            self.last_score = critic.score
            self._log(
                f"[Reflection] score={critic.score:.1f}/10 "
                f"threshold={self.config.confidence_threshold:.1f} "
                f"issues={critic.issues}"
            )

            if critic.score >= self.config.confidence_threshold:
                self._log("[Reflection] 已达标，结束")
                break

            if eval_round >= self.config.max_retries - 1:
                self._log("[Reflection] 已达最大评估次数，返回当前结果")
                break

            try:
                improved = self.regenerate(query, self.result, critic)
                if improved and improved.strip():
                    self.result = improved
                    self._log("[Reflection] 已根据反馈重生成")
                else:
                    self._log("[Reflection] 重生成结果为空，保留原结果")
            except Exception as e:
                self._log(f"[Reflection] 重生成失败，返回当前结果: {e}")
                break

        self.total_tokens = self._token_snapshot() - start_tokens
        return ReflectionRunResult(
            text=self.result or initial,
            score=self.last_score,
            tokens=self.total_tokens,
            reflection_enabled=True,
        )


def compare_reflection(
    query: str,
    *,
    provider: str = "deepseek",
    max_retry: int = 2,
    coverage_threshold: float = 7.0,
    verbose: bool = True,
) -> tuple[ReflectionRunResult, ReflectionRunResult]:
    """
    同一任务各跑一次：Reflection 关 / 开。
    各自记录一个质量分（score）和一个任务 token 数。
    """
    print("\n===== Reflection OFF =====")
    off_agent = ReflectionAgent(
        verbose=verbose,
        provider=provider,
        max_retry=max_retry,
        coverage_threshold=coverage_threshold,
        enabled=False,
    )
    off = off_agent.run_with_metrics(query)

    print("\n===== Reflection ON =====")
    on_agent = ReflectionAgent(
        verbose=verbose,
        provider=provider,
        max_retry=max_retry,
        coverage_threshold=coverage_threshold,
        enabled=True,
    )
    on = on_agent.run_with_metrics(query)

    print("\n===== 对比（质量 / token）=====")
    print(f"{'mode':<18}{'score':>8}{'tokens':>10}")
    print("-" * 36)
    print(f"{'Reflection OFF':<18}{off.score:>8.1f}{off.tokens:>10}")
    print(f"{'Reflection ON':<18}{on.score:>8.1f}{on.tokens:>10}")
    print("-" * 36)
    print(
        f"{'delta (ON-OFF)':<18}"
        f"{(on.score - off.score):>+8.1f}"
        f"{(on.tokens - off.tokens):>+10}"
    )
    return off, on


if __name__ == "__main__":
    compare_reflection(
        "请帮我生成一个200字的文章，主题是怎么做一个好玩的游戏",
        coverage_threshold=9.0,
        max_retry=2,
        verbose=True,
    )

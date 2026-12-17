from difflib import SequenceMatcher
import json
import re
import time
from agent.types import Budget, StopReason
from providers import ChatResponse, ToolCallRequest, get_failover_provider, get_provider
from tools.registry import toolRegistry
from tools.tool import ToolResult, ToolResultMeta
from utils.run_logger import RunLogger, tokens_from_usage
from utils.tool import execute_with_timeout


class ReactLoop:
    def __init__(
        self,
        failover: str | None = None,
        provider: str | None = None,
        max_iter: int = 10,
        verbose: bool = False,
        no_stream: bool = False,
        enable_routing: bool = True,
        max_retry: int = 3,
        messages: list[dict] | None = None,
        logger: RunLogger | None = None,
    ):
        self.max_iter = max_iter
        self.enable_routing = enable_routing
        self.routed_tools: list[dict] | None = None  # 本次任务路由后的工具 schema
        self.last_route_categories: list[str] | None = None
        self.last_route_tokens: int = 0
        self.verbose = verbose
        self.no_stream = no_stream
        self.messages = messages or [
            {
                "role": "system",
                "content": "",
            }
        ]
        self.iter = 0
        self.max_retry = max_retry
        self.last_tool_call_fp: str = ""  # 上一次调用的工具指纹
        self.consecutive_repeats: int = 0  # 连续重复调用次数
        self.last_assistant_content: str = ""  # 上一轮助手文本回复
        self.start_time: float = 0.0
        self.logger = logger
        self._run_start_tokens: int = 0

        if failover is not None:
            self.provider = get_failover_provider(
                names=failover.split(","), max_retry=max_retry
            )
        elif provider is not None:
            self.provider = get_provider(name=provider, max_retry=max_retry)
        else:
            raise ValueError("请输入正确的provider或failover")

    def _provider_name(self) -> str:
        return getattr(getattr(self.provider, "config", None), "name", "") or ""

    def _model_name(self) -> str:
        return getattr(getattr(self.provider, "config", None), "model_name", "") or ""

    def _latest_usage_tokens(self) -> dict:
        records = self.provider.usage_tracker.records
        if not records:
            return {}
        return tokens_from_usage(records[-1])

    def _finish(
        self, reason: StopReason, message: str
    ) -> tuple[StopReason, str]:
        if self.logger is not None:
            run_tokens = (
                self.provider.usage_tracker.total.total_token - self._run_start_tokens
            )
            tokens = {
                **self._latest_usage_tokens(),
                "run_total_token": run_tokens,
            }
            self.logger.set_turn(self.iter)
            self.logger.stop(
                reason=reason.value,
                message=message,
                latency_ms=round((time.monotonic() - self.start_time) * 1000, 2),
                tokens=tokens,
            )
        self._reset_loop_state()
        return (reason, message)

    def _reset_loop_state(self) -> None:
        """重置单次任务的运行状态（迭代轮次、计时与收敛检测状态）"""
        self.iter = 0
        self.last_tool_call_fp = ""
        self.consecutive_repeats = 0
        self.last_assistant_content = ""
        self.start_time = 0.0

    def _check_text_convergence(
        self, content: str | None, threshold: float = 0.9
    ) -> bool:
        """检测连续两轮助手文本回复是否高度相似（排除空文本）"""
        curr = (content or "").strip()
        if not curr:
            self.last_assistant_content = ""
            return False

        prev = self.last_assistant_content
        self.last_assistant_content = curr
        if not prev:
            return False

        return SequenceMatcher(None, prev, curr).ratio() >= threshold

    def _check_tool_loop(self, tool_name: str, tool_args: dict) -> tuple[bool, str]:
        """
        死循环检测
        返回: (是否熔断, 警告提示信息)
        """
        fp = f"{tool_name}:{json.dumps(tool_args, sort_keys=True, ensure_ascii=False)}"

        if fp == self.last_tool_call_fp:
            self.consecutive_repeats += 1
        else:
            self.last_tool_call_fp = fp
            self.consecutive_repeats = 1

        # 连续 3 次 -> 触发硬熔断
        if self.consecutive_repeats >= 3:
            return True, "连续三次完全相同的工具调用，触发硬熔断"

        # 连续 2 次 -> 注入给模型的警告 Observation
        if self.consecutive_repeats == 2:
            warning = "\n[系统警告]: 检测到你连续两次使用了完全相同的参数调用此工具，且结果未变化。请更换思路或调整参数，切勿重复调用！"
            return False, warning

        return False, ""

    def _execute_tool_calls(self, tool_calls: list[ToolCallRequest]) -> str | None:
        """统一执行流式/非流式工具调用，包含死循环检测与悬空 tool_call 兜底"""
        for idx, tc in enumerate(tool_calls):
            tool_id = tc.tool_id
            tool_name = tc.tool_name

            try:
                tool_args = json.loads(tc.tool_args) if tc.tool_args else {}
            except json.JSONDecodeError as e:
                tool_result = f"错误：工具参数 JSON 解析失败 ({e})"
                if self.logger is not None:
                    self.logger.tool_call(
                        tool_id=tool_id,
                        tool_name=tool_name,
                        tool_args=tc.tool_args,
                    )
                    self.logger.tool_result(
                        tool_id=tool_id,
                        tool_name=tool_name,
                        ok=False,
                        content=None,
                        error=tool_result,
                        latency_ms=0,
                    )
                self.messages.append(
                    {"role": "tool", "content": tool_result, "tool_call_id": tool_id}
                )
                if self.verbose:
                    print(f"Observation: {tool_result}")
                continue

            is_circuit_break, warning_msg = self._check_tool_loop(tool_name, tool_args)
            if is_circuit_break:
                print(f"\n[Circuit Breaker]: {warning_msg}")
                # 为当前及后续所有未执行的 tool_call 补齐占位 tool 消息，防止悬空 tool_call_id 导致下次请求报 400
                for remaining_tc in tool_calls[idx:]:
                    self.messages.append(
                        {
                            "role": "tool",
                            "content": f"已跳过执行：{warning_msg}",
                            "tool_call_id": remaining_tc.tool_id,
                        }
                    )
                break_msg = f"任务因死循环熔断终止：{warning_msg}"
                self.messages.append({"role": "assistant", "content": break_msg})
                return self._finish(StopReason.CONVERGED, break_msg)

            if self.logger is not None:
                self.logger.tool_call(
                    tool_id=tool_id,
                    tool_name=tool_name,
                    tool_args=tool_args,
                )

            tool = toolRegistry.get_tool(tool_name)
            tool_started = time.monotonic()
            if tool is None:
                tool_str = f"错误：未注册的工具 '{tool_name}'"
                tool_result = ToolResult(
                    ok=False,
                    content="",
                    error=tool_str,
                    meta=ToolResultMeta(execute_time=0),
                )
            else:
                tool_result: ToolResult = execute_with_timeout(tool, tool_args)
            tool_latency_ms = round((time.monotonic() - tool_started) * 1000, 2)

            content = tool_result.content or tool_result.error or ""
            if warning_msg:
                print(f"\n[Warning]: {warning_msg.strip()}")
                content = f"{content}{warning_msg}"

            if self.logger is not None:
                self.logger.tool_result(
                    tool_id=tool_id,
                    tool_name=tool_name,
                    ok=tool_result.ok,
                    content=tool_result.content,
                    error=tool_result.error,
                    latency_ms=tool_latency_ms,
                )

            self.messages.append(
                {
                    "role": "tool",
                    "content": content,
                    "tool_call_id": tool_id,
                }
            )
            if self.verbose:
                print(f"Observation: {tool_result}")

        return None

    def _handle_tool_turn(self, result: ChatResponse) -> tuple[StopReason, str] | None:
        """处理模型返回 tool_calls 的一轮：先判文本收敛，再执行工具调用"""
        if self._check_text_convergence(result.content):
            converged_msg = "连续两轮模型回复高度相似，判定为收敛，任务终止。"
            if self.verbose:
                print(f"\n[Converged]: {converged_msg}")
            self.messages.append({"role": "assistant", "content": converged_msg})
            return self._finish(StopReason.CONVERGED, converged_msg)

        self.messages.append(result.to_assistant_message())
        if self.verbose:
            tool_names = [tc.tool_name for tc in result.tool_calls]
            print(
                f"[Action] 模型决定调用工具 ({len(result.tool_calls)} 个): {tool_names}"
            )

        return self._execute_tool_calls(result.tool_calls)

    def _route_tools(self, input_str: str) -> list[dict]:
        """意图路由：先用一次便宜的调用判断工具类别，只返回该类工具的 schema。

        任何失败（调用异常、解析失败、类别不存在、空数组）都回退到全量工具，保证不会因路由而不可用。
        """
        all_schemas = toolRegistry.tool_schemas
        self.last_route_categories = None
        self.last_route_tokens = 0
        if not self.enable_routing:
            return all_schemas

        valid = toolRegistry.get_tool_categories()
        catalog = "\n".join(
            f"- {c}: {', '.join(toolRegistry.get_tool_category_tools(c))}"
            for c in valid
        )
        system_prompt = (
            "你是工具路由器。根据用户输入，从下面的工具类别中选出完成任务可能需要的类别。\n"
            f"工具类别及其包含的工具：\n{catalog}\n"
            "要求：只返回 JSON 字符串数组，如 [\"search\"]；可多选；"
            "闲聊或不需要工具时返回 []；不要输出任何其他内容。"
        )

        before = self.provider.usage_tracker.total.total_token
        route_messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": input_str},
        ]
        if self.logger is not None:
            self.logger.llm_request(
                phase="route",
                provider=self._provider_name(),
                model=self._model_name(),
                messages=route_messages,
                tools=None,
                temperature=0,
                stream=False,
                turn=0,
            )
        route_started = time.monotonic()
        try:
            resp = self.provider.chat(
                messages=route_messages,
                temperature=0,
            )
        except Exception as e:
            if self.verbose:
                print(f"[Route] 路由调用失败，回退全量工具: {e}")
            return all_schemas
        self.last_route_tokens = self.provider.usage_tracker.total.total_token - before
        if self.logger is not None:
            self.logger.llm_response(
                phase="route",
                provider=self._provider_name(),
                model=self._model_name(),
                content=resp.content,
                tool_calls=[],
                latency_ms=round((time.monotonic() - route_started) * 1000, 2),
                tokens=tokens_from_usage(resp.usage) or self._latest_usage_tokens(),
                turn=0,
            )

        # 容错解析：模型可能包 ```json 代码块或多余文字，只取第一个 [...]
        match = re.search(r"\[.*?\]", resp.content or "", re.S)
        try:
            raw = json.loads(match.group(0)) if match else None
        except json.JSONDecodeError:
            raw = None
        if not isinstance(raw, list):
            if self.verbose:
                print(f"[Route] 解析失败({resp.content!r})，回退全量工具")
            return all_schemas

        categories = [c for c in raw if isinstance(c, str) and c in valid]
        self.last_route_categories = categories
        if not categories:
            # [] 表示不需要工具；但保险起见仍回退全量，避免漏路由导致模型无工具可用
            if self.verbose:
                print("[Route] 未命中任何类别，回退全量工具")
            return all_schemas

        tools = toolRegistry.filter_tool_schemas(categories=categories)
        if self.verbose:
            names = [t["function"]["name"] for t in tools]
            print(
                f"[Route] 类别={categories} 工具={names} "
                f"({len(tools)}/{len(all_schemas)}) 路由耗 token={self.last_route_tokens}"
            )
        return tools

    def run(self, input_str: str, timeout_s: float = 60.0) -> tuple[StopReason, str]:
        """
        执行 react loop
        """
        self._reset_loop_state()
        self.start_time = time.monotonic()
        self._run_start_tokens = self.provider.usage_tracker.total.total_token
        if self.logger is None:
            self.logger = RunLogger()
        self.messages.append({"role": "user", "content": input_str})

        # 每次任务只路由一次，结果在整个 ReAct 循环（流式/非流式）里复用
        self.routed_tools = self._route_tools(input_str)

        while True:
            try:
                task_tokens = (
                    self.provider.usage_tracker.total.total_token
                    - self._run_start_tokens
                )
                if task_tokens > Budget["max_tokens_budget"]:
                    budget_msg = (
                        f"超出预算 ({task_tokens} > {Budget['max_tokens_budget']})"
                    )
                    self.messages.append({"role": "assistant", "content": budget_msg})
                    return self._finish(StopReason.BUDGET, budget_msg)

                elapsed = time.monotonic() - self.start_time
                if elapsed > timeout_s:
                    timeout_msg = f"超时执行 ({elapsed:.2f}s > {timeout_s}s)"
                    self.messages.append({"role": "assistant", "content": timeout_msg})
                    return self._finish(StopReason.TIMEOUT, timeout_msg)

                if self.iter >= self.max_iter:
                    max_iter_msg = (
                        f"已超出最大迭代轮数 ({self.max_iter})，任务强制终止。"
                    )
                    self.messages.append({"role": "assistant", "content": max_iter_msg})
                    return self._finish(StopReason.MAX_ITER, max_iter_msg)

                self.iter += 1
                self.logger.set_turn(self.iter)
                if self.verbose:
                    print(f"第{self.iter}轮迭代: Thought: {self.messages}")

                self.logger.llm_request(
                    provider=self._provider_name(),
                    model=self._model_name(),
                    messages=self.messages,
                    tools=self.routed_tools,
                    temperature=0.3,
                    stream=not self.no_stream,
                )
                llm_started = time.monotonic()

                if self.no_stream:
                    result = self.provider.chat(
                        messages=self.messages,
                        tools=self.routed_tools,
                        temperature=0.3,
                    )
                    self.logger.llm_response(
                        provider=self._provider_name(),
                        model=self._model_name(),
                        content=result.content,
                        tool_calls=[
                            {
                                "tool_id": tc.tool_id,
                                "tool_name": tc.tool_name,
                                "tool_args": tc.tool_args,
                            }
                            for tc in (result.tool_calls or [])
                        ],
                        latency_ms=round((time.monotonic() - llm_started) * 1000, 2),
                        tokens=tokens_from_usage(result.usage)
                        or self._latest_usage_tokens(),
                    )
                    if not result.tool_calls:
                        self.messages.append(
                            {"role": "assistant", "content": result.content}
                        )
                        if self.verbose:
                            print("[Task Complete] 最终回答已生成。")
                            print(
                                f"[Usage Total] {self.provider.usage_tracker.summary()}"
                            )
                        return self._finish(StopReason.COMPLETED, result.content)

                    break_msg = self._handle_tool_turn(result)
                    if break_msg is not None:
                        return break_msg
                else:
                    response = self.provider.chat_stream(
                        messages=self.messages, tools=self.routed_tools
                    )
                    acc = {}
                    content = ""
                    for delta in response:
                        if delta.content:
                            print(delta.content, end="", flush=True)
                            content += delta.content
                        if delta.tool_calls:
                            for tc in delta.tool_calls:
                                slot = acc.setdefault(
                                    tc.index,
                                    {"tool_id": "", "tool_name": "", "tool_args": ""},
                                )
                                if tc.id:
                                    slot["tool_id"] += tc.id
                                if tc.function.name:
                                    slot["tool_name"] += tc.function.name
                                if tc.function.arguments:
                                    slot["tool_args"] += tc.function.arguments

                    if content and not acc:
                        print()

                    tool_calls = [
                        ToolCallRequest(
                            tool_id=tc.get("tool_id"),
                            tool_name=tc.get("tool_name"),
                            tool_args=tc.get("tool_args"),
                        )
                        for tc in acc.values()
                    ]
                    self.logger.llm_response(
                        provider=self._provider_name(),
                        model=self._model_name(),
                        content=content,
                        tool_calls=[
                            {
                                "tool_id": tc.tool_id,
                                "tool_name": tc.tool_name,
                                "tool_args": tc.tool_args,
                            }
                            for tc in tool_calls
                        ],
                        latency_ms=round((time.monotonic() - llm_started) * 1000, 2),
                        tokens=self._latest_usage_tokens(),
                    )

                    if not acc:
                        self.messages.append({"role": "assistant", "content": content})
                        if self.verbose:
                            print("[Task Complete] 最终回答已生成。")
                            print(
                                f"[Usage Total] {self.provider.usage_tracker.summary()}"
                            )
                        return self._finish(StopReason.COMPLETED, content)

                    result = ChatResponse(
                        tool_calls=tool_calls,
                        content=content,
                        provider_name=self.provider.config.name,
                    )
                    break_msg = self._handle_tool_turn(result)
                    if break_msg is not None:
                        return break_msg

            except KeyboardInterrupt:
                return self._finish(StopReason.INTERRUPTED, "中断执行")

            except Exception as e:
                return self._finish(StopReason.ERROR, f"执行出错: {e}")
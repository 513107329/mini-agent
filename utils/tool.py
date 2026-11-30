from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any

from tools.tool import BaseTool, ToolResult, ToolResultMeta


def execute_with_timeout(tool: BaseTool, args: dict[str, Any]) -> ToolResult:
    """在线程里跑同步工具，并按 tool.meta.timeout_seconds 做超时控制。"""
    timeout = tool.meta.timeout_seconds
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(tool.run, args)
        try:
            return future.result(timeout=timeout)
        except FuturesTimeoutError:
            return ToolResult(
                ok=False,
                content=None,
                err=f"执行超时（>{timeout}s）",
                meta=ToolResultMeta(execute_time=timeout),
            )

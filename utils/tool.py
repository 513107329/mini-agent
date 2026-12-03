from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any

from tools.tool import BaseTool, ToolResult, ToolResultMeta


def execute_with_timeout(tool: BaseTool, args: dict[str, Any]) -> ToolResult:
    """
    先在调用线程里做人工确认，再在工作线程里跑同步工具并做超时控制。
    确认放在线程外，用户思考的时间不会被算进工具超时。
    """
    try:
        allowed = tool.confirm(args)
    except Exception as e:
        return ToolResult(
            ok=False,
            content=None,
            error=str(e),
            meta=ToolResultMeta(execute_time=0),
        )
    if not allowed:
        return ToolResult(
            ok=False,
            content=None,
            error="user denied",
            meta=ToolResultMeta(execute_time=0),
        )

    timeout = tool.meta.timeout_seconds
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(tool.run, args)
        try:
            return future.result(timeout=timeout)
        except FuturesTimeoutError:
            future.cancel()
            return ToolResult(
                ok=False,
                content=None,
                error=f"工具执行超过 {timeout}s 已中止，请缩小请求范围或换参数后重试",
                meta=ToolResultMeta(execute_time=timeout),
            )
from tools.tool import ToolResult, ToolResultMeta
import asyncio


async def execute_with_timeout(tool, kwargs):
    try:
        return await asyncio.wait_for(tool.run(**kwargs), tool.metadata.timeout_seconds)
    except asyncio.TimeoutError:
        return ToolResult(
            ok=True,
            err="执行超时",
            meta=ToolResultMeta(execute_time=tool.metadata.timeout_seconds),
        )

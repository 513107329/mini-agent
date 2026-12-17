from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _truncate(value: Any, limit: int = 4000) -> Any:
    if isinstance(value, str) and len(value) > limit:
        return value[:limit] + f"...(truncated,{len(value)})"
    if isinstance(value, list):
        return [_truncate(item, limit) for item in value]
    if isinstance(value, dict):
        return {key: _truncate(item, limit) for key, item in value.items()}
    return value


class RunLogger:
    """把一次 run 的关键事件追加写入 logs/run-<时间戳>.jsonl。"""

    def __init__(self, log_dir: str | Path = "logs", run_id: str | None = None):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_id = run_id or stamp
        self.path = self.log_dir / f"run-{self.run_id}.jsonl"
        self.turn = 0

    def set_turn(self, turn: int) -> None:
        self.turn = turn

    def log(self, event: str, **fields: Any) -> None:
        record = {
            "ts": _utc_now(),
            "run_id": self.run_id,
            "event": event,
            "turn": fields.pop("turn", self.turn),
            **fields,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(_truncate(record), ensure_ascii=False) + "\n")

    def llm_request(
        self,
        *,
        provider: str,
        model: str | None = None,
        messages: list[dict] | None = None,
        tools: list[dict] | None = None,
        temperature: float | None = None,
        stream: bool = False,
        phase: str = "react",
        **extra: Any,
    ) -> None:
        self.log(
            "llm_request",
            phase=phase,
            provider=provider,
            model=model,
            message_count=len(messages or []),
            messages=messages or [],
            tool_count=len(tools or []),
            tool_names=[
                (t.get("function") or {}).get("name")
                for t in (tools or [])
                if isinstance(t, dict)
            ],
            temperature=temperature,
            stream=stream,
            **extra,
        )

    def llm_response(
        self,
        *,
        provider: str,
        model: str | None = None,
        content: str | None = None,
        tool_calls: list[dict] | None = None,
        latency_ms: float | None = None,
        tokens: dict[str, Any] | None = None,
        phase: str = "react",
        **extra: Any,
    ) -> None:
        self.log(
            "llm_response",
            phase=phase,
            provider=provider,
            model=model,
            content=content,
            tool_calls=tool_calls or [],
            latency_ms=latency_ms,
            tokens=tokens or {},
            **extra,
        )

    def tool_call(
        self,
        *,
        tool_id: str | None,
        tool_name: str,
        tool_args: dict | str | None = None,
        **extra: Any,
    ) -> None:
        self.log(
            "tool_call",
            tool_id=tool_id,
            tool_name=tool_name,
            tool_args=tool_args if tool_args is not None else {},
            **extra,
        )

    def tool_result(
        self,
        *,
        tool_id: str | None,
        tool_name: str,
        ok: bool | None = None,
        content: str | None = None,
        error: str | None = None,
        latency_ms: float | None = None,
        **extra: Any,
    ) -> None:
        self.log(
            "tool_result",
            tool_id=tool_id,
            tool_name=tool_name,
            ok=ok,
            content=content,
            error=error,
            latency_ms=latency_ms,
            **extra,
        )

    def stop(
        self,
        *,
        reason: str,
        message: str | None = None,
        latency_ms: float | None = None,
        tokens: dict[str, Any] | None = None,
        **extra: Any,
    ) -> None:
        self.log(
            "stop",
            reason=reason,
            message=message,
            latency_ms=latency_ms,
            tokens=tokens or {},
            **extra,
        )


def tokens_from_usage(usage: Any) -> dict[str, Any]:
    if usage is None:
        return {}
    return {
        "prompt_token": getattr(usage, "prompt_token", 0) or 0,
        "completion_token": getattr(usage, "completion_token", 0) or 0,
        "total_token": getattr(usage, "total_token", 0) or 0,
        "model": getattr(usage, "model", "") or "",
        "provider": getattr(usage, "provider", "") or "",
    }

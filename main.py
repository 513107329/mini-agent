import argparse
from enum import Enum
from agent.react import ReactLoop
from providers import (
    get_provider
)


class StopReason(str, Enum):
    INTERRUPTED = "interrupted"
    COMPLETED = "completed"
    BUDGET = "budget"
    TIMEOUT = "timeout"
    CONVERGED = "converged"
    MAX_ITER = "max_iter"
    ERROR = "error"


Budget = {"max_tokens_budget": 15000}

def str_to_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("请传入 true 或 false")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="sum the integers at the command line")
    parser.add_argument("--provider", help="提供的provider", default="deepseek")
    parser.add_argument(
        "--failover", help="多provider执行失败切换provider", default=None
    )
    parser.add_argument("--max-iter", help="最大执行轮数", type=int, default=10)
    parser.add_argument("--max-retry", help="最大重试次数", type=int, default=3)
    parser.add_argument(
        "--no-stream",
        help="关闭流式输出",
        type=str_to_bool,
        default=False,
    )
    parser.add_argument(
        "--verbose",
        help="是否打印详细信息",
        type=str_to_bool,
        default=False,
    )
    parser.add_argument(
        "--routing",
        help="是否启用意图路由（先判类别再只注入该类工具），用于前后对比",
        type=str_to_bool,
        default=True,
    )
    parser.add_argument("--query", help="用户的输入", default="")

    args = parser.parse_args()

    react_loop = ReactLoop(
        failover=args.failover,
        provider=args.provider,
        max_iter=args.max_iter,
        verbose=args.verbose,
        no_stream=args.no_stream,
        enable_routing=args.routing,
        max_retry=args.max_retry
    )

    while True:
        try:
            query = input("请输入你的问题: ")
        except KeyboardInterrupt, EOFError:
            print("\n退出")
            break

        query = query.strip()
        if not query:
            continue
        if query.startswith("/"):
            parts = query.split(maxsplit=1)
            cmd = parts[0]
            arg = parts[1] if len(parts) > 1 else None

            if cmd == "/exit":
                break

            if cmd == "/reset":
                react_loop.messages = react_loop.messages[:1]
                react_loop._reset_loop_state()
                print("重置成功")
                continue

            if cmd == "/provider":
                if not arg:
                    print("请输入正确的provider")
                    continue
                try:
                    switch_provider = get_provider(name=arg, max_retry=args.max_retry)
                    react_loop.provider = switch_provider
                    print(f"切换成功: {switch_provider.config.name}")
                except Exception as e:
                    print(f"切换失败: {e}")
                continue

            if cmd == "/usage":
                print(f"Usage: {react_loop.provider.usage_tracker.summary()}")
                continue

            print("Unknown command")
            continue

        reason, answer = react_loop.run(query)
        if reason == StopReason.COMPLETED:
            print(f"最终回答: {answer}")
        else:
            print(f"[{reason.value}] {answer}")

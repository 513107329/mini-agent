from pathlib import Path

def resolve_in_project(project_root: Path, path: str, must_exist: bool = True) -> Path:
    """
    把 path 解析为项目内的路径。
    must_exist=True：要求是已存在的文件（读取用）。
    must_exist=False：允许文件不存在（写入新建用），但仍不能越界，且已存在的部分必须是文件。
    """
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = project_root / candidate

    # resolve() 会展开 .. 和符号链接，因此能拦住 ../ 和指向项目外的链接
    resolved = candidate.resolve()
    if not resolved.is_relative_to(project_root):
        raise ValueError(f"路径不在项目目录内: {path}")
    if must_exist:
        if not resolved.exists():
            raise FileNotFoundError(f"文件不存在: {path}")
        if not resolved.is_file():
            raise ValueError(f"不是文件: {path}")
    elif resolved.exists() and not resolved.is_file():
        raise ValueError(f"不是文件: {path}")
    return resolved

def ask_yes_no(question: str) -> bool:
    """
    询问用户 y/n，默认 n：直接回车、Ctrl+C、输入结束都视为否。
    """
    try:
        answer = input(f"{question} [y/N] ").strip().lower()
    except (KeyboardInterrupt, EOFError):
        print()
        return False
    return answer in ("y", "yes")


def ask_for_dangerous_operation() -> bool:
    """
    询问用户是否继续危险操作，返回 True 或 False
    """
    while True:
        user_input = input(f"当前操作是危险操作，是否继续（y/n）：")
        if user_input == "y":
            return True
        elif user_input == "n":
            return False
        else:
            print("请输入 y 或 n")
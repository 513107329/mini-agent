from dataclasses import dataclass, field
from datetime import datetime
import ast
import operator
from typing import Any, Literal, Union

from pydantic import BaseModel, Field, ValidationError, field_validator

from tools.tool import (
    BaseTool,
    ResponseFormatType,
    ToolMetadata,
    ToolResult,
    ToolResultMeta,
)

BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def eval_node(node: ast.AST) -> Union[int, float]:
    """
    1、如果节点是表达式类型(ast.Expression)，则取得node的body继续进行计算
    2、如果节点是常量，则返回数字
    3、如果节点是二元运算符(ast.BinOp)，则分别对左右节点进行计算，然后调用BIN_OPS中的对应函数(除零保护机制，指数过大防护机制)
    4、如果节点是一元运算符(ast.UnaryOp)，则对节点进行计算，然后调用UNARY_OPS中的对应函数
    7、如果节点是其他类型，则返回错误
    """
    if isinstance(node, ast.Expression):
        return eval_node(node.body)

    elif isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Unsupported constant value: {node.value}")

    elif isinstance(node, ast.BinOp):
        type_op = type(node.op)
        if type_op not in BIN_OPS:
            raise ValueError(f"Unsupported binary operator: {type_op}")

        left = eval_node(node.left)
        right = eval_node(node.right)

        if type_op == ast.Div and right == 0:
            raise ZeroDivisionError("Division by zero")

        if type_op == ast.Pow and (abs(right) > 1000 or abs(left) > 1000):
            raise ValueError("Exponent too large")

        op = BIN_OPS[type(node.op)]

        return op(left, right)

    elif isinstance(node, ast.UnaryOp):
        type_op = type(node.op)
        if type_op not in UNARY_OPS:
            raise ValueError(f"Unsupported unary operator: {type_op}")

        operand = eval_node(node.operand)

        op = UNARY_OPS[type(node.op)]
        return op(operand)

    raise ValueError(f"Unsupported node type: {type(node)}")


def calculator(
    expression: str, response_format: str = ResponseFormatType.CONCISE.value
) -> str:
    """计算表达式；按 response_format 决定回传详略（仍只含有用信息）。"""
    if not expression or not expression.strip():
        raise ValueError(
            '缺少必填参数 expression，请传入算术表达式，如 "(23+17)*4"'
        )

    expression_str = expression.strip()
    try:
        node = ast.parse(expression_str, mode="eval")
        result = eval_node(node)
        if isinstance(result, float) and result.is_integer():
            result = int(result)
        result_str = str(result)
    except ZeroDivisionError as e:
        raise ValueError("计算错误：除数不能为 0，请修改 expression 后重试") from e
    except SyntaxError as e:
        raise ValueError(
            f"计算错误：表达式语法不合法 '{expression_str}'。"
            "请只使用数字与 + - * / // % ** 和括号。"
        ) from e
    except Exception as e:
        raise ValueError(f"计算失败：{e}。请检查 expression 后重试") from e

    fmt = (response_format or ResponseFormatType.CONCISE.value).strip().lower()
    if fmt == ResponseFormatType.DETAILED.value:
        return f"expression={expression_str}\nresult={result_str}"
    return result_str


class CalculatorParams(BaseModel):
    """CalculatorTool 的输入参数校验模型。"""

    expression: str = Field(
        ...,
        description=(
            '待计算的算术表达式，仅含数字、括号与 + - * / // % **。'
            '单位不要写进表达式。示例："14-5"、"(23+17)*4"。'
        ),
    )
    response_format: Literal["concise", "detailed"] = Field(
        default=ResponseFormatType.CONCISE.value,
        description=(
            "返回给模型的详细程度。"
            "concise：只返回关键字段，省 token；"
            "detailed：返回更完整的有用字段（仍不是原始 API JSON）。"
            "默认 concise。"
        ),
    )

    @field_validator("expression")
    @classmethod
    def validate_expression(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError(
                '缺少必填参数 expression，请传入算术表达式，如 "(23+17)*4"'
            )
        return stripped

    @field_validator("response_format", mode="before")
    @classmethod
    def normalize_response_format(cls, v: Any) -> Any:
        if v is None:
            return ResponseFormatType.CONCISE.value
        if isinstance(v, str):
            stripped = v.strip().lower()
            return stripped or ResponseFormatType.CONCISE.value
        return v


@dataclass
class CalculatorTool(BaseTool):
    """基础算术计算器；返回值按 response_format 裁剪。"""

    meta: ToolMetadata = field(
        default_factory=lambda: ToolMetadata(
            name="calculator",
            version="1.1.0",
            description=(
                "计算基础算术表达式的数值结果（+ - * / // % ** 与括号）。"
                "何时用：用户明确要求算数、求值、算温差/华氏度等，且能写成纯表达式。"
                "何时不用：概念题、写代码、查天气；无需精确计算的闲聊不要调用。"
                "expression 只能是数字与运算符，不要写单位或函数名（如 abs、sin）。"
                "response_format=concise 只返回结果数字；detailed 额外带回原表达式。"
                "示例：expression=\"(23+17)*4\"；中文「二十四乘三」先写成 expression=\"24*3\"。"
            ),
            category="calculate",
            require_auth=False,
            rate_limit=50,
            timeout_seconds=60,
            cost_per_use=100,
        )
    )

    def get_schema(self) -> dict[str, Any]:
        raw_schema = CalculatorParams.model_json_schema()
        properties = {
            name: {k: v for k, v in prop.items() if k != "title"}
            for name, prop in raw_schema.get("properties", {}).items()
        }
        parameters: dict[str, Any] = {
            "type": "object",
            "properties": properties,
            "required": raw_schema.get("required", []),
        }
        if "$defs" in raw_schema:
            parameters["$defs"] = raw_schema["$defs"]
        return {
            "type": "function",
            "function": {
                "name": self.meta.name,
                "description": self.meta.description,
                "parameters": parameters,
            },
        }

    def run(self, args: dict[str, Any]) -> ToolResult:
        known = set(CalculatorParams.model_fields.keys())
        ignored = [name for name in args if name not in known]
        filtered = {name: value for name, value in args.items() if name in known}
        tip = f"（提示：已忽略未知参数 {', '.join(ignored)}）" if ignored else ""

        pre = datetime.now()
        try:
            validated = CalculatorParams.model_validate(filtered)
            content = self.execute(validated.model_dump())
            elapsed = (datetime.now() - pre).total_seconds()
            return ToolResult(
                ok=True,
                content=f"{content}{tip}",
                error=None,
                meta=ToolResultMeta(execute_time=elapsed),
            )
        except ValidationError as e:
            details = "; ".join(
                f"{'.'.join(str(loc) for loc in err['loc']) or 'args'}: {err['msg']}"
                for err in e.errors()
            )
            elapsed = (datetime.now() - pre).total_seconds()
            return ToolResult(
                ok=False,
                content=None,
                error=f"参数校验失败: {details}{tip}",
                meta=ToolResultMeta(execute_time=elapsed),
            )
        except Exception as e:
            elapsed = (datetime.now() - pre).total_seconds()
            return ToolResult(
                ok=False,
                content=None,
                error=f"{e}{tip}",
                meta=ToolResultMeta(execute_time=elapsed),
            )

    def execute(self, args: dict[str, Any]) -> str:
        return calculator(
            expression=args["expression"],
            response_format=args.get(
                "response_format", ResponseFormatType.CONCISE.value
            ),
        )


if __name__ == "__main__":
    print(calculator("1 + 2 * 4"))
    print(calculator("1 + 2 * 3"))

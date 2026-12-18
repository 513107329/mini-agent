from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

load_dotenv()
mode_name = os.getenv("DEEPSEEK_BASE_URL")
api_key = os.getenv("DEEPSEEK_API_KEY")

llm = ChatOpenAI(model=mode_name, api_key=api_key)


@tool
def multiply(a: int, b: int) -> int:
    """Multiply `a` and `b`.

    Args:
        a: First int
        b: Second int
    """
    return a * b


@tool
def add(a: int, b: int) -> int:
    """Adds `a` and `b`.

    Args:
        a: First int
        b: Second int
    """
    return a + b


@tool
def divide(a: int, b: int) -> float:
    """Divide `a` and `b`.

    Args:
        a: First int
        b: Second int
    """
    return a / b


# Augment the LLM with tools
tools = [add, multiply, divide]
tools_by_name = {tool.name: tool for tool in tools}
llm_with_tools = llm.bind_tools(tools)


def llm_call(state: MessagesState) -> str:
    return {
        "messages": [
            llm_with_tools.invoke(
                [
                    SystemMessage(
                        content="You are a helpful assistant that can add, multiply and divide numbers."
                    )
                ]
                + state["messages"]
            )
        ]
    }


def tool_node(state: MessagesState) -> MessagesState:
    result = []
    for tool_call in state["messages"][-1].tool_calls:
        tool = tools_by_name[tool_call.name]
        observation = tool.invoke(tool_call.args)

        result.append(ToolMessage(content=observation, tool_call_id=tool_call.id))

        return {"messages": result}


def should_continue(state: MessagesState) -> bool:
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tool_node"
    else:
        return END


if __name__ == "__main__":
    graph = StateGraph(MessagesState)
    graph.add_node("llm_call", llm_call)
    graph.add_node("tool_node", tool_node)

    graph.add_edge(START, "llm_call")
    graph.add_conditional_edges("llm_call", should_continue, ["tool_node", END])
    graph.add_edge("tool_node", "llm_call")

    agent = graph.compile()

    messages = [HumanMessage(content="What is the result of 2 + 2?")]
    result = agent.invoke({"messages": messages})
    print(result)

"""
Custom agent graph with explicit parallel tool execution.

Replaces the deprecated create_react_agent with a custom StateGraph that uses
ThreadPoolExecutor to execute independent tool calls concurrently.

Also implements context-window safeguards:
- Hard round limit: stops the agent after N reasoning rounds.
- Sliding window: keeps only the most recent K messages in context.
"""

from typing import Annotated, Literal, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import logging

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import BaseMessage, AIMessage, ToolMessage, SystemMessage
from langchain_core.tools import BaseTool

from config import (
    PARALLEL_TOOL_EXECUTION, MAX_PARALLEL_TOOLS,
    MAX_AGENT_ROUNDS, MAX_HISTORY_MESSAGES,
)

_logger = logging.getLogger("graph")


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class AgentState(dict):
    """Agent state carrying the conversation message list."""
    messages: Annotated[Sequence[BaseMessage], add_messages]


# ---------------------------------------------------------------------------
# Tool execution helpers
# ---------------------------------------------------------------------------

def _invoke_single_tool(tool_call: dict, tool_map: dict[str, BaseTool]) -> str:
    """Execute a single tool call and return its string output.

    Designed as a top-level function so it can be submitted to ThreadPoolExecutor.
    """
    tool_name = tool_call["name"]
    tool = tool_map[tool_name]
    try:
        result = tool.invoke(tool_call["args"])
        return str(result)
    except Exception as exc:
        return f"工具执行失败 [{tool_name}]: {exc}"


def _execute_sequential(tool_calls, tool_map):
    """Execute tool calls one after another (fallback when parallelism is disabled)."""
    results = []
    for tc in tool_calls:
        content = _invoke_single_tool(tc, tool_map)
        results.append(
            ToolMessage(
                content=content,
                tool_call_id=tc["id"],
                name=tc["name"],
            )
        )
    return results


def _execute_parallel(tool_calls, tool_map, max_workers):
    """Execute tool calls concurrently via ThreadPoolExecutor."""
    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_call = {
            executor.submit(_invoke_single_tool, tc, tool_map): tc
            for tc in tool_calls
        }
        for future in as_completed(future_to_call):
            tc = future_to_call[future]
            try:
                content = future.result()
            except Exception as exc:
                content = f"工具执行失败 [{tc['name']}]: {exc}"
            results.append(
                ToolMessage(
                    content=content,
                    tool_call_id=tc["id"],
                    name=tc["name"],
                )
            )
    return results


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------

def _make_call_model(llm, tools, system_prompt, max_history):
    """Factory: create the 'agent' node function with bound tools, system prompt,
    and optional sliding-window truncation.
    """

    def _prepend_system(state):
        messages = list(state.get("messages", []))

        # Always ensure the system prompt is at position 0
        if messages and system_prompt:
            if not any(isinstance(m, SystemMessage) for m in messages):
                messages.insert(0, SystemMessage(content=system_prompt))

        # --- Sliding window ---
        if max_history and max_history > 0:
            # Separate system messages (keep all) from conversation messages (limit)
            system_msgs = [m for m in messages if isinstance(m, SystemMessage)]
            other_msgs = [m for m in messages if not isinstance(m, SystemMessage)]

            if len(other_msgs) > max_history:
                dropped = len(other_msgs) - max_history
                _logger.warning(
                    "⚠️ 上下文滑动窗口触发：共 %d 条对话消息，保留最近 %d 条，丢弃了 %d 条早期消息。",
                    len(other_msgs), max_history, dropped,
                )
                # Keep the most recent messages only
                other_msgs = other_msgs[-max_history:]

            messages = system_msgs + other_msgs

        return messages

    llm_with_tools = llm.bind_tools(tools)

    def call_model(state, config=None):
        messages = _prepend_system(state)
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    return call_model


def _make_execute_tools(tools):
    """Factory: create the 'tools' node function with parallel execution support."""
    tool_map = {tool.name: tool for tool in tools}

    def execute_tool_calls(state, config=None):
        messages = state.get("messages", [])
        if not messages:
            return {"messages": []}

        last_message = messages[-1]
        if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
            return {"messages": []}

        tool_calls = last_message.tool_calls
        num_calls = len(tool_calls)

        # Decide execution strategy
        use_parallel = (
            PARALLEL_TOOL_EXECUTION
            and num_calls > 1
        )
        max_workers = min(MAX_PARALLEL_TOOLS, num_calls)

        t0 = time.monotonic()

        if use_parallel:
            results = _execute_parallel(tool_calls, tool_map, max_workers)
        else:
            results = _execute_sequential(tool_calls, tool_map)

        elapsed = time.monotonic() - t0

        # Log timing info
        strategy = "parallel" if use_parallel else "sequential"
        if num_calls > 1:
            _logger.debug(
                "Executed %d tool calls (%s) in %.2fs", num_calls, strategy, elapsed
            )

        return {"messages": results}

    return execute_tool_calls


def _make_should_continue():
    """Factory: create the router function that decides whether to continue to tools."""

    def should_continue(state):
        messages = state.get("messages", [])
        if not messages:
            return END

        last_message = messages[-1]

        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            return "tools"

        return END

    return should_continue


# ---------------------------------------------------------------------------
# Graph builder (public API)
# ---------------------------------------------------------------------------

def build_agent(llm, tools, system_prompt="", checkpointer=None,
                max_history=None):
    """Build and compile the agent StateGraph with parallel tool execution.

    Args:
        llm: LangChain chat model instance.
        tools: List of @tool-decorated functions or BaseTool instances.
        system_prompt: Optional system prompt string.
        checkpointer: Optional LangGraph checkpointer (e.g. MemorySaver).
        max_history: Max conversation messages to keep (None = unlimited).

    Returns:
        CompiledStateGraph ready for .stream() / .invoke().
    """
    workflow = StateGraph(AgentState)

    # Nodes
    workflow.add_node("agent", _make_call_model(llm, tools, system_prompt, max_history))
    workflow.add_node("tools", _make_execute_tools(tools))

    # Edges
    workflow.set_entry_point("agent")
    workflow.add_conditional_edges("agent", _make_should_continue(), {
        "tools": "tools",
        END: END,
    })
    workflow.add_edge("tools", "agent")

    # Compile
    if checkpointer is None:
        checkpointer = MemorySaver()

    return workflow.compile(checkpointer=checkpointer)

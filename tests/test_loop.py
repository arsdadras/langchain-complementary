"""Unit tests for langcomp.core.loop and langcomp.core.nodes (sync + async execution loop)."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

import pytest
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool, tool
from langgraph.types import Command, interrupt

from langcomp import (
    AgentBuilder,
    FakeModel,
    TraceCollector,
    checkpointer,
    create_agent,
)
from langcomp.core.loop import normalize_tools
from langcomp.errors import ApprovalRejectedError, ConfigurationError
from langcomp.middleware import ToolGuardMiddleware, wrap_model_call
from langcomp.tools import ApprovalGate


def _multiply(a: int, b: int) -> int:
    """Multiply two integers (plain callable, auto-converted to BaseTool)."""
    return a * b


def test_agent_with_no_tools_calls_model_once() -> None:
    model = FakeModel(script=["hello there"])
    ag = AgentBuilder("SimpleChat").with_model(model).compile()

    result = ag.invoke("hi")
    assert [m.content for m in result["messages"]] == ["hi", "hello there"]
    assert model.call_count == 1


def test_agent_executes_tool_call_and_loops_back_to_model(add_tool: BaseTool) -> None:
    model = FakeModel(
        script=[
            AIMessage("", tool_calls=[{"name": "add", "args": {"a": 2, "b": 3}, "id": "call_1"}]),
            AIMessage("The answer is 5."),
        ]
    )
    ag = AgentBuilder("Calculator").with_model(model).with_tools([add_tool]).compile()

    result = ag.invoke("what is 2 + 3?")
    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1
    assert tool_messages[0].content == "5"
    assert tool_messages[0].tool_call_id == "call_1"
    assert result["messages"][-1].content == "The answer is 5."
    assert model.call_count == 2


def test_agent_auto_wraps_plain_callable_tools() -> None:
    model = FakeModel(
        script=[
            AIMessage(
                "", tool_calls=[{"name": "_multiply", "args": {"a": 6, "b": 7}, "id": "c1"}]
            ),
            AIMessage("42"),
        ]
    )
    ag = create_agent(model=model, tools=[_multiply])
    result = ag.invoke("6 * 7?")
    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert tool_messages[0].content == "42"
    assert result["messages"][-1].content == "42"


def test_normalize_tools_rejects_invalid_item() -> None:
    with pytest.raises(TypeError, match="Expected BaseTool or callable"):
        normalize_tools([42])  # type: ignore[list-item]


def test_create_agent_rejects_duplicate_tool_names() -> None:
    @tool("dup")
    def t1() -> str:
        """First."""
        return "1"

    @tool("dup")
    def t2() -> str:
        """Second."""
        return "2"

    with pytest.raises(ConfigurationError, match="Duplicate tool name"):
        create_agent(FakeModel(script=["ok"]), tools=[t1, t2])


def test_agent_supports_multiple_parallel_tool_calls_in_one_turn(add_tool: BaseTool) -> None:
    model = FakeModel(
        script=[
            AIMessage(
                "",
                tool_calls=[
                    {"name": "add", "args": {"a": 1, "b": 1}, "id": "call_1"},
                    {"name": "add", "args": {"a": 2, "b": 2}, "id": "call_2"},
                ],
            ),
            AIMessage("Done."),
        ]
    )
    ag = create_agent(model=model, tools=[add_tool])
    result = ag.invoke("add two pairs")
    tool_messages = {
        m.tool_call_id: m.content for m in result["messages"] if isinstance(m, ToolMessage)
    }
    assert tool_messages == {"call_1": "2", "call_2": "4"}


def test_agent_turns_tool_exception_into_error_tool_message(explode_tool: BaseTool) -> None:
    model = FakeModel(
        script=[
            AIMessage("", tool_calls=[{"name": "explode", "args": {}, "id": "call_1"}]),
            AIMessage("It failed, as expected."),
        ]
    )
    ag = create_agent(model=model, tools=[explode_tool])
    result = ag.invoke("try the broken tool")
    tool_message = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert tool_message.status == "error"
    assert "kaboom" in str(tool_message.content)
    assert result["messages"][-1].content == "It failed, as expected."


def test_agent_reports_unknown_tool_without_crashing(add_tool: BaseTool) -> None:
    model = FakeModel(
        script=[
            AIMessage("", tool_calls=[{"name": "ghost_tool", "args": {}, "id": "call_1"}]),
            AIMessage("I could not find that tool."),
        ]
    )
    ag = create_agent(model=model, tools=[add_tool])
    result = ag.invoke("call ghost")
    tool_message = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert tool_message.status == "error"
    assert "ghost_tool" in str(tool_message.content)


def test_system_prompt_is_transient_and_not_persisted_in_state() -> None:
    model = FakeModel(script=["ok"])
    ag = (
        AgentBuilder("TerseBot")
        .with_model(model)
        .with_system_prompt("You are terse.")
        .compile()
    )
    result = ag.invoke("hi")
    assert model.calls[0][0] == SystemMessage("You are terse.")
    assert not any(isinstance(m, SystemMessage) for m in result["messages"])


def test_agent_binds_tools_to_model(add_tool: BaseTool, explode_tool: BaseTool) -> None:
    model = FakeModel(script=["ok"])
    create_agent(model=model, tools=[add_tool, explode_tool])
    assert set(model.bound_tool_names) == {"add", "explode"}


def test_graph_interrupt_inside_tool_propagates_through_loop_and_tool_guard() -> None:
    @tool
    def confirm_transfer(amount: int) -> str:
        """Pause for human confirmation."""
        decision = interrupt({"amount": amount})
        return f"transferred {amount}: {decision}"

    model = FakeModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[{"name": "confirm_transfer", "args": {"amount": 500}, "id": "c1"}],
            ),
            AIMessage(content="Transfer complete."),
        ]
    )
    with pytest.warns(UserWarning, match="in-memory checkpointer"):
        saver = checkpointer("memory")

    ag = create_agent(
        model,
        tools=[confirm_transfer],
        middleware=[ToolGuardMiddleware(max_retries=2, retry_delay_seconds=0.0)],
        checkpointer=saver,
    )
    cfg = {"configurable": {"thread_id": "hitl-tool"}}
    paused = ag.invoke("Transfer 500", config=cfg)
    assert "__interrupt__" in paused

    resumed = ag.invoke(Command(resume="approved"), config=cfg)
    assert resumed["messages"][-1].content == "Transfer complete."
    tool_msg = next(m for m in resumed["messages"] if isinstance(m, ToolMessage))
    assert "transferred 500: approved" in str(tool_msg.content)


def test_approval_rejected_error_from_wrapped_tool_propagates() -> None:
    @tool
    def danger() -> str:
        """Dangerous op."""
        return "boom"

    gated = ApprovalGate(approval_func=lambda _n, _p: False).wrap_tool(danger)
    model = FakeModel(
        script=[
            AIMessage(content="", tool_calls=[{"name": "danger", "args": {}, "id": "c1"}]),
            AIMessage(content="never reached"),
        ]
    )
    ag = create_agent(model, tools=[gated])
    with pytest.raises(ApprovalRejectedError):
        ag.invoke("do danger")


def test_model_request_override_tools_rebinds_and_clears_tools(
    add_tool: BaseTool, explode_tool: BaseTool
) -> None:
    @wrap_model_call
    def only_add(request: Any, handler: Any) -> Any:
        return handler(request.override(tools=(add_tool,)))

    model = FakeModel(script=["ok"])
    ag = create_agent(model, tools=[add_tool, explode_tool], middleware=[only_add])
    ag.invoke("hi")
    assert model.bound_tool_names == ("add",)

    @wrap_model_call
    def clear_tools(request: Any, handler: Any) -> Any:
        return handler(request.override(tools=()))

    model2 = FakeModel(script=["ok"])
    ag2 = create_agent(model2, tools=[add_tool], middleware=[clear_tools])
    ag2.invoke("hi")
    assert model2.call_count == 1


async def test_async_only_tool_and_async_loop_execution() -> None:
    async def async_add(a: int, b: int) -> int:
        return a + b

    async_tool = StructuredTool.from_function(
        coroutine=async_add,
        name="async_add",
        description="Add two numbers asynchronously.",
    )
    model = FakeModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[{"name": "async_add", "args": {"a": 10, "b": 5}, "id": "c1"}],
            ),
            AIMessage(content="15"),
        ]
    )
    ag = create_agent(model=model, tools=[async_tool])
    result = await ag.ainvoke("10 + 5")
    tool_msg = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert tool_msg.status != "error"
    assert tool_msg.content == "15"
    assert result["messages"][-1].content == "15"


def test_create_agent_rejects_model_kwargs_with_prebuilt_model() -> None:
    with pytest.raises(ConfigurationError, match="model_kwargs"):
        create_agent(FakeModel(script=["ok"]), temperature=0.5)


async def test_async_tool_calls_execute_concurrently_via_taskgroup_and_preserve_order() -> None:
    @tool
    async def sleep_echo(label: str, delay: float) -> str:
        """Sleep for ``delay`` seconds and echo ``label``."""
        await asyncio.sleep(delay)
        return f"done:{label}"

    model = FakeModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "sleep_echo", "args": {"label": "first", "delay": 0.08}, "id": "c1"},
                    {"name": "sleep_echo", "args": {"label": "second", "delay": 0.05}, "id": "c2"},
                    {"name": "sleep_echo", "args": {"label": "third", "delay": 0.05}, "id": "c3"},
                ],
            ),
            AIMessage(content="All done."),
        ]
    )
    ag = create_agent(model=model, tools=[sleep_echo])

    start = time.monotonic()
    result = await ag.ainvoke("run concurrently")
    elapsed = time.monotonic() - start

    assert elapsed < 0.15
    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert [(m.tool_call_id, m.content) for m in tool_msgs] == [
        ("c1", "done:first"),
        ("c2", "done:second"),
        ("c3", "done:third"),
    ]
    assert result["messages"][-1].content == "All done."


async def test_async_max_tool_concurrency_caps_inflight_tasks_and_isolates_errors() -> None:
    inflight = 0
    peak = 0

    @tool
    async def tracked_work(idx: int) -> str:
        """Track concurrent inflight calls and fail for idx == 2."""
        nonlocal inflight, peak
        inflight += 1
        peak = max(peak, inflight)
        try:
            await asyncio.sleep(0.03)
            if idx == 2:
                raise RuntimeError("boom-2")
            return f"ok-{idx}"
        finally:
            inflight -= 1

    model = FakeModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "tracked_work", "args": {"idx": 1}, "id": "c1"},
                    {"name": "tracked_work", "args": {"idx": 2}, "id": "c2"},
                    {"name": "tracked_work", "args": {"idx": 3}, "id": "c3"},
                    {"name": "tracked_work", "args": {"idx": 4}, "id": "c4"},
                ],
            ),
            AIMessage(content="Finished with partial error."),
        ]
    )
    ag = create_agent(model=model, tools=[tracked_work], max_tool_concurrency=2)
    result = await ag.ainvoke("run capped")

    assert peak == 2
    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert [m.status for m in tool_msgs] == ["success", "error", "success", "success"]
    assert "boom-2" in str(tool_msgs[1].content)


async def test_async_parallel_tools_unwrap_interrupt_and_approval_rejected() -> None:
    @tool
    async def ask_human(item: str) -> str:
        """Pause for human confirmation."""
        decision = interrupt({"item": item})
        return f"{item}:{decision}"

    @tool
    async def fast_ok() -> str:
        """Fast async tool."""
        await asyncio.sleep(0.01)
        return "fast-done"

    model = FakeModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "ask_human", "args": {"item": "deploy"}, "id": "c1"},
                    {"name": "fast_ok", "args": {}, "id": "c2"},
                ],
            ),
            AIMessage(content="Confirmed."),
        ]
    )
    with pytest.warns(UserWarning, match="in-memory checkpointer"):
        saver = checkpointer("memory")

    ag = create_agent(model=model, tools=[ask_human, fast_ok], checkpointer=saver)
    cfg = {"configurable": {"thread_id": "async-hitl-parallel"}}

    paused = await ag.ainvoke("go", config=cfg)
    assert "__interrupt__" in paused

    resumed = await ag.ainvoke(Command(resume="yes"), config=cfg)
    assert resumed["messages"][-1].content == "Confirmed."

    @tool
    async def sibling_ok() -> str:
        """Sibling async tool."""
        await asyncio.sleep(0.01)
        return "sibling-done"

    gated = ApprovalGate(approval_func=lambda _n, _p: False).wrap_tool(fast_ok)
    model2 = FakeModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "fast_ok", "args": {}, "id": "c1"},
                    {"name": "sibling_ok", "args": {}, "id": "c2"},
                ],
            ),
            AIMessage(content="never reached"),
        ]
    )
    ag2 = create_agent(model=model2, tools=[gated, sibling_ok])
    with pytest.raises(ApprovalRejectedError):
        await ag2.ainvoke("do gated parallel")


def test_sync_tool_concurrency_opt_in_callbacks_and_validation() -> None:
    barrier = threading.Barrier(2, timeout=1.0)

    @tool
    def sync_pair(x: int) -> str:
        """Wait for a sibling call in the thread pool and return x * 10."""
        barrier.wait()
        return str(x * 10)

    model = FakeModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "sync_pair", "args": {"x": 1}, "id": "c1"},
                    {"name": "sync_pair", "args": {"x": 2}, "id": "c2"},
                ],
            ),
            AIMessage(content="Synced."),
        ]
    )
    ag = (
        AgentBuilder("SyncParallel")
        .with_model(model)
        .with_tools([sync_pair])
        .with_tool_concurrency(2)
        .compile()
    )
    collector = TraceCollector(out_dir=None)
    result = ag.invoke("pair", config={"callbacks": [collector]})

    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert [(m.tool_call_id, m.content) for m in tool_msgs] == [("c1", "10"), ("c2", "20")]
    assert len(collector.events) == 2

    with pytest.raises(ConfigurationError):
        create_agent(FakeModel(script=["ok"]), max_tool_concurrency=0)

    with pytest.raises(ConfigurationError):
        AgentBuilder("Bad").with_tool_concurrency(True)

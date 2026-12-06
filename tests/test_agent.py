"""Unit tests for langcomp.core.agent (Agent, AgentBuilder, @node, @agent, interop)."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langgraph.graph import END, START
from langgraph.types import Command, interrupt

from langcomp import (
    Agent,
    AgentBuilder,
    AgentMiddleware,
    FakeModel,
    Reduce,
    State,
    agent,
    checkpointer,
    node,
)
from langcomp.core.agent import Node, _diff_subgraph_output
from langcomp.devtools import GraphVisualizer
from langcomp.errors import ConfigurationError
from langcomp.middleware.types import ModelRequest, ModelResponse


def test_node_decorator_custom_name_and_invoke_for_test() -> None:
    @node
    def double_counter(state: dict[str, Any]) -> dict[str, Any]:
        return {"counter": state["counter"] * 2}

    @node(name="renamed_step")
    def raw_step(state: dict[str, Any]) -> dict[str, Any]:
        return state

    assert double_counter.name == "double_counter"
    assert raw_step.name == "renamed_step"
    assert double_counter.invoke_for_test({"counter": 7}) == {"counter": 14}
    assert double_counter({"counter": 3}) == {"counter": 6}


def test_agent_builder_custom_nodes() -> None:
    def dummy_node(state: dict[str, Any]) -> dict[str, Any]:
        del state
        return {"messages": [AIMessage(content="Processed by dummy_node")]}

    agent_inst = (
        AgentBuilder("TestAgent")
        .add_node("step1", dummy_node)
        .add_edge(START, "step1")
        .add_edge("step1", END)
        .compile()
    )
    assert agent_inst.name == "TestAgent"

    result = agent_inst.invoke("User query")
    assert len(result["messages"]) == 2
    assert isinstance(result["messages"][0], HumanMessage)
    assert result["messages"][-1].content == "Processed by dummy_node"


def test_idempotent_node_runs_once_per_checkpointed_thread_and_blocks_external_injection() -> None:
    side_effect_calls = 0

    class HitlState(State):
        approved: bool = False
        charged: bool = False

    @node(idempotent=True)
    def reserve_inventory(state: dict[str, Any]) -> dict[str, Any]:
        nonlocal side_effect_calls
        side_effect_calls += 1
        return {"charged": True}

    @node
    def ask_approval(state: dict[str, Any]) -> dict[str, Any]:
        decision = interrupt({"action": "confirm_order"})
        return {"approved": bool(decision)}

    with pytest.warns(UserWarning, match="in-memory checkpointer"):
        saver = checkpointer("memory")

    ag = (
        AgentBuilder("PaymentAgent")
        .with_state_schema(HitlState)
        .with_checkpointer(saver)
        .add_node(reserve_inventory)
        .add_node(ask_approval)
        .add_edge(START, reserve_inventory)
        .add_edge(reserve_inventory, ask_approval)
        .add_edge(ask_approval, END)
        .compile()
    )

    cfg = {"configurable": {"thread_id": "order-42"}}
    first = ag.invoke({}, config=cfg)
    assert "__interrupt__" in first
    assert side_effect_calls == 1

    # Resuming on the same thread completes without re-running reserve_inventory
    resumed = ag.invoke(Command(resume=True), config=cfg)
    assert resumed["approved"] is True
    assert resumed["charged"] is True
    assert side_effect_calls == 1

    # Re-invoking the same thread with a new turn still skips already-completed idempotent node
    second_turn = ag.invoke({"approved": False}, config=cfg)
    assert "__interrupt__" in second_turn
    assert side_effect_calls == 1

    # External input MUST NOT be able to inject _langcomp_done to bypass an idempotent node
    fresh_cfg = {"configurable": {"thread_id": "order-spoofed"}}
    ag.invoke({"_langcomp_done": ["reserve_inventory"]}, config=fresh_cfg)
    assert side_effect_calls == 2


async def test_async_idempotent_node_and_callable_object() -> None:
    runs = 0

    class AsyncCallableStep:
        __name__ = "async_step"

        async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
            nonlocal runs
            runs += 1
            return {"messages": [AIMessage(content="async-ok")]}

    step = node(AsyncCallableStep(), name="async_step", idempotent=True)
    with pytest.warns(UserWarning, match="in-memory checkpointer"):
        saver = checkpointer("memory")
    ag = AgentBuilder("AsyncIdem").add_node(step).with_checkpointer(saver).compile()

    cfg = {"configurable": {"thread_id": "async-t1"}}
    res = await ag.ainvoke("go", config=cfg)
    assert res["messages"][-1].content == "async-ok"
    assert runs == 1

    # Second run on same checkpointed thread skips execution
    res2 = await ag.ainvoke("go again", config=cfg)
    assert runs == 1
    assert len(res2["messages"]) == 3


def test_idempotent_node_preserves_command_update_and_goto() -> None:
    @node(idempotent=True)
    def router(state: dict[str, Any]) -> Command[str]:
        return Command(update={"tag": "routed"}, goto="finish")

    @node
    def finish(state: dict[str, Any]) -> dict[str, Any]:
        return {"tag": f"{state['tag']}:done"}

    ag = (
        AgentBuilder("CmdIdem")
        .with_state_schema({"tag": str})
        .add_node(router)
        .add_node(finish)
        .add_edge(START, router)
        .add_edge(finish, END)
        .compile()
    )
    res = ag.invoke({"tag": ""})
    assert res["tag"] == "routed:done"


async def test_agent_ainvoke_stream_astream_and_state_methods() -> None:
    @node
    def step_a(state: dict[str, Any]) -> dict[str, Any]:
        return {"messages": [AIMessage(content="from_a")]}

    @node
    def step_b(state: dict[str, Any]) -> dict[str, Any]:
        return {"messages": [AIMessage(content="from_b")]}

    with pytest.warns(UserWarning, match="in-memory checkpointer"):
        saver = checkpointer("memory")

    ag = AgentBuilder("StreamAgent").add_node(step_a).add_node(step_b).with_checkpointer(saver).compile()

    cfg = {"configurable": {"thread_id": "stream-1"}}
    async_res = await ag.ainvoke("hello", config=cfg)
    assert async_res["messages"][-1].content == "from_b"

    snap_sync = ag.get_state(cfg)
    snap_async = await ag.aget_state(cfg)
    assert snap_sync.values["messages"][-1].content == "from_b"
    assert snap_async.values["messages"][-1].content == "from_b"

    ag.update_state(cfg, {"messages": [AIMessage(content="patched")]})
    assert ag.get_state(cfg).values["messages"][-1].content == "patched"
    await ag.aupdate_state(cfg, {"messages": [AIMessage(content="apatched")]})
    assert (await ag.aget_state(cfg)).values["messages"][-1].content == "apatched"

    sync_chunks = list(ag.stream("hello", config={"configurable": {"thread_id": "stream-2"}}))
    assert len(sync_chunks) == 2

    async_chunks = [
        chunk async for chunk in ag.astream("hello", config={"configurable": {"thread_id": "stream-3"}})
    ]
    assert len(async_chunks) == 2


def test_agent_checkpointer_requires_explicit_thread_id() -> None:
    with pytest.warns(UserWarning, match="in-memory checkpointer"):
        saver = checkpointer("memory")

    ag = AgentBuilder("Checked").add_node("n", lambda s: s).with_checkpointer(saver).compile()
    with pytest.raises(ConfigurationError, match="thread_id"):
        ag.invoke("hi")
    with pytest.raises(ConfigurationError, match="thread_id"):
        ag.invoke("hi", config={"configurable": {}})


def test_agent_stateless_generates_unique_thread_ids() -> None:
    seen_ids: list[str] = []

    class CapturingRunnable:
        def invoke(self, payload: Any, config: Any = None) -> dict[str, Any]:
            seen_ids.append(config["configurable"]["thread_id"])
            return {"messages": [AIMessage(content="ok")]}

    ag = Agent.from_runnable(CapturingRunnable(), name="Cap")
    ag.invoke("first")
    ag.invoke("second")
    assert len(seen_ids) == 2
    assert seen_ids[0] != seen_ids[1]
    assert "default" not in seen_ids


async def test_agent_from_runnable_forwards_payload_and_config() -> None:
    captured: list[tuple[Any, Any]] = []

    class MockRunnable:
        def invoke(self, payload: Any, config: Any = None) -> dict[str, Any]:
            captured.append((payload, config))
            return {"messages": [AIMessage(content="sync-ok")]}

        async def ainvoke(self, payload: Any, config: Any = None) -> dict[str, Any]:
            captured.append((payload, config))
            return {"messages": [AIMessage(content="async-ok")]}

    ag = Agent.from_runnable(MockRunnable(), name="ModernLangChainAgent")
    res = ag.invoke("Test query", config={"configurable": {"thread_id": "t-99"}})
    assert res["messages"][0].content == "sync-ok"
    assert isinstance(captured[0][0]["messages"][0], HumanMessage)
    assert captured[0][1]["configurable"]["thread_id"] == "t-99"

    ares = await ag.ainvoke(HumanMessage(content="Async query"))
    assert ares["messages"][0].content == "async-ok"
    assert captured[1][0]["messages"][0].content == "Async query"


def test_agent_decorator_supports_node_and_model_modes() -> None:
    @agent(name="DecoratedNode")
    def node_fn(state: dict[str, Any]) -> dict[str, Any]:
        return {"messages": [AIMessage(content="Decorated response")]}

    assert node_fn.invoke("Hi")["messages"][-1].content == "Decorated response"

    @node(name="wrapped_node")
    def my_node(state: dict[str, Any]) -> dict[str, Any]:
        return {"messages": [AIMessage(content="Node response")]}

    node_agent = agent(name="NodeAgent")(my_node)
    assert node_agent.invoke("Hi")["messages"][-1].content == "Node response"

    fake = FakeModel(script=[AIMessage(content="LLM response")])

    @agent(name="ModelBot", model=fake)
    def bot_spec() -> None:
        """You are a terse decorated bot."""

    res = bot_spec.invoke("Hello")
    assert res["messages"][-1].content == "LLM response"
    assert fake.calls[0][0].content == "You are a terse decorated bot."

    with pytest.raises(ConfigurationError, match="requires 'model'"):

        @agent(name="Bad", system_prompt="hi")
        def _bad(state: dict[str, Any]) -> dict[str, Any]:
            return state

    with pytest.raises(ConfigurationError, match="expects a node function or Node"):

        @agent(name="BadClass")
        class _NotANode:
            pass


def test_agent_builder_validation_errors() -> None:
    with pytest.raises(ValueError, match="requires either a model"):
        AgentBuilder("Empty").compile()

    with pytest.raises(ValueError, match="requires a callable"):
        AgentBuilder("NoFn").add_node("missing_fn")

    dup = AgentBuilder("DupAgent").add_node("step", lambda s: s)
    with pytest.raises(ValueError, match="already"):
        dup.add_node("step", lambda s: s)

    with pytest.raises(ValueError, match="non-empty"):
        AgentBuilder("EmptyCustomNodeName").add_node("", lambda s: s)

    with pytest.raises(ValueError, match="non-empty"):
        AgentBuilder("WhitespaceCustomNodeName").add_node("   ", lambda s: s)

    with pytest.raises(ValueError, match="non-empty"):
        Node(fn=lambda s: s, name="   ")

    with pytest.raises(ValueError, match="non-empty"):
        AgentBuilder("EmptyModelNodeName").with_model(FakeModel(script=["x"]), node_name="   ")

    with pytest.raises(ValueError, match="non-empty"):
        AgentBuilder("EmptyAgentNodeName").add_agent_node("   ", model=FakeModel(script=["x"]))

    with pytest.raises(ValueError, match="already|unique|collision|exists"):
        AgentBuilder("DupModelVsCustom").add_node("agent", lambda s: s).with_model(
            FakeModel(script=["x"])
        )

    with pytest.raises(ValueError, match="already|unique"):
        AgentBuilder("DupCustomVsModel").with_model(FakeModel(script=["x"])).add_node(
            "agent", lambda s: s
        )

    with pytest.raises(ValueError, match="already|unique"):
        (
            AgentBuilder("DupAgentNodes")
            .add_agent_node("worker", model=FakeModel(script=["x"]))
            .add_agent_node("worker", model=FakeModel(script=["y"]))
        )

    with pytest.raises(ValueError, match="already|unique"):
        (
            AgentBuilder("DupAgentVsCustom")
            .add_node("worker", lambda s: s)
            .add_agent_node("worker", model=FakeModel(script=["x"]))
        )

    with pytest.raises(ValueError, match="already|unique"):
        (
            AgentBuilder("DupAgentVsModel")
            .with_model(FakeModel(script=["x"]), node_name="worker")
            .add_agent_node("worker", model=FakeModel(script=["y"]))
        )

    bad_target = AgentBuilder("BadTarget").add_node("a", lambda s: s).add_edge("a", "nonexistent")
    with pytest.raises(ValueError, match="not a registered node"):
        bad_target.compile()

    bad_source = AgentBuilder("BadSource").add_node("a", lambda s: s).add_edge("ghost", "a")
    with pytest.raises(ValueError, match="Edge source"):
        bad_source.compile()

    bad_cond_source = (
        AgentBuilder("BadCondSource")
        .add_node("a", lambda s: s)
        .add_conditional_edges("ghost", lambda s: "a", {"a": "a"})
    )
    with pytest.raises(ValueError, match="Conditional edge source"):
        bad_cond_source.compile()

    bad_cond_dict_target = (
        AgentBuilder("BadCondDictTarget")
        .add_node("a", lambda s: s)
        .add_conditional_edges("a", lambda s: "x", {"x": "missing"})
    )
    with pytest.raises(ValueError, match="Conditional edge target"):
        bad_cond_dict_target.compile()

    bad_cond_list_target = (
        AgentBuilder("BadCondListTarget")
        .add_node("a", lambda s: s)
        .add_conditional_edges("a", lambda s: "a", ["a", "missing"])
    )
    with pytest.raises(ValueError, match="Conditional edge target"):
        bad_cond_list_target.compile()

    with pytest.raises(TypeError, match="mapping, sequence"):
        AgentBuilder("BadPathMap").add_node("a", lambda s: s).add_conditional_edges(
            "a",
            lambda s: "a",
            "bad",  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="requires either a model"):
        AgentBuilder("EdgeOnlyEmpty").add_edge(START, END).compile()

    with pytest.raises(ValueError, match="requires with_model\\(\\)"):
        AgentBuilder("HybridPrompt").add_node("a", lambda s: s).with_system_prompt("hi").compile()

    class CustomState(State):
        x: int = 0

    with pytest.raises(ValueError, match="Cannot mix"):
        AgentBuilder("Mix1").with_state_schema(CustomState).with_state_schema({"y": int})

    with pytest.raises(ValueError, match="Cannot mix"):
        AgentBuilder("Mix2").with_state_schema({"y": int}).with_state_schema(CustomState)

    with pytest.raises(TypeError, match="with_state_schema expects"):
        AgentBuilder("BadSchema").with_state_schema("invalid")  # type: ignore[arg-type]


def test_agent_builder_HybridConc_rejects_tool_concurrency() -> None:
    with pytest.raises(ValueError, match="requires with_model\\(\\)"):
        AgentBuilder("HybridConc").add_node("a", lambda s: s).with_tool_concurrency(2).compile()


def test_agent_decorator_BadConc_requires_model() -> None:
    with pytest.raises(ConfigurationError, match="requires 'model'"):

        @agent(name="BadConc", max_tool_concurrency=2)
        def _bad_conc(state: dict[str, Any]) -> dict[str, Any]:
            return state


async def test_agent_builder_hybrid_linear_sync_and_async(add_tool: BaseTool) -> None:
    class HybridState(State):
        topic: str = ""
        steps: list[str] = []

    class MwSchema(TypedDict, total=False):
        mw_runs: Annotated[int, lambda a, b: (a or 0) + (b or 0)]

    class HybridAuditMiddleware(AgentMiddleware):
        state_schema = MwSchema

        def before_agent(self, state: dict[str, Any]) -> dict[str, Any] | None:
            del state
            return {"mw_runs": 1}

        def wrap_model_call(self, request: ModelRequest, handler: Any) -> ModelResponse:
            return handler(request)

        async def awrap_model_call(self, request: ModelRequest, handler: Any) -> ModelResponse:
            return await handler(request)

    @node
    def preprocess(state: dict[str, Any]) -> dict[str, Any]:
        return {
            "steps": ["preprocess"],
            "messages": [HumanMessage(content=f"Compute for {state['topic']}")],
        }

    @node
    def postprocess(state: dict[str, Any]) -> dict[str, Any]:
        del state
        return {"steps": ["postprocess"]}

    fake = FakeModel(
        script=[
            AIMessage("", tool_calls=[{"name": "add", "args": {"a": 2, "b": 3}, "id": "c_sync"}]),
            AIMessage("sum=5"),
            AIMessage("", tool_calls=[{"name": "add", "args": {"a": 4, "b": 6}, "id": "c_async"}]),
            AIMessage("sum=10"),
        ]
    )

    ag = (
        AgentBuilder("HybridLinear")
        .with_state_schema(HybridState)
        .add_node(preprocess)
        .with_model(fake)
        .with_tools([add_tool])
        .with_middleware([HybridAuditMiddleware()])
        .with_system_prompt("Be terse.")
        .add_node(postprocess)
        .compile()
    )

    sync_res = ag.invoke({"topic": "sync_math"})
    assert sync_res["topic"] == "sync_math"
    assert sync_res["steps"] == ["preprocess", "postprocess"]
    assert sync_res["mw_runs"] == 1
    assert any(isinstance(m, ToolMessage) and m.content == "5" for m in sync_res["messages"])
    assert sync_res["messages"][-1].content == "sum=5"

    async_res = await ag.ainvoke({"topic": "async_math"})
    assert async_res["topic"] == "async_math"
    assert async_res["steps"] == ["preprocess", "postprocess"]
    assert async_res["mw_runs"] == 1
    assert any(isinstance(m, ToolMessage) and m.content == "10" for m in async_res["messages"])
    assert async_res["messages"][-1].content == "sum=10"


def test_agent_builder_hybrid_conditional_edges_and_multi_agent_nodes() -> None:
    class RouterState(State):
        mode: str = "fast"
        trail: list[str] = []

    @node
    def classifier(state: dict[str, Any]) -> dict[str, Any]:
        del state
        return {"trail": ["classifier"]}

    def route_mode(state: dict[str, Any]) -> str:
        return "research" if state.get("mode") == "deep" else "fast"

    @node
    def fast_exit(state: dict[str, Any]) -> dict[str, Any]:
        del state
        return {"trail": ["fast_exit"], "messages": [AIMessage(content="fast-done")]}

    researcher_model = FakeModel(script=[AIMessage(content="research-notes")])
    writer_model = FakeModel(script=[AIMessage(content="final-report")])

    ag = (
        AgentBuilder("MultiAgentRouter")
        .with_state_schema(RouterState)
        .add_node(classifier)
        .add_agent_node("researcher", model=researcher_model, system_prompt="Research.")
        .add_agent_node("writer", model=writer_model, system_prompt="Write.")
        .add_node(fast_exit)
        .add_edge(START, classifier)
        .add_conditional_edges(
            classifier,
            route_mode,
            {"research": "researcher", "fast": fast_exit},
        )
        .add_edge("researcher", "writer")
        .add_edge("writer", END)
        .add_edge(fast_exit, END)
        .compile()
    )

    deep_res = ag.invoke({"mode": "deep", "messages": [HumanMessage(content="Topic X")]})
    assert deep_res["trail"] == ["classifier"]
    assert deep_res["messages"][-1].content == "final-report"
    assert researcher_model.call_count == 1
    assert researcher_model.calls[0][0].content == "Research."
    assert writer_model.call_count == 1
    assert writer_model.calls[0][0].content == "Write."

    fast_res = ag.invoke({"mode": "fast", "messages": [HumanMessage(content="Quick")]})
    assert fast_res["trail"] == ["classifier", "fast_exit"]
    assert fast_res["messages"][-1].content == "fast-done"
    assert researcher_model.call_count == 1
    assert writer_model.call_count == 1


def test_agent_builder_hybrid_interrupt_resume_and_xray_mermaid() -> None:
    prep_runs = 0

    class HitlHybridState(State):
        done_steps: list[str] = []

    @node(idempotent=True)
    def preprocess(state: dict[str, Any]) -> dict[str, Any]:
        del state
        nonlocal prep_runs
        prep_runs += 1
        return {"done_steps": ["preprocess"]}

    @tool
    def approve_action(action: str) -> str:
        """Pause for human approval before running action."""
        decision = interrupt({"action": action})
        return f"tool:{decision}"

    @node
    def postprocess(state: dict[str, Any]) -> dict[str, Any]:
        del state
        return {"done_steps": ["postprocess"]}

    fake = FakeModel(
        script=[
            AIMessage("", tool_calls=[{"name": "approve_action", "args": {"action": "deploy"}, "id": "c1"}]),
            AIMessage("confirmed_done"),
        ]
    )

    with pytest.warns(UserWarning, match="in-memory checkpointer"):
        saver = checkpointer("memory")

    ag = (
        AgentBuilder("HybridHITL")
        .with_state_schema(HitlHybridState)
        .with_checkpointer(saver)
        .add_node(preprocess)
        .with_model(fake)
        .with_tools([approve_action])
        .add_node(postprocess)
        .compile()
    )

    mermaid = GraphVisualizer.to_mermaid(ag, xray=True)
    assert "preprocess" in mermaid
    assert "agent" in mermaid
    assert "postprocess" in mermaid
    assert "model" in mermaid
    assert "tools" in mermaid

    cfg = {"configurable": {"thread_id": "hybrid-hitl-1"}}
    paused = ag.invoke("deploy now", config=cfg)
    assert "__interrupt__" in paused
    assert prep_runs == 1

    resumed = ag.invoke(Command(resume="approved"), config=cfg)
    assert prep_runs == 1
    assert resumed["done_steps"] == ["preprocess", "postprocess"]
    assert any(
        isinstance(m, ToolMessage) and m.content == "tool:approved" for m in resumed["messages"]
    )
    assert resumed["messages"][-1].content == "confirmed_done"


def test_agent_builder_model_rename_agent_node_middleware_and_dict_delta() -> None:
    class AgentNodeSchema(TypedDict, total=False):
        node_tag: str

    class AgentNodeMw(AgentMiddleware):
        state_schema = AgentNodeSchema

        def before_agent(self, state: dict[str, Any]) -> dict[str, Any] | None:
            del state
            return {"node_tag": "mw-tagged"}

    class DictState(State):
        tags: list[str] = []
        meta: dict[str, str] = {}

    @tool
    def record_delta(tag: str) -> Command[str]:
        """Append a tag and merge metadata from inside the subgraph."""
        return Command(
            update={"tags": [tag], "meta": {"from_tool": "yes"}},
        )

    m1 = FakeModel(script=[AIMessage("unused")])
    m2 = FakeModel(
        script=[
            AIMessage("", tool_calls=[{"name": "record_delta", "args": {"tag": "sub"}, "id": "t1"}]),
            AIMessage("main-ok"),
        ]
    )
    sub_m = FakeModel(script=[AIMessage("worker-ok")])

    def pick_next(state: dict[str, Any]) -> str:
        del state
        return "worker"

    ag = (
        AgentBuilder("SmartHybrid")
        .with_state_schema(DictState)
        .add_node("prep", lambda s: {"tags": ["prep"], "meta": {"from_prep": "1"}})
        .with_model(m1, node_name="first_llm")
        .with_model(m2, node_name="main_llm")
        .with_tools([record_delta])
        .add_agent_node("worker", model=sub_m, middleware=[AgentNodeMw()])
        .add_edge(START, "prep")
        .add_edge("prep", "main_llm")
        .add_conditional_edges("main_llm", pick_next)
        .add_edge("worker", END)
        .compile()
    )

    res = ag.invoke("run")
    assert res["tags"] == ["prep", "sub"]
    assert res["meta"] == {"from_prep": "1", "from_tool": "yes"}
    assert res["node_tag"] == "mw-tagged"
    assert res["messages"][-1].content == "worker-ok"


def test_agent_builder_hybrid_additive_int_and_custom_reducers() -> None:
    class ScoreState(State):
        points: int = Reduce(operator.add, default=0)

    class MwCountSchema(TypedDict, total=False):
        mw_runs: Annotated[int, lambda a, b: (a or 0) + (b or 0)]

    class CountMW(AgentMiddleware):
        state_schema = MwCountSchema

        def before_model(self, state: dict[str, Any]) -> dict[str, Any] | None:
            del state
            return {"mw_runs": 1}

    @tool
    def award_points(amount: int) -> Command[str]:
        """Award additive points via Command update."""
        return Command(update={"points": amount})

    m1 = FakeModel(
        script=[
            AIMessage("", tool_calls=[{"name": "award_points", "args": {"amount": 1}, "id": "p1"}]),
            AIMessage("worker_a_done"),
        ]
    )
    m2 = FakeModel(
        script=[
            AIMessage("", tool_calls=[{"name": "award_points", "args": {"amount": 1}, "id": "p2"}]),
            AIMessage("worker_b_done"),
        ]
    )

    mw = CountMW()
    ag = (
        AgentBuilder("AdditiveHybrid")
        .with_state_schema(ScoreState)
        .add_agent_node("worker_a", model=m1, tools=[award_points], middleware=[mw])
        .add_agent_node("worker_b", model=m2, tools=[award_points], middleware=[mw])
        .compile()
    )

    res = ag.invoke(
        {
            "points": 5,
            "mw_runs": 10,
            "messages": [HumanMessage(content="run both workers")],
        }
    )
    assert res["points"] == 7
    assert res["mw_runs"] == 14
    assert res["messages"][-1].content == "worker_b_done"


def test_diff_subgraph_output_additive_and_custom_reducers() -> None:
    def custom_list_add(a: list[str] | None, b: list[str] | None) -> list[str]:
        return [*(a or []), *(b or [])]

    def custom_int_add(a: int | None, b: int | None) -> int:
        return (a or 0) + (b or 0)

    reducers = {
        "lst": operator.add,
        "tup": operator.add,
        "txt": operator.add,
        "num_int": operator.add,
        "num_flt": operator.add,
        "flag": operator.add,
        "bag": operator.or_,
        "fbag": operator.or_,
        "c_int": custom_int_add,
        "c_max": max,
        "c_lst": custom_list_add,
    }
    inp = {
        "lst": [1],
        "tup": ("a",),
        "txt": "hi",
        "num_int": 5,
        "num_flt": 1.5,
        "flag": False,
        "bag": {"x"},
        "fbag": frozenset({"a"}),
        "c_int": 10,
        "c_max": 3,
        "c_lst": ["p"],
    }
    out = {
        "lst": [1, 2],
        "tup": ("a", "b"),
        "txt": "hi!",
        "num_int": 8,
        "num_flt": 4.0,
        "flag": True,
        "bag": {"x", "y"},
        "fbag": frozenset({"a", "b"}),
        "c_int": 12,
        "c_max": 9,
        "c_lst": ["p", "q"],
    }
    delta = _diff_subgraph_output(inp, out, reducers)
    assert delta == {
        "lst": [2],
        "tup": ("b",),
        "txt": "!",
        "num_int": 3,
        "num_flt": 2.5,
        "flag": True,
        "bag": {"y"},
        "fbag": frozenset({"b"}),
        "c_int": 2,
        "c_max": 9,
        "c_lst": ["q"],
    }

    # Unchanged values are omitted cleanly
    assert _diff_subgraph_output(inp, dict(inp), reducers) == {}


async def test_agent_builder_hybrid_async_interrupt_resume_and_stream_subgraphs() -> None:
    class AsyncHitlState(State):
        trail: list[str] = []

    @node(idempotent=True)
    async def prep(state: dict[str, Any]) -> dict[str, Any]:
        del state
        return {"trail": ["prep"]}

    @tool
    async def ask_human(topic: str) -> str:
        """Interrupt inside async tool."""
        answer = interrupt({"topic": topic})
        return f"approved:{answer}"

    @node
    async def finish(state: dict[str, Any]) -> dict[str, Any]:
        del state
        return {"trail": ["finish"]}

    fake_async = FakeModel(
        script=[
            AIMessage("", tool_calls=[{"name": "ask_human", "args": {"topic": "ship"}, "id": "a1"}]),
            AIMessage("async-confirmed"),
        ]
    )
    with pytest.warns(UserWarning, match="in-memory checkpointer"):
        saver = checkpointer("memory")

    ag = (
        AgentBuilder("AsyncHybridHITL")
        .with_state_schema(AsyncHitlState)
        .with_checkpointer(saver)
        .add_node(prep)
        .with_model(fake_async)
        .with_tools([ask_human])
        .add_node(finish)
        .compile()
    )

    cfg = {"configurable": {"thread_id": "async-hybrid-1"}}
    paused = await ag.ainvoke("ship it", config=cfg)
    assert "__interrupt__" in paused

    resumed = await ag.ainvoke(Command(resume="yes"), config=cfg)
    assert resumed["trail"] == ["prep", "finish"]
    assert any(
        isinstance(m, ToolMessage) and m.content == "approved:yes" for m in resumed["messages"]
    )
    assert resumed["messages"][-1].content == "async-confirmed"

    # Smoke check for ag.stream(..., subgraphs=True)
    fake_stream = FakeModel(script=[AIMessage("streamed-ok")])
    stream_ag = (
        AgentBuilder("StreamSubgraphs")
        .add_node("first", lambda s: {"messages": [HumanMessage(content="ping")]})
        .with_model(fake_stream)
        .compile()
    )
    chunks = list(stream_ag.stream("go", subgraphs=True))
    assert len(chunks) >= 2

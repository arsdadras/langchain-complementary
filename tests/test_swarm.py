"""Unit tests for langcomp.swarm (SwarmPool, SubAgent, Team)."""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass
from typing import Any

import pytest
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver

from langcomp import (
    Agent,
    AgentBuilder,
    AgentMiddleware,
    FakeModel,
    SubAgent,
    SwarmPool,
    Team,
    TraceCollector,
)
from langcomp.errors import ConfigurationError
from langcomp.middleware import (
    ContextBufferMiddleware,
    ModelHandler,
    ModelRequest,
    ModelResponse,
)
from langcomp.swarm.pool import _merge_subagent_config


def test_swarm_pool_crud_validation_and_execution() -> None:
    pool = SwarmPool("TestPool")

    sub = pool.register(
        name="researcher",
        description="Researches information",
        agent_or_callable=lambda q: f"Processed query: {q}",
        capabilities=["research", "search"],
    )
    assert sub.name == "researcher"
    assert "researcher" in pool
    assert len(pool) == 1
    assert pool.get("researcher") is sub
    assert "Processed query: quantum computing" in sub.run("quantum computing")

    # Duplicate registration rejected unless overwrite=True
    with pytest.raises(ConfigurationError, match="already registered"):
        pool.register("researcher", "Dup", lambda q: q)
    pool.register("researcher", "Updated", lambda q: f"v2:{q}", overwrite=True)
    assert pool.get("researcher").description == "Updated"  # type: ignore[union-attr]

    # Defensive copy in list_subagents()
    listing = pool.list_subagents()
    assert len(listing) == 1
    listing[0]["capabilities"].append("mutated")
    assert pool.get("researcher").capabilities == []  # type: ignore[union-attr]

    tools = pool.get_tools()
    assert len(tools) == 1
    assert tools[0].name == "researcher"

    removed = pool.unregister("researcher")
    assert removed is not None
    assert len(pool) == 0


def test_subagent_agent_raw_graph_non_message_dict_and_deepagents_dict() -> None:
    sub_agent_inst = (
        AgentBuilder("SubAgentCore")
        .add_node("step", lambda _s: {"messages": [AIMessage(content="Agent output content")]})
        .compile()
    )
    pool = SwarmPool("AgentPool")
    sub = pool.register("agent_worker", "Worker agent", sub_agent_inst)

    tool_inst = sub.as_tool()
    assert tool_inst.invoke({"task_description": "do work"}) == "Agent output content"

    # Compiled runnable exports CompiledSubAgent-compatible dict (no conflicting system_prompt)
    deep_compiled = sub.to_deepagents_subagent_dict()
    assert deep_compiled["name"] == "agent_worker"
    assert deep_compiled["runnable"] is sub_agent_inst.graph
    assert "system_prompt" not in deep_compiled

    # Plain callable exports declarative dict with system_prompt
    callable_sub = SubAgent(name="reviewer", description="Security reviewer", agent_instance=lambda q: q)
    deep_decl = callable_sub.to_deepagents_subagent_dict()
    assert deep_decl["name"] == "reviewer"
    assert "reviewer" in deep_decl["system_prompt"]
    assert "runnable" not in deep_decl

    # Raw compiled graph & non-message dict output
    raw_graph = sub_agent_inst.graph
    raw_sub = SubAgent(name="raw_worker", description="Raw graph", agent_instance=raw_graph)
    assert raw_sub.run("ping") == "Agent output content"

    class NonMessageRunnable:
        def invoke(self, _payload: Any, config: Any = None) -> dict[str, Any]:
            return {"score": 99}

    dict_sub = SubAgent(name="scorer", description="Scores", agent_instance=NonMessageRunnable())
    assert '"score": 99' in dict_sub.run("eval")

    bad_sub = SubAgent(name="bad", description="Bad", agent_instance=12345)
    with pytest.raises(ValueError, match="Unsupported subagent instance type"):
        bad_sub.run("hi")


async def test_subagent_async_execution_and_sync_rejection_of_async_callable() -> None:
    async def async_worker(query: str) -> str:
        return f"async:{query}"

    sub = SubAgent(name="async_w", description="Async worker", agent_instance=async_worker)
    with pytest.raises(TypeError, match="arun"):
        sub.run("ping")

    assert await sub.arun("ping") == "async:ping"
    assert await sub.as_tool().ainvoke({"task_description": "pong"}) == "async:pong"


def test_team_public_compile_transitive_inheritance_override_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @dataclass
    class StubCompiledSubAgent:
        name: str
        description: str
        runnable: Any

    compiled_calls: list[dict[str, Any]] = []

    def stub_create_deep_agent(**kwargs: Any) -> dict[str, Any]:
        compiled_calls.append(kwargs)
        return {"compiled": kwargs}

    stub_mod = types.ModuleType("deepagents")
    stub_mod.CompiledSubAgent = StubCompiledSubAgent  # type: ignore[attr-defined]
    stub_mod.create_deep_agent = stub_create_deep_agent  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "deepagents", stub_mod)

    leaf = Team(name="fact_checker", description="Checks facts")
    mid = Team(name="researcher", description="Researches topics", children=[leaf])
    root = Team(
        name="supervisor",
        description="Coordinates team",
        system_prompt="Be concise.",
        tools=["search_tool"],
        model="old-model",
        skills=["./skills"],
        children=[mid],
    )

    # compile(model="override-model", backend="deepagents") MUST propagate override-model transitively to leaf!
    graph = root.compile(model="override-model", backend="deepagents")
    assert len(compiled_calls) == 2
    child_call, root_call = compiled_calls[0], compiled_calls[1]
    assert root_call["model"] == "override-model"
    assert child_call["model"] == "override-model"
    assert child_call["subagents"][0]["model"] == "override-model"
    assert child_call["subagents"][0]["system_prompt"] == "Be concise."
    assert child_call["subagents"][0]["tools"] == ["search_tool"]
    assert child_call["subagents"][0]["skills"] == ["./skills"]
    assert isinstance(graph["compiled"]["subagents"][0], StubCompiledSubAgent)

    # Empty system_prompt="" is preserved (not replaced by default via truthiness)
    quiet = Team(name="quiet", description="No prompt", system_prompt="", model="m")
    compiled_calls.clear()
    quiet.compile(backend="deepagents")
    assert compiled_calls[0]["system_prompt"] == ""

    # Missing model raises ValueError
    with pytest.raises(ValueError, match="requires a model"):
        Team(name="nomodel", description="No model").compile(backend="deepagents")

    # Duplicate sibling names & 'general-purpose' shadowing
    with pytest.raises(ValueError, match="duplicate child name"):
        Team(
            name="root",
            description="root",
            model="m",
            children=[Team(name="w", description="a"), Team(name="w", description="b")],
        ).compile(backend="deepagents")

    with pytest.raises(ValueError, match="general-purpose"):
        Team(
            name="root",
            description="root",
            model="m",
            children=[Team(name="general-purpose", description="shadow")],
        ).compile(backend="deepagents")

    # Cycle detection
    a = Team(name="a", description="A", model="m")
    b = Team(name="b", description="B")
    a.children = [b]
    b.children = [a]
    with pytest.raises(ConfigurationError, match="Cycle detected"):
        a.compile(backend="deepagents")

    # Missing deepagents package raises actionable ImportError
    monkeypatch.setitem(sys.modules, "deepagents", None)  # type: ignore[arg-type]
    with pytest.raises(ImportError, match="langcomp\\[deepagents\\]"):
        Team(name="x", description="X", model="m").compile(backend="deepagents")


async def test_team_native_langcomp_backend_3_level_hierarchy_and_trace_propagation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Ensure default backend="langcomp" works with zero deepagents installed/imported
    monkeypatch.setitem(sys.modules, "deepagents", None)  # type: ignore[arg-type]

    @tool
    def lookup_fact(topic: str) -> str:
        """Look up a fact by topic."""
        return f"fact:{topic}"

    class RecordingMiddleware(AgentMiddleware):
        def __init__(self) -> None:
            self.sync_prompts: list[str | None] = []
            self.async_prompts: list[str | None] = []

        def wrap_model_call(self, request: ModelRequest, handler: ModelHandler) -> ModelResponse:
            self.sync_prompts.append(request.system_prompt)
            return handler(request)

        async def awrap_model_call(
            self, request: ModelRequest, handler: Any
        ) -> ModelResponse:
            self.async_prompts.append(request.system_prompt)
            return await handler(request)

    mw = RecordingMiddleware()

    def build_models() -> tuple[FakeModel, FakeModel, FakeModel]:
        root_model = FakeModel(
            script=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "researcher",
                            "args": {"task_description": "Research Mars"},
                            "id": "call_root_1",
                        }
                    ],
                ),
                "Final report: fact:Mars",
            ]
        )
        mid_model = FakeModel(
            script=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "fact_checker",
                            "args": {"task_description": "Verify Mars"},
                            "id": "call_mid_1",
                        }
                    ],
                ),
                "Verified: fact:Mars",
            ]
        )
        leaf_model = FakeModel(
            script=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "lookup_fact",
                            "args": {"topic": "Mars"},
                            "id": "call_leaf_1",
                        }
                    ],
                ),
                "fact:Mars",
            ]
        )
        return root_model, mid_model, leaf_model

    # Verify SubAgent.as_tool().args_schema exposes ONLY task_description (NOT config)
    probe_sub = SubAgent(name="probe", description="Probe", agent_instance=lambda q: q)
    probe_tool = probe_sub.as_tool()
    assert probe_tool.args_schema is not None
    schema_props = probe_tool.args_schema.model_json_schema()["properties"]  # type: ignore[union-attr]
    assert set(schema_props.keys()) == {"task_description"}

    # Verify _merge_subagent_config filters unsafe/internal keys and isolates thread_id
    merged_cfg = _merge_subagent_config(
        "worker",
        None,
        {
            "callbacks": ["cb"],
            "tags": ["t1"],
            "metadata": {"m": 1},
            "run_name": "r1",
            "max_concurrency": 4,
            "recursion_limit": 20,
            "unsafe_extra": "drop-me",
            "configurable": {
                "thread_id": "parent-thread",
                "__pregel_resuming": True,
                "checkpoint_ns": "root:1",
                "checkpoint_id": "chk-1",
                "tenant": "acme",
            },
        },
    )
    assert "unsafe_extra" not in merged_cfg
    assert merged_cfg["callbacks"] == ["cb"]
    assert merged_cfg["tags"] == ["t1"]
    assert merged_cfg["metadata"] == {"m": 1}
    assert merged_cfg["run_name"] == "r1"
    assert merged_cfg["max_concurrency"] == 4
    assert merged_cfg["recursion_limit"] == 20
    assert merged_cfg["configurable"]["tenant"] == "acme"
    assert "__pregel_resuming" not in merged_cfg["configurable"]
    assert "checkpoint_ns" not in merged_cfg["configurable"]
    assert "checkpoint_id" not in merged_cfg["configurable"]
    assert merged_cfg["configurable"]["thread_id"] != "parent-thread"
    assert merged_cfg["configurable"]["thread_id"].startswith("subagent_worker_")

    # Sync 3-level hierarchy execution + checkpointer thread isolation + TraceCollector propagation
    root_m_sync, mid_m_sync, leaf_m_sync = build_models()
    team_sync = Team(
        name="supervisor",
        description="Coordinates team",
        system_prompt="Team policy: cite sources.",
        tools=[lookup_fact],
        model=root_m_sync,
        middleware=[ContextBufferMiddleware(max_messages=10), mw],
        children=[
            Team(
                name="researcher",
                description="Researches topics",
                model=mid_m_sync,
                children=[
                    Team(
                        name="fact_checker",
                        description="Checks facts",
                        model=leaf_m_sync,
                    )
                ],
            )
        ],
    )
    supervisor_sync = team_sync.compile(checkpointer=MemorySaver())
    assert isinstance(supervisor_sync, Agent)

    sync_collector = TraceCollector(out_dir=None)
    sync_result = supervisor_sync.invoke(
        "Tell me about Mars",
        config={
            "configurable": {"thread_id": "parent-sync-thread"},
            "callbacks": [sync_collector],
        },
    )
    assert sync_result["messages"][-1].content == "Final report: fact:Mars"
    assert root_m_sync.call_count == 2
    assert mid_m_sync.call_count == 2
    assert leaf_m_sync.call_count == 2
    assert "lookup_fact" in root_m_sync.bound_tool_names
    assert "researcher" in root_m_sync.bound_tool_names
    assert "lookup_fact" in mid_m_sync.bound_tool_names
    assert "fact_checker" in mid_m_sync.bound_tool_names
    assert "lookup_fact" in leaf_m_sync.bound_tool_names
    assert len(mw.sync_prompts) == 6
    assert all(p == "Team policy: cite sources." for p in mw.sync_prompts)
    assert isinstance(leaf_m_sync.calls[0][0], SystemMessage)
    assert leaf_m_sync.calls[0][0].content == "Team policy: cite sources."
    assert len(sync_collector.events) == 6

    # Async 3-level hierarchy execution + TraceCollector propagation
    root_m_async, mid_m_async, leaf_m_async = build_models()
    team_async = Team(
        name="supervisor",
        description="Coordinates team",
        system_prompt="Team policy: cite sources.",
        tools=[lookup_fact],
        model=root_m_async,
        middleware=[ContextBufferMiddleware(max_messages=10), mw],
        children=[
            Team(
                name="researcher",
                description="Researches topics",
                model=mid_m_async,
                children=[
                    Team(
                        name="fact_checker",
                        description="Checks facts",
                        model=leaf_m_async,
                    )
                ],
            )
        ],
    )
    supervisor_async = team_async.compile(checkpointer=MemorySaver())
    assert isinstance(supervisor_async, Agent)

    async_collector = TraceCollector(out_dir=None)
    async_result = await supervisor_async.ainvoke(
        "Tell me about Mars",
        config={
            "configurable": {"thread_id": "parent-async-thread"},
            "callbacks": [async_collector],
        },
    )
    assert async_result["messages"][-1].content == "Final report: fact:Mars"
    assert root_m_async.call_count == 2
    assert mid_m_async.call_count == 2
    assert leaf_m_async.call_count == 2
    assert len(mw.async_prompts) == 6
    assert all(p == "Team policy: cite sources." for p in mw.async_prompts)
    assert len(async_collector.events) == 6


def test_team_backend_validation_and_mismatch_errors() -> None:
    # Team.skills rejected under backend="langcomp" (root and child)
    with pytest.raises(ConfigurationError, match="Team\\.skills is only supported with backend='deepagents'"):
        Team(name="x", description="X", model="m", skills=["./s"]).compile()

    with pytest.raises(ConfigurationError, match="Team\\.skills is only supported with backend='deepagents'"):
        Team(
            name="r",
            description="R",
            model="m",
            children=[Team(name="c", description="C", skills=["./s"])],
        ).compile()

    # langcomp.AgentMiddleware rejected under backend="deepagents" (root and child)
    with pytest.raises(ConfigurationError, match="AgentMiddleware"):
        Team(
            name="x",
            description="X",
            model="m",
            middleware=[ContextBufferMiddleware()],
        ).compile(backend="deepagents")

    with pytest.raises(ConfigurationError, match="AgentMiddleware"):
        Team(
            name="r",
            description="R",
            model="m",
            children=[Team(name="c", description="C", middleware=[ContextBufferMiddleware()])],
        ).compile(backend="deepagents")

    # Unknown backend rejected
    with pytest.raises(ConfigurationError, match="Unknown Team backend"):
        Team(name="x", description="X", model="m").compile(backend="invalid")  # type: ignore[arg-type]

    # Native backend="langcomp" validation: missing model, duplicate child, general-purpose, cycle
    with pytest.raises(ValueError, match="requires a model"):
        Team(name="nomodel", description="No model").compile()

    with pytest.raises(ValueError, match="duplicate child name"):
        Team(
            name="root",
            description="root",
            model=FakeModel(script=["ok"]),
            children=[Team(name="w", description="a"), Team(name="w", description="b")],
        ).compile()

    with pytest.raises(ValueError, match="general-purpose"):
        Team(
            name="root",
            description="root",
            model=FakeModel(script=["ok"]),
            children=[Team(name="general-purpose", description="shadow")],
        ).compile()

    a = Team(name="a", description="A", model=FakeModel(script=["ok"]))
    b = Team(name="b", description="B")
    a.children = [b]
    b.children = [a]
    with pytest.raises(ConfigurationError, match="Cycle detected"):
        a.compile()

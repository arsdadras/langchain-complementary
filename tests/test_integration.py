"""Cross-module end-to-end integration tests for langcomp."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.types import Command

from langcomp import (
    AgentBuilder,
    FakeModel,
    SwarmPool,
    TraceCollector,
    checkpointer,
    create_agent,
    managed_checkpointer,
    summarize,
)
from langcomp.devtools import GraphVisualizer
from langcomp.middleware import (
    ApprovalGateMiddleware,
    ContextBufferMiddleware,
    ToolGuardMiddleware,
)
from langcomp.testing import run_and_snapshot
from langcomp.tools import ApprovalGate


def test_traced_react_loop_with_callbacks_and_mermaid(add_tool: BaseTool) -> None:
    model = FakeModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[{"name": "add", "args": {"a": 4, "b": 5}, "id": "c1"}],
                usage_metadata={"input_tokens": 30, "output_tokens": 10, "total_tokens": 40},
            ),
            AIMessage(
                content="9",
                usage_metadata={"input_tokens": 50, "output_tokens": 5, "total_tokens": 55},
            ),
        ]
    )
    ag = AgentBuilder("TracedLoop").with_model(model).with_tools([add_tool]).compile()
    collector = TraceCollector(out_dir=None)

    result = ag.invoke("4 + 5?", config={"callbacks": [collector]})
    assert result["messages"][-1].content == "9"

    summary = summarize(collector)
    assert summary["total_calls"] == 2
    assert summary["total_input_tokens"] == 80
    assert summary["total_output_tokens"] == 15
    assert "model" in summary["by_node"]

    mermaid = GraphVisualizer.to_mermaid(ag)
    assert "model" in mermaid
    assert "tools" in mermaid


async def test_supervisor_with_swarm_pool_middleware_and_snapshot(tmp_path: Path) -> None:
    pool = SwarmPool("ResearchSwarm")

    async def researcher(query: str) -> str:
        return f"findings:{query}"

    pool.register("researcher", "Researches topics", researcher, capabilities=["research"])

    model = FakeModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "researcher",
                        "args": {"task_description": "langgraph"},
                        "id": "call_1",
                    }
                ],
            ),
            AIMessage(content="Summary: findings:langgraph"),
        ]
    )
    with pytest.warns(UserWarning, match="in-memory checkpointer"):
        saver = checkpointer("memory")

    supervisor = create_agent(
        model=model,
        tools=pool.get_tools(),
        middleware=[
            ContextBufferMiddleware(max_messages=10),
            ApprovalGateMiddleware(ApprovalGate(approval_func=lambda _n, _p: True)),
            ToolGuardMiddleware(max_retries=2, retry_delay_seconds=0.0),
        ],
        checkpointer=saver,
    )

    cfg = {"configurable": {"thread_id": "e2e-thread"}}
    result = await supervisor.ainvoke("Research langgraph", config=cfg)
    assert result["messages"][-1].content == "Summary: findings:langgraph"

    # Also verify golden-master snapshot works on sync Agent with explicit config
    sync_agent = create_agent(FakeModel(script=["stable"]), checkpointer=saver)
    snap_path = tmp_path / "e2e_snap.json"
    run_and_snapshot(sync_agent, "ping", snap_path, config={"configurable": {"thread_id": "snap-1"}})
    sync_agent2 = create_agent(FakeModel(script=["stable"]), checkpointer=saver)
    run_and_snapshot(sync_agent2, "ping", snap_path, config={"configurable": {"thread_id": "snap-2"}})


def _load_incident_triage_module() -> ModuleType:
    app_path = Path(__file__).resolve().parents[1] / "examples" / "07_incident_triage_app.py"
    spec = importlib.util.spec_from_file_location("incident_triage_app", app_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec from {app_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_incident_triage_low_severity_path() -> None:
    mod = _load_incident_triage_module()
    triage_model, analyst_model = mod.build_offline_models()
    audit_calls: list[str] = []

    copilot = mod.build_triage_copilot(
        triage_model=triage_model,
        analyst_model=analyst_model,
        audit_sink=lambda state: audit_calls.append(str(state.get("incident_id", ""))),
    )

    result = copilot.invoke(
        {
            "messages": ["Disk usage warning at 72% on worker-3"],
            "incident_id": "INC-100",
            "severity": "low",
        }
    )

    assert result["audit_logged"] is True
    assert result["metrics"]["status"] == "triaging"
    assert result["metrics"]["resolution"] == "auto_closed"
    assert result["metrics"]["audit"] == "recorded"
    assert any("INC-100" in item for item in result["findings"])
    assert triage_model.call_count == 0
    assert analyst_model.call_count == 0
    assert audit_calls == ["INC-100"]
    assert isinstance(result["messages"][-1], AIMessage)


def test_incident_triage_high_severity_hitl_sqlite_team_and_tracing(tmp_path: Path) -> None:
    mod = _load_incident_triage_module()
    triage_model, analyst_model = mod.build_offline_models()
    db_file = tmp_path / "incident_triage.sqlite"
    audit_calls: list[str] = []
    collector = TraceCollector(out_dir=None)

    with managed_checkpointer("sqlite", path=db_file) as saver:
        copilot = mod.build_triage_copilot(
            triage_model=triage_model,
            analyst_model=analyst_model,
            checkpointer=saver,
            audit_sink=lambda state: audit_calls.append(str(state.get("incident_id", ""))),
        )

        mermaid = GraphVisualizer.to_mermaid(copilot, xray=True)
        assert "triage_agent" in mermaid
        assert "ingest_alert" in mermaid
        assert "record_audit_log" in mermaid

        cfg = {"configurable": {"thread_id": "inc-high-e2e"}, "callbacks": [collector]}
        paused = copilot.invoke(
            {
                "messages": ["High 5xx error rate spike on checkout-api"],
                "incident_id": "INC-200",
                "severity": "high",
            },
            config=cfg,
        )
        assert "__interrupt__" in paused
        assert paused["__interrupt__"][0].value["action"] == "restart_service"
        assert paused["__interrupt__"][0].value["service"] == "checkout-api"
        assert audit_calls == []

        resumed = copilot.invoke(Command(resume="approved"), config=cfg)
        assert resumed["audit_logged"] is True
        assert resumed["metrics"]["status"] == "triaging"
        assert resumed["metrics"]["audit"] == "recorded"
        assert any("INC-200" in item for item in resumed["findings"])
        assert audit_calls == ["INC-200"]
        assert any(
            isinstance(msg, ToolMessage) and "PoolExhaustedError" in str(msg.content)
            for msg in resumed["messages"]
        )
        assert any(
            isinstance(msg, ToolMessage) and "approved" in str(msg.content)
            for msg in resumed["messages"]
        )

        summary = summarize(collector)
        assert summary["total_calls"] >= 4
        assert summary["total_calls"] == 6
        assert summary["total_input_tokens"] == 1015
        assert summary["total_output_tokens"] == 170
        assert triage_model.call_count == 4
        assert analyst_model.call_count == 2
        assert any(
            str(ev.get("checkpoint_ns") or "").startswith("triage_agent:")
            for ev in collector.events
        )
        assert any(
            str(ev.get("checkpoint_ns") or "").startswith("model:")
            for ev in collector.events
        )

    assert db_file.exists()
    db_file.unlink()


def test_incident_triage_run_demo_end_to_end(tmp_path: Path) -> None:
    mod = _load_incident_triage_module()
    demo_db = tmp_path / "demo.sqlite"

    outcome = mod.run_demo(db_path=demo_db)

    assert demo_db.exists()
    assert outcome["low_result"]["audit_logged"] is True
    assert outcome["low_result"]["metrics"]["resolution"] == "auto_closed"
    assert "__interrupt__" in outcome["high_paused"]
    assert outcome["high_result"]["audit_logged"] is True
    assert outcome["high_result"]["metrics"]["audit"] == "recorded"
    assert outcome["trace_summary"]["total_calls"] >= 4
    assert "triage_agent" in outcome["mermaid"]
    assert "ingest_alert" in outcome["mermaid"]
    assert "record_audit_log" in outcome["mermaid"]
    demo_db.unlink()

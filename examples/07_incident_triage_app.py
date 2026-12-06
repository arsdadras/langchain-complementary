"""Example 07: End-to-end AI Incident Triage & Remediation Copilot (v0.3.0 reference app).

Exercises the unified langcomp v0.3.0 architecture in one realistic workflow:
- Typed ``State`` with automatic ``add_messages``, list append, and dict merge reducers
- Hybrid ``AgentBuilder`` combining deterministic ``@node`` steps, conditional routing,
  and a model-backed ``add_agent_node(...)`` subgraph
- Native ``Team(backend="langcomp")`` subagent wrapped via ``SubAgent.as_tool()``
  with automatic ``TraceCollector`` callback propagation
- Onion middleware (``ContextBufferMiddleware`` + ``ToolGuardMiddleware``)
- LangGraph ``interrupt()`` / ``Command(resume=...)`` HITL approval + ``@node(idempotent=True)``
- Durable SQLite persistence via ``managed_checkpointer("sqlite", ...)``
- ``GraphVisualizer.to_mermaid(..., xray=True)`` and ``summarize(collector)``

Run completely offline (zero API keys):
    uv run python examples/07_incident_triage_app.py

Optionally supply a live provider model spec:
    uv run python examples/07_incident_triage_app.py --model openai:gpt-4o-mini
"""

from __future__ import annotations

import argparse
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Annotated, Any

from langchain_core.messages import AIMessage, AnyMessage
from langchain_core.tools import tool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

from langcomp import (
    Agent,
    AgentBuilder,
    FakeModel,
    State,
    SubAgent,
    Team,
    TraceCollector,
    managed_checkpointer,
    node,
    resolve_model,
    summarize,
)
from langcomp.devtools import GraphVisualizer
from langcomp.middleware import ContextBufferMiddleware, ToolGuardMiddleware


class IncidentState(State):
    """Typed incident workflow state with inferred list/dict reducers."""

    messages: Annotated[list[AnyMessage], add_messages] = []
    incident_id: str = ""
    severity: str = "low"
    findings: list[str] = []
    metrics: dict[str, str] = {}
    audit_logged: bool = False


@tool
def fetch_service_logs(service: str) -> str:
    """Fetch recent error log lines for a service."""
    return (
        f"[{service}] ERROR PoolExhaustedError: max_connections=100 reached; "
        f"timeout waiting for checkout-db connection (count=42)"
    )


@tool
def check_metrics(service: str) -> str:
    """Check current latency and HTTP 5xx error-rate metrics for a service."""
    return f"service={service} p99_latency_ms=1840 error_rate_5xx=14.2% saturation=98%"


@tool
def restart_service(service: str, reason: str) -> str:
    """Restart a degraded service after explicit human-in-the-loop approval."""
    decision = interrupt({"action": "restart_service", "service": service, "reason": reason})
    return f"Restart executed for {service} (decision={decision}): {reason}"


@node
def ingest_alert(state: dict[str, Any]) -> dict[str, Any]:
    """Extract alert metadata and initialize triage findings and status metrics."""
    incident_id = str(state.get("incident_id") or "INC-000")
    severity = str(state.get("severity") or "low").lower()
    return {
        "findings": [f"Ingested alert {incident_id} with severity={severity}"],
        "metrics": {"status": "triaging", "severity": severity},
    }


def route_by_severity(state: dict[str, Any]) -> str:
    """Route low-severity alerts to auto-close and high-severity alerts to triage_agent."""
    severity = str(state.get("severity") or "low").lower()
    return "high" if severity == "high" else "low"


@node
def auto_close(state: dict[str, Any]) -> dict[str, Any]:
    """Auto-close low-severity alerts without invoking an LLM."""
    incident_id = str(state.get("incident_id") or "INC-000")
    summary = f"Incident {incident_id} classified as low severity and auto-closed."
    return {
        "findings": [f"Auto-closed {incident_id}: no manual remediation required"],
        "metrics": {"resolution": "auto_closed"},
        "messages": [AIMessage(content=summary)],
    }


def build_offline_models() -> tuple[FakeModel, FakeModel]:
    """Build deterministic scripted FakeModels for offline triage and log analysis."""
    triage_model = FakeModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_metrics_1",
                        "name": "check_metrics",
                        "args": {"service": "checkout-api"},
                    }
                ],
                usage_metadata={"input_tokens": 110, "output_tokens": 22, "total_tokens": 132},
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_analyst_1",
                        "name": "log_analyst",
                        "args": {
                            "task_description": (
                                "Inspect recent error logs for checkout-api and identify root cause."
                            )
                        },
                    }
                ],
                usage_metadata={"input_tokens": 165, "output_tokens": 28, "total_tokens": 193},
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_restart_1",
                        "name": "restart_service",
                        "args": {
                            "service": "checkout-api",
                            "reason": "Mitigate checkout-db connection pool exhaustion (14.2% 5xx).",
                        },
                    }
                ],
                usage_metadata={"input_tokens": 230, "output_tokens": 34, "total_tokens": 264},
            ),
            AIMessage(
                content=(
                    "Incident remediated: checkout-api showed 14.2% 5xx errors caused by "
                    "checkout-db connection pool exhaustion; service restart was approved and completed."
                ),
                usage_metadata={"input_tokens": 290, "output_tokens": 38, "total_tokens": 328},
            ),
        ]
    )

    analyst_model = FakeModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_logs_1",
                        "name": "fetch_service_logs",
                        "args": {"service": "checkout-api"},
                    }
                ],
                usage_metadata={"input_tokens": 80, "output_tokens": 18, "total_tokens": 98},
            ),
            AIMessage(
                content=(
                    "Root cause: checkout-api exhausted its checkout-db connection pool "
                    "(42 PoolExhaustedError timeouts at max_connections=100)."
                ),
                usage_metadata={"input_tokens": 140, "output_tokens": 30, "total_tokens": 170},
            ),
        ]
    )
    return triage_model, analyst_model


def build_triage_copilot(
    *,
    triage_model: Any,
    analyst_model: Any,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    audit_sink: Callable[[dict[str, Any]], Any] | None = None,
) -> Agent:
    """Assemble the hybrid IncidentTriageCopilot Agent with native Team subagent and HITL."""
    log_analyst_team = Team(
        name="log_analyst",
        description="Inspects service error logs and identifies root causes.",
        system_prompt=(
            "You inspect service error logs using fetch_service_logs and return a concise "
            "root-cause summary."
        ),
        tools=[fetch_service_logs],
        model=analyst_model,
    )
    log_analyst_agent = log_analyst_team.compile()
    log_analyst_tool = SubAgent(
        name="log_analyst",
        description="Inspects service error logs and identifies root causes.",
        agent_instance=log_analyst_agent,
    ).as_tool()

    @node(idempotent=True)
    def record_audit_log(state: dict[str, Any]) -> dict[str, Any]:
        if audit_sink is not None:
            audit_sink(state)
        return {
            "audit_logged": True,
            "metrics": {"audit": "recorded"},
        }

    builder = (
        AgentBuilder("IncidentTriageCopilot")
        .with_state_schema(IncidentState)
        .add_node(ingest_alert)
        .add_node(auto_close)
        .add_agent_node(
            "triage_agent",
            model=triage_model,
            tools=[check_metrics, log_analyst_tool, restart_service],
            system_prompt=(
                "You are an SRE incident triage copilot. Check metrics, consult log_analyst, "
                "and call restart_service for approval when remediation is needed."
            ),
            middleware=[
                ContextBufferMiddleware(max_messages=12),
                ToolGuardMiddleware(max_retries=2, retry_delay_seconds=0.0),
            ],
        )
        .add_node(record_audit_log)
        .add_edge(START, "ingest_alert")
        .add_conditional_edges(
            "ingest_alert",
            route_by_severity,
            {"low": "auto_close", "high": "triage_agent"},
        )
        .add_edge("auto_close", "record_audit_log")
        .add_edge("triage_agent", "record_audit_log")
        .add_edge("record_audit_log", END)
    )
    if checkpointer is not None:
        builder.with_checkpointer(checkpointer)
    return builder.compile()


def _execute_demo(
    saver: BaseCheckpointSaver[Any],
    *,
    model_spec: str | None = None,
) -> dict[str, Any]:
    if model_spec is not None:
        triage_model: Any = resolve_model(model_spec)
        analyst_model: Any = resolve_model(model_spec)
    else:
        triage_model, analyst_model = build_offline_models()

    audit_events: list[str] = []
    collector = TraceCollector(out_dir=None)
    copilot = build_triage_copilot(
        triage_model=triage_model,
        analyst_model=analyst_model,
        checkpointer=saver,
        audit_sink=lambda state: audit_events.append(str(state.get("incident_id", ""))),
    )

    low_result = copilot.invoke(
        {
            "messages": ["Disk usage warning at 72% on worker-3"],
            "incident_id": "INC-101",
            "severity": "low",
        },
        config={"configurable": {"thread_id": "incident-low-1"}, "callbacks": [collector]},
    )

    high_cfg = {"configurable": {"thread_id": "incident-high-1"}, "callbacks": [collector]}
    high_paused = copilot.invoke(
        {
            "messages": ["High 5xx spike on checkout-api"],
            "incident_id": "INC-202",
            "severity": "high",
        },
        config=high_cfg,
    )
    high_result = copilot.invoke(Command(resume="approved"), config=high_cfg)

    return {
        "low_result": low_result,
        "high_paused": high_paused,
        "high_result": high_result,
        "audit_events": audit_events,
        "trace_summary": summarize(collector),
        "mermaid": GraphVisualizer.to_mermaid(copilot, xray=True),
    }


def run_demo(*, db_path: Path | None = None, model_spec: str | None = None) -> dict[str, Any]:
    """Run low-severity and high-severity HITL incident workflows end-to-end."""
    if db_path is None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            sqlite_path = Path(tmp_dir) / "incident_triage.sqlite"
            with managed_checkpointer("sqlite", path=sqlite_path) as saver:
                return _execute_demo(saver, model_spec=model_spec)

    with managed_checkpointer("sqlite", path=db_path) as saver:
        return _execute_demo(saver, model_spec=model_spec)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="langcomp v0.3.0 Incident Triage Copilot demo")
    parser.add_argument(
        "--model",
        dest="model_spec",
        default=None,
        help="Optional provider:model spec (defaults to offline FakeModel when omitted).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    outcome = run_demo(model_spec=args.model_spec)
    low_msg = outcome["low_result"]["messages"][-1].content
    high_msg = outcome["high_result"]["messages"][-1].content
    print(f"Low-severity outcome : {low_msg}")
    print(f"High-severity paused : {'__interrupt__' in outcome['high_paused']}")
    print(f"High-severity outcome: {high_msg}")
    print(f"Audit events         : {outcome['audit_events']}")
    print(f"Trace summary        : {outcome['trace_summary']}")
    print(f"Mermaid preview lines: {len(outcome['mermaid'].splitlines())}")


if __name__ == "__main__":
    main()

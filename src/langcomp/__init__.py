"""
langcomp: LangChain-Complementary Framework
High-level, developer-friendly abstractions on top of LangChain, LangGraph, and DeepAgents.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("langcomp")
except PackageNotFoundError:  # pragma: no cover - source checkout without metadata
    __version__ = "0.3.0"

from langcomp.core.agent import Agent, AgentBuilder, Node, agent, create_agent, node
from langcomp.core.state import Reduce, SmartState, State
from langcomp.devtools.trace import TraceCollector, summarize
from langcomp.errors import LangcompError
from langcomp.middleware import AgentMiddleware, JumpTo
from langcomp.models import resolve_model
from langcomp.persistence import async_checkpointer, checkpointer, managed_checkpointer
from langcomp.swarm.pool import SubAgent, SwarmPool
from langcomp.swarm.team import Team
from langcomp.testing import FakeModel

__all__ = [
    "Agent",
    "AgentBuilder",
    "AgentMiddleware",
    "FakeModel",
    "JumpTo",
    "LangcompError",
    "Node",
    "Reduce",
    "SmartState",
    "State",
    "SubAgent",
    "SwarmPool",
    "Team",
    "TraceCollector",
    "__version__",
    "agent",
    "async_checkpointer",
    "checkpointer",
    "create_agent",
    "managed_checkpointer",
    "node",
    "resolve_model",
    "summarize",
]

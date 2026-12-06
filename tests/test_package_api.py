"""Tests for package root exports, exception hierarchy, and deprecation shims."""

from __future__ import annotations

import importlib
import sys

import pytest

import langcomp
from langcomp.errors import (
    ApprovalRejectedError,
    ConfigurationError,
    InvalidModelSpecError,
    LangcompError,
    MissingApiKeyError,
    ProviderNotInstalledError,
    ReducerConflictError,
    ScriptExhaustedError,
    SnapshotMismatchError,
    ToolExecutionError,
    UnknownProviderError,
    UnknownToolError,
)
from langcomp.testing import arun_and_snapshot, run_and_snapshot

EXPECTED_ROOT_ALL = [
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


def test_root_exports_match_dunder_all() -> None:
    assert langcomp.__version__ == "0.3.0"
    assert len(langcomp.__all__) == 23
    assert len(langcomp.__all__) <= 25
    assert sorted(langcomp.__all__) == sorted(EXPECTED_ROOT_ALL)
    assert langcomp.__all__ == EXPECTED_ROOT_ALL
    for symbol in langcomp.__all__:
        assert hasattr(langcomp, symbol), f"Missing exported symbol: {symbol}"

    removed_specialized_symbols = (
        ("ConfigurationError", "langcomp.errors"),
        ("ToolExecutionError", "langcomp.errors"),
        ("ContextBufferMiddleware", "langcomp.middleware"),
        ("ApprovalGateMiddleware", "langcomp.middleware"),
        ("before_model", "langcomp.middleware"),
        ("ToolGuard", "langcomp.tools"),
        ("ApprovalGate", "langcomp.tools"),
        ("GraphVisualizer", "langcomp.devtools"),
        ("DryRunner", "langcomp.devtools"),
        ("run_and_snapshot", "langcomp.testing"),
        ("arun_and_snapshot", "langcomp.testing"),
        ("ScriptTurn", "langcomp.testing"),
        ("DEFAULT_MODEL", "langcomp.models"),
        ("register_provider", "langcomp.models"),
        ("ContextBuffer", "langcomp.memory"),
        ("AutoSummarizer", "langcomp.memory"),
        ("merge_dicts", "langcomp.core"),
    )
    root_dir = set(dir(langcomp))
    for symbol, submodule_name in removed_specialized_symbols:
        assert symbol not in langcomp.__all__
        assert symbol not in root_dir
        assert not hasattr(langcomp, symbol)
        submodule = importlib.import_module(submodule_name)
        assert hasattr(submodule, symbol), f"Expected {symbol} on {submodule_name}"


def test_error_hierarchy_inherits_from_langcomp_error() -> None:
    for err_cls in (
        ConfigurationError,
        InvalidModelSpecError,
        UnknownProviderError,
        ProviderNotInstalledError,
        MissingApiKeyError,
        ReducerConflictError,
        SnapshotMismatchError,
        ScriptExhaustedError,
        ApprovalRejectedError,
        UnknownToolError,
        ToolExecutionError,
    ):
        assert issubclass(err_cls, LangcompError)

    assert issubclass(ToolExecutionError, RuntimeError)


def test_devtools_testing_deprecation_shim() -> None:
    sys.modules.pop("langcomp.devtools.testing", None)
    with pytest.warns(DeprecationWarning, match="langcomp.devtools.testing is deprecated"):
        mod = importlib.import_module("langcomp.devtools.testing")
    assert mod.FakeModel is langcomp.FakeModel
    assert mod.run_and_snapshot is run_and_snapshot
    assert mod.arun_and_snapshot is arun_and_snapshot


def test_python_314_baseline_and_version_metadata() -> None:
    from importlib.metadata import metadata

    assert sys.version_info >= (3, 14)
    assert langcomp.__version__ == "0.3.0"
    pkg_meta = metadata("langcomp")
    assert pkg_meta["Version"] == "0.3.0"
    assert pkg_meta["Requires-Python"] == ">=3.14"

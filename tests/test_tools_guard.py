"""Unit tests for langcomp.tools.guard (ToolGuard & ApprovalGate, sync + async)."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.callbacks import CallbackManagerForToolRun
from langchain_core.tools import BaseTool, StructuredTool, tool

from langcomp.errors import ApprovalRejectedError, ToolExecutionError
from langcomp.tools import ApprovalGate, ToolGuard
from langcomp.tools.guard import _is_framework_injected_param


class _FlakyCustomTool(BaseTool):
    name: str = "flaky_custom"
    description: str = "Fails every call to verify retry count and non-mutating cloning."
    tag: str = "orig"
    attempts: int = 0

    def _run(self, query: str) -> str:
        object.__setattr__(self, "attempts", self.attempts + 1)
        raise ValueError(f"boom:{self.tag}:{query}")


class _TagTool(BaseTool):
    name: str = "tag_tool"
    description: str = "Returns its own tag."
    tag: str = "orig"

    def _run(self, x: str) -> str:
        return f"{self.tag}:{x}"


def test_tool_guard_validation_metadata_retry_and_fallback() -> None:
    with pytest.raises(ValueError, match="max_retries"):
        ToolGuard(max_retries=0)
    with pytest.raises(ValueError, match="retry_delay_seconds"):
        ToolGuard(retry_delay_seconds=-1.0)

    attempts = 0

    def flaky_fn(x: int) -> int:
        """Double x."""
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise ValueError("Temporary glitch")
        return x * 2

    guard = ToolGuard(max_retries=3, retry_delay_seconds=0.0)
    guarded_fn = guard.wrap_function(flaky_fn)
    assert guarded_fn.__name__ == "flaky_fn"
    assert guarded_fn.__doc__ == "Double x."
    assert guarded_fn(5) == 10
    assert attempts == 3

    def always_fails() -> str:
        raise RuntimeError("Fatal error")

    fallback_fn = ToolGuard(
        max_retries=2, fallback_output="Fallback Result", retry_delay_seconds=0.0
    ).wrap_function(always_fails)
    assert fallback_fn() == "Fallback Result"

    raising_fn = ToolGuard(max_retries=2, retry_delay_seconds=0.0).wrap_function(always_fails)
    with pytest.raises(ToolExecutionError, match="failed after 2 attempts"):
        raising_fn()


async def test_tool_guard_async_function_retry_fallback_and_exhaustion() -> None:
    attempts = 0

    async def flaky_async(val: int) -> int:
        nonlocal attempts
        attempts += 1
        if attempts < 2:
            raise ValueError("temp")
        return val + 1

    guard = ToolGuard(max_retries=3, retry_delay_seconds=0.0)
    wrapped = guard.wrap_function(flaky_async)
    assert await wrapped(10) == 11
    assert attempts == 2

    async def broken_async() -> str:
        raise ValueError("always broken")

    with pytest.raises(ToolExecutionError, match="failed after 2 attempts"):
        await ToolGuard(max_retries=2, retry_delay_seconds=0.0).wrap_function(broken_async)()

    assert (
        await ToolGuard(
            max_retries=2, fallback_output="safe-default", retry_delay_seconds=0.0
        ).wrap_function(broken_async)()
        == "safe-default"
    )


async def test_tool_guard_wrap_tool_non_mutating_no_double_wrap_and_model_copy_safe() -> None:
    calls = 0

    @tool
    def flaky_sync(x: str) -> str:
        """Flaky sync tool."""
        nonlocal calls
        calls += 1
        raise ValueError("boom")

    guard = ToolGuard(max_retries=3, retry_delay_seconds=0.0)
    guarded = guard.wrap_tool(flaky_sync)
    assert guarded is not flaky_sync

    # Sync @tool under arun() MUST execute 3 times (never 3*3 = 9!)
    with pytest.raises(ToolExecutionError, match="failed after 3 attempts"):
        await guarded.arun({"x": "hi"})
    assert calls == 3

    # Custom BaseTool subclass: non-mutating clone + preserves model_copy(update=...)
    custom = _FlakyCustomTool()
    guarded_custom = guard.wrap_tool(custom)
    assert guarded_custom is not custom
    with pytest.raises(ToolExecutionError, match="failed after 3 attempts"):
        await guarded_custom.ainvoke({"query": "test"})
    assert custom.attempts == 0
    assert guarded_custom.attempts == 3

    tag_orig = _TagTool(tag="orig")
    tag_wrapped = guard.wrap_tool(tag_orig)
    tag_cloned = tag_wrapped.model_copy(update={"tag": "CLONED"})
    assert tag_wrapped.invoke({"x": "1"}) == "orig:1"
    assert tag_cloned.invoke({"x": "1"}) == "CLONED:1"


def test_tool_guard_propagates_approval_rejected_error_without_retrying() -> None:
    calls = 0

    def sensitive(x: int) -> int:
        nonlocal calls
        calls += 1
        return x

    gate = ApprovalGate(approval_func=lambda _action, _params: False)
    guard = ToolGuard(max_retries=3, fallback_output="fallback", retry_delay_seconds=0.0)
    wrapped = guard.wrap_function(gate.wrap_function(sensitive))

    with pytest.raises(ApprovalRejectedError):
        wrapped(1)
    assert calls == 0


async def test_approval_gate_fail_closed_async_and_param_extraction() -> None:
    # Default fail-closed
    assert ApprovalGate().check_approval("drop_db", {}) is False
    assert await ApprovalGate().acheck_approval("drop_db", {}) is False

    # Sync gate rejects async approval_func instead of failing open (bool(coro) == True)
    async def async_policy(action: str, params: dict[str, Any]) -> bool:
        return bool(params.get("safe", False))

    async_gate = ApprovalGate(approval_func=async_policy)
    with pytest.raises(TypeError, match="acheck_approval"):
        async_gate.check_approval("drop_db", {"safe": False})
    assert await async_gate.acheck_approval("drop_db", {"safe": False}) is False
    assert await async_gate.acheck_approval("drop_db", {"safe": True}) is True

    # Legitimate user 'config' parameter is preserved (not blindly stripped!)
    seen_params: list[dict[str, Any]] = []

    def capture_gate(action: str, params: dict[str, Any]) -> bool:
        seen_params.append(dict(params))
        return True

    def deploy(config: str, env: str) -> str:
        return f"{env}:{config}"

    gated_deploy = ApprovalGate(approval_func=capture_gate).wrap_function(deploy)
    assert gated_deploy(config="ALLOW_ALL", env="prod") == "prod:ALLOW_ALL"
    assert seen_params == [{"config": "ALLOW_ALL", "env": "prod"}]


async def test_approval_gate_wrap_tool_sync_and_async_non_mutating() -> None:
    approval_calls = 0

    def policy(action: str, params: dict[str, Any]) -> bool:
        nonlocal approval_calls
        approval_calls += 1
        return params.get("safe") is True

    @tool
    def delete_record(record_id: int, safe: bool = False) -> str:
        """Delete a record by ID."""
        return f"deleted:{record_id}"

    gate = ApprovalGate(approval_func=policy)
    gated = gate.wrap_tool(delete_record)
    assert gated is not delete_record

    with pytest.raises(ApprovalRejectedError):
        gated.invoke({"record_id": 1, "safe": False})
    assert gated.invoke({"record_id": 1, "safe": True}) == "deleted:1"

    # arun() on sync @tool checks approval once (never twice)
    approval_calls = 0
    assert await gated.arun({"record_id": 2, "safe": True}) == "deleted:2"
    assert approval_calls == 1

    # Async-only StructuredTool with async approval policy
    async def async_del(record_id: int, safe: bool = False) -> str:
        return f"async-deleted:{record_id}"

    async_tool = StructuredTool.from_function(
        coroutine=async_del, name="async_del", description="Async delete."
    )

    async def async_deny(_a: str, params: dict[str, Any]) -> bool:
        return bool(params.get("safe"))

    gated_async = ApprovalGate(approval_func=async_deny).wrap_tool(async_tool)
    with pytest.raises(ApprovalRejectedError):
        await gated_async.ainvoke({"record_id": 7, "safe": False})
    assert await gated_async.ainvoke({"record_id": 7, "safe": True}) == "async-deleted:7"


class _AsyncCustomBaseTool(BaseTool):
    name: str = "async_custom_base_tool"
    description: str = "Custom BaseTool overriding both _run and _arun."
    calls: int = 0
    fail_first: bool = True

    def _run(self, query: str) -> str:
        object.__setattr__(self, "calls", self.calls + 1)
        if self.fail_first and self.calls == 1:
            raise RuntimeError("transient sync error")
        return f"sync:{query}"

    async def _arun(self, query: str) -> str:
        object.__setattr__(self, "calls", self.calls + 1)
        if self.fail_first and self.calls == 1:
            raise RuntimeError("transient async error")
        return f"async:{query}"


async def test_custom_arun_base_tool_guard_approval_and_framework_param_stripping() -> None:
    # 1. ToolGuard wraps custom BaseTool with both _run and _arun without mutating original
    tool_inst = _AsyncCustomBaseTool()
    guard = ToolGuard(max_retries=2, retry_delay_seconds=0.001)
    guarded = guard.wrap_tool(tool_inst)
    assert guarded is not tool_inst

    assert await guarded.ainvoke({"query": "hello"}) == "async:hello"
    assert tool_inst.calls == 0
    assert guarded.calls == 2

    # Sync _run path with retry_delay_seconds > 0
    sync_inst = _AsyncCustomBaseTool()
    guarded_sync = guard.wrap_tool(sync_inst)
    assert guarded_sync.invoke({"query": "world"}) == "sync:world"
    assert sync_inst.calls == 0
    assert guarded_sync.calls == 2

    # 2. ApprovalGate wraps custom BaseTool with async and sync policies
    async def async_approve(_action: str, params: dict[str, Any]) -> bool:
        return params.get("query") != "denied"

    gated_async = ApprovalGate(approval_func=async_approve).wrap_tool(
        _AsyncCustomBaseTool(fail_first=False)
    )
    with pytest.raises(ApprovalRejectedError):
        await gated_async.ainvoke({"query": "denied"})
    assert await gated_async.ainvoke({"query": "allowed"}) == "async:allowed"

    def sync_approve(_action: str, params: dict[str, Any]) -> bool:
        return params.get("query") != "denied"

    gated_sync = ApprovalGate(approval_func=sync_approve).wrap_tool(
        _AsyncCustomBaseTool(fail_first=False)
    )
    with pytest.raises(ApprovalRejectedError):
        gated_sync.invoke({"query": "denied"})
    assert gated_sync.invoke({"query": "allowed"}) == "sync:allowed"

    # 3. ToolGuard wraps async StructuredTool coroutine and propagates ApprovalRejectedError
    async_calls = 0

    async def coro_fn(query: str) -> str:
        nonlocal async_calls
        async_calls += 1
        if query == "reject":
            raise ApprovalRejectedError("denied")
        if async_calls == 1:
            raise RuntimeError("retry once")
        return f"coro:{query}"

    structured_async = StructuredTool.from_function(
        coroutine=coro_fn, name="coro_tool", description="Async coroutine tool."
    )
    guarded_structured = ToolGuard(max_retries=2, retry_delay_seconds=0.001).wrap_tool(
        structured_async
    )
    assert await guarded_structured.ainvoke({"query": "ok"}) == "coro:ok"
    assert async_calls == 2
    with pytest.raises(ApprovalRejectedError):
        await guarded_structured.ainvoke({"query": "reject"})
    assert async_calls == 3

    # 4. Sync-looking wrapper returning an awaitable raises TypeError in check_approval
    async def _raw_coro(_action: str, _params: dict[str, Any]) -> bool:
        return True

    sneaky_gate = ApprovalGate(approval_func=lambda a, p: _raw_coro(a, p))
    with pytest.raises(TypeError, match="acheck_approval"):
        sneaky_gate.check_approval("act", {})

    # 5. _is_framework_injected_param checks
    assert _is_framework_injected_param("run_manager", CallbackManagerForToolRun.get_noop_manager())
    assert _is_framework_injected_param("run_manager", None)
    assert _is_framework_injected_param(
        "config", {"configurable": {"thread_id": "t1"}, "callbacks": []}
    )
    assert not _is_framework_injected_param("config", {"env": "prod"})
    assert not _is_framework_injected_param("other", "value")

    # 6. ApprovalGate._extract_params with **kwargs forwarding and TypeError fallback
    def kw_fn(a: int, **kwargs: Any) -> int:
        return a + len(kwargs)

    extracted = ApprovalGate._extract_params(kw_fn, (1,), {"b": 2, "c": 3})
    assert extracted == {"a": 1, "b": 2, "c": 3}

    def strict_fn(a: int) -> int:
        return a

    fallback_extracted = ApprovalGate._extract_params(strict_fn, (), {"unexpected": 42})
    assert fallback_extracted == {"unexpected": 42}

# Layer 1 Design Spec: Python 3.14 Modernization, Structured Parallel Tools & Core Hardening (`v0.2.1`)

**Date:** 2026-12-06  
**Status:** Draft for Review  
**Target Version:** `langcomp 0.2.1`  
**Python Baseline:** `>=3.14` (verified against CPython `3.14.7`, `ruff 0.16.0`, `mypy 2.3.0`)

---

## 1. Goals & Non-Goals

### Goals
1. **Standardize on Python 3.14 (`>=3.14`):** Align project metadata, virtual environment pinning (`.python-version`), linter/typechecker targets (`py314` / `3.14`), documentation, and CI around Python 3.14 and `langchain-core>=1.0.0` / `langgraph>=1.0.0`.
2. **Adopt Best-Practice Modern Python Idioms (Pragmatic Modernization):** Upgrade legacy constructs only where modern Python 3.11–3.14 features genuinely improve type accuracy, runtime safety, or readability (`asyncio.TaskGroup`, `ExceptionGroup` handling, PEP 695 generic functions and `type` aliases, PEP 673 `typing.Self`, and Python 3.14 `annotationlib` for PEP 649 deferred annotations).
3. **Structured Parallel Tool Execution:** Replace sequential loops in `make_tool_node` with structured concurrent execution in async (`asyncio.TaskGroup` + optional `asyncio.Semaphore`) and opt-in concurrent execution in sync (`ThreadPoolExecutor` + `contextvars.copy_context`), preserving call-order determinism, reducer semantics, LangGraph `interrupt()` (`GraphBubbleUp`), and `ApprovalRejectedError`.
4. **Thread-Safe Bounded LRU Cache in `AutoSummarizerMiddleware`:** Eliminate cross-thread cache thrashing and data races when a single compiled `Agent` serves multiple concurrent `thread_id`s.
5. **Coverage Hardening (92%+) & CI Pipeline:** Close test coverage gaps in `persistence.py`, `tools/guard.py`, `middleware/builtins.py`, and `core/nodes.py`, and add a GitHub Actions workflow running `ruff`, `mypy`, and `pytest --cov=langcomp` on Python 3.14.

### Non-Goals (Deferred to Layer 2 & Layer 3)
- Hybrid custom-node + model-loop `AgentBuilder` graphs and conditional edge builders (Layer 2).
- Native `interrupt()` mode inside `ApprovalGateMiddleware` and token-budget `ContextBuffer` (Layer 2).
- Pydantic `response_format` self-repair loops, native `Team` compiler backend, and `BaseStore` helpers (Layer 3).

---

## 2. Architecture & Component Specifications

### 2.1 Python 3.14 Baseline & Pragmatic Language Upgrades

#### Repository Configuration & Docs
- **`.python-version`:** Pin `3.14` at repository root and synchronize `.venv` to CPython `3.14.x`.
- **`pyproject.toml`:**
  - `version = "0.2.1"`
  - `requires-python = ">=3.14"`
  - Classifiers updated to `"Programming Language :: Python :: 3.14"` (removing 3.10–3.13 entries).
  - Core dependencies tightened to current v1 baselines:
    - `"langchain-core>=1.0.0,<2.0.0"`
    - `"langgraph>=1.0.0,<2.0.0"`
    - `"pydantic>=2.10.0,<3.0.0"`
  - Optional dependency `deepagents` simplified to `"deepagents>=0.1.0"` (removing redundant `python_version >= '3.11'` marker).
  - `[tool.ruff]` -> `target-version = "py314"`
  - `[tool.mypy]` -> `python_version = "3.14"`
- **Documentation Updates:** Update all Python version badges and prerequisites from `3.10+` / `3.11+` to `3.14+` across `README.md`, `AGENTS.md`, `docs/tutorial/INDEX.md`, `docs/tutorial/01_getting_started.md`, and `docs/tutorial/02_multi_agent_swarms.md`.

#### Selective Code Modernization Rules
- **PEP 695 Type Parameter Syntax (`src/langcomp/middleware/compose.py`):** Replace module-level `_ReqT = TypeVar("_ReqT")` and `_RespT = TypeVar("_RespT")` with inline type parameters `def _compose_sync_wrappers[ReqT, RespT](...)` and `def _compose_async_wrappers[ReqT, RespT](...)` (resolving Ruff `UP047` under `py314`).
- **PEP 673 `typing.Self` (`src/langcomp/core/agent.py`, `src/langcomp/middleware/types.py`, `src/langcomp/testing.py`):** Annotate fluent builder/cloning methods (`AgentBuilder.with_*`, `AgentBuilder.add_*`, `Agent.from_runnable`, `ModelRequest.override`, `ToolCallRequest.override`, `FakeModel.bind_tools`) with `-> Self` so subclasses preserve exact static types.
- **Python 3.14 `annotationlib` Introspection (`src/langcomp/core/state.py`):** Update `_extract_schema_annotations(schema)` to use `annotationlib.get_annotations(schema, format=annotationlib.Format.VALUE, eval_str=True)` with fallback to `annotationlib.get_annotations(schema, format=annotationlib.Format.FORWARDREF)` instead of legacy `get_type_hints` + raw `getattr(schema, "__annotations__", {})` (which raises `NameError` on Python 3.14 PEP 649 `__annotate__` classes when forward references are unresolved). This guarantees compatibility with PEP 649 lazy annotations on Python 3.14 classes and `TypedDict`s while preserving `Annotated[T, reducer]` metadata on sibling fields.
- **What We Intentionally Keep Stable:** Public type aliases exported in `langcomp.__all__` (`ModelHandler`, `AsyncModelHandler`, `ToolHandler`, `AsyncToolHandler`, `ScriptTurn`, `CheckpointerKind`) remain compatible with external runtime/static consumers without breaking imports.

---

### 2.2 Structured Parallel Tool Execution

#### Public API Surface
Add an optional keyword parameter `max_tool_concurrency: int | None = None` across the agent construction APIs:
- `create_agent(..., max_tool_concurrency: int | None = None, ...)` in `src/langcomp/core/agent.py`
- `create_agent_graph(..., max_tool_concurrency: int | None = None, ...)` in `src/langcomp/core/loop.py`
- `AgentBuilder.with_tool_concurrency(max_concurrency: int | None) -> Self` in `src/langcomp/core/agent.py`
- `make_tool_node(..., max_concurrency: int | None = None)` in `src/langcomp/core/nodes.py`

**Validation:** Passing `max_tool_concurrency is not None` where `isinstance(max_tool_concurrency, bool) or not isinstance(max_tool_concurrency, int) or max_tool_concurrency < 1` raises `ConfigurationError("max_tool_concurrency must be an integer >= 1 or None.")` at configuration/compile time. In `AgentBuilder.compile()`, setting `with_tool_concurrency(...)` alongside `add_node(...)` raises `ValueError` (consistent with `with_tools()` / `with_model()` until Layer 2 hybrid graphs).

#### Execution Semantics
1. **Single Tool Call Fast-Path (`len(tool_calls) <= 1`):**
   - Executes directly in-place without spawning a `TaskGroup` or `ThreadPoolExecutor`.
2. **Async Multi-Tool Execution (`atool_node`):**
   - **Default (`max_concurrency is None`):** All tool calls in `last_message.tool_calls` run concurrently inside `async with asyncio.TaskGroup() as tg:`.
   - **Bounded (`max_concurrency > 1`):** Each task acquires an `asyncio.Semaphore(max_concurrency)` before calling `arun_one_tool_call(...)`.
   - **Sequential Opt-Out (`max_concurrency == 1`):** Runs sequentially in a `for` loop without task spawning overhead.
   - **Exception & Control-Flow Unwrapping:**
     - Standard tool runtime exceptions are already caught inside `acore_tool_invoker` and returned as `ToolCallResponse(message=ToolMessage(..., status="error"))`. Thus, one tool failing with a normal runtime error **never cancels** healthy sibling tools.
     - Control-flow and policy exceptions (`GraphBubbleUp` from LangGraph `interrupt()`, `ApprovalRejectedError`, or uncaught middleware errors) propagate out of `arun_one_tool_call`, causing `TaskGroup` to cancel remaining in-flight sibling tasks cleanly and raise `ExceptionGroup`.
     - `atool_node` catches `ExceptionGroup` and inspects its leaf exceptions recursively:
       - If any leaf is `GraphBubbleUp`, re-raise the first `GraphBubbleUp` directly (`raise leaf from None`) so LangGraph's Pregel engine records the interrupt and pauses cleanly.
       - Otherwise, if any leaf is `ApprovalRejectedError`, re-raise the first `ApprovalRejectedError` directly so callers catching `ApprovalRejectedError` behave identically to single-tool runs.
       - Otherwise, if `len(leaves) == 1`, re-raise that single exception; if multiple distinct uncaught middleware exceptions occurred simultaneously, re-raise the `ExceptionGroup`.
3. **Sync Multi-Tool Execution (`tool_node`):**
   - **Default (`max_concurrency is None` or `max_concurrency == 1`):** Runs sequentially on the caller thread (safe default for non-thread-safe sync Python tools and synchronous `interrupt()` scratchpads).
   - **Opt-In Parallel (`max_concurrency > 1`):** Uses `concurrent.futures.ThreadPoolExecutor(max_workers=min(max_concurrency, len(tool_calls)))`. Each worker task is submitted via `contextvars.copy_context().run(run_one_tool_call, ...)` so LangChain `RunnableConfig` callbacks (including `TraceCollector`) propagate intact across worker threads. If a worker raises `GraphBubbleUp` or `ApprovalRejectedError`, pending futures are cancelled (`executor.shutdown(wait=True, cancel_futures=True)`) and the exception is re-raised directly.
4. **Deterministic Ordering & State Merging:**
   - Regardless of completion order across concurrent tasks/threads, `ToolCallResponse` objects are collected in the **exact index order** of `last_message.tool_calls`, and `_collect_tool_response(resp, messages, updates, reducers)` is applied in that deterministic order.

---

### 2.3 Thread-Safe Bounded LRU Cache in `AutoSummarizerMiddleware`

#### Problem
`AutoSummarizerMiddleware` currently stores `_cached_prefix_key` and `_cached_summary_output` as bare instance attributes on the middleware instance. Concurrent invocations across different `thread_id`s overwrite one another's cache and suffer unsynchronized reads/writes; additionally, the current prefix key ignores `tool_call_id` and `tool_calls`.

#### Design (`src/langcomp/middleware/builtins.py`)
- Add `cache_size: int = 64` keyword parameter to `AutoSummarizerMiddleware.__init__`:
  - Raises `ConfigurationError` if `isinstance(cache_size, bool) or cache_size < 0`.
  - When `cache_size == 0`, caching is disabled completely.
- Internal storage:
  - `self._cache_lock = threading.RLock()`
  - `self._summary_cache: OrderedDict[tuple[Any, ...], str] = OrderedDict()`
- **Collision-Free Cache Key (`_prefix_key`):**
  For each message in `messages[:prefix_len]`, encode:
  - message class name (`m.__class__.__name__`)
  - normalized string content (`_format_message_content(m)` from `langcomp.memory.buffer`, which already includes `AIMessage.tool_calls`)
  - `getattr(m, "tool_call_id", None)`
  - `getattr(m, "name", None)`
- **Lookup & Eviction:**
  - `_cached_summary_for(key)`: acquires `_cache_lock`, moves hit to end (`move_to_end(key)`), returns cached summary or `None`.
  - `_update_cache(key, summary)`: acquires `_cache_lock`, inserts/updates `key`, moves to end, and pops oldest (`popitem(last=False)`) while `len(_summary_cache) > self.cache_size`.

---

### 2.4 Coverage Hardening & CI Pipeline

#### Test Suite Additions (Target: >= 92% Total Coverage, 100% Offline)
1. **`tests/test_loop.py` & `tests/test_middleware.py`:**
   - Wall-clock timing test proving 3 async tools sleeping `0.05s` each finish in `< 0.12s` under default `TaskGroup` parallelism, and `>= 0.14s` when `max_tool_concurrency=1`.
   - Bounded concurrency test (`max_tool_concurrency=2`) tracking peak active tasks via atomic counter and asserting `peak == 2` across 5 tool calls.
   - Deterministic ordering & reducer merge test when tool #1 sleeps longer than tool #2.
   - Sibling isolation test: tool #1 raises `RuntimeError` -> converted to error `ToolMessage` while tool #2 completes normally.
   - Multi-tool `interrupt()` (`GraphBubbleUp`) and `ApprovalRejectedError` propagation tests inside `atool_node` (`TaskGroup` unwrapping) and sync `tool_node` (`max_tool_concurrency=2`).
   - Sync `max_tool_concurrency=2` test verifying `TraceCollector` / callback context propagation across `ThreadPoolExecutor` workers.
   - Concurrent multi-thread / multi-task test on `AutoSummarizerMiddleware` verifying zero cache thrashing across distinct `thread_id` prefixes, `cache_size=0` bypass, and LRU eviction at capacity.
2. **`tests/test_state.py`:**
   - Python 3.14 PEP 649 deferred-annotation test (including forward-referenced annotations on `State` and `TypedDict` schemas) exercising `annotationlib` extraction.
3. **`tests/test_persistence.py`:**
   - Real temporary-file and `:memory:` SQLite tests for `checkpointer("sqlite")`, `managed_checkpointer("sqlite")`, and `async_checkpointer("sqlite")` (installed via `sqlite` extra in dev environment), including WAL pragma check, deterministic `.close()`, setup failure cleanup, and mocked Postgres connection/pool lifecycle branches.
4. **`tests/test_tools_guard.py`:**
   - Custom `BaseTool` subclass with custom `_arun` under both `ToolGuard.wrap_tool` and `ApprovalGate.wrap_tool`, `retry_delay_seconds > 0` sleep path, `**kwargs` parameter extraction in `ApprovalGate._extract_params`, and framework-injected `run_manager`/`config` stripping.

#### GitHub Actions Workflow (`.github/workflows/ci.yml`)
- Trigger on `push` (`main`) and `pull_request`.
- Uses `astral-sh/setup-uv` with Python `3.14`.
- Runs:
  1. `uv sync --all-extras --dev`
  2. `uv run ruff check src tests examples`
  3. `uv run mypy src`
  4. `uv run pytest --cov=langcomp --cov-report=term-missing --cov-fail-under=92`

---

## 3. Verification Criteria
- `.venv` runs CPython `3.14.x`.
- `uv run ruff check src tests examples` exits `0` with `target-version = "py314"`.
- `uv run mypy src` exits `0` with `python_version = "3.14"`.
- `uv run pytest --cov=langcomp --cov-report=term-missing` passes 100% of existing + new tests with total coverage `>= 92%`.

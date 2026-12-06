# Layer 1: Refine, Concurrency & Python 3.14 Modernization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Standardize `langcomp` (`v0.2.1`) on Python `3.14+`, upgrade targeted type, annotation, and concurrency constructs to modern Python 3.14 best practices (`annotationlib`, `asyncio.TaskGroup`, PEP 695 generics/type aliases, `typing.Self`), deliver structured parallel tool execution and a thread-safe bounded LRU cache in `AutoSummarizerMiddleware`, raise test coverage to `>= 92%`, and add GitHub Actions CI.

**Architecture:** All changes preserve 100% compatibility with native LangGraph `CompiledStateGraph`, `Command` / `interrupt()` control flow, and Pydantic v2 non-mutating tool wrappers. Schema introspection in `state.py` adopts Python 3.14 `annotationlib` (`Format.VALUE` with `Format.FORWARDREF` fallback) so PEP 649 deferred annotations never crash on unresolved forward refs; async multi-tool turns run concurrently inside `asyncio.TaskGroup()` (with recursive `ExceptionGroup` unwrapping for `GraphBubbleUp` and `ApprovalRejectedError`); sync multi-tool turns remain sequential by default unless `max_tool_concurrency > 1` opts into `ThreadPoolExecutor` with `contextvars` propagation; and `AutoSummarizerMiddleware` replaces its single-slot cache with an `RLock`-guarded `OrderedDict` keyed on collision-free message/tool-call fingerprints.

**Tech Stack:** Python `3.14` (`cpython-3.14.6` / `3.14.7`), `uv`, `langchain-core>=1.0.0,<2.0.0`, `langgraph>=1.0.0,<2.0.0`, `pydantic>=2.10.0,<3.0.0`, `pytest`, `pytest-asyncio`, `pytest-cov`, `ruff` (`py314`), `mypy` (`3.14`).

## Global Constraints

- Python baseline is strictly `>=3.14` across `.python-version`, `pyproject.toml`, `.venv`, `ruff` (`target-version = "py314"`), `mypy` (`python_version = "3.14"`), documentation, and CI.
- All framework configuration errors MUST raise `langcomp.errors.ConfigurationError` (inheriting from `LangcompError`).
- Never catch and swallow `langgraph.errors.GraphBubbleUp` or `langcomp.errors.ApprovalRejectedError` inside tool wrappers or `TaskGroup` handlers.
- Never mutate caller-owned Pydantic v2 `BaseTool` instances in place.
- Keep all optional provider/checkpointer/visualizer SDK imports lazy inside functions/methods.
- All tests MUST run 100% offline using `FakeModel` and pass `uv run ruff check src tests examples`, `uv run mypy src`, and `uv run pytest --cov=langcomp --cov-report=term-missing` (`>= 92%` total coverage).

---

## File Structure Map

- **Create:** `.python-version` — Pins `3.14` for `uv` virtual environment management.
- **Create:** `.github/workflows/ci.yml` — Automated lint, typecheck, and `92%+` coverage gate on Python `3.14`.
- **Modify:** `pyproject.toml` — Version `0.2.1`, `requires-python = ">=3.14"`, `langchain-core>=1.0.0`, `langgraph>=1.0.0`, `pydantic>=2.10.0`, `ruff` `py314`, `mypy` `3.14`.
- **Modify:** `src/langcomp/__init__.py` — Fallback `__version__ = "0.2.1"`.
- **Modify:** `src/langcomp/core/state.py` — Python 3.14 `annotationlib.get_annotations` (`Format.VALUE, eval_str=True` -> `Format.FORWARDREF` fallback) for PEP 649 deferred annotations.
- **Modify:** `src/langcomp/middleware/compose.py` — PEP 695 generic functions `_compose_sync_wrappers[ReqT, RespT]` and `_compose_async_wrappers[ReqT, RespT]`.
- **Modify:** `src/langcomp/middleware/types.py` — `typing.Self` on `ModelRequest.override()` and `ToolCallRequest.override()`.
- **Modify:** `src/langcomp/testing.py` — `typing.Self` on `FakeModel.bind_tools()`.
- **Modify:** `src/langcomp/core/nodes.py` — `validate_tool_concurrency()`, `make_tool_node(..., max_concurrency: int | None = None)` with `asyncio.TaskGroup` + `Semaphore` + `ExceptionGroup` unwrapping (async) and `ThreadPoolExecutor` + `contextvars` propagation (sync).
- **Modify:** `src/langcomp/core/loop.py` — `max_tool_concurrency: int | None = None` on `create_agent_graph()`.
- **Modify:** `src/langcomp/core/agent.py` — `typing.Self` on `Agent.from_runnable` and all `AgentBuilder` fluent methods, `AgentBuilder.with_tool_concurrency()`, and `max_tool_concurrency` on `create_agent()` and `agent()`.
- **Modify:** `src/langcomp/middleware/builtins.py` — Thread-safe bounded LRU cache (`cache_size: int = 64`, `OrderedDict` + `RLock`) and collision-free `_prefix_key()` in `AutoSummarizerMiddleware`.
- **Modify:** `README.md`, `AGENTS.md`, `docs/tutorial/INDEX.md`, `docs/tutorial/01_getting_started.md`, `docs/tutorial/02_multi_agent_swarms.md` — Update all Python version references to `3.14+` and document `max_tool_concurrency` / `cache_size`.
- **Modify:** `tests/test_package_api.py`, `tests/test_state.py`, `tests/test_loop.py`, `tests/test_middleware.py`, `tests/test_persistence.py`, `tests/test_tools_guard.py` — TDD tests for Python 3.14 baseline, PEP 649 `annotationlib`, `TaskGroup` concurrency, thread-safe summarizer cache, and `92%+` coverage.

---

### Task 1: Python 3.14 Baseline, PEP 649 `annotationlib`, PEP 695 Generics & Documentation Alignment

**Files:**
- Create: `.python-version`
- Modify: `pyproject.toml`
- Modify: `src/langcomp/__init__.py`
- Modify: `src/langcomp/core/state.py`
- Modify: `src/langcomp/middleware/compose.py`
- Modify: `src/langcomp/middleware/types.py`
- Modify: `src/langcomp/testing.py`
- Modify: `README.md`
- Modify: `AGENTS.md`
- Modify: `docs/tutorial/INDEX.md`
- Modify: `docs/tutorial/01_getting_started.md`
- Modify: `docs/tutorial/02_multi_agent_swarms.md`
- Test: `tests/test_package_api.py`, `tests/test_state.py`

**Interfaces:**
- Consumes: Installed `cpython-3.14.x` managed by `uv`, standard library `annotationlib`.
- Produces: Python `3.14` `.venv`, `langcomp.__version__ == "0.2.1"`, PEP 649-safe `_extract_schema_annotations(schema)` in `state.py`, PEP 695 generic helpers in `compose.py`, `Self`-typed `override()` and `bind_tools()`.

- [ ] **Step 1: Write failing Python 3.14 baseline and PEP 649 deferred-annotation tests**

Append to `tests/test_package_api.py`:

```python
def test_python_314_baseline_and_version_metadata() -> None:
    from importlib.metadata import metadata

    assert sys.version_info >= (3, 14)
    assert langcomp.__version__ == "0.2.1"
    pkg_meta = metadata("langcomp")
    assert pkg_meta["Requires-Python"] == ">=3.14"
```

Append to `tests/test_state.py`:

```python
def test_pep649_deferred_annotations_with_unresolved_forward_ref_preserve_reducers() -> None:
    import operator
    from typing import Annotated, TypedDict

    from langcomp.core.state import extract_schema_reducers

    ns: dict[str, object] = {"Annotated": Annotated, "TypedDict": TypedDict, "operator": operator}
    exec(
        "class DeferredSchema(TypedDict):\n"
        "    items: Annotated[list[str], operator.add]\n"
        "    pending: UnresolvedFutureModel\n",
        ns,
    )
    schema = ns["DeferredSchema"]
    assert isinstance(schema, type)
    reducers = extract_schema_reducers(schema)
    assert reducers == {"items": operator.add}
```

- [ ] **Step 2: Run pytest on the current environment to confirm failure**

Run: `uv run pytest tests/test_package_api.py::test_python_314_baseline_and_version_metadata tests/test_state.py::test_pep649_deferred_annotations_with_unresolved_forward_ref_preserve_reducers -v`
Expected: FAIL (`sys.version_info` < `(3, 14)` / `__version__ == "0.2.0"` and `NameError: name 'UnresolvedFutureModel' is not defined` on Python 3.14 without `annotationlib`).

- [ ] **Step 3: Pin `.python-version`, update `pyproject.toml`, `state.py`, `compose.py`, `types.py`, `testing.py`, and docs**

1. Create `.python-version`:
```text
3.14
```

2. Update `pyproject.toml`:
```toml
[project]
name = "langcomp"
version = "0.2.1"
description = "A developer-friendly, high-level complementary framework for LangChain, LangGraph, and DeepAgents."
readme = "README.md"
authors = [
    { name = "AR_S.DADRAS", email = "arsdadras@github.com" }
]
license = { text = "MIT" }
requires-python = ">=3.14"
classifiers = [
    "Development Status :: 4 - Beta",
    "Intended Audience :: Developers",
    "License :: OSI Approved :: MIT License",
    "Programming Language :: Python :: 3",
    "Programming Language :: Python :: 3.14",
    "Typing :: Typed",
]
dependencies = [
    "langchain-core>=1.0.0,<2.0.0",
    "langgraph>=1.0.0,<2.0.0",
    "pydantic>=2.10.0,<3.0.0",
]
```
And in `[project.optional-dependencies]`, `[tool.ruff]`, and `[tool.mypy]`:
```toml
deepagents = [
    "deepagents>=0.1.0",
]
```
```toml
[tool.ruff]
target-version = "py314"
line-length = 100
```
```toml
[tool.mypy]
python_version = "3.14"
warn_unused_ignores = true
warn_redundant_casts = true
ignore_missing_imports = true
```

3. Update `src/langcomp/__init__.py` fallback version to `"0.2.1"`:
```python
try:
    __version__ = version("langcomp")
except PackageNotFoundError:  # pragma: no cover - source checkout without metadata
    __version__ = "0.2.1"
```

4. Update `_extract_schema_annotations` in `src/langcomp/core/state.py` to use Python 3.14 `annotationlib` (replacing `get_type_hints` + raw `__annotations__` fallback):
```python
import annotationlib
```
```python
def _extract_schema_annotations(schema: type[Any]) -> dict[str, Any]:
    """Extract field annotations from a TypedDict, Pydantic State, or PEP 649 annotated class."""
    if isinstance(schema, type) and issubclass(schema, State):
        return dict(schema._annotated_fields())
    try:
        return dict(
            annotationlib.get_annotations(
                schema, format=annotationlib.Format.VALUE, eval_str=True
            )
        )
    except Exception:  # noqa: BLE001 - fall back to FORWARDREF proxies if forward refs are unresolved
        return dict(
            annotationlib.get_annotations(schema, format=annotationlib.Format.FORWARDREF)
        )
```

5. Upgrade `src/langcomp/middleware/compose.py` to PEP 695 generic functions (removing `TypeVar`):
```python
def _compose_sync_wrappers[ReqT, RespT](
    middlewares: Sequence[AgentMiddleware],
    hook_name: str,
    core_handler: Callable[[ReqT], RespT],
) -> Callable[[ReqT], RespT]:
    active = [mw for mw in middlewares if mw.has_hook(hook_name)]

    def _wrap(
        next_handler: Callable[[ReqT], RespT],
        mw: AgentMiddleware,
    ) -> Callable[[ReqT], RespT]:
        hook = getattr(mw, hook_name)

        def _call(request: ReqT) -> RespT:
            return hook(request, next_handler)

        return _call

    return functools.reduce(_wrap, reversed(active), core_handler)


def _compose_async_wrappers[ReqT, RespT](
    middlewares: Sequence[AgentMiddleware],
    sync_hook_name: str,
    async_hook_name: str,
    core_handler: Callable[[ReqT], Awaitable[RespT]],
) -> Callable[[ReqT], Awaitable[RespT]]:
    active = [
        mw
        for mw in middlewares
        if mw.has_hook(async_hook_name) or mw.has_hook(sync_hook_name)
    ]

    def _wrap(
        next_handler: Callable[[ReqT], Awaitable[RespT]],
        mw: AgentMiddleware,
    ) -> Callable[[ReqT], Awaitable[RespT]]:
        if mw.has_hook(async_hook_name):
            async_hook = getattr(mw, async_hook_name)

            async def _acall(request: ReqT) -> RespT:
                return await async_hook(request, next_handler)

            return _acall

        sync_hook = getattr(mw, sync_hook_name)

        async def _bridged_call(request: ReqT) -> RespT:
            loop = asyncio.get_running_loop()

            async def _await_next(modified_request: ReqT) -> RespT:
                return await next_handler(modified_request)

            def _sync_next(modified_request: ReqT) -> RespT:
                future = asyncio.run_coroutine_threadsafe(_await_next(modified_request), loop)
                return future.result()

            return await asyncio.to_thread(sync_hook, request, _sync_next)

        return _bridged_call

    return functools.reduce(_wrap, reversed(active), core_handler)
```

6. Add `Self` from `typing` in `src/langcomp/middleware/types.py` (`def override(self, **changes: Any) -> Self:`) and in `src/langcomp/testing.py` (`def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Self:`).

7. Update Python version mentions from `3.10+` / `3.11+` to `3.14+` in `README.md`, `AGENTS.md`, `docs/tutorial/INDEX.md`, `docs/tutorial/01_getting_started.md`, and `docs/tutorial/02_multi_agent_swarms.md`.

- [ ] **Step 4: Sync `.venv` onto Python 3.14 and run checks**

Run:
```powershell
uv sync --python 3.14 --extra dev --extra sqlite
uv run ruff check src tests examples
uv run mypy src
uv run pytest tests/test_package_api.py tests/test_state.py -v
```
Expected: `.venv` synced to CPython `3.14.x`, `ruff` 0 errors, `mypy` 0 issues, all tests in `test_package_api.py` and `test_state.py` PASS.

- [ ] **Step 5: Commit Task 1**

```powershell
git add .python-version pyproject.toml uv.lock README.md AGENTS.md docs/tutorial/INDEX.md docs/tutorial/01_getting_started.md docs/tutorial/02_multi_agent_swarms.md src/langcomp/__init__.py src/langcomp/core/state.py src/langcomp/middleware/compose.py src/langcomp/middleware/types.py src/langcomp/testing.py tests/test_package_api.py tests/test_state.py
git commit -m "build: standardize project baseline and PEP 649/695 typing on Python 3.14"
```

---

### Task 2: Structured Parallel Tool Execution (`TaskGroup` + Optional Sync Pool)

**Files:**
- Modify: `src/langcomp/core/nodes.py`
- Modify: `src/langcomp/core/loop.py`
- Modify: `src/langcomp/core/agent.py`
- Test: `tests/test_loop.py`, `tests/test_agent.py`

**Interfaces:**
- Consumes: `ConfigurationError`, `ApprovalRejectedError`, `GraphBubbleUp`, `ToolCallRequest`, `ToolCallResponse`.
- Produces:
  - `validate_tool_concurrency(value: int | None) -> int | None` in `src/langcomp/core/nodes.py`
  - `make_tool_node(..., *, reducers: ReducerMap | None = None, max_concurrency: int | None = None) -> Runnable[Any, Any]` in `src/langcomp/core/nodes.py`
  - `create_agent_graph(..., *, max_tool_concurrency: int | None = None, ...)` in `src/langcomp/core/loop.py`
  - `create_agent(..., *, max_tool_concurrency: int | None = None, ...)`, `agent(..., max_tool_concurrency: int | None = None, ...)`, and `AgentBuilder.with_tool_concurrency(self, max_concurrency: int | None) -> Self` in `src/langcomp/core/agent.py`

- [ ] **Step 1: Write failing concurrency, ordering, semaphore, interrupt, and validation tests in `tests/test_loop.py`**

Append to `tests/test_loop.py`:

```python
async def test_async_tool_calls_execute_concurrently_via_taskgroup_and_preserve_order() -> None:
    import asyncio
    import time

    async def delayed_echo(label: str, delay: float) -> str:
        await asyncio.sleep(delay)
        return f"done:{label}"

    slow_tool = StructuredTool.from_function(
        coroutine=delayed_echo,
        name="delayed_echo",
        description="Sleep then echo label.",
    )
    model = FakeModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "delayed_echo", "args": {"label": "first", "delay": 0.08}, "id": "c1"},
                    {"name": "delayed_echo", "args": {"label": "second", "delay": 0.05}, "id": "c2"},
                    {"name": "delayed_echo", "args": {"label": "third", "delay": 0.05}, "id": "c3"},
                ],
            ),
            AIMessage(content="All finished."),
        ]
    )
    ag = create_agent(model=model, tools=[slow_tool])
    started = time.perf_counter()
    result = await ag.ainvoke("run three")
    elapsed = time.perf_counter() - started

    # Sequential would take >= 0.18s; parallel TaskGroup finishes around ~0.08s
    assert elapsed < 0.15
    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert [(m.tool_call_id, m.content) for m in tool_msgs] == [
        ("c1", "done:first"),
        ("c2", "done:second"),
        ("c3", "done:third"),
    ]


async def test_async_max_tool_concurrency_caps_inflight_tasks_and_isolates_errors() -> None:
    import asyncio

    active = 0
    peak = 0

    async def tracked_op(idx: int, fail: bool = False) -> str:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            await asyncio.sleep(0.03)
            if fail:
                raise RuntimeError(f"boom-{idx}")
            return f"ok-{idx}"
        finally:
            active -= 1

    tracked_tool = StructuredTool.from_function(
        coroutine=tracked_op,
        name="tracked_op",
        description="Track active concurrency.",
    )
    model = FakeModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "tracked_op", "args": {"idx": 1, "fail": False}, "id": "c1"},
                    {"name": "tracked_op", "args": {"idx": 2, "fail": True}, "id": "c2"},
                    {"name": "tracked_op", "args": {"idx": 3, "fail": False}, "id": "c3"},
                    {"name": "tracked_op", "args": {"idx": 4, "fail": False}, "id": "c4"},
                ],
            ),
            AIMessage(content="Recovered."),
        ]
    )
    ag = create_agent(model=model, tools=[tracked_tool], max_tool_concurrency=2)
    result = await ag.ainvoke("go")
    assert peak == 2
    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert [m.status for m in tool_msgs] == ["success", "error", "success", "success"]
    assert "boom-2" in str(tool_msgs[1].content)


async def test_async_parallel_tools_unwrap_interrupt_and_approval_rejected() -> None:
    @tool
    def ask_human(item: str) -> str:
        """Ask human during parallel batch."""
        ans = interrupt({"item": item})
        return f"{item}:{ans}"

    @tool
    def fast_ok() -> str:
        """Fast helper."""
        return "ok"

    with pytest.warns(UserWarning, match="in-memory checkpointer"):
        saver = checkpointer("memory")

    model = FakeModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "ask_human", "args": {"item": "wire"}, "id": "c1"},
                    {"name": "fast_ok", "args": {}, "id": "c2"},
                ],
            ),
            AIMessage(content="Confirmed."),
        ]
    )
    ag = create_agent(model=model, tools=[ask_human, fast_ok], checkpointer=saver)
    cfg = {"configurable": {"thread_id": "async-hitl-1"}}
    paused = await ag.ainvoke("wire money", config=cfg)
    assert "__interrupt__" in paused

    resumed = await ag.ainvoke(Command(resume="yes"), config=cfg)
    assert resumed["messages"][-1].content == "Confirmed."

    gated = ApprovalGate(approval_func=lambda _n, _p: False).wrap_tool(fast_ok)
    model_deny = FakeModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "fast_ok", "args": {}, "id": "c1"},
                    {"name": "fast_ok", "args": {}, "id": "c2"},
                ],
            )
        ]
    )
    ag_deny = create_agent(model=model_deny, tools=[gated])
    with pytest.raises(ApprovalRejectedError):
        await ag_deny.ainvoke("run both")


def test_sync_tool_concurrency_opt_in_callbacks_and_validation() -> None:
    import threading
    import time

    from langcomp import TraceCollector

    barrier = threading.Barrier(2, timeout=1.0)

    @tool
    def sync_pair(x: int) -> int:
        """Requires 2 concurrent threads to pass barrier."""
        barrier.wait()
        time.sleep(0.01)
        return x * 10

    model = FakeModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "sync_pair", "args": {"x": 1}, "id": "c1"},
                    {"name": "sync_pair", "args": {"x": 2}, "id": "c2"},
                ],
            ),
            AIMessage(content="30"),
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
    res = ag.invoke("pair up", config={"callbacks": [collector]})
    tool_msgs = [m for m in res["messages"] if isinstance(m, ToolMessage)]
    assert [(m.tool_call_id, m.content) for m in tool_msgs] == [("c1", "10"), ("c2", "20")]
    assert len(collector.events) == 2

    with pytest.raises(ConfigurationError, match="max_tool_concurrency"):
        create_agent(FakeModel(script=["ok"]), max_tool_concurrency=0)
    with pytest.raises(ConfigurationError, match="max_tool_concurrency"):
        AgentBuilder("Bad").with_tool_concurrency(True)  # type: ignore[arg-type]
```

- [ ] **Step 2: Run the new tests to confirm failure**

Run: `uv run pytest tests/test_loop.py -k "taskgroup or max_tool_concurrency or sync_tool_concurrency or unwrap_interrupt" -v`
Expected: FAIL (`TypeError: create_agent() got an unexpected keyword argument 'max_tool_concurrency'`, `AttributeError: 'AgentBuilder' object has no attribute 'with_tool_concurrency'`).

- [ ] **Step 3: Implement `validate_tool_concurrency`, `TaskGroup` async execution, opt-in sync pool, and builder/factory wiring**

1. In `src/langcomp/core/nodes.py`:
   - Add imports:
     ```python
     import asyncio
     import contextvars
     from concurrent.futures import ThreadPoolExecutor
     from langgraph.errors import GraphBubbleUp
     from langcomp.errors import ApprovalRejectedError, ConfigurationError, UnknownToolError
     ```
   - Add validation and recursive `ExceptionGroup` leaf extraction helpers:
     ```python
     def validate_tool_concurrency(value: int | None) -> int | None:
         """Validate ``max_tool_concurrency`` configuration (``None`` or integer >= 1)."""
         if value is None:
             return None
         if isinstance(value, bool) or not isinstance(value, int) or value < 1:
             raise ConfigurationError(
                 f"max_tool_concurrency must be an integer >= 1 or None, got {value!r}."
             )
         return value


     def _flatten_exception_leaves(eg: BaseExceptionGroup[BaseException]) -> list[BaseException]:
         leaves: list[BaseException] = []
         for sub in eg.exceptions:
             if isinstance(sub, BaseExceptionGroup):
                 leaves.extend(_flatten_exception_leaves(sub))
             else:
                 leaves.append(sub)
         return leaves
     ```
   - Update `make_tool_node` to support `max_concurrency: int | None = None`:
     ```python
     def make_tool_node(
         tools: Sequence[BaseTool],
         wrapped_handler: ToolHandler,
         wrapped_async_handler: AsyncToolHandler | None = None,
         *,
         reducers: ReducerMap | None = None,
         max_concurrency: int | None = None,
     ) -> Runnable[Any, Any]:
         """Construct the sync + async tool-execution node runnable for ``StateGraph``."""
         validated_concurrency = validate_tool_concurrency(max_concurrency)
         tool_by_name = {t.name: t for t in tools}

         def tool_node(state: Any, config: RunnableConfig | None = None) -> dict[str, Any]:
             last_message = _get_last_ai_message(state)
             calls = list(last_message.tool_calls)
             messages: list[ToolMessage] = []
             updates: dict[str, Any] = {}

             if len(calls) > 1 and validated_concurrency is not None and validated_concurrency > 1:
                 workers = min(validated_concurrency, len(calls))
                 pool = ThreadPoolExecutor(max_workers=workers)
                 try:
                     futures = [
                         pool.submit(
                             contextvars.copy_context().run,
                             run_one_tool_call,
                             tool_by_name,
                             call,
                             wrapped_handler,
                             state,
                             config,
                         )
                         for call in calls
                     ]
                     responses = [fut.result() for fut in futures]
                 except BaseException:
                     pool.shutdown(wait=True, cancel_futures=True)
                     raise
                 else:
                     pool.shutdown(wait=True)
             else:
                 responses = [
                     run_one_tool_call(tool_by_name, call, wrapped_handler, state, config=config)
                     for call in calls
                 ]

             for resp in responses:
                 _collect_tool_response(resp, messages, updates, reducers)
             _merge_update(updates, {"messages": messages}, reducers=reducers)
             return updates

         async def atool_node(state: Any, config: RunnableConfig | None = None) -> dict[str, Any]:
             if wrapped_async_handler is None:
                 return tool_node(state, config=config)
             last_message = _get_last_ai_message(state)
             calls = list(last_message.tool_calls)
             messages: list[ToolMessage] = []
             updates: dict[str, Any] = {}

             if len(calls) <= 1 or validated_concurrency == 1:
                 responses = [
                     await arun_one_tool_call(
                         tool_by_name, call, wrapped_async_handler, state, config=config
                     )
                     for call in calls
                 ]
             else:
                 sem = (
                     asyncio.Semaphore(validated_concurrency)
                     if validated_concurrency is not None
                     else None
                 )

                 async def _run_bounded(call: ToolCall) -> ToolCallResponse:
                     if sem is None:
                         return await arun_one_tool_call(
                             tool_by_name, call, wrapped_async_handler, state, config=config
                         )
                     async with sem:
                         return await arun_one_tool_call(
                             tool_by_name, call, wrapped_async_handler, state, config=config
                         )

                 try:
                     async with asyncio.TaskGroup() as tg:
                         tasks = [tg.create_task(_run_bounded(call)) for call in calls]
                 except BaseExceptionGroup as eg:
                     leaves = _flatten_exception_leaves(eg)
                     for leaf in leaves:
                         if isinstance(leaf, GraphBubbleUp):
                             raise leaf from None
                     for leaf in leaves:
                         if isinstance(leaf, ApprovalRejectedError):
                             raise leaf from None
                     if len(leaves) == 1:
                         raise leaves[0] from None
                     raise
                 responses = [t.result() for t in tasks]

             for resp in responses:
                 _collect_tool_response(resp, messages, updates, reducers)
             _merge_update(updates, {"messages": messages}, reducers=reducers)
             return updates

         return RunnableLambda(tool_node, afunc=atool_node)
     ```

2. In `src/langcomp/core/loop.py`:
   - Import `validate_tool_concurrency` from `langcomp.core.nodes`.
   - Add `max_tool_concurrency: int | None = None` keyword-only argument to `create_agent_graph(...)`, validate eagerly via `validated_concurrency = validate_tool_concurrency(max_tool_concurrency)`, and pass `max_concurrency=validated_concurrency` to `make_tool_node(...)`.

3. In `src/langcomp/core/agent.py`:
   - Import `Self` from `typing` and `validate_tool_concurrency` from `langcomp.core.nodes`.
   - Annotate `Agent.from_runnable` and all `AgentBuilder` fluent methods (`with_model`, `with_model_kwargs`, `with_tools`, `with_tool_concurrency`, `with_middleware`, `add_middleware`, `with_system_prompt`, `with_state_schema`, `with_checkpointer`, `add_node`, `add_edge`) with `-> Self`.
   - Add `self._max_tool_concurrency: int | None = None` to `AgentBuilder.__init__`, implement `with_tool_concurrency(self, max_concurrency: int | None) -> Self`, include `or self._max_tool_concurrency is not None` in the `if self._custom_nodes:` guard inside `compile()`, and pass `max_tool_concurrency=self._max_tool_concurrency` into `create_agent_graph(...)`.
   - Add `max_tool_concurrency: int | None = None` to `create_agent(...)` and `agent(...)` and forward it cleanly.

- [ ] **Step 4: Run tests, ruff, and mypy**

Run:
```powershell
uv run ruff check src tests
uv run mypy src
uv run pytest tests/test_loop.py tests/test_agent.py -v
```
Expected: All tests PASS, `ruff` 0 errors, `mypy` 0 issues.

- [ ] **Step 5: Commit Task 2**

```powershell
git add src/langcomp/core/nodes.py src/langcomp/core/loop.py src/langcomp/core/agent.py tests/test_loop.py
git commit -m "feat(core): add structured TaskGroup parallel tool execution and concurrency controls"
```

---

### Task 3: Thread-Safe Bounded LRU Cache & Collision-Free Fingerprints in `AutoSummarizerMiddleware`

**Files:**
- Modify: `src/langcomp/middleware/builtins.py`
- Test: `tests/test_middleware.py`

**Interfaces:**
- Consumes: `AutoSummarizer`, `_format_message_content`, `ConfigurationError`, `ModelRequest`, `ModelResponse`.
- Produces: `AutoSummarizerMiddleware(..., cache_size: int = 64)` with thread-safe `OrderedDict` + `threading.RLock` LRU caching and collision-free `_prefix_key()`.

- [ ] **Step 1: Write failing concurrency, LRU eviction, zero-cache, and tool-call collision tests in `tests/test_middleware.py`**

Append to `tests/test_middleware.py`:

```python
def test_auto_summarizer_middleware_lru_cache_thread_safety_and_tool_call_fingerprints() -> None:
    from concurrent.futures import ThreadPoolExecutor

    summary_calls: list[str] = []

    def counting_summarizer(text: str) -> str:
        summary_calls.append(text)
        return f"SUM({hash(text)})"

    mw = AutoSummarizerMiddleware(
        trigger_threshold=3,
        keep_recent=1,
        summarizer_func=counting_summarizer,
        cache_size=2,
    )

    hist_a = [
        HumanMessage("run a"),
        AIMessage("", tool_calls=[{"id": "c1", "name": "echo_tool", "args": {"text": "alpha"}}]),
        ToolMessage("out-alpha", tool_call_id="c1"),
        HumanMessage("follow up"),
    ]
    hist_b = [
        HumanMessage("run a"),
        AIMessage("", tool_calls=[{"id": "c1", "name": "echo_tool", "args": {"text": "BETA"}}]),
        ToolMessage("out-alpha", tool_call_id="c1"),
        HumanMessage("follow up"),
    ]

    ag = create_agent(model=FakeModel(script=["r1", "r2"]), middleware=[mw])
    ag.invoke(hist_a)
    assert len(summary_calls) == 1
    ag.invoke(hist_a)
    assert len(summary_calls) == 1

    # Distinct tool_calls with empty AIMessage.content MUST NOT collide
    create_agent(model=FakeModel(script=["r3"]), middleware=[mw]).invoke(hist_b)
    assert len(summary_calls) == 2

    # Refresh hist_a so hist_b becomes LRU, then insert hist_c to evict hist_b
    create_agent(model=FakeModel(script=["r4"]), middleware=[mw]).invoke(hist_a)
    assert len(summary_calls) == 2

    hist_c = [HumanMessage(f"c-{i}") for i in range(4)]
    create_agent(model=FakeModel(script=["r5"]), middleware=[mw]).invoke(hist_c)
    assert len(summary_calls) == 3

    create_agent(model=FakeModel(script=["r6"]), middleware=[mw]).invoke(hist_a)
    assert len(summary_calls) == 3

    create_agent(model=FakeModel(script=["r7"]), middleware=[mw]).invoke(hist_b)
    assert len(summary_calls) == 4

    shared_mw = AutoSummarizerMiddleware(
        trigger_threshold=2,
        keep_recent=1,
        summarizer_func=lambda txt: f"THREAD_SUM:{len(txt)}",
        cache_size=8,
    )

    def _worker(tid: int) -> str:
        m = FakeModel(script=[f"ans-{tid}"])
        a = create_agent(model=m, middleware=[shared_mw])
        res = a.invoke(
            [HumanMessage(f"t{tid}-1"), HumanMessage(f"t{tid}-2"), HumanMessage(f"t{tid}-3")]
        )
        return str(res["messages"][-1].content)

    with ThreadPoolExecutor(max_workers=6) as pool:
        outputs = list(pool.map(_worker, range(12)))
    assert outputs == [f"ans-{i}" for i in range(12)]

    uncached_hits = 0

    def uncached_fn(txt: str) -> str:
        nonlocal uncached_hits
        uncached_hits += 1
        return f"U:{len(txt)}"

    no_cache_mw = AutoSummarizerMiddleware(
        trigger_threshold=2, keep_recent=1, summarizer_func=uncached_fn, cache_size=0
    )
    ag_nc = create_agent(model=FakeModel(script=["1", "2"]), middleware=[no_cache_mw])
    ag_nc.invoke([HumanMessage("a"), HumanMessage("b"), HumanMessage("c")])
    ag_nc.invoke([HumanMessage("a"), HumanMessage("b"), HumanMessage("c")])
    assert uncached_hits == 2

    with pytest.raises(ConfigurationError, match="cache_size"):
        AutoSummarizerMiddleware(cache_size=-1)
    with pytest.raises(ConfigurationError, match="cache_size"):
        AutoSummarizerMiddleware(cache_size=True)  # type: ignore[arg-type]
```

- [ ] **Step 2: Run the new test to confirm failure**

Run: `uv run pytest tests/test_middleware.py::test_auto_summarizer_middleware_lru_cache_thread_safety_and_tool_call_fingerprints -v`
Expected: FAIL (`TypeError: AutoSummarizerMiddleware.__init__() got an unexpected keyword argument 'cache_size'`).

- [ ] **Step 3: Implement collision-free `_prefix_key` and thread-safe bounded `OrderedDict` LRU cache in `src/langcomp/middleware/builtins.py`**

Update `src/langcomp/middleware/builtins.py`:
- Import `threading`, `OrderedDict` from `collections`, and `_format_message_content` from `langcomp.memory.buffer`.
- Update `AutoSummarizerMiddleware`:
  ```python
      def __init__(
          self,
          summarizer: AutoSummarizer | None = None,
          *,
          summarizer_func: Callable[[str], str | Awaitable[str]] | None = None,
          trigger_threshold: int = _UNSET,
          keep_recent: int = _UNSET,
          cache_size: int = 64,
      ) -> None:
          if isinstance(cache_size, bool) or not isinstance(cache_size, int) or cache_size < 0:
              raise ConfigurationError(
                  f"AutoSummarizerMiddleware cache_size must be an integer >= 0, got {cache_size!r}."
              )
          if summarizer is not None:
              if trigger_threshold is not _UNSET or keep_recent is not _UNSET:
                  raise ConfigurationError(
                      "AutoSummarizerMiddleware cannot combine an explicit 'summarizer' instance "
                      "with 'trigger_threshold' or 'keep_recent' overrides."
                  )
              self.summarizer = summarizer
          else:
              self.summarizer = AutoSummarizer(
                  trigger_threshold=15 if trigger_threshold is _UNSET else trigger_threshold,
                  keep_recent=5 if keep_recent is _UNSET else keep_recent,
              )
          self.summarizer_func = summarizer_func
          self.cache_size = cache_size
          self._cache_lock = threading.RLock()
          self._summary_cache: OrderedDict[tuple[tuple[Any, ...], ...], str] = OrderedDict()

      @staticmethod
      def _extract_messages(request: ModelRequest) -> list[BaseMessage]:
          return [m for m in request.messages if isinstance(m, BaseMessage)]

      def _prefix_key(self, messages: Sequence[BaseMessage]) -> tuple[tuple[Any, ...], ...]:
          prefix_len = max(0, len(messages) - self.summarizer.keep_recent)
          return tuple(
              (
                  m.__class__.__name__,
                  _format_message_content(m),
                  getattr(m, "tool_call_id", None),
                  getattr(m, "name", None),
              )
              for m in messages[:prefix_len]
          )

      def _cached_summary_for(self, prefix_key: tuple[tuple[Any, ...], ...]) -> str | None:
          if self.summarizer_func is None or self.cache_size == 0:
              return None
          with self._cache_lock:
              cached = self._summary_cache.get(prefix_key)
              if cached is not None:
                  self._summary_cache.move_to_end(prefix_key)
              return cached

      def _update_cache(self, prefix_key: tuple[tuple[Any, ...], ...], summary: str) -> None:
          if self.cache_size == 0:
              return
          with self._cache_lock:
              self._summary_cache[prefix_key] = summary
              self._summary_cache.move_to_end(prefix_key)
              while len(self._summary_cache) > self.cache_size:
                  self._summary_cache.popitem(last=False)
  ```

- [ ] **Step 4: Run tests, ruff, and mypy**

Run:
```powershell
uv run ruff check src tests
uv run mypy src
uv run pytest tests/test_middleware.py -v
```
Expected: All tests PASS, `ruff` 0 errors, `mypy` 0 issues.

- [ ] **Step 5: Commit Task 3**

```powershell
git add src/langcomp/middleware/builtins.py tests/test_middleware.py
git commit -m "fix(middleware): replace single-slot summarizer cache with thread-safe bounded LRU cache"
```

---

### Task 4: Test Suite Hardening to 92%+ Coverage (`persistence`, `tools/guard`, `middleware/builtins`)

**Files:**
- Modify: `tests/test_persistence.py`
- Modify: `tests/test_tools_guard.py`
- Modify: `tests/test_middleware.py`

**Interfaces:**
- Consumes: `langcomp.persistence`, `langcomp.tools.guard`, `langcomp.middleware.builtins` (no production API changes).
- Produces: Complete offline unit tests raising overall `langcomp` coverage from `87%` to `>= 92%`.

- [ ] **Step 1: Add SQLite & mocked Postgres lifecycle tests to `tests/test_persistence.py`**

Append to `tests/test_persistence.py`:

```python
async def test_sqlite_checkpointers_file_wal_managed_and_async(tmp_path: Any) -> None:
    db_file = tmp_path / "nested" / "checkpoints.sqlite"

    saver = checkpointer("sqlite", path=db_file)
    assert db_file.exists()
    assert hasattr(saver, "close")
    saver.close()

    with managed_checkpointer("sqlite", path=tmp_path / "managed.sqlite") as m_saver:
        assert m_saver is not None

    async with async_checkpointer("sqlite", path=tmp_path / "async.sqlite") as a_saver:
        assert a_saver is not None


async def test_postgres_and_setup_error_teardown_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    import types
    from contextlib import asynccontextmanager, contextmanager

    closed_conns: list[str] = []

    class FakeBrokenSqliteSaver:
        def __init__(self, conn: Any) -> None:
            self.conn = conn

        def setup(self) -> None:
            raise RuntimeError("sqlite setup boom")

    fake_sqlite_mod = types.ModuleType("langgraph.checkpoint.sqlite")
    fake_sqlite_mod.SqliteSaver = FakeBrokenSqliteSaver  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "langgraph.checkpoint.sqlite", fake_sqlite_mod)
    with pytest.raises(RuntimeError, match="sqlite setup boom"):
        checkpointer("sqlite", path=tmp_path / "broken.db")

    class FakePgConn:
        def __init__(self, fail_setup: bool = False) -> None:
            self.fail_setup = fail_setup

        def close(self) -> None:
            closed_conns.append("pg_conn_closed")

    class FakePostgresSaver:
        fail_next = False

        def __init__(self, conn_or_pool: Any) -> None:
            self.conn_or_pool = conn_or_pool

        def setup(self) -> None:
            if FakePostgresSaver.fail_next:
                raise RuntimeError("pg setup boom")

        @classmethod
        @contextmanager
        def from_conn_string(cls, uri: str) -> Any:
            del uri
            yield cls("from_conn_string")

    class FakeAsyncPostgresSaver:
        @classmethod
        @asynccontextmanager
        async def from_conn_string(cls, uri: str) -> Any:
            del uri
            inst = cls()
            yield inst

        async def setup(self) -> None:
            return None

    class FakeConnectionCls:
        @staticmethod
        def connect(uri: str, **kwargs: Any) -> FakePgConn:
            del uri, kwargs
            return FakePgConn()

    class FakePool:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        def __enter__(self) -> FakePool:
            return self

        def __exit__(self, *exc: Any) -> None:
            closed_conns.append("pg_pool_closed")

    pg_mod = types.ModuleType("langgraph.checkpoint.postgres")
    pg_mod.PostgresSaver = FakePostgresSaver  # type: ignore[attr-defined]
    pg_aio_mod = types.ModuleType("langgraph.checkpoint.postgres.aio")
    pg_aio_mod.AsyncPostgresSaver = FakeAsyncPostgresSaver  # type: ignore[attr-defined]
    psycopg_mod = types.ModuleType("psycopg")
    psycopg_mod.Connection = FakeConnectionCls  # type: ignore[attr-defined]
    psycopg_rows_mod = types.ModuleType("psycopg.rows")
    psycopg_rows_mod.dict_row = object()  # type: ignore[attr-defined]
    psycopg_pool_mod = types.ModuleType("psycopg_pool")
    psycopg_pool_mod.ConnectionPool = FakePool  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "langgraph.checkpoint.postgres", pg_mod)
    monkeypatch.setitem(sys.modules, "langgraph.checkpoint.postgres.aio", pg_aio_mod)
    monkeypatch.setitem(sys.modules, "psycopg", psycopg_mod)
    monkeypatch.setitem(sys.modules, "psycopg.rows", psycopg_rows_mod)
    monkeypatch.setitem(sys.modules, "psycopg_pool", psycopg_pool_mod)

    pg_saver = checkpointer("postgres", conn_string="postgresql://localhost/testdb")
    pg_saver.close()
    assert "pg_conn_closed" in closed_conns

    FakePostgresSaver.fail_next = True
    with pytest.raises(RuntimeError, match="pg setup boom"):
        checkpointer("postgres", conn_string="postgresql://localhost/testdb")
    FakePostgresSaver.fail_next = False

    with managed_checkpointer("postgres", conn_string="postgresql://localhost/testdb") as mp_saver:
        assert mp_saver is not None
    assert "pg_pool_closed" in closed_conns

    monkeypatch.setitem(sys.modules, "psycopg_pool", None)  # type: ignore[arg-type]
    with managed_checkpointer("postgres", conn_string="postgresql://localhost/testdb") as fb_saver:
        assert fb_saver.conn_or_pool == "from_conn_string"

    async with async_checkpointer("postgres", conn_string="postgresql://localhost/testdb") as apg:
        assert apg is not None
```

- [ ] **Step 2: Add custom `_arun` `BaseTool` and framework-param stripping tests to `tests/test_tools_guard.py`**

Append to `tests/test_tools_guard.py`:

```python
class _AsyncCustomBaseTool(BaseTool):
    name: str = "async_custom_tool"
    description: str = "Custom BaseTool implementing both _run and _arun."
    calls: int = 0

    def _run(self, query: str) -> str:
        return f"sync:{query}"

    async def _arun(self, query: str) -> str:
        object.__setattr__(self, "calls", self.calls + 1)
        if self.calls < 2:
            raise ValueError("transient async custom error")
        return f"async:{query}"


async def test_custom_basetool_arun_with_tool_guard_and_approval_gate() -> None:
    from langchain_core.callbacks import CallbackManagerForToolRun
    from langcomp.tools.guard import _is_framework_injected_param

    tool_inst = _AsyncCustomBaseTool()
    guarded = ToolGuard(max_retries=2, retry_delay_seconds=0.001).wrap_tool(tool_inst)
    out = await guarded.ainvoke({"query": "hello"})
    assert out == "async:hello"
    assert guarded.calls == 2
    assert tool_inst.calls == 0

    seen: list[dict[str, Any]] = []

    async def async_approve(action: str, params: dict[str, Any]) -> bool:
        seen.append({action: params})
        return params.get("query") == "allowed"

    gated = ApprovalGate(approval_func=async_approve).wrap_tool(_AsyncCustomBaseTool())
    with pytest.raises(ApprovalRejectedError):
        await gated.ainvoke({"query": "denied"})
    assert await gated.ainvoke({"query": "allowed"}) == "async:allowed"
    assert seen[-1] == {"async_custom_tool": {"query": "allowed"}}

    assert _is_framework_injected_param("run_manager", CallbackManagerForToolRun.get_noop_manager())
    assert _is_framework_injected_param(
        "config", {"configurable": {"thread_id": "t1"}, "callbacks": []}
    )
    assert not _is_framework_injected_param("config", {"env": "prod"})
```

- [ ] **Step 3: Add async `AutoSummarizerMiddleware` & `ToolGuardMiddleware` coverage tests to `tests/test_middleware.py`**

Append to `tests/test_middleware.py`:

```python
async def test_async_auto_summarizer_cache_and_async_tool_guard_fallback() -> None:
    calls = 0

    async def async_sum(text: str) -> str:
        nonlocal calls
        calls += 1
        return f"ASYNC_SUM({len(text)})"

    mw = AutoSummarizerMiddleware(
        trigger_threshold=2, keep_recent=1, summarizer_func=async_sum, cache_size=4
    )
    ag = create_agent(model=FakeModel(script=["a1", "a2"]), middleware=[mw])
    hist = [HumanMessage("m1"), HumanMessage("m2"), HumanMessage("m3")]
    await ag.ainvoke(hist)
    await ag.ainvoke(hist)  # hits async cache branch!
    assert calls == 1

    # Sync invoke with async summarizer_func raises clean TypeError
    ag_sync = create_agent(
        model=FakeModel(script=["x"]),
        middleware=[
            AutoSummarizerMiddleware(
                trigger_threshold=2, keep_recent=1, summarizer_func=async_sum, cache_size=0
            )
        ],
    )
    with pytest.raises(TypeError, match="Async summarizer_func"):
        ag_sync.invoke(hist)

    flaky_calls = 0

    @tool
    async def always_fail_async() -> str:
        """Always fails asynchronously."""
        nonlocal flaky_calls
        flaky_calls += 1
        raise RuntimeError("async boom")

    ag_guard = create_agent(
        model=FakeModel(
            script=[
                AIMessage("", tool_calls=[{"id": "c1", "name": "always_fail_async", "args": {}}]),
                AIMessage("Recovered via async fallback"),
            ]
        ),
        tools=[always_fail_async],
        middleware=[
            ToolGuardMiddleware(
                max_retries=2, fallback_output="async-fallback-value", retry_delay_seconds=0.001
            )
        ],
    )
    res = await ag_guard.ainvoke("run")
    tool_msg = next(m for m in res["messages"] if isinstance(m, ToolMessage))
    assert flaky_calls == 2
    assert tool_msg.content == "async-fallback-value"
```

- [ ] **Step 4: Run full test suite with coverage report**

Run: `uv run pytest --cov=langcomp --cov-report=term-missing`
Expected: All tests PASS and `TOTAL` coverage is `>= 92%`.

- [ ] **Step 5: Commit Task 4**

```powershell
git add tests/test_persistence.py tests/test_tools_guard.py tests/test_middleware.py
git commit -m "test: harden persistence, tool guard, and async middleware coverage above 92%"
```

---

### Task 5: GitHub Actions CI Pipeline & Full Verification Ladder

**Files:**
- Create: `.github/workflows/ci.yml`

**Interfaces:**
- Consumes: Python `3.14` configuration in `pyproject.toml` and `.python-version`.
- Produces: Automated GitHub Actions CI workflow enforcing `ruff`, `mypy`, and `pytest --cov-fail-under=92`.

- [ ] **Step 1: Create `.github/workflows/ci.yml`**

```yaml
name: CI

on:
  push:
    branches: ["main"]
  pull_request:

permissions:
  contents: read

jobs:
  check:
    name: Lint, Typecheck & Test (Python 3.14)
    runs-on: ubuntu-latest
    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Set up uv and Python 3.14
        uses: astral-sh/setup-uv@v5
        with:
          python-version: "3.14"
          enable-cache: true

      - name: Install dependencies
        run: uv sync --all-extras --dev

      - name: Run Ruff linter
        run: uv run ruff check src tests examples

      - name: Run Mypy typechecker
        run: uv run mypy src

      - name: Run Pytest with coverage gate
        run: uv run pytest -v --cov=langcomp --cov-report=term-missing --cov-fail-under=92
```

- [ ] **Step 2: Execute the full mandatory verification ladder locally**

Run:
```powershell
uv run ruff check src tests examples
uv run mypy src
uv run pytest -v --cov=langcomp --cov-report=term-missing --cov-fail-under=92
foreach ($f in Get-ChildItem examples/*.py) { uv run python $f.FullName }
git status --short
```
Expected: 0 lint errors, 0 mypy errors, 100% tests passing with `>= 92%` coverage, and all 6 runnable offline examples executing cleanly.

- [ ] **Step 3: Commit Task 5**

```powershell
git add .github/workflows/ci.yml
git commit -m "ci: add GitHub Actions workflow for Python 3.14 lint, mypy, and 92% coverage gate"
```

# `langcomp` — Architecture, Invariants & Production Roadmap (Agent Handoff Guide)

> **Purpose:** Complete technical onboarding document for any human engineer or AI coding agent continuing development on **`langcomp`**. Reading this file alongside [AGENTS.md](../AGENTS.md) gives full context on what is built, why key architectural decisions were made, hard-won runtime pitfalls to never reintroduce, and the exact production roadmap from `v0.3.0` to `v1.0.0`.

**Current Release:** `0.3.0` (verified at commit `068855d`)  
**Python Baseline:** `>=3.14` (pinned in `.python-version`, verified on CPython `3.14.7`)  
**Repository Goal:** Production development (a dedicated separate repository handles educational content).

---

## 1. Product Identity & Positioning

### What `langcomp` IS
**`langcomp`** is a lightweight **Production Reliability & Developer Experience (DX) Layer** on top of **LangGraph** and **LangChain Core** (and optionally **DeepAgents**). Its relationship to LangGraph is analogous to **FastAPI over Starlette**:
- **Zero Lock-In:** Every compiled `langcomp.Agent` wraps a native `langgraph.graph.state.CompiledStateGraph` (`agent.graph`), preserving 100% compatibility with LangGraph checkpointers, `Command` / `interrupt()`, streaming (`stream` / `astream`), and LangSmith callbacks.
- **Minimal Core Dependencies:** Depends only on `langchain-core>=1.0.0,<2.0.0`, `langgraph>=1.0.0,<2.0.0`, and `pydantic>=2.10.0,<3.0.0`. All provider SDKs (`openai`, `google`), DB drivers (`sqlite`, `postgres`), `deepagents`, and `grandalf` are **strictly optional extras imported lazily**.
- **Production-First Value Proposition:** Solves the recurring engineering gaps teams hit when taking LangGraph agents from prototype to production:
  1. **Typed State & Hybrid Graph Ergonomics:** Pydantic `State` with automatic type-inferred reducers, `@node(idempotent=True)` replay protection, and unified hybrid `AgentBuilder` mixing custom nodes, conditional routing, and multi-turn model/tool/middleware subgraphs without reducer double-counting.
  2. **Deterministic Safety & Concurrency:** Structured `asyncio.TaskGroup` parallel tool execution, fail-closed `ApprovalGate`, non-mutating Pydantic v2 `ToolGuard`, explicit `thread_id` enforcement on checkpointed agents, and deadlock-free onion middleware.
  3. **Zero-SaaS Offline Testing & Local Observability:** Deterministic thread-safe `FakeModel`, atomic symlink-safe golden snapshots (`run_and_snapshot`), local JSONL token/cost/latency/namespace tracing (`TraceCollector`), and Mermaid/ASCII topology export (`GraphVisualizer`).

### What `langcomp` is NOT
- Not a replacement for LangGraph's Pregel runtime or LangChain's `BaseChatModel` / `BaseTool` abstractions.
- Not a hosted cloud platform or SaaS observability service.
- Not a kitchen-sink re-export of every symbol (root exports are intentionally capped at `<= 25` symbols).

---

## 2. Repository Layout & Curated Public API (`v0.3.0`)

### Directory Map
```text
.
├── .github/workflows/ci.yml              # Automated Python 3.14 CI (ruff, mypy, pytest --cov-fail-under=92)
├── .python-version                       # Pins Python 3.14 for uv
├── AGENTS.md                             # Repo-level engineering rules & commands
├── pyproject.toml                        # Hatchling build, v0.3.0, py314 ruff/mypy targets, optional extras
├── src/langcomp/
│   ├── __init__.py                       # Curated 23-symbol core public API
│   ├── errors.py                         # Typed LangcompError exception hierarchy (12 classes)
│   ├── persistence.py                    # checkpointer / managed_checkpointer / async_checkpointer
│   ├── testing.py                        # FakeModel, ScriptTurn, run_and_snapshot, arun_and_snapshot
│   ├── py.typed                          # PEP 561 typed package marker
│   ├── core/
│   │   ├── agent.py                      # Agent, AgentBuilder (hybrid), create_agent, @agent, @node, Node
│   │   ├── loop.py                       # Hand-built StateGraph tool-calling loop (create_agent_graph)
│   │   ├── nodes.py                      # Sync/async node builders, TaskGroup parallel tool_node, JumpTo routing
│   │   └── state.py                      # State(BaseModel), Reduce, SmartState, Python 3.14 annotationlib
│   ├── middleware/
│   │   ├── base.py                       # AgentMiddleware base class (sync + async lifecycle & wrap hooks)
│   │   ├── builtins.py                   # ContextBuffer, AutoSummarizer (LRU), ToolGuard, ApprovalGate adapters
│   │   ├── compose.py                    # PEP 695 onion wrapper composition (fail-fast sync-in-async policy)
│   │   ├── decorators.py                 # @before_agent, @before_model, @wrap_model_call, @after_model, @wrap_tool_call, @after_agent, @dynamic_prompt
│   │   └── types.py                      # Frozen immutable contracts (ModelRequest/Response, ToolCallRequest/Response, JumpTo)
│   ├── models/
│   │   ├── constants.py                  # DEFAULT_MODEL, CAPABLE_MODEL, SPEC_SEPARATOR
│   │   ├── registry.py                   # Thread-safe PROVIDERS registry (google_genai, openai, openrouter)
│   │   ├── resolver.py                   # Lazy "provider:model" resolver with base_url API-key leak protection
│   │   └── spec.py                       # ProviderSpec dataclass & parse_model_spec
│   ├── memory/
│   │   └── buffer.py                     # Tool-call-pair-safe ContextBuffer & AutoSummarizer (sync + async)
│   ├── tools/
│   │   └── guard.py                      # Non-mutating Pydantic v2 ToolGuard & fail-closed ApprovalGate
│   ├── swarm/
│   │   ├── pool.py                       # Thread-safe SwarmPool & SubAgent (isolated thread_id + callback forwarding)
│   │   └── team.py                       # Hierarchical Team compiler (default backend="langcomp" + optional "deepagents")
│   └── devtools/
│       ├── trace.py                      # Thread-safe local JSONL TraceCollector + summarize()
│       ├── visualizer.py                 # GraphVisualizer (Mermaid/ASCII + xray) & DryRunner
│       └── testing.py                    # Deprecated re-export shim -> langcomp.testing
├── tests/                                # 1:1 module mapping + conftest.py + test_integration.py (100% offline)
├── examples/                             # 01..06 focused examples + 07_incident_triage_app.py (end-to-end reference app)
└── docs/
    ├── ARCHITECTURE_AND_ROADMAP.md       # This handoff guide
    ├── tutorial/                         # Reference chapters 00..05 + INDEX.md
    └── superpowers/{specs,plans}/        # Design specs & TDD plans for completed milestones
```

### Curated Root Exports (`src/langcomp/__init__.py` — 23 Symbols)
Root exports are intentionally restricted (enforced by `tests/test_package_api.py`, `len(langcomp.__all__) == 23 <= 25`) to prevent abstraction bloat:
- **Core & State (9):** `Agent`, `AgentBuilder`, `Node`, `Reduce`, `SmartState`, `State`, `agent`, `create_agent`, `node`
- **Middleware (2):** `AgentMiddleware`, `JumpTo`
- **Models & Persistence (4):** `resolve_model`, `checkpointer`, `managed_checkpointer`, `async_checkpointer`
- **Multi-Agent (3):** `SubAgent`, `SwarmPool`, `Team`
- **Testing & Observability (3):** `FakeModel`, `TraceCollector`, `summarize`
- **Base Error & Metadata (2):** `LangcompError`, `__version__`

All specialized symbols are imported from their semantic submodules:
- `langcomp.errors` — `ConfigurationError`, `ApprovalRejectedError`, `InvalidModelSpecError`, `MissingApiKeyError`, `ProviderNotInstalledError`, `ReducerConflictError`, `ScriptExhaustedError`, `SnapshotMismatchError`, `ToolExecutionError`, `UnknownProviderError`, `UnknownToolError`
- `langcomp.middleware` — built-in middleware classes, request/response contracts, handler types, and hook decorators
- `langcomp.models` — `DEFAULT_MODEL`, `CAPABLE_MODEL`, `ProviderSpec`, `register_provider`, `get_provider`, `known_providers`, `unregister_provider`, `parse_model_spec`
- `langcomp.memory` — `ContextBuffer`, `AutoSummarizer`, `SUMMARY_PREFIX`
- `langcomp.tools` — `ToolGuard`, `ApprovalGate`
- `langcomp.devtools` — `GraphVisualizer`, `DryRunner`, `DEFAULT_PRICE_TABLE`, `TraceCollector`, `summarize`
- `langcomp.testing` — `FakeModel`, `ScriptTurn`, `run_and_snapshot`, `arun_and_snapshot`
- `langcomp.core` — `merge_dicts`, `overwrite`, `create_agent_graph`, `normalize_tools`, node name constants

---

## 3. Deep-Dive: Implemented Subsystems (`v0.3.0`)

### 3.1 Declarative Core, Hybrid `AgentBuilder` & Hand-Built Loop
- **Hand-Built Loop (`core/loop.py`, `core/nodes.py`):**
  - Compiles `START -> [before_agent ->] model <-> tools [-> after_agent] -> END` on a native `StateGraph`.
  - Every node uses `RunnableLambda(sync_fn, afunc=async_fn)` for full sync + async parity.
  - `system_prompt` is prepended **transiently** per model call (never persisted into message history).
  - Tool runtime exceptions are caught in `core_tool_invoker` / `acore_tool_invoker` and turned into recoverable `ToolMessage(status="error")`, **except** `langgraph.errors.GraphBubbleUp` and `ApprovalRejectedError`, which always propagate.
- **Structured Parallel Tool Execution (`core/nodes.py`, `core/loop.py`, `core/agent.py`):**
  - Controlled via `max_tool_concurrency: int | None = None` on `create_agent()`, `create_agent_graph()`, `@agent()`, and `AgentBuilder.with_tool_concurrency(...)` (validated by `validate_tool_concurrency()`, rejecting `bool`, non-`int`, or `< 1` with `ConfigurationError`).
  - **Async (`atool_node`):** Single-call or `max_concurrency == 1` uses sequential fast-path; multi-call runs concurrently inside Python 3.14 **`asyncio.TaskGroup()`** with optional `asyncio.Semaphore(max_concurrency)`. Normal tool errors become error `ToolMessage`s without cancelling siblings. If `BaseExceptionGroup` escapes, `_flatten_exception_leaves()` unwraps and re-raises `GraphBubbleUp` first, then `ApprovalRejectedError`, then single-leaf exceptions. Results are folded in exact `last_message.tool_calls` index order.
  - **Sync (`tool_node`):** Sequential by default (`None` or `1`); when `max_concurrency > 1` and `len(calls) > 1`, uses `ThreadPoolExecutor` submitting `contextvars.copy_context().run(...)` per call and `pool.shutdown(wait=True, cancel_futures=True)` on `BaseException`.
- **Unified Hybrid `AgentBuilder` (`core/agent.py`):**
  - **Pure Model Fast-Path:** When no custom nodes, explicit agent nodes, or edges are registered, compiles directly via `create_agent_graph()` (single flat graph).
  - **Hybrid / Graph Mode:** Combines `add_node(...)`, `with_model(..., node_name="agent")`, `add_agent_node(name, model=..., tools=..., middleware=..., system_prompt=..., max_tool_concurrency=...)`, `add_edge(...)`, and `add_conditional_edges(source, path, path_map)`.
  - Merges middleware `state_schema`s across all model nodes into a shared `resolved_schema`.
  - Mounts compiled model subgraphs (`checkpointer=None` so they inherit the parent checkpointer) via `_wrap_subgraph_node` + `_diff_subgraph_output`, which computes minimal state deltas for `operator.add` (`list`, `tuple`, `str`, `int`/`float`), `operator.or_` (`set`/`frozenset`), `merge_dicts` (`dict`), and custom additive reducers—preventing LangGraph's shared-schema subgraph reducer double-counting while preserving `xray=True`, `stream(subgraphs=True)`, and `interrupt()` / `Command(resume=...)`.
- **Idempotency & Payload Safety (`core/agent.py`):**
  - `@node(idempotent=True)` tracks completed node names in `_langcomp_done` so side effects do not re-run after downstream `interrupt()` resumes on the same checkpointed thread.
  - `Agent._prepare_payload()` strips any external `_langcomp*` keys to prevent spoofing.
  - `Agent._default_config()` enforces an explicit `thread_id` whenever a checkpointer is attached (raising `ConfigurationError` otherwise) and generates a fresh UUID per stateless invocation.

### 3.2 Typed State & Python 3.14 `annotationlib` (`core/state.py`)
- `State(BaseModel)` infers reducers automatically (`list` -> `operator.add`, `dict` -> `merge_dicts`, scalars -> `overwrite`), supports `Reduce(fn, default=..., default_factory=...)`, rejects conflicting reducers with `ReducerConflictError`, and exposes `State.explain()` and `State.to_typed_dict(include_internal=True)`.
- `_extract_schema_annotations()` uses Python 3.14's `annotationlib.get_annotations(schema, format=Format.VALUE, eval_str=True)` with fallback to `Format.FORWARDREF` and per-field `ForwardRef` evaluation—compatible with both PEP 649 deferred annotations and PEP 563 `from __future__ import annotations`.
- `SmartState` dynamically builds `TypedDict` schemas with `add_messages` and normalizes raw `str`, `(role, content)` tuples, and message dicts.

### 3.3 Onion Middleware Pipeline (`middleware/`)
- **Lifecycle Hooks:** `before_agent`, `before_model` (forward order), `after_model`, `after_agent` (reverse order); non-terminal hooks may return `JumpTo("end" | "tools" | "model", messages=..., state_update=...)` compiled into LangGraph `Command`.
- **Onion Wrappers (`compose.py`):** PEP 695 generic composition (`_compose_sync_wrappers[ReqT, RespT]`, `_compose_async_wrappers[ReqT, RespT]`) around immutable `ModelRequest` / `ToolCallRequest` (with `-> Self` `.override()`).
- **Deadlock-Free Async Policy:** Sync-only `wrap_model_call` / `wrap_tool_call` hooks **fail fast with `ConfigurationError`** under `ainvoke()`/`astream()` (the old `asyncio.to_thread` + `run_coroutine_threadsafe` bridge was intentionally removed because stacked sync wrappers under load cause thread-pool starvation deadlocks). Sync `@dynamic_prompt` registers both sync and async wrappers natively with zero threads.
- **Built-In Adapters (`middleware/builtins.py`):**
  - `ContextBufferMiddleware` (transient sliding window)
  - `AutoSummarizerMiddleware` (`cache_size: int = 64`, `threading.RLock`-guarded bounded `OrderedDict` LRU cache, collision-free `_prefix_key` encoding class + `_format_message_content(m)` + `tool_call_id` + `name`, and `res.close()` cleanup before raising `TypeError` on async summarizer in sync mode)
  - `ToolGuardMiddleware` (never retries or falls back on `GraphBubbleUp`, `ApprovalRejectedError`, or `approval_rejected=True` responses)
  - `ApprovalGateMiddleware` (supports `guarded_tools`, custom `denial_message`, and `raise_on_reject`)

### 3.4 Lazy Models, Memory, Tool Safety, Persistence & Multi-Agent
- **Models (`models/`):** Thread-safe `"provider:model"` registry (`google_genai`, `openai`, `openrouter` with `max_tokens=4096` safety default, plus `register_provider`). Refuses to auto-inject `api_key_env` if `base_url` is overridden without an explicit key.
- **Memory (`memory/buffer.py`):** `ContextBuffer` and `AutoSummarizer` never split an `AIMessage(tool_calls=...)` from its following `ToolMessage`s (preventing chat API HTTP 400 errors).
- **Tools (`tools/guard.py`):** `ToolGuard` and fail-closed `ApprovalGate` wrap `StructuredTool` and custom `BaseTool` subclasses via non-mutating clones/dynamic subclasses (`model_copy(deep=False)`), preserving `model_copy(update=...)` and avoiding `arun()` double-wrapping.
- **Swarms & Teams (`swarm/pool.py`, `swarm/team.py`):**
  - `SwarmPool` / `SubAgent`: `SubAgent.as_tool()` accepts `config: RunnableConfig` (hidden from LLM tool schema) and `_merge_subagent_config` forwards safe keys (`callbacks`, `tags`, `metadata`, `run_name`, `max_concurrency`, `recursion_limit`) while stripping `__pregel*` / `checkpoint*` keys and isolating `thread_id`.
  - `Team.compile(backend="langcomp" | "deepagents")`: defaults to **`backend="langcomp"`**, recursively compiling nested `Team` trees into real `langcomp.Agent`s connected via `SubAgent.as_tool()` with transitive inheritance, cycle & depth checks, and full `TraceCollector` propagation across the tree. `backend="deepagents"` remains supported lazily and rejects `langcomp.AgentMiddleware` instances with `ConfigurationError`.
- **Persistence (`persistence.py`):** `checkpointer`, `managed_checkpointer`, and `async_checkpointer` for `"memory"` (with explicit durability `UserWarning`), `"sqlite"` (WAL mode + `busy_timeout=5000` + deterministic `.close()`), and `"postgres"` (`ConnectionPool[Connection[dict[str, Any]]]` with `dict_row` + remote `sslmode` warning).
- **Testing & DevTools (`testing.py`, `devtools/`):** Thread-safe `FakeModel` (`.calls`, `.bound_tool_names`, `.call_count`, `.reset()`), atomic symlink-safe `run_and_snapshot` / `arun_and_snapshot`, thread-safe local `.jsonl` `TraceCollector` + `summarize()` (per-node, per-model, `checkpoint_ns`), `GraphVisualizer`, and `DryRunner`.
- **Reference Dogfood App (`examples/07_incident_triage_app.py`):** End-to-end **AI Incident Triage & Remediation Copilot** exercising `IncidentState`, hybrid `AgentBuilder` + `add_conditional_edges` + `add_agent_node`, native `Team(backend="langcomp")`, `SubAgent.as_tool()`, `ContextBufferMiddleware`, `ToolGuardMiddleware`, `interrupt()` HITL, `@node(idempotent=True)`, `managed_checkpointer("sqlite")`, `TraceCollector`, and `GraphVisualizer(xray=True)`.

---

## 4. Architecture Decisions, Hard-Won Pitfalls & Non-Negotiable Invariants

Any incoming agent MUST preserve these hard-won lessons:

1. **Python 3.14 `annotationlib` Rule:** `annotationlib.get_annotations(cls, eval_str=True)` raises `ValueError` unless `format=annotationlib.Format.VALUE`. Always try `Format.VALUE, eval_str=True` first and fall back to `Format.FORWARDREF` (without `eval_str`). Also, when writing PEP 649 tests inside files that have `from __future__ import annotations`, use `compile(..., "<string>", "exec", dont_inherit=True)` so `exec()` does not inherit PEP 563 stringification.
2. **`asyncio.TaskGroup` + LangGraph `GraphBubbleUp`:** `GraphBubbleUp` inherits from `Exception`, so `TaskGroup` wraps it in `ExceptionGroup`. LangGraph's Pregel engine will NOT recognize `GraphBubbleUp` inside an `ExceptionGroup`—always flatten and re-raise `GraphBubbleUp` first (`raise leaf from None`), then `ApprovalRejectedError`.
3. **LangGraph Shared-Schema Subgraph Reducer Double-Counting:** Mounting a shared-schema `CompiledStateGraph` directly via `StateGraph.add_node(name, sub_graph)` causes LangGraph to re-apply parent reducers (`operator.add`, `merge_dicts`, custom additive reducers) to unchanged input values returned in `sub_graph`'s final state. Always mount model subgraphs through `_wrap_subgraph_node` + `_diff_subgraph_output`.
4. **LangChain `StructuredTool` `RunnableConfig` Parameter Filtering:** `langchain_core.tools.structured._get_runnable_config_param` checks `type_ is RunnableConfig` strictly. Annotating `config: RunnableConfig | None = None` leaks `config` into the LLM JSON `args_schema`. Always annotate `config: RunnableConfig` (exact type) on tool delegate callables.
5. **No Sync-in-Async Onion Bridge:** Never reintroduce `asyncio.to_thread` + `asyncio.run_coroutine_threadsafe(...).result()` in `middleware/compose.py`—under concurrent load (especially with `TaskGroup` parallel tools), stacked sync wrappers starve the default `ThreadPoolExecutor` and deadlock deterministically.
6. **Root Export Budget (`<= 25`):** Keep `src/langcomp/__init__.py` strictly at core symbols. New specialized middleware, errors, adapters, or eval helpers belong in their semantic submodules (`langcomp.middleware`, `langcomp.errors`, etc.).
7. **Windows PowerShell 5.1 Tooling Rules:**
   - Never use `&&` or `||` in shell commands; use `;` and check `$LASTEXITCODE`.
   - Never run `uv sync` *inside* `uv run` on Windows (locks `.venv\Scripts\python.exe`).
   - Always close SQLite checkpointers cleanly (`with managed_checkpointer(...)` or `try/finally: saver.close()`) before Windows `tmp_path` teardown.
8. **Known Minor Non-Blocking Items (Triaged from `v0.3.0` Review):**
   - `src/langcomp/swarm/team.py:160-175`: `_validate_deepagents_middleware_tree` checks cycle `_visited` but not `_depth > _MAX_TEAM_DEPTH` (enforced later in `_as_subagent_entry:113`).
   - `tests/test_swarm.py`: native `backend="langcomp"` test sets `model=` on each `Team` level rather than also asserting transitive `model` inheritance / `compile(model=override)` under native backend.
   - `docs/tutorial/INDEX.md:37,65`: wording still says `Required for Team.compile()` instead of `Team.compile(backend="deepagents")`.

---

## 5. Current Health Baseline (`v0.3.0` @ `068855d`)

- **Runtime & Tooling:** `Python 3.14.7`, `langchain-core 1.8.2`, `langgraph 1.2.22`, `pydantic 2.13.4`, `ruff 0.16.0`, `mypy 2.3.0`, `pytest 9.1.1`.
- **Observed Verification Results:**
  - `uv run ruff check src tests examples` -> `All checks passed!` (0 errors)
  - `uv run mypy src` -> `Success: no issues found in 31 source files`
  - `uv run pytest -v --cov=langcomp --cov-report=term-missing --cov-fail-under=92 -W error::RuntimeWarning` -> **`141 passed in 2.17s`**, **0 warnings**, **Total coverage: `93.94%`** (`2952` statements, `179` missed)
  - All 7 offline examples (`examples/01..07_*.py`) exit `0`.
  - GitHub Actions CI active in [.github/workflows/ci.yml](../.github/workflows/ci.yml) on Python `3.14`.

---

## 6. Production Roadmap (`v0.4.0` -> `v1.0.0`)

Before writing code for any milestone below, verify current LangChain/LangGraph v1 signatures against official docs (via `docs-langchain` MCP if available) and follow strict **Spec -> TDD Plan -> Red-Green Implementation -> Per-Task Review -> Full Verification Ladder**.

### Milestone 1 (`v0.4.0`) — Production Safety, Native HITL & Cost/Timeout Control
*Goal: Eliminate the top production failure modes (infinite loops, hung tools, context blowups, blocking approval callbacks).*

1. **Native LangGraph `interrupt()` Mode in `ApprovalGateMiddleware` (`middleware/builtins.py`):**
   - Add `mode: Literal["callback", "interrupt"] = "callback"` and `allowed_decisions: Sequence[Literal["approve", "edit", "reject"]] = ("approve", "edit", "reject")`.
   - In `mode="interrupt"`, pause via `langgraph.types.interrupt({"type": "tool_approval", "tool": tool_name, "args": args, "allowed_decisions": list(allowed_decisions)})`.
   - Handle structured `Command(resume=...)` payloads:
     - `{"decision": "approve"}` -> execute `handler(request)`.
     - `{"decision": "edit", "args": {...}}` -> rebuild `tool_call` with edited `args` via `request.override(tool_call={...})` and execute `handler(edited_request)`.
     - `{"decision": "reject", "reason": "..."}` -> return `approval_rejected=True` error `ToolMessage` (or raise `ApprovalRejectedError` when `raise_on_reject=True`).
   - Reject invalid/disallowed resume decisions cleanly with `ConfigurationError` or fail-closed rejection; preserve `GraphBubbleUp` propagation through `ToolGuardMiddleware` and `TaskGroup`.
2. **Execution Safety: `BudgetMiddleware` & Per-Tool `timeout_seconds`:**
   - Add `BudgetExceededError(LangcompError)` in `src/langcomp/errors.py`.
   - Add `BudgetMiddleware(max_model_calls: int | None = None, max_tokens: int | None = None, max_cost_usd: float | None = None, price_table: Mapping[str, tuple[float, float]] | None = None, on_exceed: Literal["stop", "raise"] = "stop")` in `middleware/builtins.py`:
     - Track per-invocation / per-state usage safely (via middleware `state_schema` counters so checkpointed threads track accurately without cross-thread instance races!).
     - When limit is reached: `on_exceed="stop"` returns `JumpTo("end", messages=[AIMessage(...)])`; `on_exceed="raise"` raises `BudgetExceededError`.
   - Add `timeout_seconds: float | None = None` to `ToolGuard` (`tools/guard.py`) and `ToolGuardMiddleware` (`middleware/builtins.py`):
     - Async path uses Python 3.14 native `async with asyncio.timeout(timeout_seconds):` (retrying on `TimeoutError` per `max_retries`, converting to fallback or `ToolExecutionError`/`ToolMessage(status="error")`).
     - Sync path documents/implements clean timeout handling (e.g., `ThreadPoolExecutor` single-future `.result(timeout=timeout_seconds)` when `timeout_seconds is not None`).
3. **Token-Budget Memory (`memory/buffer.py`, `middleware/builtins.py`):**
   - Extend `ContextBuffer` and `AutoSummarizer` with optional `max_tokens: int | None = None` and pluggable `token_counter: Callable[[Sequence[BaseMessage]], int] | None = None` (defaulting to a fast, deterministic zero-dependency estimator that inspects message text + `tool_calls` JSON length, while allowing `model.get_num_tokens_from_messages` or `tiktoken` injection).
   - Maintain strict tool-call-pair integrity (`AIMessage(tool_calls=...)` + `ToolMessage`s never split).

### Milestone 2 (`v0.5.0`) — Provider Resilience, Typed Contracts & Long-Term State
*Goal: Survive provider outages/rate limits, guarantee typed LLM outputs, and support LangGraph v1 `Runtime` & `BaseStore`.*

1. **Model Fallback Cascade & Smart Routing (`models/` & `middleware/`):**
   - `resolve_model_chain(specs: Sequence[str | BaseChatModel], **kwargs)` returning a resilient chat runnable / fallback sequence across providers (`openai` -> `google_genai` -> `openrouter`) on transient HTTP/rate-limit/timeout failures.
   - `ModelRouterMiddleware(router: Callable[[ModelRequest], str | BaseChatModel | None])` enabling dynamic per-turn model switching (e.g., `DEFAULT_MODEL` for routine turns, escalating to `CAPABLE_MODEL` on complex states or after tool errors) via `request.override(model=...)`.
2. **Typed Structured Output with Self-Repair Loop (`response_format`):**
   - Support `response_format: type[BaseModel] | None = None` (plus `max_validation_retries: int = 2`) on `create_agent()` and `AgentBuilder`.
   - Validate final `AIMessage` against the Pydantic schema (storing validated output in `state["structured_response"]`); if validation fails, feed the concise Pydantic `ValidationError` back to the model for up to `max_validation_retries` self-repair turns (100% offline-testable with `FakeModel`).
3. **LangGraph v1 `Runtime` Context & `BaseStore` (`persistence.py`, `core/agent.py`, `core/loop.py`):**
   - Forward `store: BaseStore | None = None` and `context_schema: type[Any] | None = None` through `AgentBuilder` and `create_agent()` into `StateGraph(..., context_schema=...)` and `.compile(checkpointer=..., store=...)`.
   - Add `store("memory" | "sqlite" | "postgres", ...)` and `managed_store` / `async_store` factories in `persistence.py` mirroring `checkpointer()` ergonomics.

### Milestone 3 (`v0.6.0` -> `v1.0.0`) — Offline CI Evals, Guarded MCP & Release Hardening
*Goal: Turn `langcomp`'s offline-first design into a standout CI quality gate and prepare `v1.0.0` stability.*

1. **Offline CI Eval & Trajectory Gate (`langcomp.evals`):**
   - Lightweight eval runner built directly on `FakeModel`, `TraceCollector`, and `run_and_snapshot`:
     - Assert tool-call trajectories (`exact`, `subset`, `ordered` tool names/args), max token/cost/latency budgets, and golden output invariants in `pytest` CI with zero live network calls.
2. **Guarded MCP Tool Adapter (`langcomp.tools.mcp`):**
   - Lazy optional extra (`langcomp[mcp]`) wrapping MCP server tools with `ToolGuard` (timeouts + retries) and `ApprovalGate` (HITL) out of the box.
3. **`v1.0.0` Release Polish:**
   - Resolve the 3 minor non-blocking items from Section 4.8.
   - Add `CHANGELOG.md`, `SECURITY.md`, semantic versioning stability guarantees, and PyPI trusted-publishing workflow (`uv build` + release tag check).

---

## 7. Incoming AI Agent Onboarding & Execution Playbook

When starting a new session on this repository:

1. **Read First:** Read `AGENTS.md` and this file (`docs/ARCHITECTURE_AND_ROADMAP.md`). Do not guess existing signatures—read the target module before editing.
2. **Verify Baseline:** Run:
   ```powershell
   uv run python -V
   uv run ruff check src tests examples
   uv run mypy src
   uv run pytest -v --cov=langcomp --cov-report=term-missing --cov-fail-under=92 -W error::RuntimeWarning
   ```
3. **Verify LangChain/LangGraph APIs:** Before changing any `langchain-core` / `langgraph` / `deepagents` call, verify the exact current signature against installed versions or official LangChain docs.
4. **Follow Strict TDD (Red -> Green):**
   - Write failing tests first (both sync and async where applicable, 100% offline with `FakeModel`).
   - Run `pytest` to confirm Red failure before implementing production code.
   - Never weaken, skip, or delete existing test assertions unless a spec explicitly changes behavior (and document why).
5. **Mandatory Verification Ladder Before Completion:**
   - `uv run ruff check src tests examples` (0 errors)
   - `uv run mypy src` (0 issues)
   - `uv run pytest -v --cov=langcomp --cov-report=term-missing --cov-fail-under=92 -W error::RuntimeWarning` (100% pass, 0 warnings, `>= 92%` coverage)
   - Run all offline examples in `examples/*.py`
   - Review `git diff` and `git status --short` before committing atomically.

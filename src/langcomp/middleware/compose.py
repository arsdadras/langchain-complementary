"""Onion composition helpers for chaining sync and async middleware wrap hooks."""

from __future__ import annotations

import functools
from collections.abc import Awaitable, Callable, Sequence

from langcomp.errors import ConfigurationError
from langcomp.middleware.base import AgentMiddleware
from langcomp.middleware.types import (
    AsyncModelHandler,
    AsyncToolHandler,
    ModelHandler,
    ToolHandler,
)


def normalize_middleware(item: AgentMiddleware) -> AgentMiddleware:
    """Validate that an input is an :class:`AgentMiddleware` instance."""
    if isinstance(item, AgentMiddleware):
        return item
    raise TypeError(
        f"Expected AgentMiddleware instance or langcomp hook decorator, got {type(item).__name__}"
    )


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

        mw_name = getattr(mw, "__name__", type(mw).__name__)

        async def _unsupported_sync_wrapper(request: ReqT) -> RespT:
            del request
            raise ConfigurationError(
                f"Sync-only middleware hook {sync_hook_name!r} on {mw_name!r} cannot safely wrap async "
                f"execution without thread-pool deadlock risk; implement {async_hook_name!r} "
                f"(or decorate an 'async def' hook) for ainvoke()/astream()."
            )

        return _unsupported_sync_wrapper

    return functools.reduce(_wrap, reversed(active), core_handler)


def compose_model_wrappers(
    middlewares: Sequence[AgentMiddleware],
    core_handler: ModelHandler,
) -> ModelHandler:
    """Compose ``wrap_model_call`` hooks into a nested sync onion callable.

    The first middleware in ``middlewares`` becomes the outermost wrapper:
    ``M1(M2(...(core_handler)...))``.
    """
    return _compose_sync_wrappers(middlewares, "wrap_model_call", core_handler)


def compose_async_model_wrappers(
    middlewares: Sequence[AgentMiddleware],
    core_handler: AsyncModelHandler,
) -> AsyncModelHandler:
    """Compose ``awrap_model_call`` hooks into a nested async onion callable.

    Sync-only ``wrap_model_call`` hooks fail fast with :class:`ConfigurationError`.
    """
    return _compose_async_wrappers(
        middlewares, "wrap_model_call", "awrap_model_call", core_handler
    )


def compose_tool_wrappers(
    middlewares: Sequence[AgentMiddleware],
    core_handler: ToolHandler,
) -> ToolHandler:
    """Compose ``wrap_tool_call`` hooks into a nested sync onion callable.

    The first middleware in ``middlewares`` becomes the outermost wrapper:
    ``M1(M2(...(core_handler)...))``.
    """
    return _compose_sync_wrappers(middlewares, "wrap_tool_call", core_handler)


def compose_async_tool_wrappers(
    middlewares: Sequence[AgentMiddleware],
    core_handler: AsyncToolHandler,
) -> AsyncToolHandler:
    """Compose ``awrap_tool_call`` hooks into a nested async onion callable.

    Sync-only ``wrap_tool_call`` hooks fail fast with :class:`ConfigurationError`.
    """
    return _compose_async_wrappers(
        middlewares, "wrap_tool_call", "awrap_tool_call", core_handler
    )


__all__ = [
    "compose_async_model_wrappers",
    "compose_async_tool_wrappers",
    "compose_model_wrappers",
    "compose_tool_wrappers",
    "normalize_middleware",
]

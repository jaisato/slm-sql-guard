"""FastAPI serving layer with async Dynamic Request Pooling (Micro-Batching)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from slm_sql_guard.serving.batcher import DynamicBatcher, PooledBatchStats, PooledItemResult

if TYPE_CHECKING:
    from slm_sql_guard.serving.app import create_app, get_asgi_app

__all__ = [
    "DynamicBatcher",
    "PooledBatchStats",
    "PooledItemResult",
    "create_app",
    "get_asgi_app",
]


def __getattr__(name: str) -> Any:
    if name in ("create_app", "get_asgi_app"):
        from slm_sql_guard.serving import app

        return getattr(app, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)

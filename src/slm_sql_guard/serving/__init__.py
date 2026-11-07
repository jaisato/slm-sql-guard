"""FastAPI serving layer with async Dynamic Request Pooling (Micro-Batching)."""

from slm_sql_guard.serving.app import create_app, get_asgi_app
from slm_sql_guard.serving.batcher import DynamicBatcher, PooledBatchStats, PooledItemResult

__all__ = [
    "DynamicBatcher",
    "PooledBatchStats",
    "PooledItemResult",
    "create_app",
    "get_asgi_app",
]

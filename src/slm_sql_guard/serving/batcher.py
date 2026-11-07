"""Asynchronous Dynamic Request Pooler (Micro-Batching) for low-p95 SLM inference."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections import deque
from collections.abc import Callable

import numpy as np
from pydantic import BaseModel


class PooledItemResult(BaseModel):
    """Metadata attached to an individual item processed inside a pooled micro-batch."""

    batch_size_served: int
    queue_wait_ms: float
    total_latency_ms: float


class PooledBatchStats(BaseModel):
    """Live telemetry for the Dynamic Request Pooler."""

    total_requests: int
    total_batches: int
    avg_batch_size: float
    max_observed_batch_size: int
    p50_queue_wait_ms: float
    p95_queue_wait_ms: float
    p50_total_latency_ms: float
    p95_total_latency_ms: float


class _QueueEnvelope[TIn, TOut]:
    def __init__(
        self,
        payload: TIn,
        enqueued_at: float,
        future: asyncio.Future[tuple[TOut, PooledItemResult]],
    ) -> None:
        self.payload = payload
        self.enqueued_at = enqueued_at
        self.future = future


class DynamicBatcher[TIn, TOut]:
    """Groups concurrent incoming requests within `max_wait_ms` up to `max_batch_size`."""

    def __init__(
        self,
        batch_fn: Callable[[list[TIn]], list[TOut]],
        *,
        max_batch_size: int = 8,
        max_wait_ms: float = 15.0,
        history_window: int = 2048,
    ) -> None:
        self._batch_fn = batch_fn
        self.max_batch_size = max(1, max_batch_size)
        self.max_wait_ms = max(0.5, max_wait_ms)
        self._queue: asyncio.Queue[_QueueEnvelope[TIn, TOut]] = asyncio.Queue()
        self._worker_task: asyncio.Task[None] | None = None
        self._running = False

        self._total_requests = 0
        self._total_batches = 0
        self._max_observed_batch = 0
        self._queue_waits: deque[float] = deque(maxlen=history_window)
        self._total_latencies: deque[float] = deque(maxlen=history_window)

    async def start(self) -> None:
        """Start background micro-batch consumer task."""
        if self._running:
            return
        self._running = True
        self._worker_task = asyncio.create_task(self._drain_loop())

    async def stop(self) -> None:
        """Gracefully stop the background micro-batch consumer task."""
        self._running = False
        if self._worker_task is not None:
            self._worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker_task
            self._worker_task = None

    async def submit(self, item: TIn) -> tuple[TOut, PooledItemResult]:
        """Enqueue a single request and await its pooled batch execution result."""
        if not self._running:
            await self.start()
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[tuple[TOut, PooledItemResult]] = loop.create_future()
        envelope = _QueueEnvelope(item, time.perf_counter(), fut)
        await self._queue.put(envelope)
        return await fut

    async def _drain_loop(self) -> None:
        wait_s = self.max_wait_ms / 1000.0
        while self._running:
            first = await self._queue.get()
            batch: list[_QueueEnvelope[TIn, TOut]] = [first]
            deadline = time.perf_counter() + wait_s

            while len(batch) < self.max_batch_size:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                try:
                    nxt = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                    batch.append(nxt)
                except TimeoutError:
                    break

            dispatch_started = time.perf_counter()
            inputs = [env.payload for env in batch]
            try:
                outputs = await asyncio.to_thread(self._batch_fn, inputs)
            except Exception as exc:
                for env in batch:
                    if not env.future.done():
                        env.future.set_exception(exc)
                continue

            finished = time.perf_counter()
            b_size = len(batch)
            self._total_batches += 1
            self._total_requests += b_size
            self._max_observed_batch = max(self._max_observed_batch, b_size)

            for env, out in zip(batch, outputs, strict=True):
                q_wait = round((dispatch_started - env.enqueued_at) * 1000.0, 3)
                tot_lat = round((finished - env.enqueued_at) * 1000.0, 3)
                self._queue_waits.append(q_wait)
                self._total_latencies.append(tot_lat)
                meta = PooledItemResult(
                    batch_size_served=b_size,
                    queue_wait_ms=q_wait,
                    total_latency_ms=tot_lat,
                )
                if not env.future.done():
                    env.future.set_result((out, meta))

    def stats(self) -> PooledBatchStats:
        """Compute current p50/p95 queue wait and end-to-end batching statistics."""
        q_arr = np.array(self._queue_waits if self._queue_waits else [0.0], dtype=np.float64)
        t_arr = np.array(
            self._total_latencies if self._total_latencies else [0.0], dtype=np.float64
        )
        avg_b = (
            round(self._total_requests / float(self._total_batches), 2)
            if self._total_batches > 0
            else 0.0
        )
        return PooledBatchStats(
            total_requests=self._total_requests,
            total_batches=self._total_batches,
            avg_batch_size=avg_b,
            max_observed_batch_size=self._max_observed_batch,
            p50_queue_wait_ms=round(float(np.percentile(q_arr, 50)), 3),
            p95_queue_wait_ms=round(float(np.percentile(q_arr, 95)), 3),
            p50_total_latency_ms=round(float(np.percentile(t_arr, 50)), 3),
            p95_total_latency_ms=round(float(np.percentile(t_arr, 95)), 3),
        )

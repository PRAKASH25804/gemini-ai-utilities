"""Small in-memory cache for LLM responses.

Repeated prompts (e.g. re-running the same study-plan request in CampusAI)
cost time and API quota. This cache keys entries by a hash of the model,
prompt and generation parameters, expires them after a TTL, and evicts the
least-recently-used entry once ``max_size`` is reached.

It is deliberately dependency-free and single-process: use it for demos and
small services, not as a shared cache across workers.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from typing import Any, Callable


def make_cache_key(model: str, prompt: str, params: dict[str, Any] | None = None) -> str:
    """Return a stable key for a model/prompt/parameter combination.

    Parameter order does not matter, so ``{"a": 1, "b": 2}`` and
    ``{"b": 2, "a": 1}`` produce the same key.
    """
    payload = json.dumps(
        {"model": model, "prompt": prompt, "params": params or {}},
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class LLMResponseCache:
    """TTL + LRU cache for model responses."""

    def __init__(
        self,
        max_size: int = 128,
        ttl_seconds: float = 3600,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_size < 1:
            raise ValueError("max_size must be at least 1")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._entries: OrderedDict[str, tuple[float, Any]] = OrderedDict()

    def get(self, key: str) -> Any | None:
        """Return the cached value, or ``None`` on a miss/expiry."""
        entry = self._entries.get(key)
        if entry is None:
            return None
        stored_at, value = entry
        if self._clock() - stored_at >= self.ttl_seconds:
            del self._entries[key]
            return None
        self._entries.move_to_end(key)  # mark as recently used
        return value

    def set(self, key: str, value: Any) -> None:
        """Store ``value`` under ``key``, evicting LRU entries as needed."""
        self._entries[key] = (self._clock(), value)
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_size:
            self._entries.popitem(last=False)

    def get_or_compute(self, key: str, compute: Callable[[], Any]) -> Any:
        """Return the cached value, computing and caching it on a miss.

        ``None`` results are not cached, so a failed/empty model response
        is retried on the next call instead of being served repeatedly.
        """
        cached = self.get(key)
        if cached is not None:
            return cached
        value = compute()
        if value is not None:
            self.set(key, value)
        return value

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()

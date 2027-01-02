"""Tests for llm_cache. Run with: python -m pytest test_llm_cache.py
(or plain: python test_llm_cache.py)"""

from llm_cache import LLMResponseCache, make_cache_key


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_key_is_stable_and_param_order_independent():
    a = make_cache_key("gemini-2.0-flash", "Explain recursion", {"temperature": 0.2, "top_p": 0.9})
    b = make_cache_key("gemini-2.0-flash", "Explain recursion", {"top_p": 0.9, "temperature": 0.2})
    assert a == b
    assert a != make_cache_key("gemini-2.0-flash", "Explain iteration", {"temperature": 0.2})


def test_get_set_and_miss():
    cache = LLMResponseCache()
    assert cache.get("missing") is None
    cache.set("k", "answer")
    assert cache.get("k") == "answer"
    assert len(cache) == 1


def test_ttl_expiry():
    clock = FakeClock()
    cache = LLMResponseCache(ttl_seconds=60, clock=clock)
    cache.set("k", "answer")
    clock.now = 59
    assert cache.get("k") == "answer"
    clock.now = 60
    assert cache.get("k") is None
    assert len(cache) == 0


def test_lru_eviction():
    cache = LLMResponseCache(max_size=2)
    cache.set("a", 1)
    cache.set("b", 2)
    assert cache.get("a") == 1  # 'a' now most recently used
    cache.set("c", 3)  # evicts 'b', the least recently used
    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3


def test_get_or_compute_caches_and_skips_none():
    cache = LLMResponseCache()
    calls = []
    compute = lambda: calls.append(1) or "computed"
    assert cache.get_or_compute("k", compute) == "computed"
    assert cache.get_or_compute("k", compute) == "computed"
    assert len(calls) == 1  # second call served from cache
    assert cache.get_or_compute("empty", lambda: None) is None
    assert cache.get("empty") is None  # None is never cached


def test_invalid_arguments():
    for kwargs in ({"max_size": 0}, {"ttl_seconds": 0}):
        try:
            LLMResponseCache(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {kwargs}")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("All llm_cache tests passed.")

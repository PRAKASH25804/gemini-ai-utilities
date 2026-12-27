"""Exponential-backoff retry for LLM API calls."""
import time


def with_retry(fn, attempts=4, base_delay=1.0, max_delay=16.0):
    """Call fn(), retrying transient failures with exponential backoff."""
    delay = base_delay
    last_error = None
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:  # network / rate-limit / 5xx
            last_error = exc
            if attempt == attempts - 1:
                break
            time.sleep(min(delay, max_delay))
            delay *= 2
    raise last_error

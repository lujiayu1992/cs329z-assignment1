import threading
import time
from openai import RateLimitError

_RATE_LOCK = threading.Lock()
_NEXT_REQUEST_AT = 0.0
MIN_INTERVAL_S = 4.0  # <= 15 requests/min, safely under OpenRouter's 20 RPM limit


def _wait_for_slot() -> None:
    """Reserve the next 4-second slot across all threads, then sleep outside the lock."""
    global _NEXT_REQUEST_AT
    with _RATE_LOCK:
        now = time.monotonic()
        scheduled = max(now, _NEXT_REQUEST_AT)
        _NEXT_REQUEST_AT = scheduled + MIN_INTERVAL_S
        wait = scheduled - now
    if wait > 0:
        time.sleep(wait)

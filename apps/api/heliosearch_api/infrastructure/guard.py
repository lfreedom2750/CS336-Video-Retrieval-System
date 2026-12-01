"""Bounded external calls (AGENTS.md: every outside call has a timeout and a bounded retry).

`call_with_timeout` runs the call in a worker thread and waits at most `timeout_s`. A timeout is
not retried (the latency budget is spent); other errors are retried up to `retries` times. Every
failure becomes GatewayError(service, error_type) - the SDK message (URLs, keys) is never kept.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import TypeVar

from heliosearch_core.domain.errors import GatewayError

T = TypeVar("T")
log = logging.getLogger(__name__)
_POOL = ThreadPoolExecutor(max_workers=16, thread_name_prefix="helio-outbound")


def call_with_timeout(service: str, fn: Callable[[], T], timeout_s: float, retries: int = 1) -> T:
    attempt = 0
    while True:
        future = _POOL.submit(fn)
        try:
            return future.result(timeout=timeout_s)
        except FutureTimeout:
            future.cancel()
            log.warning("outbound.timeout", extra={"service": service, "timeout_s": timeout_s})
            raise GatewayError(service, "TimeoutError") from None
        except GatewayError:
            raise
        except Exception as exc:  # noqa: BLE001 - any SDK error becomes GatewayError (no SDK text)
            attempt += 1
            log.warning(
                "outbound.error",
                extra={"service": service, "error_type": type(exc).__name__, "attempt": attempt},
            )
            if attempt > retries:
                raise GatewayError(service, type(exc).__name__) from None

"""Shared HTTP behaviour for the ingesters: timeouts, redirects and rate-limit back-off."""

import time
from collections.abc import Callable

import httpx

RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})


def make_client(transport: httpx.BaseTransport | None = None) -> httpx.Client:
    """Client used by every ingester. Tests pass a mock transport."""
    return httpx.Client(timeout=30.0, follow_redirects=True, transport=transport)


def get_with_retry(
    client: httpx.Client,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    params: dict[str, str] | None = None,
    max_attempts: int = 5,
    sleep: Callable[[float], None] = time.sleep,
) -> httpx.Response:
    """GET a URL, waiting and retrying on rate limits and server errors.

    Waits for the server's Retry-After value when it sends one, otherwise backs off
    exponentially (2, 4, 8... seconds). Raises httpx.HTTPStatusError on any other
    error status, or when the last attempt still fails.
    """
    attempt = 1
    while True:
        response = client.get(url, headers=headers, params=params)
        if response.status_code not in RETRY_STATUSES or attempt >= max_attempts:
            response.raise_for_status()
            return response
        retry_after = response.headers.get("Retry-After", "")
        sleep(float(retry_after) if retry_after.isdigit() else 2.0**attempt)
        attempt += 1

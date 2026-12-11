import httpx
import pytest

from bayes_football.ingest.http import get_with_retry, make_client


def client_returning(*responses: httpx.Response) -> tuple[httpx.Client, list[httpx.Request]]:
    """A client whose transport replays the given responses in order and records requests."""
    queue = list(responses)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return queue.pop(0)

    return make_client(httpx.MockTransport(handler)), seen


def test_retries_after_rate_limit_using_retry_after_header() -> None:
    client, seen = client_returning(
        httpx.Response(429, headers={"Retry-After": "7"}), httpx.Response(200, text="ok")
    )
    waits: list[float] = []

    response = get_with_retry(client, "https://example.test/data", sleep=waits.append)

    assert response.text == "ok"
    assert len(seen) == 2
    assert waits == [7.0]


def test_backs_off_exponentially_without_retry_after() -> None:
    client, _ = client_returning(
        httpx.Response(503), httpx.Response(503), httpx.Response(200, text="ok")
    )
    waits: list[float] = []

    get_with_retry(client, "https://example.test/data", sleep=waits.append)

    assert waits == [2.0, 4.0]


def test_gives_up_after_max_attempts() -> None:
    client, seen = client_returning(*[httpx.Response(429) for _ in range(3)])

    with pytest.raises(httpx.HTTPStatusError):
        get_with_retry(client, "https://example.test/data", max_attempts=3, sleep=lambda _: None)
    assert len(seen) == 3


def test_does_not_retry_client_errors() -> None:
    client, seen = client_returning(httpx.Response(404))

    with pytest.raises(httpx.HTTPStatusError):
        get_with_retry(client, "https://example.test/data", sleep=lambda _: None)
    assert len(seen) == 1

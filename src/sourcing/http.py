"""Rate-limited HTTP client for public portals.

Government portals are not API contracts: requests are spaced to the
descriptor's rate (default 0.5 req/s) and transient failures back off
exponentially (2**attempt seconds).
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

USER_AGENT = "audit-rag-sourcing/1.0 (+public legal corpus harvester)"
RETRY_STATUS = {429, 500, 502, 503, 504}


class SourceUnavailableError(RuntimeError):
    """The source kept failing after retries."""


class PoliteClient:
    def __init__(
        self,
        rate_limit_rps: float = 0.5,
        *,
        max_retries: int = 3,
        timeout_s: float = 60.0,
        max_bytes: int = 50 * 1024 * 1024,
        client: Optional[httpx.AsyncClient] = None,
        sleep=asyncio.sleep,
    ) -> None:
        self.min_interval = 1.0 / rate_limit_rps if rate_limit_rps > 0 else 0.0
        self.max_retries = max_retries
        self.max_bytes = max_bytes
        self._client = client or httpx.AsyncClient(
            timeout=timeout_s,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT},
        )
        self._sleep = sleep
        self._last_request = 0.0
        self.requests_made = 0

    async def close(self) -> None:
        await self._client.aclose()

    async def _wait_turn(self) -> None:
        wait = self._last_request + self.min_interval - time.monotonic()
        if wait > 0:
            await self._sleep(wait)
        self._last_request = time.monotonic()

    async def _get(self, url: str) -> httpx.Response:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            await self._wait_turn()
            self.requests_made += 1
            try:
                response = await self._client.get(url)
                if response.status_code in RETRY_STATUS:
                    raise httpx.HTTPStatusError(
                        f"retryable status {response.status_code}",
                        request=response.request,
                        response=response,
                    )
                response.raise_for_status()
                return response
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status is not None and status not in RETRY_STATUS:
                    raise SourceUnavailableError(f"GET {url} -> {status}") from exc
                last_error = exc
                if attempt < self.max_retries:
                    backoff = 2**attempt
                    logger.warning("GET %s failed (%s); retrying in %ss", url, exc, backoff)
                    await self._sleep(backoff)
        raise SourceUnavailableError(f"GET {url} failed after retries: {last_error}")

    async def get_text(self, url: str) -> str:
        return (await self._get(url)).text

    async def get_bytes(self, url: str) -> bytes:
        response = await self._get(url)
        if len(response.content) > self.max_bytes:
            raise SourceUnavailableError(f"{url} is larger than {self.max_bytes} bytes")
        return response.content

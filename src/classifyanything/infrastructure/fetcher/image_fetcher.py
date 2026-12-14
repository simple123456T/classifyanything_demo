"""High-performance async image fetcher with HTTP/2 keep-alive pool and local-file fast-path."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx

from classifyanything.core.config import FetcherConfig, SecurityConfig
from classifyanything.core.exceptions import (
    ImageFetchError,
    ImageFetchTimeoutError,
    ImageTooLargeError,
)
from classifyanything.infrastructure.fetcher.ssrf_guard import SSRFGuard
from classifyanything.infrastructure.fetcher.url_rewriter import URLRewriter


class HybridImageFetcher:
    """Fetches image bytes via local-file fast path or persistent HTTP/2 connection pool."""

    def __init__(
        self,
        fetcher_cfg: FetcherConfig,
        security_cfg: SecurityConfig,
    ) -> None:
        self.fetcher_cfg = fetcher_cfg
        self.max_image_bytes = security_cfg.max_image_bytes
        self.rewriter = URLRewriter(fetcher_cfg.rewrite_rules)
        self.ssrf_guard = SSRFGuard(security_cfg)

        timeout = httpx.Timeout(
            connect=fetcher_cfg.connect_timeout_sec,
            read=fetcher_cfg.read_timeout_sec,
            write=fetcher_cfg.connect_timeout_sec,
            pool=fetcher_cfg.connect_timeout_sec,
        )
        limits = httpx.Limits(
            max_connections=fetcher_cfg.max_connections,
            max_keepalive_connections=fetcher_cfg.max_keepalive_connections,
            keepalive_expiry=fetcher_cfg.keepalive_expiry_sec,
        )
        self._client = httpx.AsyncClient(
            http2=fetcher_cfg.http2,
            trust_env=fetcher_cfg.trust_env,
            timeout=timeout,
            limits=limits,
            follow_redirects=fetcher_cfg.max_redirects > 0,
            max_redirects=fetcher_cfg.max_redirects,
            headers={"User-Agent": "ClassifyAnything/1.0"},
        )

    def _read_local_sync(self, path_str: str) -> bytes:
        path = Path(path_str)
        if not path.is_file():
            raise ImageFetchError(f"Local image file not found: {path}")
        size = path.stat().st_size
        if size > self.max_image_bytes:
            raise ImageTooLargeError(
                f"Local image size {size} exceeds limit {self.max_image_bytes} bytes"
            )
        return path.read_bytes()

    async def fetch(self, url: str) -> tuple[bytes, str]:
        """Fetch raw image bytes from rewritten local file or HTTP(S) URL."""
        resolved = self.rewriter.resolve(url)

        if resolved.mode == "local_file":
            data = await asyncio.to_thread(self._read_local_sync, resolved.target)
            return data, "local_file"

        self.ssrf_guard.validate_url(resolved.target)

        try:
            async with self._client.stream("GET", resolved.target) as resp:
                if resp.status_code >= 400:
                    raise ImageFetchError(
                        f"Upstream HTTP {resp.status_code} fetching image URL",
                        detail={"status_code": resp.status_code, "url": resolved.target},
                    )
                content_len = resp.headers.get("content-length")
                if content_len and content_len.isdigit():
                    if int(content_len) > self.max_image_bytes:
                        raise ImageTooLargeError(
                            f"Content-Length {content_len} exceeds limit {self.max_image_bytes}"
                        )
                    # Fast path: single buffered read avoids Python per-chunk overhead
                    return await resp.aread(), "http"

                chunks: list[bytes] = []
                total = 0
                async for chunk in resp.aiter_bytes(chunk_size=262144):
                    total += len(chunk)
                    if total > self.max_image_bytes:
                        raise ImageTooLargeError(
                            f"Streamed image exceeded limit {self.max_image_bytes} bytes"
                        )
                    chunks.append(chunk)
                return b"".join(chunks), "http"
        except (ImageFetchError, ImageTooLargeError, ImageFetchTimeoutError):
            raise
        except httpx.TimeoutException as exc:
            raise ImageFetchTimeoutError(
                f"Timed out fetching image URL: {exc}",
                detail={"url": resolved.target},
            ) from exc
        except httpx.HTTPError as exc:
            raise ImageFetchError(
                f"HTTP error fetching image URL: {exc}",
                detail={"url": resolved.target},
            ) from exc

    async def close(self) -> None:
        await self._client.aclose()

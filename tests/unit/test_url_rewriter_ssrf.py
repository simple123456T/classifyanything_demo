"""Unit tests for URL fast-path rewriter and SSRF security guard."""

from __future__ import annotations

import pytest

from classifyanything.core.config import SecurityConfig, URLRewriteRule
from classifyanything.core.exceptions import SSRFBlockedError, ValidationError
from classifyanything.infrastructure.fetcher.ssrf_guard import SSRFGuard
from classifyanything.infrastructure.fetcher.url_rewriter import URLRewriter


def test_url_rewriter_local_mount_and_oss_thumbnail() -> None:
    rules = [
        URLRewriteRule(
            name="local-nas",
            pattern=r"^https://img\.corp\.local/uploads/(.+)$",
            replacement=r"E:/data/uploads/\1",
            mode="local_file",
        ),
        URLRewriteRule(
            name="oss-thumb",
            pattern=r"^(https?://[^/]+\.aliyuncs\.com/[^?]+)$",
            replacement=r"\1?x-oss-process=image/resize,m_lfit,w_512/format,jpg",
            mode="http",
        ),
    ]
    rw = URLRewriter(rules)

    r1 = rw.resolve("https://img.corp.local/uploads/2026/a.pic")
    assert r1.mode == "local_file"
    assert r1.target == "E:/data/uploads/2026/a.pic"

    r2 = rw.resolve("https://bucket.oss-cn-hangzhou.aliyuncs.com/dir/pic.png")
    assert r2.mode == "http"
    assert "x-oss-process=image/resize" in r2.target

    r3 = rw.resolve("file:///E:/my_proj/test.jpg")
    assert r3.mode == "local_file"
    assert r3.target == "E:/my_proj/test.jpg"


def test_ssrf_guard_blocks_metadata_and_enforces_allowlist() -> None:
    guard = SSRFGuard(
        SecurityConfig(
            ssrf_enabled=True,
            ssrf_allow_loopback=True,
            ssrf_allow_private_nets=True,
        )
    )
    # Cloud metadata endpoint MUST always be blocked
    with pytest.raises(SSRFBlockedError):
        guard.validate_url("http://169.254.169.254/latest/meta-data/")

    # Loopback allowed when configured (local test server / same-host MinIO)
    guard.validate_url("http://127.0.0.1:18080/images/a.jpg")

    # Unsupported scheme rejected
    with pytest.raises(ValidationError):
        guard.validate_url("ftp://example.com/a.jpg")

    # Strict allowlist blocks non-listed hosts
    strict = SSRFGuard(
        SecurityConfig(
            ssrf_enabled=True,
            ssrf_allow_loopback=False,
            ssrf_allowed_domains=["cdn.trusted.com"],
        )
    )
    with pytest.raises(SSRFBlockedError):
        strict.validate_url("http://127.0.0.1:8000/img.jpg")

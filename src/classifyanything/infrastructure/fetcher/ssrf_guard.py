"""SSRF security guard with hostname allowlist, IP CIDR blocklist, and cached DNS checks."""

from __future__ import annotations

import ipaddress
import socket
import time
from urllib.parse import urlparse

from classifyanything.core.config import SecurityConfig
from classifyanything.core.exceptions import SSRFBlockedError, ValidationError


class SSRFGuard:
    """Validates remote HTTP/HTTPS URLs against SSRF and cloud metadata exfiltration."""

    def __init__(self, config: SecurityConfig, dns_cache_ttl_sec: float = 300.0) -> None:
        self.enabled = config.ssrf_enabled
        self.allow_loopback = config.ssrf_allow_loopback
        self.allow_private_nets = config.ssrf_allow_private_nets
        self.allowed_domains = {d.lower().strip() for d in config.ssrf_allowed_domains if d.strip()}
        self.blocked_networks = [
            ipaddress.ip_network(cidr, strict=False) for cidr in config.ssrf_blocked_cidrs
        ]
        self._dns_cache_ttl = dns_cache_ttl_sec
        self._dns_cache: dict[str, tuple[float, list[str]]] = {}

    def _resolve_ips(self, hostname: str) -> list[str]:
        now = time.monotonic()
        cached = self._dns_cache.get(hostname)
        if cached and now - cached[0] < self._dns_cache_ttl:
            return cached[1]
        try:
            infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
            ips = list({info[4][0] for info in infos})
        except socket.gaierror as exc:
            raise SSRFBlockedError(f"DNS resolution failed for host '{hostname}'") from exc
        self._dns_cache[hostname] = (now, ips)
        return ips

    def _validate_ip(self, ip_str: str) -> None:
        ip = ipaddress.ip_address(ip_str)
        for net in self.blocked_networks:
            if ip in net:
                raise SSRFBlockedError(f"Target IP {ip_str} falls into blocked network {net}")
        if ip.is_loopback and not self.allow_loopback:
            raise SSRFBlockedError(f"Loopback target IP {ip_str} is disallowed")
        if ip.is_private and not ip.is_loopback and not self.allow_private_nets:
            raise SSRFBlockedError(f"Private network target IP {ip_str} is disallowed")
        if ip.is_link_local or ip.is_multicast or ip.is_unspecified:
            raise SSRFBlockedError(f"Restricted target IP {ip_str} is disallowed")

    def validate_url(self, url: str) -> None:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            raise ValidationError(f"Unsupported URL scheme '{parsed.scheme}'; expected http/https")
        hostname = (parsed.hostname or "").lower()
        if not hostname:
            raise ValidationError("URL is missing hostname")

        if not self.enabled:
            return

        if self.allowed_domains:
            matched = any(
                hostname == dom or hostname.endswith(f".{dom}") for dom in self.allowed_domains
            )
            if not matched:
                raise SSRFBlockedError(f"Host '{hostname}' is not in SSRF domain allowlist")

        # Direct IP literal or DNS resolution
        try:
            ipaddress.ip_address(hostname)
            self._validate_ip(hostname)
            return
        except ValueError:
            pass

        for ip_str in self._resolve_ips(hostname):
            self._validate_ip(ip_str)

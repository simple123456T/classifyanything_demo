"""Regex-based URL fast-path rewriter (local NAS mount / intranet VIP / OSS thumbnail)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from classifyanything.core.config import URLRewriteRule


@dataclass(frozen=True, slots=True)
class ResolvedTarget:
    target: str
    mode: str  # "http" | "local_file"
    rule_name: str | None = None


class URLRewriter:
    """Applies ordered regex rewrite rules before fetching a URL."""

    def __init__(self, rules: list[URLRewriteRule] | None = None) -> None:
        self._compiled: list[tuple[URLRewriteRule, re.Pattern[str]]] = [
            (rule, re.compile(rule.pattern)) for rule in (rules or [])
        ]

    def resolve(self, url: str) -> ResolvedTarget:
        """Resolve incoming URL to either a rewritten HTTP URL or a direct local file path."""
        cleaned = url.strip()
        if cleaned.startswith("file://"):
            # Handle file:///E:/... or file:///mnt/...
            local = cleaned[7:]
            if len(local) >= 3 and local[0] == "/" and local[2] == ":":
                local = local[1:]
            return ResolvedTarget(target=local, mode="local_file", rule_name="file_scheme")

        for rule, pattern in self._compiled:
            if pattern.search(cleaned):
                rewritten = pattern.sub(rule.replacement, cleaned)
                return ResolvedTarget(target=rewritten, mode=rule.mode, rule_name=rule.name)

        return ResolvedTarget(target=cleaned, mode="http", rule_name=None)

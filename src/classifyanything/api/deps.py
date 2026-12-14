"""Application service container, FastAPI DI provider, and live GPU/CPU runtime switcher."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

from fastapi import Request

from classifyanything.application.batch_scheduler import AdaptiveBatchScheduler
from classifyanything.application.classification_svc import ClassificationService
from classifyanything.application.taxonomy_svc import TaxonomyService
from classifyanything.core.config import Settings
from classifyanything.core.exceptions import ValidationError
from classifyanything.core.logging import get_logger
from classifyanything.domain.ports import (
    CachePort,
    ImageFetcherPort,
    TaxonomyRepositoryPort,
    TextEnginePort,
    VisionEnginePort,
)
from classifyanything.infrastructure.inference.factory import build_vision_engine

logger = get_logger(__name__)


@dataclass
class ServiceContainer:
    settings: Settings
    vision_engine: VisionEnginePort
    text_engine: TextEnginePort
    scheduler: AdaptiveBatchScheduler
    fetcher: ImageFetcherPort
    cache: CachePort
    repo: TaxonomyRepositoryPort
    taxonomy_svc: TaxonomyService
    classification_svc: ClassificationService
    warmup_ms: float = 0.0
    active_device: str = "cpu"
    available_devices: list[str] = field(default_factory=lambda: ["cpu"])
    vision_engine_cache: dict[str, VisionEnginePort] = field(default_factory=dict)
    switch_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    extra: dict[str, Any] | None = None

    def runtime_status(self, *, switch_ms: float = 0.0, cached: bool = True) -> dict[str, Any]:
        return {
            "active_device": self.active_device,
            "runtime_backend": self.vision_engine.backend_name,
            "text_backend": self.text_engine.backend_name,
            "compact_size": getattr(self.vision_engine, "compact_size", 0),
            "adaptive_multilabel": self.settings.classification.adaptive_multilabel,
            "fixed_roots_available": self.classification_svc.fixed_roots_available,
            "model_id": self.vision_engine.model_id,
            "available_devices": list(self.available_devices),
            "cuda_available": "cuda" in self.available_devices,
            "cuda_graph_active": bool(getattr(self.vision_engine, "cuda_graph_active", False)),
            "gpu_keepalive_active": self.scheduler.keepalive_active,
            "max_batch_size": self.scheduler.max_batch_size,
            "warmup_ms": round(self.warmup_ms, 2),
            "switch_ms": round(switch_ms, 2),
            "cached": cached,
        }

    async def switch_vision_device(self, target_device: str) -> dict[str, Any]:
        """Hot-switch active vision inference backend between 'cuda' (GPU) and 'cpu' (OpenVINO)."""
        normalized = target_device.lower().strip()
        if normalized == "gpu":
            normalized = "cuda"
        if normalized not in self.available_devices:
            raise ValidationError(
                f"Device '{target_device}' is not available on this host. "
                f"Available: {', '.join(self.available_devices)}"
            )

        async with self.switch_lock:
            if normalized == self.active_device:
                return self.runtime_status(switch_ms=0.0, cached=True)

            t0 = time.perf_counter()
            cached = normalized in self.vision_engine_cache
            if cached:
                new_engine = self.vision_engine_cache[normalized]
            else:
                loop = asyncio.get_running_loop()
                new_engine = await loop.run_in_executor(
                    None,
                    lambda: build_vision_engine(
                        self.settings,
                        device_override=normalized,
                        precision_override="auto",
                    ),
                )
                self.vision_engine_cache[normalized] = new_engine

            if normalized == "cuda":
                max_bs = max(8, self.settings.runtime.max_batch_size)
                max_wait_ms = 0.0
                max_conc = 1
                keepalive = True
                warmup_bs = [1, 4, 8] if not cached else [1]
            elif normalized == "cpu":
                max_bs = 1
                max_wait_ms = 0.0
                max_conc = max(1, self.settings.runtime.max_concurrent_inferences)
                keepalive = False
                warmup_bs = [1]
            else:
                max_bs = 1
                max_wait_ms = 0.0
                max_conc = 1
                keepalive = False
                warmup_bs = [1]

            self.classification_svc.set_vision_switching(True)
            try:
                warmup_ms = await self.scheduler.swap_engine(
                    new_engine,
                    max_batch_size=max_bs,
                    max_wait_ms=max_wait_ms,
                    max_concurrent_inferences=max_conc,
                    gpu_keepalive_enabled=keepalive,
                    warmup_batch_sizes=warmup_bs,
                    image_size=self.settings.image.target_size,
                )
                self.vision_engine = new_engine
                self.classification_svc.vision_engine = new_engine
                self.taxonomy_svc.vision_engine = new_engine
                self.active_device = normalized
                self.warmup_ms = warmup_ms
            finally:
                self.classification_svc.set_vision_switching(False)

            switch_ms = (time.perf_counter() - t0) * 1000.0
            logger.info(
                "vision_device_switched",
                active_device=self.active_device,
                backend=new_engine.backend_name,
                cached=cached,
                warmup_ms=round(warmup_ms, 2),
                switch_ms=round(switch_ms, 2),
                gpu_keepalive_active=self.scheduler.keepalive_active,
            )
            return self.runtime_status(switch_ms=switch_ms, cached=cached)


def get_container(request: Request) -> ServiceContainer:
    return request.app.state.container

"""Kubernetes liveness/readiness probes and Prometheus /metrics endpoint."""

from __future__ import annotations

import platform

from fastapi import APIRouter, Depends, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from classifyanything import __version__
from classifyanything.api.deps import ServiceContainer, get_container

router = APIRouter(tags=["Observability"])


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "alive", "version": __version__}


@router.get("/readyz")
async def readyz(container: ServiceContainer = Depends(get_container)) -> Response:
    ready = container.vision_engine.is_ready
    payload = {
        "status": "ready" if ready else "warming_up",
        "version": __version__,
        "model_id": container.vision_engine.model_id,
        "active_device": container.active_device,
        "available_devices": list(container.available_devices),
        "cuda_available": "cuda" in container.available_devices,
        "cuda_graph_active": bool(getattr(container.vision_engine, "cuda_graph_active", False)),
        "gpu_keepalive_active": container.scheduler.keepalive_active,
        "runtime_backend": container.vision_engine.backend_name,
        "text_backend": container.text_engine.backend_name,
        "compact_size": getattr(container.vision_engine, "compact_size", 0),
        "adaptive_multilabel": container.settings.classification.adaptive_multilabel,
        "fixed_roots_available": container.classification_svc.fixed_roots_available,
        "label_descriptions": True,
        "background_z": (container.settings.classification.background_z
                         if container.settings.classification.background_bank else None),
        "scoring_mode": container.vision_engine.scoring_mode,
        "warmup_ms": round(container.warmup_ms, 2),
        "max_batch_size": container.scheduler.max_batch_size,
        "host_os": platform.system(),
        "cache": container.cache.stats(),
    }
    return JSONResponse(status_code=200 if ready else 503, content=payload)


@router.get("/metrics")
async def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

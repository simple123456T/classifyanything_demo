"""Runtime control endpoints: inspect and hot-switch vision backend (GPU CUDA / CPU OpenVINO)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from classifyanything.api.deps import ServiceContainer, get_container

router = APIRouter(prefix="/v1/runtime", tags=["Runtime"])


class SwitchDeviceRequest(BaseModel):
    device: str = Field(
        ...,
        description="Target vision inference device: 'cuda' (or 'gpu') | 'cpu'",
        min_length=2,
        max_length=16,
    )


@router.get("/status")
async def get_runtime_status(
    container: ServiceContainer = Depends(get_container),
) -> dict[str, Any]:
    """Return active vision backend, available devices, CUDA Graph, and GPU keep-alive status."""
    return container.runtime_status()


@router.post("/device")
async def switch_runtime_device(
    body: SwitchDeviceRequest,
    container: ServiceContainer = Depends(get_container),
) -> dict[str, Any]:
    """Hot-switch vision inference engine between GPU (CUDA Graph FP16) and CPU (OpenVINO INT8)."""
    return await container.switch_vision_device(body.device)

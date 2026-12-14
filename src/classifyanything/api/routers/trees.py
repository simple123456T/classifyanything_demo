"""Opt-in V1 tree endpoints; workspace keys are local bearer capabilities, never URL parameters."""

from __future__ import annotations

import asyncio
import hashlib
from typing import Annotated

from fastapi import APIRouter, Depends, Form, Header, Path, Request, UploadFile
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints

from classifyanything.api.schemas import LabelDescriptions
from classifyanything.application.trees import TreeService
from classifyanything.core.exceptions import ImageTooLargeError

router = APIRouter(prefix="/v1/trees/{name}", tags=["Versioned trees"])


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Definition(Input):
    version: int = Field(ge=0)
    labels: list[Annotated[str, StringConstraints(min_length=1, max_length=256)]] = Field(
        min_length=1, max_length=500
    )
    descriptions: LabelDescriptions = Field(default_factory=dict)


class Revert(Input):
    version: int = Field(ge=1)
    target: int = Field(ge=1)


class Receipt(Input):
    feedback_token: str = Field(pattern="^[0-9a-f]{48}$")


class Review(Receipt):
    answers: dict[str, StrictBool] = Field(min_length=1, max_length=500)
    validation: bool = False


def identity(
    name: Annotated[str, Path(pattern="^[a-zA-Z0-9_-]{1,64}$")],
    x_workspace_key: Annotated[str, Header(pattern="^[a-f0-9]{64}$")],
):
    return hashlib.sha256(x_workspace_key.encode()).hexdigest(), name


def service(request: Request) -> TreeService:
    return request.app.state.trees


Key = Annotated[tuple[str, str], Depends(identity)]
Service = Annotated[TreeService, Depends(service)]


@router.put("")
async def save(key: Key, svc: Service, body: Definition):
    return await svc.save(key, body.version, body.labels, body.descriptions)


@router.get("")
async def status(key: Key, svc: Service):
    info = await asyncio.to_thread(svc.store.status, key)
    return {**info, "compatible": info["runtime"] == svc.runtime}


@router.post("/restore")
async def restore(key: Key, svc: Service, body: Revert):
    return await svc.restore(key, body.version, body.target)


@router.post("/classify")
async def classify(key: Key, svc: Service, file: UploadFile, version: Annotated[int, Form(ge=1)]):
    data = await file.read(svc.limit + 1)
    if len(data) > svc.limit:
        raise ImageTooLargeError("上传文件超过大小限制。")
    return await svc.classify(key, version, data)


@router.post("/feedback")
async def feedback(key: Key, svc: Service, body: Review):
    return await svc.review(key, body.feedback_token, body.answers, body.validation)


@router.post("/opinion")
async def opinion(key: Key, svc: Service, body: Receipt):
    return await svc.opinion(key, body.feedback_token)

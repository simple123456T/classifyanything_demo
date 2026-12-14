"""Data-plane hot-path classification endpoints (/v1/classify/url, /batch-urls, /file)."""

from __future__ import annotations

import orjson
from fastapi import APIRouter, Depends, File, Form, Request, Response, UploadFile
from pydantic import TypeAdapter
from pydantic import ValidationError as SchemaError

from classifyanything.api.deps import ServiceContainer, get_container
from classifyanything.api.schemas import (
    BatchClassifyResponse,
    ClassifyBatchURLRequest,
    ClassifyResponse,
    ClassifyURLRequest,
    ImageMetaResponse,
    LabelDescriptions,
    LatencyBreakdownResponse,
    PredictionResponse,
    PrepareLabelsRequest,
)
from classifyanything.core.exceptions import ValidationError
from classifyanything.domain.entities import ClassificationResult

router = APIRouter(prefix="/v1", tags=["Classification"])


def _format_response(res: ClassificationResult, response: Response) -> ClassifyResponse:
    response.headers["X-Latency-Total-Ms"] = f"{res.latency.total_ms:.2f}"
    response.headers["X-Latency-Compute-Ms"] = f"{res.latency.compute_ms:.2f}"
    response.headers["X-Runtime-Backend"] = res.runtime_backend
    response.headers["X-Embedding-Cache-Hit"] = str(res.embedding_cache_hit).lower()

    meta_out = (
        ImageMetaResponse(
            format=res.image_meta.format,
            width=res.image_meta.width,
            height=res.image_meta.height,
            decoded_width=res.image_meta.decoded_width,
            decoded_height=res.image_meta.decoded_height,
            bytes_size=res.image_meta.bytes_size,
            decoder_tier=res.image_meta.decoder_tier,
        )
        if res.image_meta is not None
        else None
    )
    return ClassifyResponse(
        request_id=res.request_id,
        model_id=res.model_id,
        runtime_backend=res.runtime_backend,
        taxonomy_id=res.taxonomy_id,
        taxonomy_version=res.taxonomy_version,
        embedding_cache_hit=res.embedding_cache_hit,
        image_meta=meta_out,
        is_unknown=res.is_unknown,
        predictions=[
            PredictionResponse(
                category_id=p.category_id,
                name=p.name,
                parent_id=p.parent_id,
                parent_name=p.parent_name,
                score=p.score,
                raw_cosine=p.raw_cosine,
            )
            for p in res.predictions
        ],
        latency_ms=LatencyBreakdownResponse(**res.latency.to_dict()),
    )


@router.post("/classify/prepare-labels")
async def prepare_labels(
    body: PrepareLabelsRequest,
    container: ServiceContainer = Depends(get_container),
) -> dict[str, float]:
    elapsed = await container.classification_svc.prepare_labels(body.labels, body.threshold, body.descriptions)
    return {"text_ms": round(elapsed, 3)}


@router.post("/classify/url", response_model=ClassifyResponse)
async def classify_url(
    body: ClassifyURLRequest,
    request: Request,
    response: Response,
    container: ServiceContainer = Depends(get_container),
) -> ClassifyResponse:
    res = await container.classification_svc.classify_url(
        image_url=body.image_url,
        taxonomy_id=body.taxonomy_id,
        labels=body.labels,
        descriptions=body.descriptions,
        top_k=body.top_k,
        threshold=body.threshold,
        multi_label=body.multi_label,
        use_embedding_cache=body.use_embedding_cache,
        request_id=getattr(request.state, "request_id", None),
    )
    return _format_response(res, response)


@router.post("/classify/batch-urls", response_model=BatchClassifyResponse)
async def classify_batch_urls(
    body: ClassifyBatchURLRequest,
    request: Request,
    response: Response,
    container: ServiceContainer = Depends(get_container),
) -> BatchClassifyResponse:
    items = [{"record_id": it.record_id or str(i), "image_url": it.image_url} for i, it in enumerate(body.items)]
    results, total_ms = await container.classification_svc.classify_batch_urls(
        items=items,
        taxonomy_id=body.taxonomy_id,
        labels=body.labels,
        descriptions=body.descriptions,
        top_k=body.top_k,
        threshold=body.threshold,
        multi_label=body.multi_label,
        use_embedding_cache=body.use_embedding_cache,
    )
    succeeded = sum(1 for r in results if r.get("ok"))
    failed = len(results) - succeeded
    avg_ms = total_ms / max(len(results), 1)
    response.headers["X-Latency-Total-Ms"] = f"{total_ms:.2f}"
    response.headers["X-Runtime-Backend"] = container.vision_engine.backend_name
    return BatchClassifyResponse(
        request_id=getattr(request.state, "request_id", ""),
        model_id=container.vision_engine.model_id,
        runtime_backend=container.vision_engine.backend_name,
        total_items=len(results),
        succeeded=succeeded,
        failed=failed,
        batch_total_ms=round(total_ms, 3),
        avg_ms_per_item=round(avg_ms, 3),
        results=results,
    )


@router.post("/classify/file", response_model=ClassifyResponse)
async def classify_file(
    request: Request,
    response: Response,
    file: UploadFile = File(...),
    taxonomy_id: str | None = Form(default=None),
    labels: str | None = Form(default=None),
    descriptions: str | None = Form(default=None),
    top_k: int = Form(default=5),
    threshold: float | None = Form(default=None),
    multi_label: bool = Form(default=False),
    reuse_scope: str | None = Form(default=None, pattern=r"^[0-9a-f]{32}$"),
    fixed_roots: bool = Form(default=False),
    expected_backend: str | None = Form(default=None, max_length=64),
    container: ServiceContainer = Depends(get_container),
) -> ClassifyResponse:
    parsed_labels: list[str] | None = None
    if labels:
        raw_lbl = labels.strip()
        if raw_lbl.startswith("["):
            try:
                loaded = orjson.loads(raw_lbl)
                if not isinstance(loaded, list):
                    raise ValidationError("labels JSON must be a list of strings")
                parsed_labels = [str(x) for x in loaded]
            except Exception as exc:
                raise ValidationError(f"Invalid labels JSON: {exc}") from exc
        else:
            parsed_labels = [s.strip() for s in raw_lbl.replace("，", ",").split(",") if s.strip()]

    try:
        parsed_descriptions = TypeAdapter(LabelDescriptions).validate_json(descriptions) if descriptions else None
    except SchemaError as exc:
        raise ValidationError("描述应为完整路径到 1 至 120 字文本的 JSON 对象。") from exc
    raw_bytes = await file.read()
    res = await container.classification_svc.classify_bytes(
        raw_bytes=raw_bytes,
        taxonomy_id=taxonomy_id or None,
        labels=parsed_labels,
        descriptions=parsed_descriptions,
        top_k=top_k,
        threshold=threshold,
        multi_label=multi_label,
        request_id=getattr(request.state, "request_id", None),
        reuse_scope=reuse_scope,
        fixed_roots=fixed_roots,
        expected_backend=expected_backend,
    )
    if res.extra.get("file_result_reused"):
        response.headers["X-File-Result-Reused"] = "true"
    return _format_response(res, response)


@router.post("/cache/embeddings/clear")
async def clear_embedding_cache(
    container: ServiceContainer = Depends(get_container),
) -> dict[str, object]:
    if hasattr(container.cache, "clear_image_embeddings"):
        container.cache.clear_image_embeddings()  # type: ignore[attr-defined]
    return {"status": "cleared", "cache": container.cache.stats()}

"""Demo helper routes: browse local SQLite URL table and serve magic-byte typed preview images."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Query, Response

from classifyanything.api.deps import ServiceContainer, get_container
from classifyanything.core.exceptions import NotFoundError
from classifyanything.infrastructure.image.fast_decoder import sniff_image_format
from classifyanything.infrastructure.persistence.sqlite_repo import SQLiteTaxonomyRepository

router = APIRouter(tags=["Demo"])

_FORMAT_TO_MIME = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
    "GIF": "image/gif",
    "BMP": "image/bmp",
    "TIFF": "image/tiff",
    "ICO": "image/x-icon",
    "AVIF": "image/avif",
    "HEIF": "image/heif",
}


@router.get("/v1/demo/dataset/summary")
async def dataset_summary(
    container: ServiceContainer = Depends(get_container),
) -> dict[str, Any]:
    if not isinstance(container.repo, SQLiteTaxonomyRepository):
        return {"total_images": 0, "parent_count": 0, "leaf_count": 0, "hierarchy": {}}
    return await container.repo.get_local_dataset_summary()


@router.get("/v1/demo/dataset/samples")
async def dataset_samples(
    parent_category: str | None = Query(default=None),
    leaf_category: str | None = Query(default=None),
    limit: int = Query(default=24, ge=1, le=200),
    random_order: bool = Query(default=True),
    container: ServiceContainer = Depends(get_container),
) -> dict[str, Any]:
    if not isinstance(container.repo, SQLiteTaxonomyRepository):
        return {"items": []}
    rows = await container.repo.query_local_image_urls(
        parent_category=parent_category,
        leaf_category=leaf_category,
        limit=limit,
        random_order=random_order,
    )
    return {"count": len(rows), "items": rows}


@router.get("/demo-images/{rel_path:path}")
async def serve_demo_image(
    rel_path: str,
    container: ServiceContainer = Depends(get_container),
) -> Response:
    """Serve local dataset images with true magic-byte MIME type (even for .pic or extensionless files)."""
    ds_root = Path(container.settings.app.local_dataset_dir).resolve()
    target = (ds_root / rel_path).resolve()
    try:
        target.relative_to(ds_root)
    except ValueError as exc:
        raise NotFoundError("Invalid image path") from exc
    if not target.is_file():
        raise NotFoundError(f"Demo image not found: {rel_path}")

    raw = target.read_bytes()
    fmt = sniff_image_format(raw)
    mime = _FORMAT_TO_MIME.get(fmt, "application/octet-stream")
    return Response(
        content=raw,
        media_type=mime,
        headers={"Cache-Control": "public, max-age=3600"},
    )

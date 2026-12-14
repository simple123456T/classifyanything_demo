"""Control-plane custom taxonomy CRUD and few-shot visual calibration endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile

from classifyanything.api.deps import ServiceContainer, get_container
from classifyanything.api.schemas import (
    CalibrateURLsRequest,
    CategoryInput,
    CategoryOutput,
    TaxonomyResponse,
    TaxonomySummaryResponse,
    TaxonomyUpdateBody,
    TaxonomyUpsertRequest,
)
from classifyanything.core.exceptions import ValidationError
from classifyanything.domain.entities import CategoryItem, Taxonomy

router = APIRouter(prefix="/v1/taxonomies", tags=["Taxonomies"])


def _to_category_items(items: list[CategoryInput]) -> list[CategoryItem]:
    return [
        CategoryItem(
            id=c.id,
            name=c.name,
            parent_id=c.parent_id,
            parent_name=c.parent_name,
            aliases=c.aliases,
            description=c.description,
            negative_prompts=c.negative_prompts,
            threshold=c.threshold,
        )
        for c in items
    ]


def _to_taxonomy_response(tax: Taxonomy, compile_ms: float | None = None) -> TaxonomyResponse:
    return TaxonomyResponse(
        taxonomy_id=tax.taxonomy_id,
        name=tax.name,
        version=tax.version,
        model_id=tax.model_id,
        default_threshold=tax.default_threshold,
        description=tax.description,
        category_count=len(tax.categories),
        compile_ms=round(compile_ms, 2) if compile_ms is not None else None,
        categories=[
            CategoryOutput(
                id=c.id,
                name=c.name,
                parent_id=c.parent_id,
                parent_name=c.parent_name,
                aliases=c.aliases,
                description=c.description,
                threshold=c.threshold,
                few_shot_count=c.few_shot_count,
            )
            for c in tax.categories
        ],
        created_at=tax.created_at,
        updated_at=tax.updated_at,
    )


@router.post("", response_model=TaxonomyResponse)
async def create_taxonomy(
    body: TaxonomyUpsertRequest,
    container: ServiceContainer = Depends(get_container),
) -> TaxonomyResponse:
    tax, compile_ms = await container.taxonomy_svc.create_or_update(
        taxonomy_id=body.taxonomy_id,
        name=body.name,
        categories=_to_category_items(body.categories),
        default_threshold=body.default_threshold,
        description=body.description,
    )
    return _to_taxonomy_response(tax, compile_ms)


@router.get("", response_model=list[TaxonomySummaryResponse])
async def list_taxonomies(
    container: ServiceContainer = Depends(get_container),
) -> list[TaxonomySummaryResponse]:
    taxes = await container.taxonomy_svc.list_all()
    return [
        TaxonomySummaryResponse(
            taxonomy_id=t.taxonomy_id,
            name=t.name,
            version=t.version,
            model_id=t.model_id,
            default_threshold=t.default_threshold,
            category_count=len(t.categories),
            description=t.description,
            updated_at=t.updated_at,
        )
        for t in taxes
    ]


@router.get("/{taxonomy_id}", response_model=TaxonomyResponse)
async def get_taxonomy(
    taxonomy_id: str,
    container: ServiceContainer = Depends(get_container),
) -> TaxonomyResponse:
    tax = await container.taxonomy_svc.get(taxonomy_id)
    return _to_taxonomy_response(tax)


@router.put("/{taxonomy_id}", response_model=TaxonomyResponse)
async def update_taxonomy(
    taxonomy_id: str,
    body: TaxonomyUpdateBody,
    container: ServiceContainer = Depends(get_container),
) -> TaxonomyResponse:
    tax, compile_ms = await container.taxonomy_svc.create_or_update(
        taxonomy_id=taxonomy_id,
        name=body.name,
        categories=_to_category_items(body.categories),
        default_threshold=body.default_threshold,
        description=body.description,
    )
    return _to_taxonomy_response(tax, compile_ms)


@router.delete("/{taxonomy_id}")
async def delete_taxonomy(
    taxonomy_id: str,
    container: ServiceContainer = Depends(get_container),
) -> dict[str, str]:
    await container.taxonomy_svc.delete(taxonomy_id)
    return {"status": "deleted", "taxonomy_id": taxonomy_id}


@router.post("/{taxonomy_id}/categories/{category_id}/calibrate-urls", response_model=TaxonomyResponse)
async def calibrate_category_urls(
    taxonomy_id: str,
    category_id: str,
    body: CalibrateURLsRequest,
    container: ServiceContainer = Depends(get_container),
) -> TaxonomyResponse:
    tax, elapsed_ms = await container.taxonomy_svc.calibrate_category(
        taxonomy_id=taxonomy_id,
        category_id=category_id,
        image_urls=body.image_urls,
        alpha=body.alpha,
    )
    return _to_taxonomy_response(tax, elapsed_ms)


@router.post("/{taxonomy_id}/categories/{category_id}/calibrate-files", response_model=TaxonomyResponse)
async def calibrate_category_files(
    taxonomy_id: str,
    category_id: str,
    files: list[UploadFile] = File(...),
    alpha: float | None = Form(default=None),
    container: ServiceContainer = Depends(get_container),
) -> TaxonomyResponse:
    raws = [await f.read() for f in files]
    tax, elapsed_ms = await container.taxonomy_svc.calibrate_category(
        taxonomy_id=taxonomy_id,
        category_id=category_id,
        image_bytes_list=raws,
        alpha=alpha,
    )
    return _to_taxonomy_response(tax, elapsed_ms)


@router.post("/presets/dataset", response_model=TaxonomyResponse)
async def import_dataset_preset(
    taxonomy_id: str = Query(default="dataset_40_preset"),
    with_aliases: bool = Query(default=True),
    container: ServiceContainer = Depends(get_container),
) -> TaxonomyResponse:
    ds_dir = Path(container.settings.app.local_dataset_dir)
    tax = await container.taxonomy_svc.ensure_dataset_preset_taxonomy(
        ds_dir,
        taxonomy_id=taxonomy_id,
        with_aliases=with_aliases,
    )
    if tax is None:
        raise ValidationError(f"Local dataset directory '{ds_dir}' not found or empty")
    return _to_taxonomy_response(tax)

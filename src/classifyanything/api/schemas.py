"""Pydantic v2 API request and response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any

from pydantic import BaseModel, Field, StringConstraints


class CategoryInput(BaseModel):
    id: str = Field(..., min_length=1, max_length=128)
    name: str = Field(..., min_length=1, max_length=256)
    parent_id: str | None = None
    parent_name: str | None = None
    aliases: list[str] = Field(default_factory=list)
    description: str = ""
    negative_prompts: list[str] = Field(default_factory=list)
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)


class TaxonomyUpsertRequest(BaseModel):
    taxonomy_id: str = Field(..., min_length=1, max_length=128)
    name: str = Field(..., min_length=1, max_length=256)
    default_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    description: str = ""
    categories: list[CategoryInput] = Field(..., min_length=1, max_length=5000)


class TaxonomyUpdateBody(BaseModel):
    name: str = Field(..., min_length=1, max_length=256)
    default_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    description: str = ""
    categories: list[CategoryInput] = Field(..., min_length=1, max_length=5000)


class CategoryOutput(BaseModel):
    id: str
    name: str
    parent_id: str | None = None
    parent_name: str | None = None
    aliases: list[str] = Field(default_factory=list)
    description: str = ""
    threshold: float | None = None
    few_shot_count: int = 0


class TaxonomyResponse(BaseModel):
    taxonomy_id: str
    name: str
    version: int
    model_id: str
    default_threshold: float
    description: str
    category_count: int
    compile_ms: float | None = None
    categories: list[CategoryOutput]
    created_at: datetime
    updated_at: datetime


class TaxonomySummaryResponse(BaseModel):
    taxonomy_id: str
    name: str
    version: int
    model_id: str
    default_threshold: float
    category_count: int
    description: str
    updated_at: datetime


class CalibrateURLsRequest(BaseModel):
    image_urls: list[str] = Field(..., min_length=1, max_length=32)
    alpha: float | None = Field(default=None, ge=0.0, le=1.0)


LabelDescriptions = Annotated[
    dict[str, Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]],
    Field(max_length=500),
]


class PrepareLabelsRequest(BaseModel):
    descriptions: LabelDescriptions | None = None
    labels: list[str] = Field(min_length=1, max_length=500)
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)


class ClassifyURLRequest(BaseModel):
    descriptions: LabelDescriptions | None = None
    image_url: str = Field(..., min_length=1, max_length=4096)
    taxonomy_id: str | None = None
    labels: list[str] | None = None
    top_k: int = Field(default=5, ge=1, le=500)
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    multi_label: bool = False
    use_embedding_cache: bool = True


class BatchURLItem(BaseModel):
    record_id: str | None = None
    image_url: str = Field(..., min_length=1, max_length=4096)


class ClassifyBatchURLRequest(BaseModel):
    descriptions: LabelDescriptions | None = None
    items: list[BatchURLItem] = Field(..., min_length=1, max_length=64)
    taxonomy_id: str | None = None
    labels: list[str] | None = None
    top_k: int = Field(default=5, ge=1, le=100)
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    multi_label: bool = False
    use_embedding_cache: bool = True


class PredictionResponse(BaseModel):
    category_id: str
    name: str
    parent_id: str | None = None
    parent_name: str | None = None
    score: float
    raw_cosine: float


class ImageMetaResponse(BaseModel):
    format: str
    width: int
    height: int
    decoded_width: int
    decoded_height: int
    bytes_size: int
    decoder_tier: str


class LatencyBreakdownResponse(BaseModel):
    fetch: float
    decode: float
    preprocess: float
    vision: float
    text: float
    match: float
    compute: float
    total: float


class ClassifyResponse(BaseModel):
    request_id: str
    model_id: str
    runtime_backend: str
    taxonomy_id: str | None
    taxonomy_version: int | None
    embedding_cache_hit: bool
    image_meta: ImageMetaResponse | None
    is_unknown: bool
    predictions: list[PredictionResponse]
    latency_ms: LatencyBreakdownResponse


class BatchClassifyResponse(BaseModel):
    request_id: str
    model_id: str
    runtime_backend: str
    total_items: int
    succeeded: int
    failed: int
    batch_total_ms: float
    avg_ms_per_item: float
    results: list[dict[str, Any]]

"""Layered configuration management (YAML base + overlay + environment variables)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class URLRewriteRule(BaseModel):
    name: str
    pattern: str
    replacement: str
    mode: str = "http"  # "http" | "local_file"


class AppConfig(BaseModel):
    name: str = "ClassifyAnything"
    env: str = "production"
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"
    json_logs: bool = False
    demo_enabled: bool = True
    local_dataset_dir: str = "data/dataset"
    local_image_base_url: str = "http://127.0.0.1:8000/demo-images"


class SecurityConfig(BaseModel):
    api_key: str = ""
    max_image_bytes: int = 20 * 1024 * 1024
    max_image_pixels: int = 50_000_000
    ssrf_enabled: bool = True
    ssrf_allow_loopback: bool = True
    ssrf_allow_private_nets: bool = True
    ssrf_allowed_domains: list[str] = Field(default_factory=list)
    ssrf_blocked_cidrs: list[str] = Field(
        default_factory=lambda: ["169.254.0.0/16", "fe80::/10"]
    )


class ModelConfig(BaseModel):
    profile: str = "siglip2_b32_256"
    models_root: str = "models"
    model_dir: str = "models/siglip2_b32_256"
    device: str = "auto"  # auto | cpu | cuda | mock
    precision: str = "auto"  # auto | int8 | fp16 | fp32
    text_device: str = "cpu"


class RuntimeConfig(BaseModel):
    cpu_num_threads: int = 0
    cpu_text_num_threads: int | None = Field(default=None, ge=0)
    cpu_performance_hint: str = "LATENCY"
    cpu_num_streams: int = 0
    gpu_device_id: int = 0
    gpu_mem_limit_mb: int = 4096
    enable_cuda_graph: bool = True
    gpu_keepalive_enabled: bool = False
    gpu_keepalive_interval_sec: float = 1.5
    gpu_keepalive_target_ms: float = 5.0
    gpu_keepalive_max_burst: int = 12
    gpu_keepalive_idle_timeout_sec: float = 300.0
    max_batch_size: int = 1
    max_wait_ms: float = 2.5
    max_queue_size: int = 128
    max_concurrent_inferences: int = 2
    warmup_enabled: bool = True
    warmup_batch_sizes: list[int] = Field(default_factory=lambda: [1])


class ImageConfig(BaseModel):
    target_size: int = 256
    mean: list[float] = Field(default_factory=lambda: [0.5, 0.5, 0.5])
    std: list[float] = Field(default_factory=lambda: [0.5, 0.5, 0.5])
    extreme_aspect_ratio: float = 3.0
    enable_turbojpeg: bool = True


class FetcherConfig(BaseModel):
    connect_timeout_sec: float = 1.5
    read_timeout_sec: float = 3.0
    total_timeout_sec: float = 4.0
    max_connections: int = 100
    max_keepalive_connections: int = 50
    keepalive_expiry_sec: float = 60.0
    http2: bool = True
    trust_env: bool = False
    max_redirects: int = 3
    prefetch_concurrency: int = 16
    rewrite_rules: list[URLRewriteRule] = Field(default_factory=list)


class AdaptiveLabel(BaseModel):
    prompts: list[str] = Field(min_length=1)
    cutoff_offset: float = Field(default=0.0, ge=-5.0, le=5.0)


class ClassificationConfig(BaseModel):
    review_model_dir: Path | None = None
    auto_descriptions: bool = False
    auto_description_file: Path | None = None
    feedback_file: Path | None = None
    background_bank: Path | None = None
    background_z: float = Field(default=2.0, ge=0, le=10)
    compact_calibration: Path | None = None
    compact_small_tree: set[str] = Field(default_factory=set, max_length=7)
    adaptive_labels: dict[str, AdaptiveLabel] = Field(default_factory=dict)
    alias_taxonomy_id: str = ""
    adaptive_multilabel: bool = False
    cpu_compact_multilabel: bool = False
    default_top_k: int = 5
    default_threshold: float = 0.003
    few_shot_alpha: float = 0.35
    zh_prompt_templates: list[str] = Field(
        default_factory=lambda: [
            "{label}",
            "一张关于{label}的图片",
            "画面中的主要内容是{label}",
            "这是一张{label}的照片",
        ]
    )
    en_prompt_templates: list[str] = Field(
        default_factory=lambda: [
            "a photo of {label}",
            "an image showing {label}",
        ]
    )


class CacheConfig(BaseModel):
    embedding_cache_max_size: int = 100_000
    embedding_cache_ttl_sec: int = 86_400
    label_cache_max_size: int = 50_000
    redis_url: str = ""
    redis_channel: str = "classifyanything:taxonomy_updates"


class StorageConfig(BaseModel):
    tree_db: Path | None = None
    backend: str = "sqlite"  # sqlite | postgres
    sqlite_path: str = "data/classify.db"
    postgres_dsn: str = ""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CLASSIFY_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    app: AppConfig = Field(default_factory=AppConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    image: ImageConfig = Field(default_factory=ImageConfig)
    fetcher: FetcherConfig = Field(default_factory=FetcherConfig)
    classification: ClassificationConfig = Field(default_factory=ClassificationConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        return {}
    return data


def load_settings(
    config_file: str | Path | None = None,
    base_file: str | Path = "configs/base.yaml",
) -> Settings:
    """Load base.yaml -> optional profile yaml -> env overrides."""
    base_data = _load_yaml(Path(base_file))
    overlay_path = config_file or os.getenv("CLASSIFY_CONFIG_FILE")
    if overlay_path:
        overlay_data = _load_yaml(Path(overlay_path))
        merged = _deep_merge(base_data, overlay_data)
    else:
        merged = base_data

    # Support convenient top-level env shorthands
    env_device = os.getenv("CLASSIFY_DEVICE")
    if env_device:
        merged.setdefault("model", {})["device"] = env_device
    env_model_dir = os.getenv("CLASSIFY_MODEL_DIR")
    if env_model_dir:
        merged.setdefault("model", {})["model_dir"] = env_model_dir
    env_precision = os.getenv("CLASSIFY_PRECISION")
    if env_precision:
        merged.setdefault("model", {})["precision"] = env_precision
    env_api_key = os.getenv("CLASSIFY_API_KEY")
    if env_api_key is not None and env_api_key != "":
        merged.setdefault("security", {})["api_key"] = env_api_key
    env_log_level = os.getenv("CLASSIFY_LOG_LEVEL")
    if env_log_level:
        merged.setdefault("app", {})["log_level"] = env_log_level
    env_demo = os.getenv("CLASSIFY_DEMO_ENABLED")
    if env_demo is not None:
        merged.setdefault("app", {})["demo_enabled"] = env_demo.lower() in (
            "1",
            "true",
            "yes",
        )
    env_sqlite = os.getenv("CLASSIFY_SQLITE_PATH")
    if env_sqlite:
        merged.setdefault("storage", {})["sqlite_path"] = env_sqlite
    env_port = os.getenv("CLASSIFY_PORT")
    if env_port:
        try:
            port_num = int(env_port)
            merged.setdefault("app", {})["port"] = port_num
            if not os.getenv("CLASSIFY_LOCAL_IMAGE_BASE_URL"):
                cur_base = merged.get("app", {}).get("local_image_base_url", "")
                if not cur_base or cur_base == "http://127.0.0.1:8000/demo-images":
                    merged["app"]["local_image_base_url"] = (
                        f"http://127.0.0.1:{port_num}/demo-images"
                    )
        except ValueError:
            pass
    env_base_url = os.getenv("CLASSIFY_LOCAL_IMAGE_BASE_URL")
    if env_base_url:
        merged.setdefault("app", {})["local_image_base_url"] = env_base_url

    return Settings(**merged)

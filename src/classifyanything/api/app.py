"""FastAPI application factory with Lifespan warmup, global error handling, and Web Demo."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from classifyanything import __version__
from classifyanything.api.deps import ServiceContainer
from classifyanything.api.middleware import RequestContextMiddleware
from classifyanything.api.routers import classify, demo, health, runtime, taxonomies
from classifyanything.application.batch_scheduler import AdaptiveBatchScheduler
from classifyanything.application.classification_svc import ClassificationService
from classifyanything.application.fixed_roots import ARTIFACT
from classifyanything.application.taxonomy_svc import TaxonomyService
from classifyanything.core.config import ImageConfig, Settings, load_settings
from classifyanything.core.exceptions import ClassifyError
from classifyanything.core.logging import configure_logging, get_logger
from classifyanything.domain.ports import CachePort, TaxonomyRepositoryPort
from classifyanything.infrastructure.cache.memory_cache import InMemoryCache
from classifyanything.infrastructure.cache.redis_cache import RedisBackedCache
from classifyanything.infrastructure.fetcher.image_fetcher import HybridImageFetcher
from classifyanything.infrastructure.image.fast_decoder import UniversalImageDecoder
from classifyanything.infrastructure.image.preprocessor import ImagePreprocessor
from classifyanything.infrastructure.inference.factory import (
    build_engines,
    detect_available_devices,
)
from classifyanything.infrastructure.persistence.postgres_repo import PostgresTaxonomyRepository
from classifyanything.infrastructure.persistence.sqlite_repo import SQLiteTaxonomyRepository

logger = get_logger(__name__)
WEB_DIR = Path(__file__).resolve().parents[1] / "web"


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or load_settings()
    configure_logging(level=cfg.app.log_level, json_logs=cfg.app.json_logs)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "starting_classifyanything",
            env=cfg.app.env,
            model_profile=cfg.model.profile,
            device=cfg.model.device,
            precision=cfg.model.precision,
        )

        # 1. Storage repository (SQLite WAL standalone or PostgreSQL cluster)
        repo: TaxonomyRepositoryPort
        if cfg.storage.backend == "postgres" and cfg.storage.postgres_dsn:
            repo = PostgresTaxonomyRepository(cfg.storage.postgres_dsn)
        else:
            repo = SQLiteTaxonomyRepository(cfg.storage.sqlite_path)
        await repo.init()

        # 2. L1 (+ optional L2 Redis) cache
        l1_cache = InMemoryCache(
            embedding_max_size=cfg.cache.embedding_cache_max_size,
            embedding_ttl_sec=cfg.cache.embedding_cache_ttl_sec,
            label_max_size=cfg.cache.label_cache_max_size,
        )
        cache: CachePort = (
            RedisBackedCache(
                l1_cache,
                redis_url=cfg.cache.redis_url,
                channel=cfg.cache.redis_channel,
                embedding_ttl_sec=cfg.cache.embedding_cache_ttl_sec,
            )
            if cfg.cache.redis_url
            else l1_cache
        )

        # 3. Inference engines + scheduler (warmup runs on scheduler's vision-infer worker thread!)
        vision_engine, text_engine = build_engines(cfg)
        available_devices = detect_available_devices(cfg)
        if vision_engine.backend_name.startswith("mock"):
            initial_device = "mock"
        elif vision_engine.backend_name.startswith("ort-cuda"):
            initial_device = "cuda"
        else:
            initial_device = "cpu"

        # 4. Image pipeline + URL fetcher + Scheduler + Services
        decoder = UniversalImageDecoder(
            target_size=cfg.image.target_size,
            max_image_bytes=cfg.security.max_image_bytes,
            max_image_pixels=cfg.security.max_image_pixels,
            enable_turbojpeg=cfg.image.enable_turbojpeg,
        )
        preprocessor = ImagePreprocessor(
            target_size=cfg.image.target_size,
            mean=cfg.image.mean,
            std=cfg.image.std,
            extreme_aspect_ratio=cfg.image.extreme_aspect_ratio,
        )
        if cfg.model.profile == "chinese_clip_b16" and initial_device == "cpu":
            preprocessor = vision_engine  # Use the checkpoint's PIL resize and normalization.
        fetcher = HybridImageFetcher(cfg.fetcher, cfg.security)
        scheduler = AdaptiveBatchScheduler(
            vision_engine,
            max_batch_size=cfg.runtime.max_batch_size,
            max_wait_ms=cfg.runtime.max_wait_ms,
            max_queue_size=cfg.runtime.max_queue_size,
            max_concurrent_inferences=cfg.runtime.max_concurrent_inferences,
            gpu_keepalive_enabled=cfg.runtime.gpu_keepalive_enabled,
            gpu_keepalive_interval_sec=cfg.runtime.gpu_keepalive_interval_sec,
            gpu_keepalive_target_ms=cfg.runtime.gpu_keepalive_target_ms,
            gpu_keepalive_max_burst=cfg.runtime.gpu_keepalive_max_burst,
            gpu_keepalive_idle_timeout_sec=cfg.runtime.gpu_keepalive_idle_timeout_sec,
        )
        await scheduler.start()

        warmup_ms = 0.0
        if cfg.runtime.warmup_enabled:
            warmup_ms = await scheduler.warmup(
                cfg.runtime.warmup_batch_sizes, cfg.image.target_size
            )

        taxonomy_svc = TaxonomyService(
            repo=repo,
            cache=cache,
            text_engine=text_engine,
            vision_engine=vision_engine,
            decoder=decoder,
            preprocessor=preprocessor,
            fetcher=fetcher,
            config=cfg.classification,
        )
        classification_svc = ClassificationService(
            vision_engine=vision_engine,
            text_engine=text_engine,
            scheduler=scheduler,
            decoder=decoder,
            preprocessor=preprocessor,
            fetcher=fetcher,
            cache=cache,
            config=cfg.classification,
            prefetch_concurrency=cfg.fetcher.prefetch_concurrency,
            fixed_roots_model=(
                Path(cfg.model.model_dir) / ARTIFACT if cfg.image == ImageConfig() else None
            ),
        )

        # 5. Preload persisted taxonomies into L1 RAM
        preloaded = await taxonomy_svc.preload_all()

        # 6. Demo convenience: sync local dataset URLs & auto-seed 40-class preset if DB empty
        if cfg.app.demo_enabled:
            ds_dir = Path(cfg.app.local_dataset_dir)
            if ds_dir.is_dir() and isinstance(repo, SQLiteTaxonomyRepository):
                indexed = await repo.sync_local_dataset_urls(
                    ds_dir, cfg.app.local_image_base_url
                )
                logger.info("demo_dataset_urls_indexed", count=indexed, dir=str(ds_dir))
                if preloaded == 0:
                    await taxonomy_svc.ensure_dataset_preset_taxonomy(ds_dir)

        if cfg.classification.alias_taxonomy_id:
            source = await repo.get(cfg.classification.alias_taxonomy_id)
            if source is not None:
                classification_svc.set_label_aliases(source.categories)

        container = ServiceContainer(
            settings=cfg,
            vision_engine=vision_engine,
            text_engine=text_engine,
            scheduler=scheduler,
            fetcher=fetcher,
            cache=cache,
            repo=repo,
            taxonomy_svc=taxonomy_svc,
            classification_svc=classification_svc,
            warmup_ms=warmup_ms,
            active_device=initial_device,
            available_devices=available_devices,
            vision_engine_cache={initial_device: vision_engine},
        )
        app.state.container = container
        if cfg.storage.tree_db:
            from classifyanything.application.trees import TreeService

            app.state.trees = TreeService(cfg, classification_svc)
        logger.info(
            "classifyanything_ready",
            active_device=initial_device,
            available_devices=available_devices,
            vision_backend=vision_engine.backend_name,
            text_backend=text_engine.backend_name,
            gpu_keepalive_active=scheduler.keepalive_active,
            warmup_ms=round(warmup_ms, 2),
        )
        try:
            yield
        finally:
            logger.info("shutting_down_classifyanything")
            if cfg.storage.tree_db:
                app.state.trees.close()
            await scheduler.stop()
            await fetcher.close()
            classification_svc.close()
            taxonomy_svc.close()
            for eng in container.vision_engine_cache.values():
                eng.close()
            text_engine.close()
            await repo.close()

    app = FastAPI(
        title=cfg.app.name,
        version=__version__,
        description="Enterprise <50ms Open-Vocabulary Custom Image Classification Platform",
        lifespan=lifespan,
    )

    app.add_middleware(RequestContextMiddleware, api_key=cfg.security.api_key)

    @app.exception_handler(ClassifyError)
    async def handle_classify_error(request: Request, exc: ClassifyError) -> JSONResponse:
        headers = {}
        if exc.status_code == 429:
            headers["Retry-After"] = "1"
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error_code": exc.error_code,
                "message": exc.message,
                "detail": exc.detail,
                "request_id": getattr(request.state, "request_id", ""),
            },
            headers=headers,
        )

    if cfg.storage.tree_db:
        from classifyanything.api.routers.trees import router as tree_router

        app.include_router(tree_router)
    app.include_router(health.router)
    app.include_router(runtime.router)
    app.include_router(taxonomies.router)
    app.include_router(classify.router)
    if cfg.app.demo_enabled:
        app.include_router(demo.router)

    if WEB_DIR.is_dir():
        app.mount("/ui", StaticFiles(directory=str(WEB_DIR), html=True), name="web_ui")

        @app.get("/", include_in_schema=False)
        async def root_redirect() -> RedirectResponse:
            return RedirectResponse(url="/ui/v1/" if cfg.storage.tree_db else "/ui/")

    return app

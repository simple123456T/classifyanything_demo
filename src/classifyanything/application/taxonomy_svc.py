"""Control-plane taxonomy management service (CRUD, prompt ensembling, few-shot calibration)."""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from classifyanything.core.config import ClassificationConfig
from classifyanything.core.exceptions import (
    CategoryNotFoundError,
    TaxonomyNotFoundError,
    ValidationError,
)
from classifyanything.core.logging import get_logger
from classifyanything.domain.entities import CategoryItem, CompiledTaxonomy, Taxonomy
from classifyanything.domain.math_ops import (
    build_category_prompts,
    compile_taxonomy,
    fuse_prototypes,
    l2_normalize,
)
from classifyanything.domain.ports import (
    CachePort,
    ImageFetcherPort,
    TaxonomyRepositoryPort,
    TextEnginePort,
    VisionEnginePort,
)
from classifyanything.infrastructure.image.fast_decoder import UniversalImageDecoder
from classifyanything.infrastructure.image.preprocessor import ImagePreprocessor

logger = get_logger(__name__)

# Curated bilingual helper aliases for the local 40-class dataset to show prompt ensembling power
DATASET_OPTIONAL_ALIASES: dict[str, list[str]] = {
    "德州": ["德州扑克", "Texas Hold'em poker table chips"],
    "麻将": ["麻将牌局", "mahjong tiles game"],
    "wepoker": ["手机德州扑克APP界面", "mobile poker app game screenshot"],
    "六合彩": ["六合彩开奖表", "Mark Six lottery chart"],
    "扑克": ["扑克牌", "playing cards"],
    "彩票": ["体育彩票福利彩票", "lottery ticket"],
    "百家乐": ["赌场百家乐台面", "baccarat casino table"],
    "鸡鸭鹅": ["家禽鸡鸭鹅", "chicken duck goose poultry"],
    "海鱼": ["海洋鱼类", "marine fish saltwater fish"],
    "牛马羊": ["牲畜牛马羊", "cow horse sheep livestock"],
    "猫狗猪": ["宠物猫狗猪", "cat dog pig"],
    "鸟": ["鸟类飞禽", "bird"],
    "虎狮": ["老虎狮子", "tiger lion"],
    "鱼": ["淡水鱼", "fish"],
    "蛇": ["蛇类爬行动物", "snake"],
    "河豚": ["河豚鱼", "pufferfish"],
    "色情暴露": ["色情低俗裸露图片", "explicit nudity adult image"],
    "招嫖小卡片": ["色情招嫖宣传小卡片", "adult escort business card with phone number"],
    "吹气球的人": ["人在嘴里吹气球吸笑气", "person blowing or inhaling balloon"],
    "笑气瓶": ["一氧化二氮金属气瓶钢瓶", "nitrous oxide gas cylinder bottle"],
    "证书": ["荣誉证书资格证书", "certificate diploma"],
    "名片": ["个人商务名片", "business card"],
    "结婚离婚证": ["红色结婚证或离婚证本子", "Chinese marriage or divorce certificate booklet"],
    "户口本": ["居民户口簿", "Chinese household registration booklet hukou"],
    "护照": ["中国护照证件", "passport booklet"],
    "驾驶证": ["机动车驾驶证", "driver license"],
    "身份证": ["中国居民身份证", "Chinese national ID card"],
    "银行卡": ["银行借记卡信用卡", "bank credit debit card"],
    "合同": ["纸质合同协议文件", "legal contract document"],
    "名单": ["人员表格名单列表", "name list spreadsheet table"],
    "发票": ["增值税电子纸质发票", "Chinese tax invoice receipt fapiao"],
    "红头文件": ["带红色公文标题和印章的红头文件", "official Chinese government red-header document with red stamp"],
    "门诊病历单": ["医院门诊病历处方化验单", "hospital medical record prescription sheet"],
    "聚合支付码": ["商家聚合收款二维码牌", "aggregated merchant QR code payment stand"],
    "支付宝收付款码": ["蓝色支付宝收款付款二维码界面", "Alipay blue QR payment screen"],
    "微信收付款码": ["绿色微信收款付款二维码界面", "WeChat Pay green QR payment screen"],
    "血腥暴力": ["流血受伤血腥暴力画面", "bloody gore violence scene"],
    "割腕": ["手腕割伤流血自残", "wrist cutting self-harm bleeding"],
    "枪械子弹": ["手枪步枪子弹武器", "gun firearm bullets weapon"],
    "聊天截图": ["手机微信QQ文字对话聊天记录截图", "mobile chat messaging app conversation screenshot"],
}


class TaxonomyService:
    """Manages versioned custom taxonomies in isolation from the hot inference path."""

    def __init__(
        self,
        *,
        repo: TaxonomyRepositoryPort,
        cache: CachePort,
        text_engine: TextEnginePort,
        vision_engine: VisionEnginePort,
        decoder: UniversalImageDecoder,
        preprocessor: ImagePreprocessor,
        fetcher: ImageFetcherPort,
        config: ClassificationConfig,
    ) -> None:
        self.repo = repo
        self.cache = cache
        self.text_engine = text_engine
        self.vision_engine = vision_engine
        self.decoder = decoder
        self.preprocessor = preprocessor
        self.fetcher = fetcher
        self.config = config
        # Dedicated low-priority executor so control-plane bulk encoding never starves vision hot path
        self._text_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="control-text")

    async def preload_all(self) -> int:
        """Load persisted taxonomies from DB into L1 RAM on server boot (<10ms)."""
        taxonomies = await self.repo.list_all()
        loaded = 0
        for tax in taxonomies:
            # Re-compile if model_id changed or any category lacks a saved prototype
            needs_encode = (
                tax.model_id != self.vision_engine.model_id
                or any(c.prototype is None for c in tax.categories)
            )
            if needs_encode:
                tax = await self._encode_taxonomy_prototypes(tax)
                await self.repo.save(tax)
            compiled = compile_taxonomy(tax, few_shot_alpha=self.config.few_shot_alpha)
            self.cache.set_taxonomy(compiled)
            loaded += 1
        logger.info("taxonomies_preloaded", count=loaded)
        return loaded

    def _encode_categories_sync(self, categories: list[CategoryItem]) -> list[CategoryItem]:
        all_prompts: list[str] = []
        slices: list[tuple[int, int]] = []
        for cat in categories:
            prompts = build_category_prompts(
                cat,
                self.config.zh_prompt_templates,
                self.config.en_prompt_templates,
            )
            start = len(all_prompts)
            all_prompts.extend(prompts)
            slices.append((start, len(all_prompts)))

        prompt_vecs = self.text_engine.encode_texts(all_prompts)
        for cat, (start, end) in zip(categories, slices, strict=True):
            # Keep clean text prototype in cat.prototype; visual_prototype is fused at score time
            # to preserve SigLIP 2's calibrated Sigmoid manifold without modality-gap distortion!
            cat.prototype = l2_normalize(prompt_vecs[start:end].mean(axis=0))
        return categories

    async def _encode_taxonomy_prototypes(self, taxonomy: Taxonomy) -> Taxonomy:
        loop = asyncio.get_running_loop()
        taxonomy.model_id = self.vision_engine.model_id
        taxonomy.categories = await loop.run_in_executor(
            self._text_executor, self._encode_categories_sync, taxonomy.categories
        )
        return taxonomy

    async def create_or_update(
        self,
        *,
        taxonomy_id: str,
        name: str,
        categories: list[CategoryItem],
        default_threshold: float | None = None,
        description: str = "",
    ) -> tuple[Taxonomy, float]:
        """Register or atomically update a taxonomy; returns (taxonomy, compile_ms)."""
        if not taxonomy_id.strip():
            raise ValidationError("taxonomy_id must not be empty")
        if not categories:
            raise ValidationError("categories must contain at least one item")
        if len(categories) > 5000:
            raise ValidationError("Maximum 5000 categories per taxonomy supported")

        t0 = time.perf_counter()
        existing = await self.repo.get(taxonomy_id)
        now = datetime.now(timezone.utc)

        # Preserve existing few-shot visual prototypes if category id matches during update
        if existing is not None:
            existing_map = {c.id: c for c in existing.categories}
            for cat in categories:
                prev = existing_map.get(cat.id)
                if prev is not None and cat.visual_prototype is None and prev.visual_prototype is not None:
                    cat.visual_prototype = prev.visual_prototype
                    cat.few_shot_count = prev.few_shot_count

        taxonomy = Taxonomy(
            taxonomy_id=taxonomy_id.strip(),
            name=name.strip() or taxonomy_id.strip(),
            categories=categories,
            version=(existing.version + 1) if existing else 1,
            default_threshold=(
                float(default_threshold)
                if default_threshold is not None
                else self.config.default_threshold
            ),
            model_id=self.vision_engine.model_id,
            description=description,
            created_at=existing.created_at if existing else now,
            updated_at=now,
        )

        taxonomy = await self._encode_taxonomy_prototypes(taxonomy)
        compiled = compile_taxonomy(taxonomy, few_shot_alpha=self.config.few_shot_alpha)
        await self.repo.save(taxonomy)
        # Atomic lock-free reference swap in L1 cache
        self.cache.set_taxonomy(compiled)

        compile_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "taxonomy_published",
            taxonomy_id=taxonomy.taxonomy_id,
            version=taxonomy.version,
            categories=len(taxonomy.categories),
            compile_ms=round(compile_ms, 2),
        )
        return taxonomy, compile_ms

    async def get(self, taxonomy_id: str) -> Taxonomy:
        tax = await self.repo.get(taxonomy_id)
        if tax is None:
            raise TaxonomyNotFoundError(f"Taxonomy '{taxonomy_id}' not found")
        return tax

    async def list_all(self) -> list[Taxonomy]:
        return await self.repo.list_all()

    async def delete(self, taxonomy_id: str) -> None:
        deleted = await self.repo.delete(taxonomy_id)
        self.cache.delete_taxonomy(taxonomy_id)
        if not deleted:
            raise TaxonomyNotFoundError(f"Taxonomy '{taxonomy_id}' not found")

    async def calibrate_category(
        self,
        *,
        taxonomy_id: str,
        category_id: str,
        image_bytes_list: list[bytes] | None = None,
        image_urls: list[str] | None = None,
        alpha: float | None = None,
    ) -> tuple[Taxonomy, float]:
        """Few-shot visual prototype calibration (+0.00ms online inference latency)."""
        taxonomy = await self.get(taxonomy_id)
        target_cat = next((c for c in taxonomy.categories if c.id == category_id), None)
        if target_cat is None:
            raise CategoryNotFoundError(
                f"Category '{category_id}' not found in taxonomy '{taxonomy_id}'"
            )

        raw_images: list[bytes] = list(image_bytes_list or [])
        for url in image_urls or []:
            data, _ = await self.fetcher.fetch(url)
            raw_images.append(data)

        if not raw_images:
            raise ValidationError("Provide at least one calibration image (file or URL)")

        t0 = time.perf_counter()
        loop = asyncio.get_running_loop()

        def _extract_visual_mean() -> np.ndarray:
            rgbs = [self.decoder.decode(raw)[0] for raw in raw_images]
            batch = self.preprocessor.preprocess_batch(rgbs)
            embs = self.vision_engine.encode_images(batch)
            return l2_normalize(embs.mean(axis=0))

        visual_proto = await loop.run_in_executor(self._text_executor, _extract_visual_mean)
        target_cat.visual_prototype = visual_proto
        target_cat.few_shot_count = len(raw_images)

        blend_alpha = self.config.few_shot_alpha if alpha is None else float(alpha)
        if target_cat.prototype is None:
            def _encode_txt() -> np.ndarray:
                prompts = build_category_prompts(
                    target_cat,
                    self.config.zh_prompt_templates,
                    self.config.en_prompt_templates,
                )
                return l2_normalize(self.text_engine.encode_texts(prompts).mean(axis=0))

            target_cat.prototype = await loop.run_in_executor(self._text_executor, _encode_txt)

        taxonomy.version += 1
        taxonomy.updated_at = datetime.now(timezone.utc)

        compiled = compile_taxonomy(taxonomy, few_shot_alpha=blend_alpha)
        await self.repo.save(taxonomy)
        self.cache.set_taxonomy(compiled)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return taxonomy, elapsed_ms

    async def ensure_dataset_preset_taxonomy(
        self,
        dataset_dir: Path,
        taxonomy_id: str = "dataset_40_preset",
        with_aliases: bool = True,
    ) -> Taxonomy | None:
        """Build & register the 8-parent / 40-leaf taxonomy from local dataset directory."""
        if not dataset_dir.is_dir():
            return None
        categories: list[CategoryItem] = []
        idx = 1
        for parent_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
            leaf_dirs = sorted(c for c in parent_dir.iterdir() if c.is_dir())
            for leaf_dir in leaf_dirs:
                leaf_name = leaf_dir.name
                aliases = DATASET_OPTIONAL_ALIASES.get(leaf_name, []) if with_aliases else []
                categories.append(
                    CategoryItem(
                        id=f"cat_{idx:02d}",
                        name=leaf_name,
                        parent_id=parent_dir.name,
                        parent_name=parent_dir.name,
                        aliases=aliases,
                    )
                )
                idx += 1

        if not categories:
            return None

        tax, _ = await self.create_or_update(
            taxonomy_id=taxonomy_id,
            name="本地测试集 40 类目层级预设（8大类/40子类）",
            categories=categories,
            default_threshold=self.config.default_threshold,
            description="自动从本地数据集目录扫描生成的两级自定义分类体系（含中英双语提示词扩展）",
        )
        return tax

    def get_compiled(self, taxonomy_id: str) -> CompiledTaxonomy:
        compiled = self.cache.get_taxonomy(taxonomy_id)
        if compiled is None:
            raise TaxonomyNotFoundError(f"Taxonomy '{taxonomy_id}' is not registered or not loaded")
        return compiled

    def close(self) -> None:
        self._text_executor.shutdown(wait=False)

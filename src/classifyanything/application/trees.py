"""Local versioned classification, independent from experiment weights and legacy APIs."""

from __future__ import annotations

import asyncio
import hashlib
import secrets
import time
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

from classifyanything.application.classification_svc import ClassificationService
from classifyanything.application.second_opinion import Reviewer
from classifyanything.core.config import Settings
from classifyanything.core.exceptions import ModelNotReadyError, NotFoundError, ValidationError
from classifyanything.domain.tree import Tree, fingerprint, validate_paths
from classifyanything.infrastructure.persistence.tree_store import TreeStore, conflict


class TreeService:
    def __init__(self, settings: Settings, engine: ClassificationService):
        cfg = settings.classification
        if (
            cfg.feedback_file
            or cfg.auto_descriptions
            or cfg.alias_taxonomy_id
            or not settings.storage.tree_db
        ):
            raise ValueError("V1 requires clean name-only compilation without lab profiles")
        self.engine = engine
        self.store = TreeStore(settings.storage.tree_db)
        self.backend = engine.vision_engine.backend_name
        if self.backend not in ("torch-chinese-clip-cpu", "mock-cpu"):
            raise ValueError("V1 requires the Chinese-CLIP CPU backend")
        folder = Path(settings.model.model_dir)
        components = {}
        if self.backend != "mock-cpu":
            components["weights"] = engine.vision_engine.weight_digest
            for name in ("config.json", "vocab.txt", "preprocessor_config.json"):
                components[name] = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        self.runtime = fingerprint(
            [
                "tree-1",
                engine.vision_engine.model_id,
                self.backend,
                components,
                settings.image.model_dump(),
                engine.reference_digest,
                cfg.background_z,
                cfg.zh_prompt_templates,
                cfg.en_prompt_templates,
            ]
        )
        self.reviewer = Reviewer(cfg.review_model_dir) if cfg.review_model_dir else None
        self.recent = OrderedDict()
        self.limit = settings.security.max_image_bytes

    def ensure_compatible(self, tree):
        if tree.runtime != self.runtime or self.backend != self.engine.vision_engine.backend_name:
            raise ModelNotReadyError("模型、参考库或预处理已变化，请重新保存分类树。")

    async def save(self, key, version, labels, descriptions):
        validate_paths(labels, descriptions)
        previous = await asyncio.to_thread(self.store.read, key) if version else None
        if previous and previous.version != version:
            raise conflict()
        compiled = await self.engine.compile_tree(labels, descriptions)
        tree = Tree.compile(compiled, descriptions, self.runtime, previous)
        await asyncio.to_thread(self.store.publish, key, tree, "edit" if previous else "create")
        return tree.manifest()

    async def restore(self, key, version, target):
        snapshot = await asyncio.to_thread(self.store.read, key, target)
        self.ensure_compatible(snapshot)
        tree = replace(snapshot, version=version + 1)
        await asyncio.to_thread(self.store.publish, key, tree, f"restore:{target}")
        return tree.manifest()

    async def classify(self, key, version, content):
        tree = await asyncio.to_thread(self.store.read, key)
        if version != tree.version:
            raise conflict()
        self.ensure_compatible(tree)
        vector = await self.engine.encode_tree_image(content)
        result = tree.decide(vector)
        token = secrets.token_hex(24)
        now = time.monotonic()
        while self.recent and (
            len(self.recent) >= 512 or next(iter(self.recent.values()))[0] < now
        ):
            self.recent.popitem(last=False)
        opinion = (
            self.reviewer.submit(content, result["details"])
            if self.reviewer
            else {"state": "disabled"}
        )
        self.recent[token] = (
            now + 1800,
            key,
            version,
            hashlib.sha256(content).hexdigest(),
            vector.copy(),
            opinion,
        )
        return {**result, "feedback_token": token, "review": dict(opinion)}

    def close(self):
        if self.reviewer:
            self.reviewer.close()

    def receipt(self, key, token):
        record = self.recent.get(token)
        if not record or record[1] != key or record[0] < time.monotonic():
            raise NotFoundError("图片记录已过期，请重新分类。")
        return record

    async def opinion(self, key, token):
        _, _, version, _, _, status = self.receipt(key, token)
        if (await asyncio.to_thread(self.store.status, key))["version"] != version:
            raise conflict()
        return dict(status)

    async def review(self, key, token, answers, validation):
        _, _, version, digest, vector, _ = self.receipt(key, token)
        tree = await asyncio.to_thread(self.store.read, key)
        if tree.version != version:
            raise conflict()
        self.ensure_compatible(tree)
        if not answers or answers.keys() - set(tree.paths):
            raise ValidationError("请明确标记要反馈的分类。")
        if validation and len(answers) != len(tree.paths):
            raise ValidationError("验证图片需逐项完成所有分类的审核。")
        await asyncio.to_thread(self.store.review, key, tree, digest, vector, answers, validation)
        return {"recorded": len(answers), "version": version}

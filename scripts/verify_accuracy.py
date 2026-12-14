"""Real-dataset accuracy benchmark comparing Zero-Shot (bare / prompt-enriched) vs Few-Shot calibration.

Evaluates all 662 images from data/dataset/ (8 parent categories / 40 leaf categories)
without any leakage on Few-Shot (2 calibration images per leaf held out strictly from evaluation).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np

from classifyanything.application.taxonomy_svc import DATASET_OPTIONAL_ALIASES
from classifyanything.core.config import load_settings
from classifyanything.core.logging import configure_logging
from classifyanything.domain.entities import CategoryItem, Taxonomy
from classifyanything.domain.math_ops import (
    build_category_prompts,
    compile_taxonomy,
    fuse_prototypes,
    l2_normalize,
    score_and_rank,
)
from classifyanything.infrastructure.image.fast_decoder import UniversalImageDecoder
from classifyanything.infrastructure.image.preprocessor import ImagePreprocessor
from classifyanything.infrastructure.inference.factory import build_engines


def _evaluate(
    embeddings: list[tuple[str, str, np.ndarray]],
    compiled,
    *,
    logit_scale: float,
    logit_bias: float,
    scoring_mode: str,
) -> dict[str, object]:
    total = len(embeddings)
    leaf_top1 = 0
    leaf_top3 = 0
    parent_top1 = 0
    per_parent: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])  # [leaf1, parent1, total]

    for true_parent, true_leaf, emb in embeddings:
        preds, _ = score_and_rank(
            emb,
            compiled,
            logit_scale=logit_scale,
            logit_bias=logit_bias,
            scoring_mode=scoring_mode,
            top_k=3,
        )
        per_parent[true_parent][2] += 1
        if preds[0].name == true_leaf:
            leaf_top1 += 1
            per_parent[true_parent][0] += 1
        if any(p.name == true_leaf for p in preds[:3]):
            leaf_top3 += 1
        if preds[0].parent_name == true_parent:
            parent_top1 += 1
            per_parent[true_parent][1] += 1

    return {
        "samples": total,
        "parent_top1": round(parent_top1 / max(total, 1) * 100.0, 2),
        "leaf_top1": round(leaf_top1 / max(total, 1) * 100.0, 2),
        "leaf_top3": round(leaf_top3 / max(total, 1) * 100.0, 2),
        "per_parent": {
            p: {
                "samples": v[2],
                "parent_top1": round(v[1] / max(v[2], 1) * 100.0, 2),
                "leaf_top1": round(v[0] / max(v[2], 1) * 100.0, 2),
            }
            for p, v in sorted(per_parent.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Zero-Shot & Few-Shot accuracy on real dataset")
    parser.add_argument("--config", default="configs/cpu_prod.yaml")
    parser.add_argument("--dataset-dir", default="data/dataset")
    parser.add_argument("--few-shot-k", type=int, default=2)
    parser.add_argument("--few-shot-alpha", type=float, default=0.45)
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()

    configure_logging(level="WARNING")
    cfg = load_settings(config_file=args.config)
    ds_dir = Path(args.dataset_dir)

    vision_engine, text_engine = build_engines(cfg)
    vision_engine.warmup([1], cfg.image.target_size)
    decoder = UniversalImageDecoder(
        target_size=cfg.image.target_size,
        enable_turbojpeg=cfg.image.enable_turbojpeg,
    )
    pre = ImagePreprocessor(
        target_size=cfg.image.target_size,
        mean=cfg.image.mean,
        std=cfg.image.std,
        extreme_aspect_ratio=cfg.image.extreme_aspect_ratio,
    )

    print(f"Extracting embeddings for all images in {ds_dir} using {vision_engine.backend_name} ...")
    t0 = time.perf_counter()
    by_leaf: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    all_records: list[tuple[str, str, np.ndarray]] = []
    decode_errors = 0

    for parent_dir in sorted(p for p in ds_dir.iterdir() if p.is_dir()):
        for leaf_dir in sorted(c for c in parent_dir.iterdir() if c.is_dir()):
            for fp in sorted(f for f in leaf_dir.iterdir() if f.is_file()):
                try:
                    rgb, _ = decoder.decode(fp.read_bytes())
                    tensor = pre.preprocess(rgb)
                    emb = vision_engine.encode_images(tensor)[0]
                    by_leaf[(parent_dir.name, leaf_dir.name)].append(emb)
                    all_records.append((parent_dir.name, leaf_dir.name, emb))
                except Exception as exc:
                    decode_errors += 1
                    print(f"  [DECODE ERROR] {fp}: {exc}")

    print(f"Encoded {len(all_records)} images in {time.perf_counter() - t0:.2f}s (decode_errors={decode_errors})")

    def _build_compiled(with_aliases: bool, visual_map: dict[str, np.ndarray] | None, alpha: float):
        cats: list[CategoryItem] = []
        for idx, (p_name, l_name) in enumerate(sorted(by_leaf.keys()), start=1):
            aliases = DATASET_OPTIONAL_ALIASES.get(l_name, []) if with_aliases else []
            cat = CategoryItem(
                id=f"cat_{idx:02d}",
                name=l_name,
                parent_id=p_name,
                parent_name=p_name,
                aliases=aliases,
            )
            prompts = build_category_prompts(
                cat,
                cfg.classification.zh_prompt_templates,
                cfg.classification.en_prompt_templates,
            )
            t_vec = l2_normalize(text_engine.encode_texts(prompts).mean(axis=0))
            cat.prototype = t_vec
            if visual_map and l_name in visual_map:
                cat.visual_prototype = visual_map[l_name]
            cats.append(cat)
        return compile_taxonomy(
            Taxonomy(taxonomy_id="eval", name="eval", categories=cats),
            few_shot_alpha=alpha,
        )

    # 1. Pure Zero-Shot (bare folder names only)
    comp_bare = _build_compiled(with_aliases=False, visual_map=None, alpha=0.0)
    res_bare = _evaluate(
        all_records,
        comp_bare,
        logit_scale=vision_engine.logit_scale,
        logit_bias=vision_engine.logit_bias,
        scoring_mode=vision_engine.scoring_mode,
    )

    # 2. Prompt-Enriched Zero-Shot (Chinese-primary + English aliases, 0ms runtime cost)
    comp_alias = _build_compiled(with_aliases=True, visual_map=None, alpha=0.0)
    res_alias = _evaluate(
        all_records,
        comp_alias,
        logit_scale=vision_engine.logit_scale,
        logit_bias=vision_engine.logit_bias,
        scoring_mode=vision_engine.scoring_mode,
    )

    # 3. Few-Shot Hybrid Calibration (strictly held-out evaluation, 0ms runtime cost!)
    visual_map: dict[str, np.ndarray] = {}
    held_out: list[tuple[str, str, np.ndarray]] = []
    for (p_name, l_name), vecs in sorted(by_leaf.items()):
        k_cal = min(args.few_shot_k, max(1, len(vecs) // 3))
        cal_vecs = np.vstack(vecs[:k_cal])
        visual_map[l_name] = l2_normalize(cal_vecs.mean(axis=0))
        for v in vecs[k_cal:]:
            held_out.append((p_name, l_name, v))

    comp_fewshot = _build_compiled(
        with_aliases=True, visual_map=visual_map, alpha=args.few_shot_alpha
    )
    res_fewshot = _evaluate(
        held_out,
        comp_fewshot,
        logit_scale=vision_engine.logit_scale,
        logit_bias=vision_engine.logit_bias,
        scoring_mode=vision_engine.scoring_mode,
    )

    print("\n" + "=" * 78)
    print(f"Accuracy Report on Real Dataset ({len(all_records)} images, 8 Parents / 40 Leaves)")
    print(f"Backend: {vision_engine.backend_name} | Model: {vision_engine.model_id}")
    print("=" * 78)
    print(f"1. Zero-Shot (Bare Chinese Names, N={res_bare['samples']}): "
          f"Parent Top-1={res_bare['parent_top1']}% | Leaf Top-1={res_bare['leaf_top1']}% | Leaf Top-3={res_bare['leaf_top3']}%")
    print(f"2. Zero-Shot + Bilingual Aliases (0ms extra, N={res_alias['samples']}): "
          f"Parent Top-1={res_alias['parent_top1']}% | Leaf Top-1={res_alias['leaf_top1']}% | Leaf Top-3={res_alias['leaf_top3']}%")
    print(f"3. {args.few_shot_k}-Shot Visual Prototype Fusion (0ms extra, Held-Out N={res_fewshot['samples']}): "
          f"Parent Top-1={res_fewshot['parent_top1']}% | Leaf Top-1={res_fewshot['leaf_top1']}% | Leaf Top-3={res_fewshot['leaf_top3']}%")
    print("=" * 78)

    full_report = {
        "backend": vision_engine.backend_name,
        "model_id": vision_engine.model_id,
        "decode_errors": decode_errors,
        "zero_shot_bare": res_bare,
        "zero_shot_bilingual_aliases": res_alias,
        "few_shot_held_out": res_fewshot,
    }
    if args.output_json:
        Path(args.output_json).write_text(
            json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    vision_engine.close()
    text_engine.close()


if __name__ == "__main__":
    main()

"""Train opt-in Chinese-CLIP heads for any reviewed local workbench taxonomy."""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import closing
from pathlib import Path

import numpy as np

from classifyanything.application.classification_svc import ClassificationService
from classifyanything.core.config import load_settings
from classifyanything.domain.feedback import annotations, fit
from classifyanything.infrastructure.cache.memory_cache import InMemoryCache
from classifyanything.infrastructure.image.fast_decoder import UniversalImageDecoder
from classifyanything.infrastructure.inference.chinese_clip import ChineseClipEngine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("directory", type=Path, help="Local root for relative image paths")
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/chinese_clip_trial.yaml"))
    parser.add_argument(
        "--descriptions", type=Path, help="Optional JSON object of user-provided descriptions"
    )
    parser.add_argument(
        "--precision-first",
        action="store_true",
        help="Require 90% leave-one-out precision on reviewed data",
    )
    args = parser.parse_args()
    root = args.directory.resolve(strict=True)
    if not root.is_dir() or args.output.exists() or args.output.suffix != ".npz":
        parser.error("Expected local directory and a new .npz output")
    cfg = load_settings(args.config)
    if (
        cfg.model.profile != "chinese_clip_b16"
        or not cfg.classification.background_bank
        or cfg.image.target_size != 224
    ):
        parser.error("Expected a Chinese-CLIP 224 experiment configuration with a reference bank")
    data = json.loads(args.annotations.read_text("utf-8-sig"))
    paths = data["categories"]
    if (
        not isinstance(paths, list)
        or not 1 <= len(paths) <= 500
        or any(not isinstance(p, str) or not p.strip() or p != p.strip() for p in paths)
    ):
        parser.error("Invalid categories")
    items = [r for r in data["items"] if r["labels"] is not None]
    if not 1 <= len(items) <= 3000:
        parser.error("Expected 1..3000 fully reviewed rows")
    files = {}
    reviewed = []
    for row in items:
        relative = Path(row["path"])
        if relative.anchor or ".." in relative.parts:
            parser.error("Only relative local paths are allowed")
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            parser.error("Image outside the input directory")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if row.get("sha256", digest) != digest:
            parser.error("Reviewed image content changed")
        files[digest] = path
        reviewed.append({"sha256": digest, "labels": row["labels"]})
    ids, truth = annotations(paths, reviewed, list(files))
    hints = json.loads(args.descriptions.read_text("utf-8-sig")) if args.descriptions else {}
    engine = ChineseClipEngine(Path(cfg.model.model_dir), cfg.runtime.cpu_num_threads)
    decoder = UniversalImageDecoder(target_size=224)
    config = cfg.classification.model_copy(update={"feedback_file": None})
    with closing(
        ClassificationService(
            vision_engine=engine,
            text_engine=engine,
            cache=InMemoryCache(),
            config=config,
            scheduler=None,
            preprocessor=engine,
            decoder=decoder,
            fetcher=None,
        )
    ) as service:
        compiled, _ = service._compile_adhoc_labels_sync(paths, 0.5, descriptions=hints)
        vectors = []
        for digest, path in files.items():
            image = path.read_bytes()
            if hashlib.sha256(image).hexdigest() != digest:
                raise ValueError("Image changed while training")
            rgb, _ = decoder.decode(image)
            vectors.append(engine.encode_images(engine.preprocess(rgb))[0])
    cols, weights, cutoffs = fit(
        np.stack(vectors)[ids], truth, min_precision=0.9 if args.precision_first else 0.5
    )
    if not len(cols):
        parser.error(
            "Insufficient positive/negative examples or weak leave-one-out scores; no artifact created"
        )
    with args.output.open("xb") as f:
        np.savez(
            f,
            version=1,
            model_id=engine.model_id,
            backend=engine.backend_name,
            size=224,
            paths=np.array(paths)[cols],
            texts=compiled.matrix[cols],
            weights=weights,
            cutoffs=cutoffs,
        )
    print(f"{len(ids)} unique examples; {len(cols)}/{len(paths)} heads saved to {args.output}")


if __name__ == "__main__":
    main()

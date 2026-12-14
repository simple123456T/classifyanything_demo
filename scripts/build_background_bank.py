"""Build a Chinese-CLIP reference bank from an unlabeled directory, without folder labels."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from classifyanything.domain.background import load_background
from classifyanything.domain.evaluation import diverse_bank
from classifyanything.infrastructure.image.fast_decoder import UniversalImageDecoder
from classifyanything.infrastructure.inference.chinese_clip import ChineseClipEngine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, default=Path(".cache/chinese_clip_b16"))
    parser.add_argument(
        "--diverse-limit", type=int, help="Optional farthest-first selection, minimum 32"
    )
    args = parser.parse_args()
    if args.diverse_limit is not None and args.diverse_limit < 32:
        parser.error("The reference bank needs at least 32 distinct images")
    if not args.images.is_dir() or args.output.exists() or args.output.suffix != ".npz":
        parser.error("Supply an image directory and a new .npz file")
    engine = ChineseClipEngine(args.model, 6)
    decoder = UniversalImageDecoder(target_size=224)
    seen = {}
    vectors = []
    for path in sorted(args.images.rglob("*")):
        if not path.is_file():
            continue
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest in seen:
            continue
        rgb, _ = decoder.decode(data)
        vectors.append(engine.encode_images(engine.preprocess(rgb))[0])
        seen[digest] = len(vectors) - 1
    if len(vectors) < 32:
        parser.error("At least 32 distinct images are required")
    matrix = np.stack(vectors)
    hashes = np.array(list(seen))
    if args.diverse_limit:
        selected = diverse_bank(matrix, list(seen), excluded=set(), limit=args.diverse_limit)
        if len(selected) < 32:
            parser.error("Insufficient diversity after filtering near duplicates")
        matrix = matrix[selected]
        hashes = hashes[selected]
    with args.output.open("xb") as f:
        np.savez(f, model_id=engine.model_id, vectors=matrix, hashes=hashes)
    load_background(args.output, engine.model_id, engine.embedding_dim)
    print(f"{len(matrix)} selected from {len(vectors)} unique images -> {args.output}")


if __name__ == "__main__":
    main()

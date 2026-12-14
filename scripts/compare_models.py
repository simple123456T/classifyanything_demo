"""Evaluate frozen SigLIP2, Chinese-CLIP and RAM++ outputs using identical masks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from freeze_lab import LAB, gallery

from classifyanything.domain.background import background_stats
from classifyanything.domain.evaluation import Trial, diverse_bank
from classifyanything.domain.math_ops import l2_normalize


def bank(key, rows, test):
    base = np.load(LAB / f"{key}.npz", allow_pickle=False)
    hashes = [r["sha256"] for r in rows]
    if not np.array_equal(base["hashes"], hashes):
        raise ValueError("Gallery hash mismatch")
    extra = np.load(
        ".cache/bench_dynamic_6.npz" if key == "sig" else ".cache/chinese_clip_b16/bench.npz",
        allow_pickle=False,
    )
    external = {
        h: i for i, h in enumerate(extra["hashes"]) if int(h[:8], 16) % 5 < 3 and h not in hashes
    }
    old = extra["x"][list(external.values())]
    mixed = np.vstack([old, base["vectors"]])
    all_hashes = [*external, *hashes]
    held = {h for h, is_test in zip(hashes, test, strict=True) if is_test}
    selected = diverse_bank(mixed, all_hashes, excluded=held, limit=400)
    np.savez(
        LAB / f"{key}_bank.npz",
        model_id=base["model_id"],
        vectors=mixed[selected],
        hashes=np.array(all_hashes)[selected],
    )
    print(key, "bank", len(old), "->", len(selected), "gallery", sum(selected >= len(old)))
    return base, old, mixed[selected]


def text_vectors(key, paths, descriptions):
    from classifyanything.domain.semantics import prompts_for
    from classifyanything.infrastructure.inference.chinese_clip import ChineseClipEngine
    from classifyanything.infrastructure.inference.openvino_engine import OpenVINOTextEngine
    from classifyanything.infrastructure.inference.tokenizer_adapter import FastTokenizerAdapter

    if key == "cn":
        engine = ChineseClipEngine(Path(".cache/chinese_clip_b16"), 6)
    else:
        folder = Path("models/siglip2_b32_256")
        meta = json.loads((folder / "model_meta.json").read_text("utf8"))
        engine = OpenVINOTextEngine(
            folder / "openvino/text_fp16.xml",
            FastTokenizerAdapter.from_model_dir(folder, meta),
            meta,
            num_threads=6,
        )
    words = list(dict.fromkeys(paths + [s.rsplit(" / ", 1)[-1] for s in paths]))
    vectors = engine.encode_texts([p for w in words for p in prompts_for(w)])
    forms = dict(zip(words, l2_normalize(vectors.reshape(len(words), 4, -1).mean(1)), strict=True))
    names = l2_normalize(np.stack([forms[p] + forms[p.rsplit(" / ", 1)[-1]] for p in paths]))
    desc = engine.encode_texts([descriptions[p] for p in paths])
    return names, l2_normalize(names + desc)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--descriptions", type=Path)
    parser.add_argument("--output", type=Path, default=LAB / "metrics.json")
    parser.add_argument("--ram", type=Path)
    args = parser.parse_args()
    ref, rows, test = gallery()
    paths = ref["categories"]
    from classifyanything.domain.semantics import describe

    descriptions = json.loads(args.descriptions.read_text("utf8")) if args.descriptions else {}
    descriptions = {p: descriptions.get(p) or describe(p) for p in paths}
    truth = np.array([[p in row["labels"] for p in paths] for row in rows])
    results = {}

    def record(name, scores):
        groups = {}
        for branch in [None, "人物"]:
            cols = [i for i, p in enumerate(paths) if branch is None or p.split(" / ")[0] == branch]
            trial = Trial([paths[i] for i in cols], truth[:, cols], test)
            metrics = trial.evaluate(scores[:, cols])
            groups[branch or "all"] = metrics
            print(
                name,
                branch,
                *(round(metrics[k] or 0, 4) for k in ("precision", "recall", "f1")),
                metrics["false_accepts"],
                "/",
                metrics["negatives"],
                flush=True,
            )
        results[name] = groups

    for key in ["sig", "cn"]:
        base, old, mixed = bank(key, rows, test)
        names, enriched = text_vectors(key, paths, descriptions)
        for label, vec in [("name", names), ("auto", enriched)]:
            raw = base["vectors"] @ vec.T
            for source, background in [("old", old), ("diverse", mixed)]:
                mean, std = background_stats(background, vec)
                margin = (raw - mean) / std - 2
                name = f"{key}_{label}_{source}"
                scores = 1 / (1 + np.exp(-margin.clip(-40, 40)))
                record(name, scores)
                np.savez(
                    LAB / f"{name}.npz",
                    paths=paths,
                    hashes=base["hashes"],
                    scores=scores,
                    texts=vec,
                )
    if args.ram:
        with np.load(args.ram, allow_pickle=False) as ram:
            if ram["paths"].tolist() != paths:
                raise ValueError("RAM++ output not aligned")
            if ram["hashes"].tolist() != [
                r["sha256"] for r, t in zip(rows, test, strict=True) if t
            ]:
                raise ValueError("Incomplete RAM++ evaluation")
            for k in ("name", "auto"):
                scores = np.zeros(truth.shape)
                scores[test] = ram[k]
                record("ram_" + k, scores)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()

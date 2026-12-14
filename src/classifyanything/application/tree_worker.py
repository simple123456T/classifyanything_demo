"""Standalone local worker. Only verified corrections may produce a new tree snapshot."""

from __future__ import annotations

import argparse
import time
from dataclasses import replace

import numpy as np

from classifyanything.core.config import load_settings
from classifyanything.domain.evaluation import counts, expand
from classifyanything.domain.feedback import fit
from classifyanything.domain.tree import Tree
from classifyanything.infrastructure.persistence.tree_store import TreeStore


def train(tree: Tree, rows):
    keys = tree.keys()
    validation = [
        (x, [a[k] for k in keys]) for held, x, a in rows if held and all(k in a for k in keys)
    ]
    updates = []
    report = {"validation": len(validation), "classes": {}, "published": updates}
    current = tree
    if validation:
        test_x = np.stack([x for x, _ in validation])
        truth = np.array([y for _, y in validation], bool)
        raw = tree.logits(test_x) >= 0
        baseline = expand(tree.paths, raw)
    for i, key in enumerate(keys):
        examples = [(x, a[key]) for held, x, a in rows if not held and key in a]
        positives = sum(v for _, v in examples)
        negatives = len(examples) - positives
        entry = {"positive": positives, "negative": negatives, "status": "need_training"}
        report["classes"][tree.paths[i]] = entry
        if positives < 6 or negatives < 10:
            continue
        entry["status"] = "need_validation"
        if not validation or min(truth[:, i].sum(), (~truth[:, i]).sum()) < 10:
            continue
        x = np.stack([v for v, _ in examples])
        y = np.array([[v] for _, v in examples], bool)
        cols, weights, cutoffs = fit(x, y, min_precision=0.9)
        entry["status"] = "rejected"
        if not len(cols):
            continue
        proposal = current.with_head(i, weights[0], cutoffs[0])
        proposed_raw = raw.copy()
        proposed_raw[:, i] = test_x @ weights[0] >= cutoffs[0]
        after = expand(tree.paths, proposed_raw)
        before_counts = counts(truth[:, i], baseline[:, i])
        after_counts = counts(truth[:, i], after[:, i])
        entry.update(before=before_counts, after=after_counts)
        # A child may change its ancestors. Never trade more false accepts or misses there.
        if (
            (after_counts["precision"] or 0) < 0.9
            or (after_counts["recall"] or 0) < 0.9
            or (after_counts["f1"] or 0) <= (before_counts["f1"] or 0)
            or np.any((after & ~truth).sum(0) > (baseline & ~truth).sum(0))
            or np.any((~after & truth).sum(0) > (~baseline & truth).sum(0))
        ):
            continue
        current = proposal
        raw = proposed_raw
        baseline = after
        updates.append(tree.paths[i])
        entry["status"] = "published"
    return (replace(current, version=tree.version + 1) if updates else None), report


def process_one(store: TreeStore) -> bool:
    job = store.next_job()
    if job is None:
        return False
    key, ticket, tree, rows = job
    candidate, report = train(tree, rows)
    store.finish(key, ticket, tree.version, candidate, report)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/classification_v1.yaml")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    path = load_settings(args.config).storage.tree_db
    if path is None:
        parser.error("Set storage.tree_db")
    store = TreeStore(path)
    while True:
        worked = process_one(store)
        if args.once:
            break
        if not worked:
            time.sleep(2)


if __name__ == "__main__":
    main()

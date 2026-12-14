"""Publish aggregate, local-only trial results. No paths to source images, identifiers or OCR text."""

import json
from pathlib import Path

import numpy as np
from freeze_lab import LAB, gallery


def read(name):
    return json.loads((LAB / f"{name}.json").read_text("utf8"))


def main():
    _, _, test = gallery()
    metrics = read("metrics")
    audit = {}
    for key in ["sig", "cn"]:
        for suffix in ["simulation", "simulation_strict"]:
            name = f"{key}_{suffix}"
            metrics[name] = read(name)
        x = np.load(LAB / f"{key}.npz", allow_pickle=False)["vectors"]
        bank = np.load(LAB / f"{key}_bank.npz", allow_pickle=False)["vectors"]
        audit[key] = {
            "dev_above_098": int(((x[test] @ x[~test].T).max(1) >= 0.98).sum()),
            "bank_above_098": int(((x[test] @ bank.T).max(1) >= 0.98).sum()),
        }
    ms = {
        name: np.percentile(
            np.load(LAB / f"{name}.npz", allow_pickle=False)["ms"], [50, 95]
        ).tolist()
        for name in ["sig", "cn", "ram_scores"]
    }
    report = {
        "trials": metrics,
        "ms_p50_p95": ms,
        "similarity_audit": audit,
        "review": read("review"),
        "quantization": read("quantization"),
        "service": read("service"),
    }
    dest = Path("docs/lab_20261214")
    dest.mkdir(exist_ok=True)
    (dest / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )
    template = Path("scripts/lab_report.html").read_text("utf-8-sig")
    raw = json.dumps(report, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    (dest / "index.html").write_text(template.replace("/*DATA*/null", raw), encoding="utf8")


if __name__ == "__main__":
    main()

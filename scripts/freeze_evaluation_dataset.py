"""Fingerprint an evaluation folder while keeping every source file in place."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO

from classifyanything.infrastructure.image.fast_decoder import sniff_image_format


def fingerprint(stream: BinaryIO, expected: os.stat_result) -> dict[str, str]:
    before = os.fstat(stream.fileno())
    identity = (expected.st_size, expected.st_mtime_ns, expected.st_dev, expected.st_ino)
    if (before.st_size, before.st_mtime_ns, before.st_dev, before.st_ino) != identity:
        return {"issue": "changed_after_enumeration"}
    image_format = sniff_image_format(stream.read(64))
    stream.seek(0)
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
    after = os.fstat(stream.fileno())
    if (after.st_size, after.st_mtime_ns, after.st_dev, after.st_ino) != identity:
        return {"issue": "changed_while_reading"}
    result = {"format": image_format, "sha256": digest}
    if not image_format or image_format == "UNKNOWN":
        result["issue"] = "unknown_image_format"
    return result


def freeze(root: Path, output: Path) -> dict:
    if not root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {root}")
    if output.is_relative_to(root):
        raise ValueError("Store the manifest outside the evaluation directory.")

    started_at = datetime.now(UTC).isoformat()
    start = time.perf_counter()
    files = sorted(path for path in root.rglob("*") if path.is_file())
    sizes: dict[Path, os.stat_result | None] = {}
    for path in files:
        try:
            sizes[path] = path.stat()
        except OSError:
            sizes[path] = None
    enumerated = time.perf_counter()
    classes: Counter[str] = Counter()
    issues: Counter[str] = Counter()
    formats: Counter[str] = Counter()
    hashes: Counter[str] = Counter()
    labels_by_hash: dict[str, set[str]] = {}
    bytes_read = 0

    print(f"Enumerated {len(files):,} files; hashing frozen file list.", flush=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        dir=output.parent,
        prefix=output.name + ".",
        encoding="utf-8",
        newline="\n",
        delete=False,
    ) as handle:
        temp = Path(handle.name)
        try:
            for index, path in enumerate(files, 1):
                relative = path.relative_to(root)
                category = " / ".join(relative.parts[:-1])
                expected = sizes[path]
                row = {"path": relative.as_posix(), "category": category}
                if expected is None:
                    row["issue"] = "unavailable_after_enumeration"
                else:
                    row.update(bytes=expected.st_size, mtime_ns=expected.st_mtime_ns)
                    try:
                        with path.open("rb") as stream:
                            row.update(fingerprint(stream, expected))
                    except OSError:
                        row["issue"] = "unreadable_file"
                if "sha256" in row:
                    digest = row["sha256"]
                    hashes[digest] += 1
                    labels_by_hash.setdefault(digest, set()).add(category)
                    formats[row["format"]] += 1
                    bytes_read += row["bytes"]
                if "issue" in row:
                    issues[row["issue"]] += 1
                classes[category] += 1
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                if index % 5000 == 0:
                    print(f"Fingerprinted {index:,}/{len(files):,}", flush=True)
            handle.close()
            temp.replace(output)
        finally:
            temp.unlink(missing_ok=True)

    return {
        "started_at_utc": started_at,
        "root": str(root),
        "files": len(files),
        "bytes": bytes_read,
        "distinct_hashes": len(hashes),
        "exact_duplicate_extra_files": sum(count - 1 for count in hashes.values()),
        "cross_label_duplicate_groups": sum(len(labels) > 1 for labels in labels_by_hash.values()),
        "categories": dict(classes),
        "formats": dict(formats),
        "issues": dict(issues),
        "enumeration_seconds": round(enumerated - start, 3),
        "fingerprint_seconds": round(time.perf_counter() - enumerated, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Folder whose subdirectory paths are the labels")
    parser.add_argument("manifest", type=Path, help="Destination JSONL file outside the dataset")
    args = parser.parse_args()
    manifest = args.manifest.resolve()
    summary = freeze(args.root.resolve(), manifest)
    summary_path = manifest.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

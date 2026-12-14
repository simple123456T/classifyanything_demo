"""Local visual descriptions: explicit user wording wins over offline generated hints."""

from __future__ import annotations

import json
from pathlib import Path


def load_hints(path: Path | None) -> dict[str, str]:
    if path is None or not path.is_file():
        return {}
    data = json.loads(path.read_text("utf-8-sig"))
    if not isinstance(data, dict):
        raise TypeError("Expected an object keyed by full category path")
    return {
        k: v.strip()
        for k, v in data.items()
        if isinstance(v, str) and 0 < len(v.strip()) <= 120 and v.isprintable() and "<|" not in v
    }


def prompts_for(path: str) -> list[str]:
    return [path, f"一张关于{path}的图片", f"画面中的主要内容是{path}", f"这是一张{path}的照片"]


def describe(path: str) -> str:
    parts = [s.strip() for s in path.split(" / ")]
    name = parts[-1]
    context = "、".join(parts[:-1])
    if name.endswith(("截图", "界面")):
        return f"屏幕画面中可见{name}的文字、图标和界面布局。"
    if name.endswith(("合影", "合照", "集体照")):
        return "两人或多人一起摆姿势，面向同一镜头拍合照。"
    return f"画面中清晰可见{name}，属于{context}。" if context else f"画面中能清晰辨认出{name}。"


def resolve_hints(
    paths: list[str], generated: dict[str, str], user: dict[str, str] | None = None
) -> dict[str, str]:
    result = {}
    for path in paths:
        text = (
            (user or {}).get(path, "").strip() or generated.get(path, "").strip() or describe(path)
        )
        result[path] = text[:120]
    return result

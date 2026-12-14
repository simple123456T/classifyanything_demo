"""Standalone lightweight HTTP image server for manual URL testing against data/dataset/."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import uvicorn
from fastapi import FastAPI, HTTPException, Response

from classifyanything.infrastructure.image.fast_decoder import sniff_image_format
from classifyanything.infrastructure.persistence.sqlite_repo import SQLiteTaxonomyRepository

_MIME = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
    "GIF": "image/gif",
    "BMP": "image/bmp",
    "TIFF": "image/tiff",
    "ICO": "image/x-icon",
    "AVIF": "image/avif",
    "HEIF": "image/heif",
}


def build_image_server_app(dataset_dir: Path) -> FastAPI:
    root = dataset_dir.resolve()
    app = FastAPI(title="ClassifyAnything Local Test Image Server")

    @app.get("/images/{rel_path:path}")
    async def get_image(rel_path: str) -> Response:
        target = (root / rel_path).resolve()
        try:
            target.relative_to(root)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="Invalid path") from exc
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Image not found")
        raw = target.read_bytes()
        fmt = sniff_image_format(raw)
        return Response(content=raw, media_type=_MIME.get(fmt, "application/octet-stream"))

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve local dataset images as real HTTP URLs")
    parser.add_argument("--dataset-dir", default="data/dataset")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--sync-db", default="data/classify.db")
    args = parser.parse_args()

    ds_dir = Path(args.dataset_dir)
    if not ds_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {ds_dir}")

    if args.sync_db:
        async def _sync() -> int:
            repo = SQLiteTaxonomyRepository(args.sync_db)
            await repo.init()
            n = await repo.sync_local_dataset_urls(ds_dir, f"http://{args.host}:{args.port}/images")
            await repo.close()
            return n

        indexed = asyncio.run(_sync())
        print(f"Indexed {indexed} image URLs into {args.sync_db} (base=http://{args.host}:{args.port}/images)")

    app = build_image_server_app(ds_dir)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

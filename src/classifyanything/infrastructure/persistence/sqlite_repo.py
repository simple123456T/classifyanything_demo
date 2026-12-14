"""Zero-dependency SQLite (WAL mode) persistence for taxonomies and local demo URL table."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import aiosqlite
import numpy as np
import orjson

from classifyanything.domain.entities import CategoryItem, Taxonomy


def _vec_to_b64(vec: np.ndarray | None) -> str | None:
    if vec is None:
        return None
    return base64.b64encode(np.asarray(vec, dtype=np.float32).tobytes()).decode("ascii")


def _b64_to_vec(val: str | None) -> np.ndarray | None:
    if not val:
        return None
    raw = base64.b64decode(val)
    return np.frombuffer(raw, dtype=np.float32).copy()


def _serialize_categories(categories: list[CategoryItem]) -> str:
    payload = [
        {
            "id": c.id,
            "name": c.name,
            "parent_id": c.parent_id,
            "parent_name": c.parent_name,
            "aliases": c.aliases,
            "description": c.description,
            "negative_prompts": c.negative_prompts,
            "threshold": c.threshold,
            "few_shot_count": c.few_shot_count,
            "visual_prototype_b64": _vec_to_b64(c.visual_prototype),
            "prototype_b64": _vec_to_b64(c.prototype),
        }
        for c in categories
    ]
    return orjson.dumps(payload).decode("utf-8")


def _deserialize_categories(raw: str) -> list[CategoryItem]:
    items = orjson.loads(raw)
    return [
        CategoryItem(
            id=d["id"],
            name=d["name"],
            parent_id=d.get("parent_id"),
            parent_name=d.get("parent_name"),
            aliases=d.get("aliases", []),
            description=d.get("description", ""),
            negative_prompts=d.get("negative_prompts", []),
            threshold=d.get("threshold"),
            few_shot_count=int(d.get("few_shot_count", 0)),
            visual_prototype=_b64_to_vec(d.get("visual_prototype_b64")),
            prototype=_b64_to_vec(d.get("prototype_b64")),
        )
        for d in items
    ]


class SQLiteTaxonomyRepository:
    """Standalone enterprise-ready SQLite repository with WAL concurrency and local URL index."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._conn: aiosqlite.Connection | None = None

    async def init(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(str(self.db_path))
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute("PRAGMA journal_mode=WAL;")
        await self._conn.execute("PRAGMA synchronous=NORMAL;")
        await self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS taxonomies (
                taxonomy_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                version INTEGER NOT NULL,
                default_threshold REAL NOT NULL,
                model_id TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                categories_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        await self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS local_image_urls (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                rel_path TEXT UNIQUE NOT NULL,
                image_url TEXT NOT NULL,
                parent_category TEXT NOT NULL,
                leaf_category TEXT NOT NULL,
                file_ext TEXT NOT NULL,
                size_bytes INTEGER NOT NULL
            )
            """
        )
        await self._conn.commit()

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("SQLiteTaxonomyRepository.init() was not called")
        return self._conn

    async def save(self, taxonomy: Taxonomy) -> None:
        conn = self._require_conn()
        cats_json = _serialize_categories(taxonomy.categories)
        await conn.execute(
            """
            INSERT INTO taxonomies (
                taxonomy_id, name, version, default_threshold, model_id,
                description, categories_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(taxonomy_id) DO UPDATE SET
                name=excluded.name,
                version=excluded.version,
                default_threshold=excluded.default_threshold,
                model_id=excluded.model_id,
                description=excluded.description,
                categories_json=excluded.categories_json,
                updated_at=excluded.updated_at
            """,
            (
                taxonomy.taxonomy_id,
                taxonomy.name,
                taxonomy.version,
                taxonomy.default_threshold,
                taxonomy.model_id,
                taxonomy.description,
                cats_json,
                taxonomy.created_at.isoformat(),
                taxonomy.updated_at.isoformat(),
            ),
        )
        await conn.commit()

    def _row_to_taxonomy(self, row: aiosqlite.Row) -> Taxonomy:
        return Taxonomy(
            taxonomy_id=row["taxonomy_id"],
            name=row["name"],
            version=int(row["version"]),
            default_threshold=float(row["default_threshold"]),
            model_id=row["model_id"],
            description=row["description"],
            categories=_deserialize_categories(row["categories_json"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    async def get(self, taxonomy_id: str) -> Taxonomy | None:
        conn = self._require_conn()
        async with conn.execute(
            "SELECT * FROM taxonomies WHERE taxonomy_id = ?", (taxonomy_id,)
        ) as cur:
            row = await cur.fetchone()
        return self._row_to_taxonomy(row) if row else None

    async def list_all(self) -> list[Taxonomy]:
        conn = self._require_conn()
        async with conn.execute("SELECT * FROM taxonomies ORDER BY updated_at DESC") as cur:
            rows = await cur.fetchall()
        return [self._row_to_taxonomy(r) for r in rows]

    async def delete(self, taxonomy_id: str) -> bool:
        conn = self._require_conn()
        cur = await conn.execute(
            "DELETE FROM taxonomies WHERE taxonomy_id = ?", (taxonomy_id,)
        )
        await conn.commit()
        return cur.rowcount > 0

    async def sync_local_dataset_urls(
        self,
        dataset_dir: Path,
        base_url: str,
    ) -> int:
        """Index a local <parent>/<leaf>/<file> dataset directory into local_image_urls table."""
        conn = self._require_conn()
        if not dataset_dir.is_dir():
            return 0

        base = base_url.rstrip("/")
        rows: list[tuple[str, str, str, str, str, int]] = []
        for path in sorted(dataset_dir.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(dataset_dir).as_posix()
            parts = rel.split("/")
            parent_cat = parts[0] if len(parts) >= 3 else "默认"
            leaf_cat = parts[1] if len(parts) >= 3 else (parts[0] if len(parts) >= 2 else "未分类")
            encoded_rel = "/".join(quote(seg, safe="") for seg in parts)
            url = f"{base}/{encoded_rel}"
            rows.append((rel, url, parent_cat, leaf_cat, path.suffix.lower(), path.stat().st_size))

        await conn.execute("DELETE FROM local_image_urls")
        await conn.executemany(
            """
            INSERT INTO local_image_urls
                (rel_path, image_url, parent_category, leaf_category, file_ext, size_bytes)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        await conn.commit()
        return len(rows)

    async def query_local_image_urls(
        self,
        *,
        parent_category: str | None = None,
        leaf_category: str | None = None,
        limit: int = 24,
        random_order: bool = False,
    ) -> list[dict[str, Any]]:
        conn = self._require_conn()
        clauses: list[str] = []
        params: list[Any] = []
        if parent_category:
            clauses.append("parent_category = ?")
            params.append(parent_category)
        if leaf_category:
            clauses.append("leaf_category = ?")
            params.append(leaf_category)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order = "ORDER BY RANDOM()" if random_order else "ORDER BY id ASC"
        sql = f"SELECT * FROM local_image_urls {where} {order} LIMIT ?"
        params.append(limit)
        async with conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def get_local_dataset_summary(self) -> dict[str, Any]:
        conn = self._require_conn()
        async with conn.execute(
            """
            SELECT parent_category, leaf_category, COUNT(*) AS cnt
            FROM local_image_urls
            GROUP BY parent_category, leaf_category
            ORDER BY parent_category, cnt DESC
            """
        ) as cur:
            rows = await cur.fetchall()
        total = sum(int(r["cnt"]) for r in rows)
        parents: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            parents.setdefault(r["parent_category"], []).append(
                {"leaf": r["leaf_category"], "count": int(r["cnt"])}
            )
        return {
            "total_images": total,
            "parent_count": len(parents),
            "leaf_count": len(rows),
            "hierarchy": parents,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

"""Enterprise PostgreSQL repository adapter (asyncpg) for multi-replica cluster deployments."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from classifyanything.domain.entities import Taxonomy
from classifyanything.infrastructure.persistence.sqlite_repo import (
    _deserialize_categories,
    _serialize_categories,
)


class PostgresTaxonomyRepository:
    """Async PostgreSQL repository implementing TaxonomyRepositoryPort."""

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        self._pool: Any = None

    async def init(self) -> None:
        import asyncpg

        self._pool = await asyncpg.create_pool(dsn=self.dsn, min_size=2, max_size=10)
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS taxonomies (
                    taxonomy_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    default_threshold DOUBLE PRECISION NOT NULL,
                    model_id TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    categories_json TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL
                )
                """
            )

    async def save(self, taxonomy: Taxonomy) -> None:
        cats_json = _serialize_categories(taxonomy.categories)
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO taxonomies (
                    taxonomy_id, name, version, default_threshold, model_id,
                    description, categories_json, created_at, updated_at
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                ON CONFLICT(taxonomy_id) DO UPDATE SET
                    name=EXCLUDED.name,
                    version=EXCLUDED.version,
                    default_threshold=EXCLUDED.default_threshold,
                    model_id=EXCLUDED.model_id,
                    description=EXCLUDED.description,
                    categories_json=EXCLUDED.categories_json,
                    updated_at=EXCLUDED.updated_at
                """,
                taxonomy.taxonomy_id,
                taxonomy.name,
                taxonomy.version,
                taxonomy.default_threshold,
                taxonomy.model_id,
                taxonomy.description,
                cats_json,
                taxonomy.created_at,
                taxonomy.updated_at,
            )

    @staticmethod
    def _row_to_taxonomy(row: Any) -> Taxonomy:
        return Taxonomy(
            taxonomy_id=row["taxonomy_id"],
            name=row["name"],
            version=int(row["version"]),
            default_threshold=float(row["default_threshold"]),
            model_id=row["model_id"],
            description=row["description"],
            categories=_deserialize_categories(row["categories_json"]),
            created_at=row["created_at"]
            if isinstance(row["created_at"], datetime)
            else datetime.fromisoformat(str(row["created_at"])),
            updated_at=row["updated_at"]
            if isinstance(row["updated_at"], datetime)
            else datetime.fromisoformat(str(row["updated_at"])),
        )

    async def get(self, taxonomy_id: str) -> Taxonomy | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM taxonomies WHERE taxonomy_id = $1", taxonomy_id
            )
        return self._row_to_taxonomy(row) if row else None

    async def list_all(self) -> list[Taxonomy]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch("SELECT * FROM taxonomies ORDER BY updated_at DESC")
        return [self._row_to_taxonomy(r) for r in rows]

    async def delete(self, taxonomy_id: str) -> bool:
        async with self._pool.acquire() as conn:
            res = await conn.execute(
                "DELETE FROM taxonomies WHERE taxonomy_id = $1", taxonomy_id
            )
        return res.endswith("1")

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

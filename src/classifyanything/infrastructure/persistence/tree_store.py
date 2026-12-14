"""SQLite snapshots and a coalescing learning queue; no original images are stored."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from classifyanything.core.exceptions import ClassifyError, NotFoundError, ValidationError
from classifyanything.domain.tree import Tree


def conflict():
    return ClassifyError(
        "分类版本已变化，请刷新后重试。", error_code="ERR_TREE_CONFLICT", status_code=409
    )


class TreeStore:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS trees(
                owner TEXT, name TEXT, version INTEGER, manifest TEXT NOT NULL, data BLOB NOT NULL,
                reason TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY(owner,name,version));
            CREATE TABLE IF NOT EXISTS reviews(
                owner TEXT, name TEXT, digest TEXT, runtime TEXT, validation INTEGER NOT NULL,
                vector BLOB NOT NULL, answers TEXT NOT NULL, PRIMARY KEY(owner,name,digest));
            CREATE TABLE IF NOT EXISTS learning(
                owner TEXT, name TEXT, ticket TEXT, report TEXT, PRIMARY KEY(owner,name));
            """)

    @contextmanager
    def connection(self, write=False):
        db = sqlite3.connect(self.path, timeout=5)
        try:
            with db:
                if write:
                    db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    @staticmethod
    def _current(db, key):
        return db.execute(
            "SELECT coalesce(max(version),0) FROM trees WHERE owner=? AND name=?", key
        ).fetchone()[0]

    @staticmethod
    def _insert(db, key, tree, reason):
        db.execute(
            "INSERT INTO trees(owner,name,version,manifest,data,reason) VALUES(?,?,?,?,?,?)",
            (*key, tree.version, json.dumps(tree.manifest()), tree.dump(), reason),
        )

    def publish(self, key, tree: Tree, reason: str):
        with self.connection(True) as db:
            if self._current(db, key) != tree.version - 1:
                raise conflict()
            self._insert(db, key, tree, reason)
            db.execute("DELETE FROM learning WHERE owner=? AND name=?", key)

    def read(self, key, version=None):
        with self.connection() as db:
            row = db.execute(
                "SELECT manifest,data FROM trees WHERE owner=? AND name=? AND (? IS NULL OR version=?) ORDER BY version DESC LIMIT 1",
                (*key, version, version),
            ).fetchone()
        if not row:
            raise NotFoundError("未找到指定分类树或版本。")
        return Tree.restore(*row)

    def status(self, key):
        with self.connection() as db:
            db.execute("BEGIN")
            history = db.execute(
                "SELECT version,reason,created FROM trees WHERE owner=? AND name=? ORDER BY version DESC LIMIT 50",
                key,
            ).fetchall()
            if not history:
                raise NotFoundError("尚未创建分类树。")
            manifest = db.execute(
                "SELECT manifest FROM trees WHERE owner=? AND name=? AND version=?",
                (*key, history[0][0]),
            ).fetchone()[0]
            job = db.execute(
                "SELECT ticket,report FROM learning WHERE owner=? AND name=?", key
            ).fetchone()
            totals = dict(
                db.execute(
                    "SELECT validation,count(*) FROM reviews WHERE owner=? AND name=? AND runtime=? GROUP BY validation",
                    (*key, json.loads(manifest)["runtime"]),
                )
            )
        return {
            **json.loads(manifest),
            "history": [{"version": v, "reason": r, "created": t} for v, r, t in history],
            "training_images": totals.get(0, 0),
            "validation_images": totals.get(1, 0),
            "pending": bool(job and job[0]),
            "report": json.loads(job[1]) if job and job[1] else None,
        }

    def review(self, key, tree, digest, vector, answers, validation):
        with self.connection(True) as db:
            if self._current(db, key) != tree.version:
                raise conflict()
            row = db.execute(
                "SELECT validation,answers,runtime FROM reviews WHERE owner=? AND name=? AND digest=?",
                (*key, digest),
            ).fetchone()
            if row and bool(row[0]) != validation:
                raise ValidationError("同一张图片不能在训练集和验证集间切换。")
            previous = json.loads(row[1]) if row and row[2] == tree.runtime else {}
            if (
                not row
                and db.execute(
                    "SELECT count(*) FROM reviews WHERE owner=? AND name=?", key
                ).fetchone()[0]
                >= 3000
            ):
                raise ValidationError("每棵树最多支持 3000 张已审核图片。")
            keys = dict(zip(tree.paths, tree.keys(), strict=True))
            valid = set(keys.values())
            merged = {k: v for k, v in previous.items() if k in valid}
            merged.update({keys[p]: v for p, v in answers.items()})
            if any(
                merged.get(keys[p]) is True
                and any(merged.get(keys[a]) is False for a in ancestors(p))
                for p in tree.paths
            ):
                raise ValidationError("子类命中时，上级分类不能标为不匹配。请同时修改矛盾的反馈。")
            if row and previous == merged:
                return
            db.execute(
                "INSERT OR REPLACE INTO reviews VALUES(?,?,?,?,?,?,?)",
                (
                    *key,
                    digest,
                    tree.runtime,
                    validation,
                    vector.astype("f").tobytes(),
                    json.dumps(merged),
                ),
            )
            db.execute(
                "INSERT OR REPLACE INTO learning VALUES(?,?,?,NULL)", (*key, uuid.uuid4().hex)
            )

    def next_job(self):
        with self.connection() as db:
            row = db.execute(
                "SELECT owner,name,ticket FROM learning WHERE ticket IS NOT NULL ORDER BY rowid LIMIT 1"
            ).fetchone()
        if not row:
            return None
        key = row[:2]
        tree = self.read(key)
        with self.connection() as db:
            rows = db.execute(
                "SELECT validation,vector,answers FROM reviews WHERE owner=? AND name=? AND runtime=? ORDER BY digest",
                (*key, tree.runtime),
            ).fetchall()
        return (
            key,
            row[2],
            tree,
            [(bool(v), np.frombuffer(x, dtype="f"), json.loads(a)) for v, x, a in rows],
        )

    def finish(self, key, ticket, version, candidate, report):
        with self.connection(True) as db:
            if self._current(db, key) != version:
                return False
            changed = db.execute(
                "UPDATE learning SET ticket=NULL,report=? WHERE owner=? AND name=? AND ticket=?",
                (json.dumps(report), *key, ticket),
            ).rowcount
            if changed and candidate is not None:
                self._insert(db, key, candidate, "learning")
            return bool(changed)


def ancestors(path):
    while " / " in path:
        path = path.rsplit(" / ", 1)[0]
        yield path

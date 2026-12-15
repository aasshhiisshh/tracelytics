"""SQLite-backed persistent vector store (no RAM-only index)."""
from __future__ import annotations

import json
import math
import sqlite3
import struct
from pathlib import Path

from .errors import IncompatibleEmbeddingError


class SQLiteVectorStore:
    """Brute-force cosine search over a SQLite table. Durable, idempotent upsert.

    The embedding model id + dim are stored in meta on first write; any later
    open with a different id/dim raises IncompatibleEmbeddingError instead of
    mixing embedding spaces in one index.
    """

    def __init__(self, path: str | Path, embedding_model_id: str, embedding_dim: int):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.embedding_model_id = embedding_model_id
        self.embedding_dim = embedding_dim
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS vectors(
              chunk_id TEXT PRIMARY KEY, embedding_model_id TEXT, dim INTEGER,
              embedding BLOB, text TEXT, metadata TEXT);
        """)
        self._conn.commit()
        existing = self._conn.execute("SELECT value FROM meta WHERE key='embedding_model_id'").fetchone()
        if existing is None:
            with self._conn:
                self._conn.execute("INSERT INTO meta VALUES('embedding_model_id',?)", (embedding_model_id,))
                self._conn.execute("INSERT INTO meta VALUES('embedding_dim',?)", (str(embedding_dim),))
        else:
            if existing[0] != embedding_model_id:
                raise IncompatibleEmbeddingError(
                    f"vector store already uses embedding '{existing[0]}', refusing to mix with '{embedding_model_id}'")
            dim_row = self._conn.execute("SELECT value FROM meta WHERE key='embedding_dim'").fetchone()
            if dim_row and int(dim_row[0]) != embedding_dim:
                raise IncompatibleEmbeddingError(
                    f"vector store dim {dim_row[0]} != requested dim {embedding_dim}")

    def upsert(self, chunk_id: str, embedding: list[float], text: str, metadata: dict | None = None) -> None:
        if len(embedding) != self.embedding_dim:
            raise IncompatibleEmbeddingError(f"embedding dim {len(embedding)} != store dim {self.embedding_dim}")
        blob = struct.pack(f"{len(embedding)}f", *embedding)
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO vectors(chunk_id,embedding_model_id,dim,embedding,text,metadata) VALUES(?,?,?,?,?,?)",
                (chunk_id, self.embedding_model_id, self.embedding_dim, blob, text, json.dumps(metadata or {})))

    def count(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) c FROM vectors").fetchone()["c"] if False else
                   self._conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0])

    def delete_by_prefix(self, prefix: str) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM vectors WHERE chunk_id LIKE ?", (prefix + "%",))

    def clear(self) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM vectors")

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[dict]:
        rows = self._conn.execute("SELECT chunk_id, embedding, text, metadata FROM vectors").fetchall()
        qn = math.sqrt(sum(x * x for x in query_embedding)) or 1.0
        scored = []
        for chunk_id, blob, text, meta in rows:
            vec = struct.unpack(f"{len(blob) // 4}f", blob)
            vn = math.sqrt(sum(x * x for x in vec)) or 1.0
            score = sum(a * b for a, b in zip(query_embedding, vec)) / (qn * vn)
            scored.append({"chunk_id": chunk_id, "score": score, "text": text, "metadata": json.loads(meta or "{}")})
        scored.sort(key=lambda d: -d["score"])
        return scored[:top_k]

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass


class QdrantAdapter:
    """Optional Qdrant adapter. Raises a clear error if qdrant-client is absent."""

    def __init__(self, *args, **kwargs):
        try:
            import qdrant_client  # noqa: F401
        except ImportError as e:
            raise ImportError("qdrant-client is not installed; install tracelytics[qdrant]") from e
        raise NotImplementedError("QdrantAdapter is a stub in v0.1.0; use SQLiteVectorStore for local runs")

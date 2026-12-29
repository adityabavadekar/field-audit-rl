"""In-memory SQLite FTS5 bounded document search store with realistic truncated snippets."""

from __future__ import annotations

import re
import sqlite3
import threading
from typing import Any

from fieldaudit.world.types import Document

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _sanitize_fts_query(query: str) -> str:
    """Convert arbitrary text into a safe FTS5 OR query over alphanumeric tokens."""
    tokens = _TOKEN_RE.findall(query)
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in tokens[:12])


class DocumentStore:
    """In-memory SQLite FTS5 BM25 search index with strict query-budget enforcement."""

    def __init__(self, documents: tuple[Document, ...] | list[Document], max_queries: int) -> None:
        self._max_queries = max_queries
        self._queries_used = 0
        self._docs: dict[str, Document] = {d.doc_id: d for d in documents}

        self._lock = threading.Lock()
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.execute(
            "CREATE VIRTUAL TABLE docs_fts USING fts5("
            "doc_id UNINDEXED, category, title, room_hint, body, "
            "tokenize='porter unicode61')"
        )
        self._conn.executemany(
            "INSERT INTO docs_fts (doc_id, category, title, room_hint, body) VALUES (?, ?, ?, ?, ?)",
            [(d.doc_id, d.category, d.title, d.room_hint, d.body) for d in documents],
        )

    @property
    def max_queries(self) -> int:
        return self._max_queries

    @property
    def queries_used(self) -> int:
        return self._queries_used

    @property
    def queries_remaining(self) -> int:
        return max(0, self._max_queries - self._queries_used)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def search_docs(self, query: str, limit: int = 3) -> dict[str, Any]:
        """Search documents with BM25 ranking, returning clipped excerpts to mirror noisy logs."""
        if self._queries_used >= self._max_queries:
            return {
                "ok": False,
                "error": "doc_query_budget_exhausted",
                "queries_remaining": 0,
                "hits": [],
            }

        self._queries_used += 1
        fts_query = _sanitize_fts_query(query)
        if not fts_query:
            return {
                "ok": True,
                "query": query,
                "queries_remaining": self.queries_remaining,
                "hits": [],
                "message": "No matches. Use complete keywords or longer prefixes.",
            }

        clamped_limit = max(1, min(int(limit), 10))
        with self._lock:
            cur = self._conn.execute(
                "SELECT doc_id, category, title, room_hint, "
                "snippet(docs_fts, 4, '[', ']', '...', 16), bm25(docs_fts) AS score "
                "FROM docs_fts WHERE docs_fts MATCH ? "
                "ORDER BY score ASC, doc_id ASC LIMIT ?",
                (fts_query, clamped_limit),
            )
            rows = cur.fetchall()
        hits = []
        for row in rows:
            doc = self._docs[row[0]]
            snip = str(row[4])
            hits.append(
                {
                    "doc_id": row[0],
                    "category": row[1],
                    "title": row[2],
                    "room_hint": row[3],
                    "timestamp": doc.timestamp,
                    "snippet": snip,
                    "bm25": round(float(row[5]), 4),
                }
            )
        out: dict[str, Any] = {
            "ok": True,
            "query": query,
            "queries_remaining": self.queries_remaining,
            "hits": hits,
        }
        if not hits:
            out["message"] = "No matches. Use complete keywords or longer prefixes."
        return out

    def read_doc(self, doc_id: str) -> dict[str, Any]:
        """Read full document body, timestamp, and author role by ID."""
        if self._queries_used >= self._max_queries:
            return {
                "ok": False,
                "error": "doc_query_budget_exhausted",
                "queries_remaining": 0,
            }

        self._queries_used += 1
        doc = self._docs.get(doc_id)
        if doc is None:
            return {
                "ok": False,
                "error": f"unknown_doc_id:{doc_id}",
                "queries_remaining": self.queries_remaining,
            }

        return {
            "ok": True,
            "doc_id": doc.doc_id,
            "category": doc.category,
            "title": doc.title,
            "room_hint": doc.room_hint,
            "timestamp": doc.timestamp,
            "author_role": doc.author_role,
            "body": doc.body,
            "queries_remaining": self.queries_remaining,
        }

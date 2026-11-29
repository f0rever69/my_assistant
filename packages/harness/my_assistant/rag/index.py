"""Private per-workspace BM25 passage index."""

from __future__ import annotations

import hashlib
import os
import sqlite3
from collections import defaultdict
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from my_assistant.config.workspace import Workspace
from my_assistant.sandbox.workspace_search import (
    _SKIPPED_DIRS,
    _split_terms,
)

from .documents import (
    EXTRACTOR_VERSION,
    SUFFIXES,
    DocumentError,
    extract_passages,
    read_source,
    source_path,
    starts_with_qualification,
)
from .retrieval import Relevance, SearchTerms, query_variants

MAX_DOCUMENTS = 500
MAX_ENTRIES = 10_000
MAX_INDEX_CHARS = 10_000_000


def passage_id(relative: str, version: str, ordinal: int) -> str:
    return hashlib.sha256(
        f"{relative}\0{version}\0{EXTRACTOR_VERSION}\0{ordinal}".encode()
    ).hexdigest()


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    path: str
    version: str
    location: str
    text: str


class KnowledgeIndex:
    def __init__(
        self,
        db_path: Path,
        workspace: Workspace,
        *,
        resolve_workspace: Callable[[], Workspace] | None = None,
    ):
        self.db_path = db_path
        self.workspace = workspace
        self.resolve_workspace = resolve_workspace

    def current_workspace(self) -> Workspace:
        workspace = (
            self.resolve_workspace() if self.resolve_workspace else self.workspace
        )
        if (workspace.id, workspace.root_fingerprint) != (
            self.workspace.id,
            self.workspace.root_fingerprint,
        ):
            raise PermissionError("Knowledge base workspace identity changed")
        return workspace

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.db_path, timeout=10)
        try:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS catalog (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS documents (
                    path TEXT PRIMARY KEY, version TEXT NOT NULL, extractor TEXT NOT NULL, chars INTEGER NOT NULL
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS passages USING fts5(
                    chunk_id UNINDEXED, path UNINDEXED, location UNINDEXED, text UNINDEXED,
                    title_terms, words, cjk_grams
                );
                CREATE TABLE IF NOT EXISTS passage_order (
                    path TEXT NOT NULL, ordinal INTEGER NOT NULL, chunk_id TEXT UNIQUE NOT NULL,
                    passage_rowid INTEGER NOT NULL, section INTEGER NOT NULL, block INTEGER NOT NULL,
                    PRIMARY KEY (path, ordinal)
                );
            """)
        except Exception:
            db.close()
            raise
        return db

    @staticmethod
    def _catalog(db: sqlite3.Connection) -> dict:
        return dict(db.execute("SELECT key, value FROM catalog"))

    def refresh(self, source: str | None = None) -> dict:
        workspace = self.current_workspace()
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            catalog = self._catalog(db)
            if source is None:
                source = catalog.get("source")
                if source is None:
                    raise ValueError("Choose a knowledge base directory using --source")
            root = source_path(workspace, source)
            if not root.is_dir():
                raise ValueError("Knowledge base source must be a directory")
            old = {
                path: (version, extractor, chars)
                for path, version, extractor, chars in db.execute(
                    "SELECT * FROM documents"
                )
            }
            kept = set()
            skipped = []
            entries = imported = total_chars = 0
            for directory, folders, files in os.walk(root, followlinks=False):
                folders[:] = sorted(
                    name
                    for name in folders
                    if not name.startswith(".") and name not in _SKIPPED_DIRS
                )
                for folder in folders[:]:
                    try:
                        workspace.resolve(Path(directory) / folder)
                    except (OSError, PermissionError):
                        folders.remove(folder)
                entries += len(folders) + len(files)
                if entries > MAX_ENTRIES:
                    skipped.append({"path": ".", "reason": "scan_limit"})
                    break
                for name in sorted(files):
                    path = Path(directory) / name
                    if path.suffix.lower() not in SUFFIXES:
                        continue
                    relative = path.relative_to(workspace.root).as_posix()
                    if len(kept) >= MAX_DOCUMENTS:
                        skipped.append({"path": ".", "reason": "document_limit"})
                        break
                    try:
                        raw, version = read_source(workspace, relative)
                        previous = old.get(relative)
                        if previous and previous[:2] == (version, EXTRACTOR_VERSION):
                            chars = previous[2]
                        else:
                            passages = extract_passages(path.suffix.lower(), raw)
                            chars = sum(len(passage.text) for passage in passages)
                        if total_chars + chars > MAX_INDEX_CHARS:
                            raise DocumentError("index_text_limit")
                        if not previous or previous[:2] != (version, EXTRACTOR_VERSION):
                            self._remove(db, relative)
                            title = " ".join(_split_terms(path.stem)[0])
                            for ordinal, passage in enumerate(passages):
                                chunk_id = passage_id(relative, version, ordinal)
                                words, grams = _split_terms(passage.text)
                                row = db.execute(
                                    "INSERT INTO passages VALUES (?, ?, ?, ?, ?, ?, ?)",
                                    (
                                        chunk_id,
                                        relative,
                                        passage.location,
                                        passage.text,
                                        title,
                                        " ".join(words),
                                        " ".join(grams),
                                    ),
                                )
                                db.execute(
                                    "INSERT INTO passage_order VALUES (?, ?, ?, ?, ?, ?)",
                                    (
                                        relative,
                                        ordinal,
                                        chunk_id,
                                        row.lastrowid,
                                        passage.section,
                                        passage.block,
                                    ),
                                )
                            db.execute(
                                "INSERT INTO documents VALUES (?, ?, ?, ?)",
                                (relative, version, EXTRACTOR_VERSION, chars),
                            )
                            imported += 1
                        kept.add(relative)
                        total_chars += chars
                    except (OSError, DocumentError) as exc:
                        reason = (
                            str(exc)
                            if isinstance(exc, DocumentError)
                            else (
                                "not_readable"
                                if not isinstance(exc, PermissionError)
                                else "permission_denied"
                            )
                        )
                        skipped.append(
                            {
                                "path": relative
                                if reason != "permission_denied"
                                else None,
                                "reason": reason,
                            }
                        )
                if len(kept) >= MAX_DOCUMENTS:
                    break
            for relative in old.keys() - kept:
                self._remove(db, relative)
            revision = int(catalog.get("revision", "0")) + 1
            db.executemany(
                "INSERT OR REPLACE INTO catalog VALUES (?, ?)",
                (
                    ("source", root.relative_to(workspace.root).as_posix()),
                    ("revision", str(revision)),
                ),
            )
            return {
                "revision": revision,
                "indexed": len(kept),
                "imported": imported,
                "skipped": skipped,
            }

    @staticmethod
    def _remove(db: sqlite3.Connection, relative: str) -> None:
        db.execute("DELETE FROM passage_order WHERE path = ?", (relative,))
        db.execute("DELETE FROM passages WHERE path = ?", (relative,))
        db.execute("DELETE FROM documents WHERE path = ?", (relative,))

    def list_documents(self) -> list[dict]:
        workspace = self.current_workspace()
        with closing(self._connect()) as db:
            return [
                {"path": path, "version": version}
                for path, version in db.execute(
                    "SELECT path, version FROM documents ORDER BY path"
                )
                if self._current_version(workspace, path) == version
            ]

    @staticmethod
    def _current_version(workspace: Workspace, path: str) -> str | None:
        try:
            return read_source(workspace, path)[1]
        except (OSError, DocumentError):
            return None

    def revision(self) -> int:
        with closing(self._connect()) as db:
            return int(self._catalog(db).get("revision", "0"))

    def search(
        self,
        question: str,
        *,
        variants: tuple[str, ...] = (),
        limit: int = 12,
    ) -> tuple[int, list[Hit]]:
        revision, hits, _ = self._search(
            question, variants, limit, include_adjacent=False
        )
        return revision, hits

    def search_for_answer(
        self, question: str, *, variants: tuple[str, ...] = ()
    ) -> tuple[int, list[Hit], dict[str, list[Hit]]]:
        return self._search(question, variants, 8, include_adjacent=True)

    def _search(
        self,
        question: str,
        variants: tuple[str, ...],
        limit: int,
        *,
        include_adjacent: bool,
    ) -> tuple[int, list[Hit], dict[str, list[Hit]]]:
        if not 1 <= limit <= 40:
            raise ValueError("Search limit must be between 1 and 40")
        workspace = self.current_workspace()
        with closing(self._connect()) as db, db:
            db.execute("BEGIN")
            revision = int(self._catalog(db).get("revision", "0"))
            if revision == 0:
                raise ValueError("Build the knowledge base index first")
            if db.execute(
                "SELECT 1 FROM documents WHERE extractor != ? LIMIT 1",
                (EXTRACTOR_VERSION,),
            ).fetchone():
                raise ValueError(
                    "Knowledge base uses older chunks. Run kb index to refresh it."
                )
            ranks = defaultdict(float)
            hits: dict[str, Hit] = {}
            best: dict[str, Relevance] = {}
            versions: dict[str, str | None] = {}
            for query in query_variants(question, variants):
                candidates = self._rank_query(db, workspace, query, limit, versions)
                for rank, (hit, relevance) in enumerate(candidates, 1):
                    ranks[hit.chunk_id] += 1 / (60 + rank)
                    hits[hit.chunk_id] = hit
                    best[hit.chunk_id] = max(
                        best.get(hit.chunk_id, relevance), relevance
                    )
            selected = [
                hits[key]
                for key in sorted(
                    hits, key=lambda key: (best[key], ranks[key], key), reverse=True
                )[:limit]
            ]
            if include_adjacent:
                selected, related = self._with_adjacent(db, selected, limit)
                return revision, selected, related
            return revision, selected, {}

    @staticmethod
    def _with_adjacent(
        db: sqlite3.Connection, hits: list[Hit], limit: int
    ) -> tuple[list[Hit], dict[str, list[Hit]]]:
        # Reserve no more than two slots, so direct results retain most of the budget.
        context_slots = min(2, limit - 1)
        direct_limit = limit - context_slots
        ranked = {hit.chunk_id: hit for hit in hits}
        direct_ids = {hit.chunk_id for hit in hits[:direct_limit]}
        additions: dict[str, Hit] = {}
        related_ids: dict[str, set[str]] = defaultdict(set)
        for rank, anchor in enumerate(hits):
            rows = db.execute(
                """
                SELECT p.chunk_id, p.path, p.location, p.text,
                       neighbor.ordinal > anchor.ordinal, neighbor.block = anchor.block
                FROM passage_order anchor
                JOIN passage_order neighbor ON neighbor.path = anchor.path
                    AND neighbor.section = anchor.section
                    AND neighbor.ordinal IN (anchor.ordinal - 1, anchor.ordinal + 1)
                JOIN passages p ON p.rowid = neighbor.passage_rowid
                WHERE anchor.chunk_id = ?
                ORDER BY neighbor.ordinal
                """,
                (anchor.chunk_id,),
            )
            for chunk_id, path, location, text, follows, same_block in rows:
                if not (
                    same_block
                    or starts_with_qualification(text if follows else anchor.text)
                ):
                    continue
                if (
                    rank < direct_limit
                    and chunk_id not in direct_ids
                    and chunk_id not in additions
                    and len(additions) < context_slots
                ):
                    additions[chunk_id] = ranked.get(chunk_id) or Hit(
                        chunk_id, path, anchor.version, location, text
                    )
                related_ids[anchor.chunk_id].add(chunk_id)
                related_ids[chunk_id].add(anchor.chunk_id)
        primary = [hit for hit in hits if hit.chunk_id not in additions]
        selected = primary[: limit - len(additions)] + list(additions.values())
        related = {
            hit.chunk_id: [
                neighbor
                for neighbor in selected
                if neighbor.chunk_id in related_ids[hit.chunk_id]
            ]
            for hit in selected
            if hit.chunk_id in related_ids
        }
        return selected, related

    def _rank_query(
        self,
        db: sqlite3.Connection,
        workspace: Workspace,
        query: SearchTerms,
        limit: int,
        versions: dict[str, str | None],
    ) -> list[tuple[Hit, Relevance]]:
        candidates: dict[str, tuple[Hit, Relevance, int, int]] = {}
        for pass_number, match in enumerate(query.expressions()):
            rows = db.execute(
                """
                SELECT p.chunk_id, p.path, d.version, p.location, p.text, p.words
                FROM passages p JOIN documents d ON p.path = d.path
                WHERE passages MATCH ? AND d.extractor = ?
                ORDER BY bm25(passages, 0, 0, 0, 0, 3, 1, 0.25), p.chunk_id
                LIMIT ?
                """,
                (match, EXTRACTOR_VERSION, limit * 4),
            )
            for rank, row in enumerate(rows):
                hit = Hit(*row[:5])
                if hit.chunk_id in candidates:
                    continue
                relevance = query.relevance(hit.text, row[5], hit.path)
                if relevance is None:
                    continue
                if hit.path not in versions:
                    versions[hit.path] = self._current_version(workspace, hit.path)
                if versions[hit.path] == hit.version:
                    candidates[hit.chunk_id] = (hit, relevance, pass_number, rank)
            if len(candidates) >= limit:
                break
        ranked = sorted(
            candidates.values(),
            key=lambda item: (item[1], -item[2], -item[3]),
            reverse=True,
        )
        return [(hit, relevance) for hit, relevance, _, _ in ranked[:limit]]

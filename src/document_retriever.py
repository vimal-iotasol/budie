"""Local Markdown indexing and retrieval for ServiceNow documentation."""

from __future__ import annotations

import argparse
import hashlib
import logging
import re
import sqlite3
import sys
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)

CHUNK_CHARS = 3600
CHUNK_OVERLAP = 250
PROGRESS_INTERVAL = 500


def chunk_markdown(text: str, max_chars: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split Markdown into bounded passages, preferring paragraph boundaries."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []

    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", normalized) if part.strip()]
    chunks: list[str] = []
    current = ""

    def add_oversized(paragraph: str) -> None:
        step = max(1, max_chars - overlap)
        for start in range(0, len(paragraph), step):
            piece = paragraph[start : start + max_chars].strip()
            if piece:
                chunks.append(piece)

    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            add_oversized(paragraph)
            continue

        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) <= max_chars:
            current = candidate
            continue

        if current:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = f"{tail}\n\n{paragraph}".strip()
            if len(current) > max_chars:
                current = paragraph
        else:
            current = paragraph

    if current:
        chunks.append(current)
    return chunks


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.execute(
        "CREATE TABLE IF NOT EXISTS documents ("
        "source TEXT PRIMARY KEY, digest TEXT NOT NULL)"
    )
    connection.execute(
        "CREATE TABLE IF NOT EXISTS passages ("
        "id INTEGER PRIMARY KEY, source TEXT NOT NULL, content TEXT NOT NULL)"
    )
    connection.execute(
        "CREATE VIRTUAL TABLE IF NOT EXISTS passages_fts USING "
        "fts5(source UNINDEXED, content, tokenize='unicode61')"
    )


def _delete_source(connection: sqlite3.Connection, source: str) -> None:
    rows = connection.execute(
        "SELECT rowid FROM passages_fts WHERE source = ?", (source,)
    ).fetchall()
    connection.executemany(
        "DELETE FROM passages_fts WHERE rowid = ?", ((row[0],) for row in rows)
    )
    connection.execute("DELETE FROM passages WHERE source = ?", (source,))
    connection.execute("DELETE FROM documents WHERE source = ?", (source,))


def index_documents(
    docs_dir: Path | str,
    index_path: Path | str,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> tuple[int, int]:
    """Incrementally index Markdown files and return (document_count, passage_count)."""
    docs_root = Path(docs_dir).expanduser().resolve()
    database_path = Path(index_path).expanduser().resolve()
    if not docs_root.is_dir():
        raise FileNotFoundError(f"Markdown directory not found: {docs_root}")

    database_path.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(path for path in docs_root.rglob("*.md") if path.is_file())
    current_sources: set[str] = set()
    connection = sqlite3.connect(database_path)
    try:
        _create_schema(connection)
        for position, path in enumerate(files, start=1):
            source = path.relative_to(docs_root).as_posix()
            current_sources.add(source)
            try:
                content_bytes = path.read_bytes()
                digest = hashlib.sha256(content_bytes).hexdigest()
                previous = connection.execute(
                    "SELECT digest FROM documents WHERE source = ?", (source,)
                ).fetchone()
                if previous and previous[0] == digest:
                    continue

                content = content_bytes.decode("utf-8", errors="replace")
                _delete_source(connection, source)
                for passage in chunk_markdown(content):
                    cursor = connection.execute(
                        "INSERT INTO passages(source, content) VALUES (?, ?)",
                        (source, passage),
                    )
                    connection.execute(
                        "INSERT INTO passages_fts(rowid, source, content) VALUES (?, ?, ?)",
                        (cursor.lastrowid, source, passage),
                    )
                connection.execute(
                    "INSERT INTO documents(source, digest) VALUES (?, ?)",
                    (source, digest),
                )
            except OSError as exc:
                logger.warning("Skipping unreadable Markdown file %s: %s", path, exc)

            if position % PROGRESS_INTERVAL == 0:
                connection.commit()
                if progress_callback:
                    progress_callback(position, len(files))

        stale_sources = connection.execute("SELECT source FROM documents").fetchall()
        for (source,) in stale_sources:
            if source not in current_sources:
                _delete_source(connection, source)

        connection.commit()
        if progress_callback:
            progress_callback(len(files), len(files))
        document_count = connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        passage_count = connection.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
        return int(document_count), int(passage_count)
    finally:
        connection.close()


class DocumentRetriever:
    """Retrieve relevant local Markdown excerpts from a built FTS5 index."""

    def __init__(
        self,
        index_path: Path | str,
        top_k: int = 5,
        max_context_chars: int = 10000,
    ) -> None:
        self.index_path = Path(index_path).expanduser().resolve()
        self.top_k = max(1, min(int(top_k), 10))
        self.max_context_chars = max(1000, min(int(max_context_chars), 24000))

    def retrieve(self, query: str) -> str:
        terms = list(dict.fromkeys(re.findall(r"[A-Za-z0-9_]{2,}", query)))[:20]
        if not terms or not self.index_path.is_file():
            return ""

        match_expression = " OR ".join(f'"{term}"' for term in terms)
        try:
            connection = sqlite3.connect(
                f"file:{self.index_path.as_posix()}?mode=ro", uri=True, timeout=2.0
            )
            try:
                rows = connection.execute(
                    "SELECT source, content, bm25(passages_fts) AS rank "
                    "FROM passages_fts WHERE passages_fts MATCH ? "
                    "ORDER BY rank LIMIT ?",
                    (match_expression, max(self.top_k * 8, 20)),
                ).fetchall()
            finally:
                connection.close()
        except sqlite3.Error as exc:
            logger.warning("Could not search local documentation index %s: %s", self.index_path, exc)
            return ""

        excerpts: list[str] = []
        seen_sources: set[str] = set()
        used_chars = 0
        for source, content, _rank in rows:
            if source in seen_sources:
                continue
            excerpt = f"[Source: {source}]\n{content.strip()}"
            remaining = self.max_context_chars - used_chars
            if remaining <= 0:
                break
            if len(excerpt) > remaining:
                excerpt = excerpt[:remaining].rstrip()
            excerpts.append(excerpt)
            seen_sources.add(source)
            used_chars += len(excerpt) + 2
            if len(excerpts) >= self.top_k:
                break

        return "\n\n".join(excerpts)


def _resolve_from_root(value: str, root: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build or update Budie's local Markdown search index.")
    parser.add_argument("--docs-dir", help="Markdown directory (default: ServiceNowDocs/markdown)")
    parser.add_argument("--index-path", help="SQLite index path (default: data/servicenow_docs.sqlite3)")
    args = parser.parse_args(argv)

    if getattr(sys, "frozen", False):
        root = Path(sys.executable).resolve().parent
    else:
        root = Path(__file__).resolve().parent.parent
    docs_dir = _resolve_from_root(args.docs_dir or "ServiceNowDocs/markdown", root)
    index_path = _resolve_from_root(args.index_path or "data/servicenow_docs.sqlite3", root)

    try:
        total_files = sum(1 for path in docs_dir.rglob("*.md") if path.is_file())

        def show_progress(done: int, total: int) -> None:
            if done == total or done % PROGRESS_INTERVAL == 0:
                print(f"Scanned {done:,} of {total:,} Markdown files...")

        document_count, passage_count = index_documents(docs_dir, index_path, show_progress)
    except (OSError, sqlite3.Error) as exc:
        print(f"Indexing failed: {exc}", file=sys.stderr)
        return 1

    print(f"Indexed {document_count:,} documents into {passage_count:,} passages.")
    print(f"Index: {index_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""Local Markdown indexing and retrieval for ServiceNow documentation."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import logging
import os
import re
import sqlite3
import sys
import threading
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)

CHUNK_CHARS = 2400
CHUNK_OVERLAP = 200
PROGRESS_INTERVAL = 1000

# Stopwords stripped before querying FTS5 so technical ServiceNow terms drive ranking
_QUERY_STOPWORDS = frozenset({
    "a", "about", "an", "and", "are", "as", "at", "be", "been", "being", "between",
    "but", "by", "can", "career", "challenging", "could", "describe", "did",
    "difference", "different", "do", "does", "doing", "done", "experience",
    "explain", "failure", "for", "from", "get", "give", "greatest", "had",
    "handle", "handled", "has", "have", "having", "he", "her", "here", "how",
    "i", "if", "in", "interview", "into", "is", "it", "its", "just", "know",
    "like", "make", "me", "mistake", "more", "my", "no", "not", "now", "of",
    "on", "or", "other", "our", "out", "personally", "platform", "please",
    "proud", "real", "resume", "say", "servicenow", "she", "should", "show",
    "situation", "so", "some", "strength", "such", "tell", "than", "that",
    "the", "their", "them", "then", "there", "these", "they", "this",
    "those", "time", "to", "too", "understand", "us", "use", "used", "using",
    "very", "was", "we", "weakness", "were", "what", "when", "where",
    "which", "who", "why", "will", "with", "work", "worked", "working",
    "works", "would", "you", "your", "yourself",
})

_BEHAVIORAL_PHRASE_RE = re.compile(
    r"\b(?:tell\s+me\s+about\s+(?:yourself|a\s+time|a\s+challenging|your\s+background)"
    r"|how\s+(?:do|did|would)\s+you\s+handle\b"
    r"|describe\s+a\s+(?:time|situation)\b"
    r"|walk\s+me\s+through\s+your\s+resume"
    r"|biggest\s+(?:weakness|strength|failure|mistake|challenge)"
    r"|conflict\s+with\s+(?:your|a)\s+(?:manager|teammate|colleague|coworker)"
    r"|why\s+(?:are\s+you\s+leaving|do\s+you\s+want\s+to\s+work))\b",
    re.IGNORECASE,
)

_BEHAVIORAL_GENERIC_NOUNS = frozenset({
    "project", "projects", "conflict", "conflicts", "manager", "managers",
    "team", "teammate", "teammates", "colleague", "colleagues", "coworker",
    "deadline", "deadlines", "challenge", "challenges", "leadership",
    "stakeholder", "stakeholders", "priority", "priorities", "feedback",
    "communication", "decision", "decisions", "mistake", "failure",
})

_SUPPORTED_DOC_EXTS = (".md", ".txt", ".pdf", ".docx")

_TECHNICAL_SYNONYMS: dict[str, tuple[str, ...]] = {
    "br": ("business", "rule"),
    "si": ("script", "include"),
    "cs": ("client", "script"),
    "atf": ("automated", "test", "framework"),
    "itsm": ("incident", "problem", "change"),
    "itom": ("discovery", "mapping"),
    "acl": ("access", "control"),
    "cmdb": ("configuration", "management"),
    "sla": ("service", "level", "agreement"),
    "mid": ("mid", "server"),
    "gr": ("gliderecord",),
    "gs": ("glidesystem",),
    "sso": ("single", "sign"),
    "k8s": ("kubernetes", "pod", "deployment"),
    "db": ("database", "sql", "index"),
    "api": ("rest", "endpoint", "http"),
    "ci": ("pipeline", "integration"),
    "cd": ("deployment", "delivery"),
    "aws": ("ec2", "s3", "lambda", "iam"),
    "llm": ("transformer", "embedding", "rag"),
    "rag": ("retrieval", "augmented", "embedding"),
    "sql": ("query", "index", "transaction"),
    "cache": ("redis", "ttl", "eviction"),
    "auth": ("oauth", "jwt", "token"),
    "jwt": ("token", "signature", "claims"),
    "orm": ("sqlalchemy", "hibernate", "model"),
}


def normalize_stream_name(stream: str) -> str:
    """Normalize display stream/area/tech-stack label (empty string means All Streams)."""
    cleaned = re.sub(r"\s+", " ", (stream or "").strip())
    if cleaned.lower() in ("", "all", "all streams", "all streams (unified)", "default"):
        return ""
    return cleaned


def _stream_slug(stream: str) -> str:
    clean = normalize_stream_name(stream).lower()
    if not clean:
        return ""
    slug = re.sub(r"[^a-z0-9]+", "-", clean).strip("-")
    return slug or "custom"


def _extract_document_text(path: Path) -> str:
    """Read text content cleanly from .md, .txt, .pdf, or .docx files."""
    ext = path.suffix.lower()
    if ext in (".md", ".txt"):
        return path.read_bytes().decode("utf-8", errors="replace")
    if ext == ".pdf":
        try:
            from pypdf import PdfReader  # type: ignore

            reader = PdfReader(str(path))
            pages = [(p.extract_text() or "").strip() for p in reader.pages]
            return "\n\n".join(p for p in pages if p)
        except Exception as exc:
            logger.warning("Failed to parse PDF %s: %s", path, exc)
            return ""
    if ext == ".docx":
        try:
            import docx  # type: ignore

            doc = docx.Document(str(path))
            parts = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
            for tbl in doc.tables:
                for row in tbl.rows:
                    cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
                    if cells:
                        parts.append(" | ".join(cells))
            return "\n\n".join(parts)
        except Exception as exc:
            logger.warning("Failed to parse DOCX %s: %s", path, exc)
            return ""
    return ""


def _unescape_md(text: str) -> str:
    return (
        text.replace(r"\(", "(")
        .replace(r"\)", ")")
        .replace(r"\[", "[")
        .replace(r"\]", "]")
        .replace(r"\_", "_")
        .replace(r"\*", "*")
    )

_OMITTED_IMAGE_RE = re.compile(r"^\\?\[Omitted image[^\]]*\\?\].*$", re.MULTILINE)
_YAML_FRONTMATTER_RE = re.compile(r"^\s*---\s*\n(.*?)\n---\s*\n?", re.DOTALL)


@dataclass
class DocHit:
    """A ranked documentation match from the local knowledge base."""

    source: str
    title: str
    content: str
    summary: str
    score: float = 0.0
    stream: str = ""


def extract_title_and_clean_body(raw_text: str, source: str = "") -> tuple[str, str]:
    """Extract clean document title/keywords from YAML frontmatter and strip noisy boilerplate."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    title = ""
    description = ""
    keywords = ""

    fm_match = _YAML_FRONTMATTER_RE.match(text)
    if fm_match:
        fm_block = fm_match.group(1)
        text = text[fm_match.end() :]
        for line in fm_block.splitlines():
            low = line.strip().lower()
            if low.startswith("title:"):
                title = line.split(":", 1)[1].strip().strip("\"'")
            elif low.startswith("description:"):
                description = line.split(":", 1)[1].strip().strip("\"'")
            elif low.startswith("keywords:"):
                keywords = line.split(":", 1)[1].strip().strip("[]\"'")

    # Strip omitted image captions and redundant markdown link noise
    text = _OMITTED_IMAGE_RE.sub("", text)
    # Collapse markdown links to readable labels while preserving text: [Label](url) -> Label
    text = re.sub(r"\[([^\]]+)\]\(https?://[^\)]+\)", r"\1", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    if not title:
        heading_match = re.search(r"^\s*#\s+(.+)$", text, re.MULTILINE)
        if heading_match:
            title = heading_match.group(1).strip()
        elif source:
            title = Path(source).stem.replace("-", " ").replace("_", " ").strip()

    # Build searchable title+metadata field so BM25 heavily rewards title/keyword/filename matches
    source_slug = Path(source).stem.replace("-", " ").replace("_", " ").strip() if source else ""
    meta_parts = [p for p in (title, source_slug, keywords) if p]
    searchable_title = " | ".join(dict.fromkeys(meta_parts))

    if description and description not in text[:300]:
        body = f"{description}\n\n{text}".strip() if text else description
    else:
        body = text

    return searchable_title or title, body


def _extract_first_summary(content: str, max_len: int = 260) -> str:
    """Pull a concise 1-2 sentence explanation from a cleaned passage."""
    lines = []
    for raw_line in content.splitlines():
        s = raw_line.strip()
        if not s or s.startswith("#") or s.startswith("---") or s.startswith("**Note:") or s == "|":
            continue
        # Strip leading markdown bullets/formatting
        clean_line = re.sub(r"^[-*•]\s+", "", s)
        clean_line = re.sub(r"\*\*([^*]+)\*\*", r"\1", clean_line)
        clean_line = _unescape_md(clean_line)
        clean_line = re.sub(r"\s+", " ", clean_line).strip()
        if len(clean_line) >= 20:
            lines.append(clean_line)
            if sum(len(x) for x in lines) >= max_len:
                break
    summary = " ".join(lines).strip()
    if len(summary) > max_len:
        # Cut cleanly at sentence or word boundary
        cut = summary[:max_len]
        last_period = cut.rfind(". ")
        if last_period >= max_len // 2:
            summary = cut[: last_period + 1]
        else:
            last_space = cut.rfind(" ")
            summary = (cut[:last_space] if last_space > 40 else cut).rstrip() + "..."
    return summary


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
    # Check if an older 2-column FTS5 schema exists; rebuild transparently if needed
    fts_row = connection.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='passages_fts'"
    ).fetchone()
    if fts_row and "title" not in (fts_row[0] or "").lower():
        connection.execute("DROP TABLE IF EXISTS passages_fts")
        connection.execute("DROP TABLE IF EXISTS passages")
        connection.execute("DROP TABLE IF EXISTS documents")

    connection.execute(
        "CREATE TABLE IF NOT EXISTS documents ("
        "source TEXT PRIMARY KEY, digest TEXT NOT NULL, stream TEXT NOT NULL DEFAULT '')"
    )
    connection.execute(
        "CREATE TABLE IF NOT EXISTS passages ("
        "id INTEGER PRIMARY KEY, source TEXT NOT NULL, content TEXT NOT NULL, stream TEXT NOT NULL DEFAULT '')"
    )
    # Migrate existing tables safely if created without stream column
    for tbl in ("documents", "passages"):
        cols = {row[1].lower() for row in connection.execute(f"PRAGMA table_info({tbl})").fetchall()}
        if "stream" not in cols:
            connection.execute(f"ALTER TABLE {tbl} ADD COLUMN stream TEXT NOT NULL DEFAULT ''")
    connection.execute(
        "CREATE VIRTUAL TABLE IF NOT EXISTS passages_fts USING "
        "fts5(source UNINDEXED, title, content, tokenize='porter unicode61')"
    )


def _delete_source(connection: sqlite3.Connection, source: str) -> None:
    rows = connection.execute(
        "SELECT rowid FROM passages_fts WHERE source = ?", (source,)
    ).fetchall()
    if rows:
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
    """Incrementally index Markdown/TXT/PDF/DOCX files using batch SQLite transactions."""
    docs_root = Path(docs_dir).expanduser().resolve()
    database_path = Path(index_path).expanduser().resolve()
    if not docs_root.is_dir():
        raise FileNotFoundError(f"Documents directory not found: {docs_root}")

    database_path.parent.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    for root_dir, _, filenames in os.walk(docs_root):
        for fname in filenames:
            if fname.lower().endswith(_SUPPORTED_DOC_EXTS):
                files.append(Path(root_dir) / fname)
    files.sort()

    current_sources: set[str] = set()
    connection = sqlite3.connect(database_path, timeout=30.0)
    try:
        # Maximize ingestion throughput for large doc corpora (50k+ files)
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA synchronous = OFF")
        connection.execute("PRAGMA temp_store = MEMORY")
        connection.execute("PRAGMA cache_size = -131072")  # 128 MB cache

        _create_schema(connection)
        existing_digests: dict[str, str] = dict(
            connection.execute("SELECT source, digest FROM documents").fetchall()
        )
        changed = False

        for position, path in enumerate(files, start=1):
            source = path.relative_to(docs_root).as_posix()
            current_sources.add(source)
            try:
                content_bytes = path.read_bytes()
                digest = hashlib.sha256(content_bytes).hexdigest()
                if existing_digests.get(source) == digest:
                    if position % PROGRESS_INTERVAL == 0 and progress_callback:
                        progress_callback(position, len(files))
                    continue

                changed = True
                raw_text = _extract_document_text(path)
                if not raw_text.strip():
                    continue
                title, clean_body = extract_title_and_clean_body(raw_text, source=source)

                if source in existing_digests:
                    _delete_source(connection, source)

                for passage in chunk_markdown(clean_body):
                    cursor = connection.execute(
                        "INSERT INTO passages(source, content) VALUES (?, ?)",
                        (source, passage),
                    )
                    connection.execute(
                        "INSERT INTO passages_fts(rowid, source, title, content) VALUES (?, ?, ?, ?)",
                        (cursor.lastrowid, source, title, passage),
                    )
                connection.execute(
                    "INSERT OR REPLACE INTO documents(source, digest) VALUES (?, ?)",
                    (source, digest),
                )
            except OSError as exc:
                logger.warning("Skipping unreadable Markdown file %s: %s", path, exc)

            if position % PROGRESS_INTERVAL == 0:
                connection.commit()
                if progress_callback:
                    progress_callback(position, len(files))

        for source in list(existing_digests.keys()):
            if source not in current_sources:
                _delete_source(connection, source)
                changed = True

        if changed:
            connection.commit()
            try:
                connection.execute("INSERT INTO passages_fts(passages_fts) VALUES ('optimize')")
                connection.commit()
            except sqlite3.Error:
                pass
        else:
            connection.commit()

        connection.execute("PRAGMA synchronous = NORMAL")
        if progress_callback:
            progress_callback(len(files), len(files))
        document_count = connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        passage_count = connection.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
        return int(document_count), int(passage_count)
    finally:
        connection.close()


class DocumentRetriever:
    """Ultra-fast local Markdown retriever backed by SQLite FTS5 + persistent memory cache."""

    def __init__(
        self,
        index_path: Path | str,
        top_k: int = 3,
        max_context_chars: int = 3600,
        docs_dir: Optional[Path | str] = None,
        active_stream: str = "",
    ) -> None:
        self.index_path = Path(index_path).expanduser().resolve()
        self.docs_dir = Path(docs_dir).expanduser().resolve() if docs_dir else None
        self.top_k = max(1, min(int(top_k), 10))
        self.max_context_chars = max(1000, min(int(max_context_chars), 24000))
        self.active_stream = normalize_stream_name(active_stream)

        self._lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = None
        self._conn_mtime: Optional[float] = None
        self._query_cache: "OrderedDict[str, list[DocHit]]" = OrderedDict()
        self._cache_max = 64
        self._index_thread: Optional[threading.Thread] = None
        self._indexing = False
        self._filename_cache: Optional[list[tuple[str, str]]] = None  # [(rel_source, lowercase_stem)]

    def set_active_stream(self, stream: str) -> str:
        """Set the active stream/tech-stack filter and clear query cache."""
        with self._lock:
            self.active_stream = normalize_stream_name(stream)
            self._query_cache.clear()
        return self.active_stream

    def close(self) -> None:
        """Close persistent SQLite connection cleanly."""
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None
                self._conn_mtime = None

    def add_document_file(self, file_path: Path | str, stream: str = "") -> int:
        """Index a single .md/.txt/.pdf/.docx file into the live knowledge SQLite index."""
        path = Path(file_path).expanduser().resolve()
        if not path.is_file() or not path.name.lower().endswith(_SUPPORTED_DOC_EXTS):
            return 0
        raw_text = _extract_document_text(path)
        if not raw_text.strip():
            return 0

        stream_name = normalize_stream_name(stream)
        slug = _stream_slug(stream_name)
        source = f"streams/{slug}/{path.name}" if slug else f"custom/{path.name}"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        title, clean_body = extract_title_and_clean_body(raw_text, source=source)
        if stream_name:
            title = f"{title} | {stream_name}" if title else stream_name
        passages = chunk_markdown(clean_body)
        if not passages:
            return 0

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self.close()
            connection = sqlite3.connect(self.index_path, timeout=30.0)
            try:
                _create_schema(connection)
                _delete_source(connection, source)
                for passage in passages:
                    cursor = connection.execute(
                        "INSERT INTO passages(source, content, stream) VALUES (?, ?, ?)",
                        (source, passage, stream_name),
                    )
                    connection.execute(
                        "INSERT INTO passages_fts(rowid, source, title, content) VALUES (?, ?, ?, ?)",
                        (cursor.lastrowid, source, title, passage),
                    )
                connection.execute(
                    "INSERT OR REPLACE INTO documents(source, digest, stream) VALUES (?, ?, ?)",
                    (source, digest, stream_name),
                )
                connection.commit()
            finally:
                connection.close()
            self._query_cache.clear()
            self._filename_cache = None
        return len(passages)

    def index_directory_into_stream(
        self,
        folder_path: Path | str,
        stream: str = "",
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> tuple[int, int]:
        """Recursively index all .md/.txt/.pdf/.docx files in folder_path tagged with `stream`."""
        folder = Path(folder_path).expanduser().resolve()
        if not folder.is_dir():
            return 0, 0
        stream_name = normalize_stream_name(stream) or folder.name.strip()
        slug = _stream_slug(stream_name)

        files: list[Path] = []
        for root_dir, _, filenames in os.walk(folder):
            for fname in filenames:
                if fname.lower().endswith(_SUPPORTED_DOC_EXTS):
                    files.append(Path(root_dir) / fname)
        files.sort()
        if not files:
            return 0, 0

        docs_added = 0
        passages_added = 0
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self.close()
            connection = sqlite3.connect(self.index_path, timeout=30.0)
            try:
                connection.execute("PRAGMA journal_mode = WAL")
                connection.execute("PRAGMA synchronous = NORMAL")
                _create_schema(connection)
                for idx, path in enumerate(files, start=1):
                    if progress_callback:
                        progress_callback(idx, len(files), path.name)
                    try:
                        raw_text = _extract_document_text(path)
                        if not raw_text.strip():
                            continue
                        rel = path.relative_to(folder).as_posix()
                        source = f"streams/{slug}/{rel}" if slug else f"custom/{rel}"
                        digest = hashlib.sha256(path.read_bytes()).hexdigest()
                        title, clean_body = extract_title_and_clean_body(raw_text, source=rel)
                        if stream_name:
                            title = f"{title} | {stream_name}" if title else stream_name
                        passages = chunk_markdown(clean_body)
                        if not passages:
                            continue
                        _delete_source(connection, source)
                        for passage in passages:
                            cursor = connection.execute(
                                "INSERT INTO passages(source, content, stream) VALUES (?, ?, ?)",
                                (source, passage, stream_name),
                            )
                            connection.execute(
                                "INSERT INTO passages_fts(rowid, source, title, content) VALUES (?, ?, ?, ?)",
                                (cursor.lastrowid, source, title, passage),
                            )
                        connection.execute(
                            "INSERT OR REPLACE INTO documents(source, digest, stream) VALUES (?, ?, ?)",
                            (source, digest, stream_name),
                        )
                        docs_added += 1
                        passages_added += len(passages)
                    except OSError as exc:
                        logger.warning("Skipping KB file %s: %s", path, exc)
                connection.commit()
                try:
                    connection.execute("INSERT INTO passages_fts(passages_fts) VALUES ('optimize')")
                    connection.commit()
                except sqlite3.Error:
                    pass
            finally:
                connection.close()
            self._query_cache.clear()
            self._filename_cache = None
        return docs_added, passages_added

    def list_streams(self) -> list[dict[str, object]]:
        """Return indexed Knowledge Base streams/tech-stacks with doc & passage counts."""
        if not self.index_path.is_file():
            return []
        with self._lock:
            self.close()
            connection = sqlite3.connect(self.index_path, timeout=10.0)
            try:
                _create_schema(connection)
                rows = connection.execute(
                    "SELECT CASE WHEN stream = '' THEN 'General / Default' ELSE stream END AS sname, "
                    "COUNT(DISTINCT d.source) AS doc_cnt, "
                    "(SELECT COUNT(*) FROM passages p WHERE p.stream = d.stream) AS pass_cnt "
                    "FROM documents d GROUP BY d.stream ORDER BY sname"
                ).fetchall()
                return [
                    {"stream": r[0], "raw_stream": "" if r[0] == "General / Default" else r[0], "doc_count": int(r[1]), "passage_count": int(r[2])}
                    for r in rows
                ]
            except sqlite3.Error as exc:
                logger.warning("Failed to list KB streams: %s", exc)
                return []
            finally:
                connection.close()

    def delete_stream(self, stream: str) -> int:
        """Delete all documents & passages belonging to the given stream."""
        if not self.index_path.is_file():
            return 0
        target = normalize_stream_name(stream)
        if stream == "General / Default":
            target = ""
        with self._lock:
            self.close()
            connection = sqlite3.connect(self.index_path, timeout=30.0)
            try:
                _create_schema(connection)
                sources = [
                    r[0] for r in connection.execute(
                        "SELECT source FROM documents WHERE stream = ?", (target,)
                    ).fetchall()
                ]
                for src in sources:
                    _delete_source(connection, src)
                connection.commit()
                self._query_cache.clear()
                self._filename_cache = None
                if self.active_stream == target and target:
                    self.active_stream = ""
                return len(sources)
            finally:
                connection.close()

    def _get_connection(self) -> Optional[sqlite3.Connection]:
        """Return a persistent read-only SQLite connection tuned for <5ms lookups."""
        if not self.index_path.is_file():
            return None
        try:
            mtime = self.index_path.stat().st_mtime
        except OSError:
            return None

        if self._conn is not None and self._conn_mtime == mtime:
            return self._conn

        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

        try:
            conn = sqlite3.connect(
                f"file:{self.index_path.as_posix()}?mode=ro",
                uri=True,
                timeout=1.5,
                check_same_thread=False,
            )
            conn.execute("PRAGMA mmap_size = 268435456")   # 256 MB memory-mapped I/O
            conn.execute("PRAGMA cache_size = -65536")      # 64 MB page cache
            conn.execute("PRAGMA temp_store = MEMORY")
            self._conn = conn
            self._conn_mtime = mtime
            self._query_cache.clear()
            return conn
        except sqlite3.Error as exc:
            logger.warning("Could not open local documentation index %s: %s", self.index_path, exc)
            return None

    def warmup(self) -> bool:
        """Pre-open connection and warm SQLite FTS5 page cache for instant live-call hits."""
        with self._lock:
            conn = self._get_connection()
            if conn is None:
                return False
            try:
                conn.execute("SELECT COUNT(*) FROM documents").fetchone()
                return True
            except sqlite3.Error:
                return False

    def ensure_index_async(self, on_ready: Optional[Callable[[int, int], None]] = None) -> bool:
        """Start non-blocking background indexing if docs_dir exists and index is missing/empty."""
        if not self.docs_dir or not self.docs_dir.is_dir():
            return False
        if self.index_path.is_file():
            try:
                if self.index_path.stat().st_size > 16384:
                    return False
            except OSError:
                pass
        if self._indexing:
            return False

        self._indexing = True

        def _worker() -> None:
            try:
                logger.info("Building ServiceNowDocs index in background from %s...", self.docs_dir)
                docs_cnt, pass_cnt = index_documents(self.docs_dir, self.index_path)
                self.warmup()
                logger.info(
                    "ServiceNowDocs background index ready: %d docs, %d passages.",
                    docs_cnt, pass_cnt,
                )
                if on_ready:
                    on_ready(docs_cnt, pass_cnt)
            except Exception as exc:
                logger.warning("Background ServiceNowDocs indexing failed: %s", exc)
            finally:
                self._indexing = False

        self._index_thread = threading.Thread(
            target=_worker, name="ServiceNowDocsIndexer", daemon=True
        )
        self._index_thread.start()
        return True

    @staticmethod
    def _extract_keywords(query: str) -> list[str]:
        """Extract high-signal technical keywords, stripping conversational filler."""
        raw_tokens = re.findall(r"[A-Za-z0-9_]{2,}", query)
        keywords: list[str] = []
        seen: set[str] = set()
        for tok in raw_tokens:
            low = tok.lower()
            if low in _QUERY_STOPWORDS or low in seen:
                continue
            seen.add(low)
            keywords.append(tok)
            if len(keywords) >= 12:
                break
        return keywords

    @staticmethod
    def _expand_keywords_with_synonyms(keywords: list[str]) -> list[str]:
        """Expand technical acronyms (e.g. BR, SI, ATF, ACL) for higher OR-stage recall."""
        expanded = list(keywords)
        seen = {k.lower() for k in expanded}
        for tok in keywords:
            for syn in _TECHNICAL_SYNONYMS.get(tok.lower(), ()):
                if syn not in seen:
                    seen.add(syn)
                    expanded.append(syn)
                if len(expanded) >= 18:
                    return expanded
        return expanded

    def _fallback_disk_search(self, keywords: list[str]) -> list[DocHit]:
        """Fast filename/path scan fallback if SQLite FTS5 index is still being built."""
        if not self.docs_dir or not self.docs_dir.is_dir() or not keywords:
            return []

        if self._filename_cache is None:
            entries: list[tuple[str, str]] = []
            for root_dir, _, filenames in os.walk(self.docs_dir):
                for fname in filenames:
                    if fname.lower().endswith(".md"):
                        p = Path(root_dir) / fname
                        rel = p.relative_to(self.docs_dir).as_posix()
                        entries.append((rel, fname.lower()))
            self._filename_cache = entries

        kw_low = [k.lower() for k in keywords]
        scored: list[tuple[int, str]] = []
        for rel, fname_low in self._filename_cache:
            path_low = rel.lower()
            hits = sum(2 if k in fname_low else (1 if k in path_low else 0) for k in kw_low)
            if hits > 0:
                scored.append((hits, rel))

        scored.sort(key=lambda x: (-x[0], len(x[1])))
        results: list[DocHit] = []
        for score_val, rel in scored[: self.top_k]:
            try:
                raw = (self.docs_dir / rel).read_text(encoding="utf-8", errors="replace")
                title, body = extract_title_and_clean_body(raw, source=rel)
                disp_title = title.split(" | ")[0] if " | " in title else title
                results.append(
                    DocHit(
                        source=rel,
                        title=disp_title or rel,
                        content=body[:1600],
                        summary=_extract_first_summary(body),
                        score=float(score_val),
                    )
                )
            except OSError:
                continue
        return results

    def retrieve_hits(self, query: str, stream: Optional[str] = None) -> list[DocHit]:
        """Search local documentation FIRST and return ranked, clean DocHit entries."""
        keywords = self._extract_keywords(query)
        if not keywords:
            return []
        # Avoid pulling unrelated docs for pure personal behavioral prompts when no specific technical keywords exist
        if _BEHAVIORAL_PHRASE_RE.search(query) and "servicenow" not in query.lower():
            non_generic = [k for k in keywords if k.lower() not in _BEHAVIORAL_GENERIC_NOUNS]
            if not non_generic:
                return []

        target_stream = normalize_stream_name(self.active_stream if stream is None else stream)
        cache_key = f"{target_stream.lower()}::" + " ".join(k.lower() for k in keywords)
        with self._lock:
            cached = self._query_cache.get(cache_key)
            if cached is not None:
                self._query_cache.move_to_end(cache_key)
                return list(cached)

            conn = self._get_connection()
            if conn is None:
                # Release lock while doing optional disk fallback
                pass

        if conn is None:
            return self._fallback_disk_search(keywords)

        # Build fast 2-stage FTS5 query:
        # 1) High-precision intersection / phrase pair query on core terms
        # 2) Weighted OR fallback including acronym/synonym expansions
        match_queries: list[str] = []
        quoted = [f'"{k}"' for k in keywords]
        if len(quoted) >= 2 and len(quoted) <= 4:
            match_queries.append(" AND ".join(quoted))
        elif len(quoted) > 4:
            # Consecutive pairs capture multi-word ServiceNow concepts cleanly
            pairs = [f"({quoted[i]} AND {quoted[i + 1]})" for i in range(len(quoted) - 1)]
            match_queries.append(" OR ".join(pairs[:4]))
        expanded = self._expand_keywords_with_synonyms(keywords)
        match_queries.append(" OR ".join(f'"{k}"' for k in expanded))

        rows: list[tuple[str, str, str, float]] = []
        seen_row_sources: set[str] = set()
        limit_rows = max(self.top_k * 6, 15)

        try:
            with self._lock:
                conn = self._get_connection()
                if conn is None:
                    return self._fallback_disk_search(keywords)
                # Detect whether older 2-col table or newer 3-col table is mounted
                cols_info = conn.execute("PRAGMA table_info(passages_fts)").fetchall()
                has_title_col = any(col[1] == "title" for col in cols_info)
                doc_cols = {c[1].lower() for c in conn.execute("PRAGMA table_info(documents)").fetchall()}
                has_stream_col = "stream" in doc_cols
                stream_lookup: dict[str, str] = {}
                if has_stream_col:
                    stream_lookup = {
                        r[0]: (r[1] or "")
                        for r in conn.execute("SELECT source, stream FROM documents").fetchall()
                    }

                for expr in match_queries:
                    if has_title_col:
                        q_rows = conn.execute(
                            "SELECT source, title, content, bm25(passages_fts, 10.0, 1.0) AS rank "
                            "FROM passages_fts WHERE passages_fts MATCH ? "
                            "ORDER BY rank LIMIT ?",
                            (expr, max(limit_rows, 25 if target_stream else limit_rows)),
                        ).fetchall()
                    else:
                        raw_rows = conn.execute(
                            "SELECT source, content, bm25(passages_fts) AS rank "
                            "FROM passages_fts WHERE passages_fts MATCH ? "
                            "ORDER BY rank LIMIT ?",
                            (expr, limit_rows),
                        ).fetchall()
                        q_rows = [(s, Path(s).stem, c, r) for s, c, r in raw_rows]

                    for row in q_rows:
                        if row[0] not in seen_row_sources:
                            seen_row_sources.add(row[0])
                            rows.append(row)
                    if len(rows) >= self.top_k * (4 if target_stream else 2):
                        break
        except sqlite3.Error as exc:
            logger.warning("Could not search local documentation index %s: %s", self.index_path, exc)
            return []

        if not rows:
            return []

        # Re-rank hits using stream priority, filename/title overlap, and BM25 score
        kw_low = [k.lower() for k in expanded]
        stream_slug = _stream_slug(target_stream)
        ranked_hits: list[tuple[float, DocHit]] = []
        stream_matched_hits: list[tuple[float, DocHit]] = []
        for source, title, content, bm25_rank in rows:
            raw_title = title.split(" | ")[0].strip() if title else Path(source).stem
            disp_title = _unescape_md(raw_title)
            doc_stream = stream_lookup.get(source, "")
            haystack_title = f"{source} {title}".lower()
            haystack_body = content[:1200].lower()

            title_overlap = sum(1 for k in kw_low if k in haystack_title)
            body_overlap = sum(1 for k in kw_low if k in haystack_body)
            total_overlap = len({k for k in kw_low if k in haystack_title or k in haystack_body})

            # Relevance gate: reject ultra-weak incidental matches when query has multiple terms
            if len(kw_low) >= 2 and total_overlap < 2 and title_overlap == 0:
                continue

            in_target_stream = bool(
                target_stream
                and (
                    doc_stream.lower() == target_stream.lower()
                    or (stream_slug and source.lower().startswith(f"streams/{stream_slug}/"))
                )
            )
            stream_bonus = 8.0 if in_target_stream else 0.0
            # Lower combined_score is better (bm25_rank is negative in FTS5)
            combined_score = float(bm25_rank) - (title_overlap * 4.5) - (body_overlap * 1.0) - stream_bonus
            hit = DocHit(
                source=source,
                title=disp_title or source,
                content=content.strip(),
                summary=_extract_first_summary(content),
                score=combined_score,
                stream=doc_stream,
            )
            ranked_hits.append((combined_score, hit))
            if in_target_stream:
                stream_matched_hits.append((combined_score, hit))

        pool = stream_matched_hits if stream_matched_hits else ranked_hits
        pool.sort(key=lambda item: item[0])
        top_hits = [hit for _, hit in pool[: self.top_k]]

        with self._lock:
            self._query_cache[cache_key] = list(top_hits)
            if len(self._query_cache) > self._cache_max:
                self._query_cache.popitem(last=False)

        return top_hits

    @staticmethod
    def format_quick_preview(hits: list[DocHit]) -> str:
        """Build an ultra-concise Markdown preview from top ServiceNowDocs match (<15ms display)."""
        if not hits:
            return ""
        top = hits[0]
        parts = [f"**{top.title}** *(Source: `{top.source}`)*"]
        if top.summary:
            parts.append(top.summary)
        return "\n".join(parts)

    def format_excerpts(self, hits: list[DocHit]) -> str:
        """Serialize DocHit objects into bounded prompt excerpts."""
        excerpts: list[str] = []
        used_chars = 0
        for hit in hits:
            excerpt = f"[Source: {hit.source} | Title: {hit.title}]\n{hit.content}"
            remaining = self.max_context_chars - used_chars
            if remaining <= 0:
                break
            if len(excerpt) > remaining:
                excerpt = excerpt[:remaining].rstrip()
            excerpts.append(excerpt)
            used_chars += len(excerpt) + 2
            if len(excerpts) >= self.top_k:
                break
        return "\n\n".join(excerpts)

    def retrieve(self, query: str, stream: Optional[str] = None) -> str:
        """Retrieve relevant local Markdown excerpts from the FTS5 index."""
        hits = self.retrieve_hits(query, stream=stream)
        return self.format_excerpts(hits)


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
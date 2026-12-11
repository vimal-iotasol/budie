"""Semi-transparent, always-on-top PyQt6 overlay for Budie.

Features:
- Frameless, tool (no taskbar icon), always-on-top stealth window.
- Live interview speech captioning and token-by-token streaming STAR answer pane.
- Toggleable click-through mode (WA_TransparentForMouseEvents).
- Interactive Career & AI Settings dialog (Ollama, Groq, OpenAI, custom resume editing).
- Draggable header bar for seamless positioning.
"""

from __future__ import annotations

import html
import io
import logging
import re
import time
import zipfile
import concurrent.futures
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Optional, List

from PyQt6.QtCore import Qt, QPoint, QRect, QSize, QTimer, pyqtSignal, pyqtSlot, QThread, QObject, QUrl, QEvent
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QIcon, QPainter, QPalette, QPixmap, QDesktopServices, QCursor, QTextOption
from PyQt6.QtSvg import QSvgRenderer
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

try:
    from .audio_capture import list_audio_loopback_devices
    from .config_loader import UIConfig, AppConfig
    from .llm_engine import list_ollama_models
    from .window_utils import (
        list_visible_windows,
        find_window_by_title,
        window_title_similarity,
        apply_stealth_window,
        enforce_topmost,
        set_window_display_affinity,
        set_window_click_through,
        add_extended_styles,
        _is_windows,
        _get_user32,
        WS_EX_TOOLWINDOW,
        WDA_EXCLUDEFROMCAPTURE,
        WDA_NONE,
    )
except ImportError:
    from src.audio_capture import list_audio_loopback_devices
    from src.config_loader import UIConfig, AppConfig
    from src.llm_engine import list_ollama_models
    from src.window_utils import (
        list_visible_windows,
        find_window_by_title,
        window_title_similarity,
        apply_stealth_window,
        enforce_topmost,
        set_window_display_affinity,
        set_window_click_through,
        add_extended_styles,
        _is_windows,
        _get_user32,
        WS_EX_TOOLWINDOW,
        WDA_EXCLUDEFROMCAPTURE,
        WDA_NONE,
    )

# Optional document parsers (graceful fallback if absent)
try:
    from pypdf import PdfReader as _PdfReader
except Exception:  # pragma: no cover
    _PdfReader = None

try:
    import docx as _python_docx
except Exception:  # pragma: no cover
    _python_docx = None

# Maximum file size to load (10 MB) — prevents hangs on huge files.
_MAX_FILE_SIZE = 10 * 1024 * 1024


def _extract_pdf(p: Path, max_pages: int = 25) -> str:
    """Extract plain text from a PDF safely with in-memory buffer and per-page limits."""
    if _PdfReader is None:
        raise ValueError("PDF support requires 'pypdf'. Install with: pip install pypdf")

    try:
        pdf_bytes = p.read_bytes()
    except Exception as e:
        raise ValueError(f"Unable to read PDF file: {e}")

    stream = io.BytesIO(pdf_bytes)
    try:
        reader = _PdfReader(stream, strict=False)
    except Exception as e:
        raise ValueError(f"Failed to parse PDF document: {e}")

    if getattr(reader, "is_encrypted", False):
        try:
            reader.decrypt("")
        except Exception:
            raise ValueError("This PDF is password-protected. Please provide an unprotected PDF.")

    pages = reader.pages[:max_pages]
    if not pages:
        raise ValueError("PDF contains no readable pages.")

    extracted_pages: list[str] = []
    for idx, page in enumerate(pages):
        try:
            txt = page.extract_text()
            if txt and txt.strip():
                extracted_pages.append(txt.strip())
        except Exception as e:
            logger.warning("Error extracting text from page %d of %s: %s", idx + 1, p.name, e)
            continue

    text = "\n\n".join(extracted_pages).strip()
    if not text:
        raise ValueError(
            "Could not extract text from this PDF (it may be a scanned image or photo). "
            "Please copy and paste the text directly into the box."
        )
    return text


def _extract_docx(p: Path) -> str:
    """Extract plain text from DOCX quickly and safely without COM or slow table scans.

    Uses standard library zipfile + xml.etree to extract all paragraphs (<w:p>)
    from document body, tables, textboxes, and headers/footers in <5ms.
    """
    extracted_text = ""
    try:
        with zipfile.ZipFile(str(p), "r") as z:
            namelist = z.namelist()
            target_xmls: list[str] = []
            for name in sorted(namelist):
                if name.startswith("word/header") and name.endswith(".xml"):
                    target_xmls.append(name)
            if "word/document.xml" in namelist:
                target_xmls.append("word/document.xml")
            for name in sorted(namelist):
                if name.startswith("word/footer") and name.endswith(".xml"):
                    target_xmls.append(name)

            lines: list[str] = []
            for xml_name in target_xmls:
                try:
                    xml_data = z.read(xml_name)
                    tree = ET.fromstring(xml_data)
                    for elem in tree.iter():
                        if elem.tag.endswith("}p"):
                            p_text = "".join(
                                t.text for t in elem.iter()
                                if t.tag.endswith("}t") and t.text
                            ).strip()
                            if p_text:
                                lines.append(p_text)
                except Exception as e:
                    logger.warning("Error parsing %s in %s: %s", xml_name, p.name, e)
                    continue

            extracted_text = "\n".join(lines).strip()
    except Exception as e:
        logger.warning("Direct XML extraction failed for %s: %s", p.name, e)

    if extracted_text:
        return extracted_text

    # Secondary fallback using python-docx if XML didn't extract anything
    if _python_docx is not None:
        try:
            doc = _python_docx.Document(str(p))
            paragraphs = [para.text.strip() for para in doc.paragraphs if para.text.strip()]
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        txt = cell.text.strip()
                        if txt and txt not in paragraphs:
                            paragraphs.append(txt)
            fallback_text = "\n".join(paragraphs).strip()
            if fallback_text:
                return fallback_text
        except Exception as e:
            raise ValueError(f"Failed to read DOCX: {e}")

    raise ValueError("Could not extract text from DOCX (document appears empty).")


def _extract_text_sync(p: Path) -> str:
    ext = p.suffix.lower()

    # --- Plain text formats ---
    if ext in (".txt", ".md", ".json", ".text", ".rtf", ".log", ".yaml", ".yml"):
        for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1", "utf-16"):
            try:
                return p.read_text(encoding=encoding)
            except (UnicodeDecodeError, UnicodeError):
                continue
        return p.read_bytes().decode("utf-8", errors="ignore")

    # --- PDF ---
    if ext == ".pdf":
        return _extract_pdf(p)

    # --- DOCX ---
    if ext in (".docx", ".docm"):
        return _extract_docx(p)

    raise ValueError(f"Unsupported file type: {ext}. Supported formats: .pdf, .docx, .txt, .md, .json")


def extract_text_from_file(path: str) -> str:
    """Extract plain text from a .txt/.md/.json/.pdf/.docx file safely."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"File not found: {path}")

    size = p.stat().st_size
    if size > _MAX_FILE_SIZE:
        raise ValueError(f"File too large ({size // 1024 // 1024} MB). Max allowed is 10 MB.")

    return _extract_text_sync(p)


class DropPlainTextEdit(QPlainTextEdit):
    """QPlainTextEdit that supports drag-and-drop of document files."""
    file_dropped = pyqtSignal(str)

    def __init__(self, placeholder: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        if placeholder:
            self.setPlaceholderText(placeholder)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if urls:
                local_path = urls[0].toLocalFile()
                if local_path and Path(local_path).is_file():
                    event.acceptProposedAction()
                    self.file_dropped.emit(local_path)
                    return
        super().dropEvent(event)


class FileExtractWorker(QThread):
    """Background worker to extract document text asynchronously without hanging the UI."""
    success = pyqtSignal(str, str, str)  # target, content, filename
    error = pyqtSignal(str, str, str)    # target, error_message, filename

    def __init__(self, path: str, target: str, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self.path = path
        self.target = target

    def run(self) -> None:
        try:
            content = extract_text_from_file(self.path)
            self.success.emit(self.target, content, Path(self.path).name)
        except Exception as e:
            self.error.emit(self.target, str(e), Path(self.path).name)


class KBIndexWorker(QThread):
    """Background worker that indexes folders or multi-selected files into a named KB stream."""

    progress = pyqtSignal(int, int, str)  # done, total, current_filename
    indexed = pyqtSignal(str, int, int)   # stream_name, docs_added, passages_added
    failed = pyqtSignal(str)              # error_message

    def __init__(
        self,
        retriever,
        stream_name: str = "",
        folder_path: str = "",
        file_paths: Optional[list[str]] = None,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self.retriever = retriever
        self.stream_name = (stream_name or "").strip()
        self.folder_path = (folder_path or "").strip()
        self.file_paths = list(file_paths or [])

    def run(self) -> None:
        try:
            docs_added = 0
            passages_added = 0
            if self.folder_path:
                docs_added, passages_added = self.retriever.index_directory_into_stream(
                    self.folder_path,
                    stream=self.stream_name,
                    progress_callback=lambda d, t, fn: self.progress.emit(d, t, fn),
                )
            elif self.file_paths:
                total = len(self.file_paths)
                for idx, fp in enumerate(self.file_paths, start=1):
                    self.progress.emit(idx, total, Path(fp).name)
                    cnt = self.retriever.add_document_file(fp, stream=self.stream_name)
                    if cnt > 0:
                        docs_added += 1
                        passages_added += cnt
            self.retriever.set_active_stream(self.stream_name)
            self.retriever.warmup()
            self.indexed.emit(self.stream_name, docs_added, passages_added)
        except Exception as exc:
            self.failed.emit(str(exc))

logger = logging.getLogger(__name__)

# Tactical Glass HUD Design System Tokens (Light-First Default + Obsidian Dark Toggle)
TACTICAL_THEMES: dict[str, dict[str, str]] = {
    "light": {
        "primary": "#4F46E5",
        "on_primary": "#FFFFFF",
        "accent": "#6366F1",
        "accent_live": "#10B981",
        "accent_warn": "#F59E0B",
        "accent_danger": "#EF4444",
        "primary_container": "#EEF2FF",
        "on_primary_container": "#3730A3",
        "live_container": "#ECFDF5",
        "on_live_container": "#065F46",
        "warn_container": "#FFFBEB",
        "on_warn_container": "#92400E",
        "danger_container": "#FEF2F2",
        "on_danger_container": "#991B1B",
        "background": "#E2E8F0",
        "surface": "#F8FAFC",
        "on_surface": "#0F172A",
        "surface_low": "#F1F5F9",
        "surface_card": "#FFFFFF",
        "surface_high": "#E2E8F0",
        "surface_highest": "#CBD5E1",
        "on_surface_variant": "#475569",
        "outline": "#64748B",
        "outline_variant": "#E2E8F0",
        "code_bg": "#F1F5F9",
        "code_fg": "#1E293B",
        "inline_code_bg": "#EEF2FF",
        "inline_code_fg": "#3730A3",
    },
    "dark": {
        "primary": "#4F46E5",
        "on_primary": "#FFFFFF",
        "accent": "#6366F1",
        "accent_live": "#10B981",
        "accent_warn": "#F59E0B",
        "accent_danger": "#EF4444",
        "primary_container": "#1E2246",
        "on_primary_container": "#C7D2FE",
        "live_container": "#0B2922",
        "on_live_container": "#6EE7B7",
        "warn_container": "#2B1F0A",
        "on_warn_container": "#FCD34D",
        "danger_container": "#2F1215",
        "on_danger_container": "#FCA5A5",
        "background": "#090B10",
        "surface": "#0D0F16",
        "on_surface": "#F1F5F9",
        "surface_low": "#131620",
        "surface_card": "#171B26",
        "surface_high": "#1E2331",
        "surface_highest": "#262C3D",
        "on_surface_variant": "#94A3B8",
        "outline": "#475569",
        "outline_variant": "#222736",
        "code_bg": "#0B0E14",
        "code_fg": "#7DD3FC",
        "inline_code_bg": "#1E2331",
        "inline_code_fg": "#93C5FD",
    },
}

_SVG_PATHS: dict[str, str] = {
    "sun": "<circle cx='12' cy='12' r='4'/><path d='M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41'/>",
    "moon": "<path d='M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z'/>",
    "headphones": "<path d='M3 14h3a2 2 0 0 1 2 2v3a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-7a9 9 0 0 1 18 0v7a2 2 0 0 1-2 2h-1a2 2 0 0 1-2-2v-3a2 2 0 0 1 2-2h3'/>",
    "monitor": "<rect width='20' height='14' x='2' y='3' rx='2'/><line x1='8' x2='16' y1='21' y2='21'/><line x1='12' x2='12' y1='17' y2='21'/>",
    "pointer": "<path d='m3 3 7.07 16.97 2.51-7.39 7.39-2.51L3 3z'/><path d='m13 13 6 6'/>",
    "shield": "<path d='M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z'/><path d='m9 12 2 2 4-4'/>",
    "trash": "<path d='M3 6h18'/><path d='M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6'/><path d='M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2'/>",
    "history": "<path d='M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8'/><path d='M3 3v5h5'/><path d='M12 7v5l4 2'/>",
    "settings": "<path d='M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z'/><circle cx='12' cy='12' r='3'/>",
    "waveform": "<path d='M4 15v-3'/><path d='M8 18V6'/><path d='M12 20V4'/><path d='M16 17V7'/><path d='M20 14v-4'/>",
    "zap": "<polygon points='13 2 3 14 12 14 11 22 21 10 12 10 13 2'/>",
    "link": "<path d='M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71'/><path d='M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71'/>",
    "copy": "<rect width='14' height='14' x='8' y='8' rx='2' ry='2'/><path d='M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2'/>",
    "send": "<path d='m22 2-7 20-4-9-9-4Z'/><path d='M22 2 11 13'/>",
    "layers": "<polygon points='12 2 2 7 12 12 22 7 12 2'/><polyline points='2 12 12 17 22 12'/><polyline points='2 17 12 22 22 17'/>",
    "cpu": "<rect width='16' height='16' x='4' y='4' rx='2'/><rect width='6' height='6' x='9' y='9' rx='1'/><path d='M15 2v2M15 20v2M9 2v2M9 20v2M2 15h2M2 9h2M20 15h2M20 9h2'/>",
    "user": "<path d='M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2'/><circle cx='12' cy='7' r='4'/>",
    "briefcase": "<rect width='20' height='14' x='2' y='7' rx='2' ry='2'/><path d='M16 21V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16'/>",
    "target": "<circle cx='12' cy='12' r='10'/><circle cx='12' cy='12' r='6'/><circle cx='12' cy='12' r='2'/>",
    "search": "<circle cx='11' cy='11' r='8'/><path d='m21 21-4.3-4.3'/>",
    "refresh": "<path d='M21 12a9 9 0 0 0-9-9 9.75 9.75 0 0 0-6.74 2.74L3 8'/><path d='M3 3v5h5'/><path d='M3 12a9 9 0 0 0 9 9 9.75 9.75 0 0 0 6.74-2.74L21 16'/><path d='M16 16h5v5'/>",
    "key": "<circle cx='7.5' cy='15.5' r='5.5'/><path d='m21 2-9.6 9.6'/><path d='m15.5 7.5 3 3L22 7l-3-3'/>",
    "save": "<path d='M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v11a2 2 0 0 1-2 2z'/><polyline points='17 21 17 13 7 13 7 21'/><polyline points='7 3 7 8 15 8'/>",
    "upload": "<path d='M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4'/><polyline points='17 8 12 3 7 8'/><line x1='12' x2='12' y1='3' y2='15'/>",
    "download": "<path d='M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4'/><polyline points='7 10 12 15 17 10'/><line x1='12' x2='12' y1='15' y2='3'/>",
    "book": "<path d='M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H20v20H6.5a2.5 2.5 0 0 1 0-5H20'/>",
    "file-text": "<path d='M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z'/><polyline points='14 2 14 8 20 8'/><line x1='16' x2='8' y1='13' y2='13'/><line x1='16' x2='8' y1='17' y2='17'/><line x1='10' x2='8' y1='9' y2='9'/>",
    "info": "<circle cx='12' cy='12' r='10'/><path d='M12 16v-4'/><path d='M12 8h.01'/>",
    "check": "<polyline points='20 6 9 17 4 12'/>",
}


def _make_svg_pixmap(name: str, color: str, size: int = 14) -> QPixmap:
    """Render an inline Lucide-style monochrome stroke SVG into a crisp QPixmap."""
    inner = _SVG_PATHS.get(name, "")
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    if not inner:
        return pix
    svg = (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='24' height='24' viewBox='0 0 24 24' "
        f"fill='none' stroke='{color}' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>"
        f"{inner}</svg>"
    ).encode("utf-8")
    renderer = QSvgRenderer(svg)
    painter = QPainter(pix)
    renderer.render(painter)
    painter.end()
    return pix


def _make_svg_icon(name: str, color: str, size: int = 14) -> QIcon:
    """Render an inline Lucide-style monochrome stroke SVG into a crisp QIcon."""
    return QIcon(_make_svg_pixmap(name, color, size))


def render_markdown_with_code_blocks(text: str, dark: bool = False) -> tuple[str, list[str]]:
    """Convert interview markdown into HTML with isolated code cards and return extracted code blocks."""
    if not text:
        return "", []

    t = TACTICAL_THEMES["dark" if dark else "light"]
    lines = text.splitlines()
    html_lines: list[str] = []
    code_blocks: list[str] = []
    in_code = False
    code_lang = ""
    code_buffer: list[str] = []
    anchor_applied = False

    def _emit_code_card(lang: str, raw_code: str, idx: int) -> str:
        disp_lang = html.escape(lang or "code")
        return (
            f"<table width='100%' cellspacing='0' cellpadding='0' "
            f"style='background:{t['code_bg']};border:1px solid {t['outline_variant']};"
            f"border-radius:8px;margin:8px 0;'>"
            f"<tr><td style='padding:5px 10px;border-bottom:1px solid {t['outline_variant']};"
            f"background:{t['surface_low']};'>"
            f"<table width='100%' cellspacing='0' cellpadding='0'><tr>"
            f"<td align='left' style='color:{t['on_surface_variant']};"
            f"font-family:\"JetBrains Mono\",Consolas,monospace;font-size:11px;'>{disp_lang}</td>"
            f"<td align='right'><a href='copycode:{idx}' style='color:{t['on_surface_variant']};"
            f"text-decoration:none;font-size:11px;font-weight:500;'>Copy Code</a></td>"
            f"</tr></table></td></tr>"
            f"<tr><td style='padding:8px 10px;'>"
            f"<pre style='margin:0;white-space:pre-wrap;word-wrap:break-word;color:{t['code_fg']};font-family:\"JetBrains Mono\",Consolas,monospace;"
            f"font-size:12px;line-height:1.45;'>{html.escape(raw_code)}</pre>"
            f"</td></tr></table>"
        )

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            if in_code:
                raw_code = "\n".join(code_buffer)
                idx = len(code_blocks)
                code_blocks.append(raw_code)
                html_lines.append(_emit_code_card(code_lang, raw_code, idx))
                code_buffer = []
                code_lang = ""
                in_code = False
            else:
                in_code = True
                code_lang = stripped[3:].strip()
            continue
        if in_code:
            code_buffer.append(line)
            continue

        # Bullet points
        if re.match(r"^[-*•]\s+", stripped):
            content = re.sub(r"^[-*•]\s+", "", stripped)
            html_lines.append(f"<li style='margin:4px 0;line-height:1.5;'>{_inline_format(content, dark=dark)}</li>")
            continue
        if stripped == "":
            html_lines.append("")
            continue
        # Two-Layer Scannability: emphasize the opening spoken-first anchor paragraph cleanly
        if not anchor_applied:
            anchor_applied = True
            html_lines.append(
                f"<p style='margin:4px 0 6px 0;line-height:1.5;font-weight:600;color:{t['on_surface']};'>"
                f"{_inline_format(stripped, dark=dark)}</p>"
            )
        else:
            html_lines.append(f"<p style='margin:4px 0;line-height:1.55;'>{_inline_format(stripped, dark=dark)}</p>")

    if in_code:
        raw_code = "\n".join(code_buffer)
        idx = len(code_blocks)
        code_blocks.append(raw_code)
        html_lines.append(_emit_code_card(code_lang, raw_code, idx))

    body = "\n".join(html_lines)
    # Wrap consecutive <li> in <ul>
    body = re.sub(r"(<li[^>]*>.*?</li>\n?)+", lambda m: f"<ul style='margin:4px 0;padding-left:18px;'>{m.group(0)}</ul>", body)
    return body, code_blocks


def markdown_to_html(text: str, dark: bool = False) -> str:
    """Convert interview markdown into theme-aware styled HTML for QTextBrowser."""
    body, _ = render_markdown_with_code_blocks(text, dark=dark)
    return body


def _inline_format(text: str, dark: bool = False) -> str:
    """Format bold keywords and inline code blocks using Tactical Glass semantic tokens."""
    t = TACTICAL_THEMES["dark" if dark else "light"]
    escaped = html.escape(text)

    # Highlight STAR & Technical Questionnaire Keywords (high-contrast per theme)
    star_keywords = [
        ("Situation", "#0284C7" if not dark else "#38BDF8"),
        ("Task", "#D97706" if not dark else "#FBBF24"),
        ("Action", "#059669" if not dark else "#34D399"),
        ("Result & Reflection", "#6D28D9" if not dark else "#A78BFA"),
        ("Result", "#6D28D9" if not dark else "#A78BFA"),
        ("Reflection", "#6D28D9" if not dark else "#A78BFA"),
        ("Direct Answer", t["primary"] if not dark else "#60A5FA"),
        ("Direct Architecture", t["primary"] if not dark else "#60A5FA"),
        ("Architecture", "#0284C7" if not dark else "#38BDF8"),
        ("Approach", "#0284C7" if not dark else "#38BDF8"),
        ("Complexity", "#BE185D" if not dark else "#F472B6"),
        ("Problem Summary", "#D97706" if not dark else "#FBBF24"),
        ("Optimal Approach", "#059669" if not dark else "#34D399"),
        ("Clean Solution Code", "#6D28D9" if not dark else "#A78BFA"),
        ("Key Edge Cases", "#DC2626" if not dark else "#F87171"),
        # Questionnaire & Online Assessment Keywords
        ("Question Detected", "#0284C7" if not dark else "#38BDF8"),
        ("Topic Detected", "#0284C7" if not dark else "#38BDF8"),
        ("Question Type", t["primary"] if not dark else "#60A5FA"),
        ("Correct Option", "#059669" if not dark else "#10B981"),
        ("Correct Options", "#059669" if not dark else "#10B981"),
        ("Exact Answer to Enter", "#059669" if not dark else "#10B981"),
        ("Exact Answer", "#059669" if not dark else "#10B981"),
        ("Confidence", "#6D28D9" if not dark else "#A78BFA"),
        ("Why It's Correct", "#059669" if not dark else "#34D399"),
        ("Distractor Analysis", "#DC2626" if not dark else "#F87171"),
        ("Option-by-Option Breakdown", "#D97706" if not dark else "#FBBF24"),
        ("Core Definition", "#0284C7" if not dark else "#38BDF8"),
        ("Key Technical Pillars", "#D97706" if not dark else "#FBBF24"),
        ("Real-World Example", "#7C3AED" if not dark else "#C084FC"),
        ("Rationale", "#D97706" if not dark else "#FBBF24"),
    ]
    for kw, color in star_keywords:
        kw_esc = html.escape(kw)
        pattern = rf"\*\*{re.escape(kw_esc)}(:?)\*\*"
        repl = rf"<b style='color:{color};font-weight:600;'>{kw_esc}\1</b>"
        escaped = re.sub(pattern, repl, escaped, flags=re.IGNORECASE)

    # Highlight Option letter headers in concise answers: Option A:, Option B:, etc.
    escaped = re.sub(
        r"^(Option\s+[A-H0-9]+:)",
        rf"<b style='color:{t['accent_live']};font-weight:600;'>\1</b>",
        escaped,
        flags=re.IGNORECASE,
    )

    # General bold
    escaped = re.sub(r"\*\*(.+?)\*\*", rf"<b style='color:{t['on_surface']};font-weight:600;'>\1</b>", escaped)
    # Inline code
    escaped = re.sub(
        r"`([^`]+)`",
        rf"<code style='background:{t['inline_code_bg']};color:{t['inline_code_fg']};"
        "font-family:\"JetBrains Mono\",Consolas,monospace;padding:1px 5px;border-radius:4px;font-size:12px;'>\\1</code>",
        escaped,
    )
    return escaped


class CareerContextDialog(QWidget):
    """Top-level window for editing resume context and selecting AI models.

    Uses QWidget (not QDialog) so Windows gives it a standard resizable frame
    with minimize/maximize/close buttons and edge/corner resize handles, just
    like any normal application window.
    """

    context_saved = pyqtSignal(str, str, str, str, str, str)  # resume, job, provider, model, base_url, api_key
    audio_settings_saved = pyqtSignal(str, float, float)  # device_name, rms_threshold, silence_duration
    window_settings_saved = pyqtSignal(str, str, bool, bool)  # target_window_title, solver_mode, auto_click_answer, concise_answer
    kb_doc_added = pyqtSignal(str)  # path to .md/.txt/.pdf/.docx file to index into knowledge base
    kb_settings_saved = pyqtSignal(bool, str)  # enabled, active_stream
    kb_indexed = pyqtSignal(str, int, int)     # stream_name, docs_added, passages_added
    ui_opacity_changed = pyqtSignal(float)     # live transparency preview while dragging (not persisted)
    ui_opacity_saved = pyqtSignal(float)       # committed transparency on save (persisted)
    finished = pyqtSignal(int)  # emitted when the window is closed (1 = accepted/saved, 0 = rejected)

    theme_changed = pyqtSignal(str)

    _KB_STREAM_PRESETS = (
        "All Streams (Unified)",
        "Backend & System Design",
        "Cloud, DevOps & Kubernetes",
        "Frontend & React / TypeScript",
        "Python, Data & AI/ML",
        "Java & Spring Microservices",
        "Security & Networking",
    )

    def __init__(
        self,
        config: AppConfig,
        parent: Optional[QWidget] = None,
        theme: Optional[str] = None,
        retriever: Optional[object] = None,
    ) -> None:
        super().__init__(parent)
        self.config = config
        self.retriever = retriever
        cfg_theme = str(getattr(getattr(config, "ui", None), "theme", "light") or "light").lower().strip()
        self._theme = "dark" if (theme or cfg_theme) == "dark" else "light"
        self.setWindowTitle("Budie · Settings")
        # Use a fully-fledged top-level window so the user gets standard Windows
        # behaviour: resizable borders on all edges and corners, plus
        # minimize/maximize/close buttons in the title bar (min and max to the
        # left of the close button). parent=None must be passed by the caller so
        # this window does not inherit the overlay's Tool / AlwaysOnTop flags.
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowMaximizeButtonHint
            | Qt.WindowType.WindowCloseButtonHint
            | Qt.WindowType.WindowMinMaxButtonsHint
        )
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)
        self.setWindowFlag(Qt.WindowType.MSWindowsFixedSizeDialogHint, False)
        # Start always-on-top so the dialog appears above the overlay (which is
        # itself always-on-top).  We drop always-on-top when the user switches
        # to another application (see changeEvent) so they can interact with it.
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        # Allow the window to be freely resized by the user, like any normal
        # application window (drag any edge or corner, or use maximize).
        self.setMinimumSize(420, 380)
        self.resize(760, 580)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._active_workers: list = []
        self._compact_tier: str = ""
        self._build_ui()
        self._load_current_values()
        self.apply_theme(self._theme)
        self._update_responsive_layout(self.width())

    def _theme_tokens(self) -> dict[str, str]:
        return TACTICAL_THEMES["dark" if getattr(self, "_theme", "light") == "dark" else "light"]

    def toggle_theme(self) -> str:
        next_theme = "dark" if self._theme == "light" else "light"
        self.apply_theme(next_theme)
        self.theme_changed.emit(self._theme)
        return self._theme

    def apply_theme(self, theme_name: str) -> str:
        """Apply Tactical Glass HUD theme tokens across CareerContextDialog."""
        self._theme = "dark" if str(theme_name).lower().strip() == "dark" else "light"
        is_dark = self._theme == "dark"
        t = self._theme_tokens()

        self.setStyleSheet(
            f"CareerContextDialog {{ background-color: {t['surface']}; color: {t['on_surface']}; "
            "font-family: 'Inter', 'Segoe UI', sans-serif; }}"
            f"QWidget {{ color: {t['on_surface']}; font-family: 'Inter', 'Segoe UI', sans-serif; }}"
            f"QLabel {{ color: {t['on_surface']}; font-size: 12px; background: transparent; border: none; }}"
            f"QLabel#dlgSubtitle {{ color: {t['on_surface_variant']}; font-size: 11px; font-weight: 500; }}"
            f"QLabel#sectionTitle {{ color: {t['on_surface']}; font-size: 12px; font-weight: 600; }}"
            f"QLabel#mutedHint {{ color: {t['on_surface_variant']}; font-size: 11px; }}"
            f"QFrame#settingsCard {{ background-color: {t['surface_card']}; border: 1px solid {t['outline_variant']}; border-radius: 10px; }}"
            f"QFrame#infoBanner {{ background-color: {t['primary_container']}; border: 1px solid {t['outline_variant']}; border-radius: 8px; }}"
            f"QLabel#infoBannerText {{ color: {t['on_primary_container']}; font-size: 11px; }}"
            f"QLineEdit, QPlainTextEdit, QComboBox, QDoubleSpinBox {{ background-color: {t['surface_low']}; color: {t['on_surface']}; "
            f"border: 1px solid {t['outline_variant']}; border-radius: 8px; padding: 6px 10px; font-size: 12px; selection-background-color: {t['primary']}; }}"
            f"QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QDoubleSpinBox:focus {{ border: 1.5px solid {t['accent']}; background-color: {t['surface_card']}; }}"
            f"QComboBox::drop-down {{ border: none; width: 22px; }}"
            f"QComboBox QAbstractItemView {{ background-color: {t['surface_card']}; color: {t['on_surface']}; "
            f"border: 1px solid {t['outline_variant']}; selection-background-color: {t['primary_container']}; selection-color: {t['on_primary_container']}; }}"
            f"QTabWidget::pane {{ border: 1px solid {t['outline_variant']}; background: {t['surface']}; border-radius: 10px; margin-top: 4px; padding: 8px; }}"
            f"QTabBar {{ background: transparent; }}"
            f"QTabBar::tab {{ background: {t['surface_low']}; color: {t['on_surface_variant']}; border: 1px solid {t['outline_variant']}; "
            "border-radius: 7px; padding: 6px 12px; margin-right: 6px; font-size: 12px; font-weight: 500; }"
            f"QTabBar::tab:hover {{ color: {t['on_surface']}; background: {t['surface_card']}; }}"
            f"QTabBar::tab:selected {{ background: {t['primary']}; color: {t['on_primary']}; border: 1px solid {t['primary']}; font-weight: 600; }}"
            f"QSlider::groove:horizontal {{ height: 6px; background: {t['surface_high']}; border-radius: 3px; }}"
            f"QSlider::sub-page:horizontal {{ background: {t['primary']}; border-radius: 3px; }}"
            f"QSlider::handle:horizontal {{ background: {t['primary']}; border: 2px solid {t['surface_card']}; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }}"
            f"QCheckBox {{ color: {t['on_surface']}; font-size: 12px; spacing: 8px; }}"
            f"QCheckBox::indicator {{ width: 16px; height: 16px; border-radius: 4px; border: 1.5px solid {t['outline']}; background: {t['surface_low']}; }}"
            f"QCheckBox::indicator:checked {{ background: {t['primary']}; border: 1.5px solid {t['primary']}; }}"
            f"QListWidget {{ background: {t['surface_low']}; color: {t['on_surface']}; border: 1px solid {t['outline_variant']}; "
            "border-radius: 8px; padding: 4px; outline: none; font-size: 12px; }}"
            f"QListWidget::item {{ padding: 6px 8px; margin-bottom: 3px; border-radius: 6px; }}"
            f"QListWidget::item:selected {{ background: {t['primary_container']}; color: {t['on_primary_container']}; font-weight: 600; }}"
            f"QScrollBar:vertical {{ background: transparent; width: 6px; margin: 2px 0; }}"
            f"QScrollBar::handle:vertical {{ background: {t['surface_highest']}; border-radius: 3px; min-height: 24px; }}"
            f"QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; }}"
        )

        # Typography tweaks for mono inputs
        mono_css = (
            f"QLineEdit {{ background-color: {t['surface_low']}; color: {t['on_surface']}; "
            f"border: 1px solid {t['outline_variant']}; border-radius: 8px; padding: 6px 10px; "
            "font-family: 'JetBrains Mono', Consolas, monospace; font-size: 12px; }"
            f"QLineEdit:focus {{ border: 1.5px solid {t['accent']}; background-color: {t['surface_card']}; }}"
        )
        for w in (getattr(self, "txt_ollama_url", None), getattr(self, "txt_cloud_model", None), getattr(self, "txt_cloud_base", None)):
            if w is not None:
                w.setStyleSheet(mono_css)

        secondary_btn_css = (
            f"QPushButton {{ background: {t['surface_card']}; color: {t['on_surface']}; border: 1px solid {t['outline_variant']}; "
            "border-radius: 8px; padding: 6px 12px; font-size: 12px; font-weight: 500; } "
            f"QPushButton:hover {{ background: {t['surface_low']}; border-color: {t['outline']}; }} "
            f"QPushButton:disabled {{ opacity: 0.5; color: {t['outline']}; }}"
        )
        primary_btn_css = (
            f"QPushButton {{ background: {t['primary']}; color: {t['on_primary']}; border: none; "
            "border-radius: 8px; padding: 7px 16px; font-size: 12px; font-weight: 600; } "
            "QPushButton:hover { background: #4338CA; } "
            f"QPushButton:disabled {{ background: {t['surface_high']}; color: {t['outline']}; }}"
        )
        pill_btn_css = (
            f"QPushButton {{ background: {t['primary_container']}; color: {t['on_primary_container']}; "
            f"border: 1px solid {t['outline_variant']}; border-radius: 6px; padding: 3px 10px; font-size: 11px; font-weight: 600; }} "
            f"QPushButton:hover {{ background: {t['primary']}; color: {t['on_primary']}; }}"
        )
        danger_btn_css = (
            f"QPushButton {{ background: {t['danger_container']}; color: {t['on_danger_container']}; "
            f"border: 1px solid {t['outline_variant']}; border-radius: 8px; padding: 6px 9px; font-size: 12px; font-weight: 500; }} "
            f"QPushButton:hover {{ background: {t['accent_danger']}; color: #FFFFFF; border-color: {t['accent_danger']}; }}"
        )

        if getattr(self, "brand_dot", None) is not None:
            self.brand_dot.setStyleSheet(f"color: {t['primary']}; font-size: 11px;")
        if getattr(self, "lbl_header_title", None) is not None:
            self.lbl_header_title.setStyleSheet(f"color: {t['on_surface']}; font-size: 15px; font-weight: 700;")
        if getattr(self, "btn_theme", None) is not None:
            self.btn_theme.setIcon(_make_svg_icon("sun" if is_dark else "moon", t["on_surface_variant"], 14))
            self.btn_theme.setIconSize(QSize(14, 14))
            self.btn_theme.setStyleSheet(
                f"QPushButton {{ background: {t['surface_card']}; border: 1px solid {t['outline_variant']}; border-radius: 7px; }} "
                f"QPushButton:hover {{ background: {t['surface_low']}; }}"
            )

        if getattr(self, "lbl_vad_value", None) is not None:
            self.lbl_vad_value.setStyleSheet(
                f"background: {t['primary_container']}; color: {t['on_primary_container']}; "
                f"border: 1px solid {t['outline_variant']}; border-radius: 6px; padding: 3px 8px; "
                "font-family: 'JetBrains Mono', Consolas, monospace; font-size: 11px; font-weight: 600;"
            )

        if getattr(self, "lbl_opacity_value", None) is not None:
            self.lbl_opacity_value.setStyleSheet(
                f"background: {t['primary_container']}; color: {t['on_primary_container']}; "
                f"border: 1px solid {t['outline_variant']}; border-radius: 6px; padding: 3px 8px; "
                "font-family: 'JetBrains Mono', Consolas, monospace; font-size: 11px; font-weight: 600;"
            )

        for b, icon_name in (
            (getattr(self, "btn_refresh_ollama", None), "refresh"),
            (getattr(self, "btn_save_profile", None), "save"),
            (getattr(self, "btn_add_kb_doc", None), "book"),
            (getattr(self, "btn_load_resume", None), "upload"),
            (getattr(self, "btn_load_job", None), "upload"),
            (getattr(self, "btn_refresh_audio", None), "refresh"),
            (getattr(self, "btn_refresh_windows", None), "refresh"),
            (getattr(self, "btn_load_kb_folder", None), "upload"),
            (getattr(self, "btn_load_kb_files", None), "file-text"),
            (getattr(self, "btn_refresh_kb_stats", None), "refresh"),
            (getattr(self, "btn_cancel", None), ""),
        ):
            if b is not None:
                if icon_name:
                    b.setIcon(_make_svg_icon(icon_name, t["on_surface_variant"], 13))
                    b.setIconSize(QSize(13, 13))
                b.setStyleSheet(secondary_btn_css)

        if getattr(self, "btn_get_free_key", None) is not None:
            self.btn_get_free_key.setIcon(_make_svg_icon("key", t["on_primary_container"], 12))
            self.btn_get_free_key.setIconSize(QSize(12, 12))
            self.btn_get_free_key.setStyleSheet(pill_btn_css)

        if getattr(self, "btn_delete_profile", None) is not None:
            self.btn_delete_profile.setIcon(_make_svg_icon("trash", t["on_danger_container"], 13))
            self.btn_delete_profile.setIconSize(QSize(13, 13))
            self.btn_delete_profile.setStyleSheet(danger_btn_css)

        if getattr(self, "btn_delete_kb_stream", None) is not None:
            self.btn_delete_kb_stream.setIcon(_make_svg_icon("trash", t["on_danger_container"], 13))
            self.btn_delete_kb_stream.setIconSize(QSize(13, 13))
            self.btn_delete_kb_stream.setStyleSheet(danger_btn_css)

        if getattr(self, "btn_activate_kb_stream", None) is not None:
            self.btn_activate_kb_stream.setIcon(_make_svg_icon("check", t["on_primary_container"], 13))
            self.btn_activate_kb_stream.setIconSize(QSize(13, 13))
            self.btn_activate_kb_stream.setStyleSheet(pill_btn_css)

        if getattr(self, "btn_save", None) is not None:
            self.btn_save.setIcon(_make_svg_icon("check", "#FFFFFF", 14))
            self.btn_save.setIconSize(QSize(14, 14))
            self.btn_save.setStyleSheet(primary_btn_css)

        if getattr(self, "tabs", None) is not None:
            tab_icons = ["cpu", "user", "briefcase", "headphones", "target", "book"]
            for i, iname in enumerate(tab_icons):
                if i < self.tabs.count():
                    col = t["on_primary"] if i == self.tabs.currentIndex() else t["on_surface_variant"]
                    self.tabs.setTabIcon(i, _make_svg_icon(iname, col, 13))
            self.tabs.setIconSize(QSize(13, 13))

        if getattr(self, "lbl_cloud_tip", None) is not None:
            self.lbl_cloud_tip.setStyleSheet(f"color: {t['on_primary_container']}; font-size: 11px;")
        if getattr(self, "cloud_tip_box", None) is not None:
            self.cloud_tip_box.setStyleSheet(
                f"QFrame {{ background: {t['primary_container']}; border: 1px solid {t['outline_variant']}; border-radius: 8px; }}"
            )
        return self._theme

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)

        # Header Bar matching OverlayWindow brand strip
        hdr_row = QHBoxLayout()
        hdr_row.setContentsMargins(2, 0, 2, 0)
        hdr_row.setSpacing(8)
        self.brand_dot = QLabel("●")
        self.lbl_header_title = QLabel("Budie · Settings")
        self._header_sub = QLabel("AI Providers, Career Grounding & Capture")
        self._header_sub.setObjectName("dlgSubtitle")
        self.btn_theme = QPushButton("")
        self.btn_theme.setFixedSize(28, 26)
        self.btn_theme.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_theme.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_theme.setToolTip("Toggle Light / Dark Tactical Glass theme")
        self.btn_theme.clicked.connect(self.toggle_theme)
        hdr_row.addWidget(self.brand_dot)
        hdr_row.addWidget(self.lbl_header_title)
        hdr_row.addWidget(self._header_sub)
        hdr_row.addStretch()
        hdr_row.addWidget(self.btn_theme)
        layout.addLayout(hdr_row)

        self.tabs = QTabWidget()
        self.tabs.setUsesScrollButtons(True)
        self.tabs.currentChanged.connect(lambda _idx: self.apply_theme(self._theme))

        # --- TAB 1: AI Provider & Models ---
        tab_ai = QWidget()
        ai_layout = QVBoxLayout(tab_ai)
        ai_layout.setContentsMargins(6, 8, 6, 6)
        ai_layout.setSpacing(10)

        prov_card = QFrame()
        prov_card.setObjectName("settingsCard")
        prov_l = QVBoxLayout(prov_card)
        prov_l.setContentsMargins(12, 10, 12, 10)
        prov_l.setSpacing(6)
        lbl_prov = QLabel("Select AI Provider")
        lbl_prov.setObjectName("sectionTitle")
        prov_l.addWidget(lbl_prov)
        self.combo_provider = QComboBox()
        self.combo_provider.addItems([
            "ollama (Local Models, 100% Offline / Private)",
            "groq (Cloud Llama 3.3, Ultra-Fast <400ms - Free API Key)",
            "openai (OpenAI GPT-4o / LocalAI / LM Studio)",
            "anthropic (Claude 3.5 Sonnet / Haiku)",
            "openrouter (Free Cloud AI: Llama 3.3 70B, DeepSeek R1, Gemini)",
            "opencode (OpenCode / HuggingFace Inference / Custom Endpoint)",
            "ornith (Ornith-1.5-35B via ngrok / Custom OpenAI-compatible endpoint)",
            "nvidia (NVIDIA NIM: Nemotron 120B / Llama 3.3 - integrate.api.nvidia.com)",
            "mock (Offline Simulation Testing)",
        ])
        self.combo_provider.currentIndexChanged.connect(self._on_provider_changed)
        prov_l.addWidget(self.combo_provider)
        ai_layout.addWidget(prov_card)

        # Ollama Card
        self.box_ollama = QFrame()
        self.box_ollama.setObjectName("settingsCard")
        box_ollama_l = QVBoxLayout(self.box_ollama)
        box_ollama_l.setContentsMargins(12, 10, 12, 10)
        box_ollama_l.setSpacing(8)

        lbl_ollama_url = QLabel("Ollama Server URL")
        lbl_ollama_url.setObjectName("sectionTitle")
        self.txt_ollama_url = QLineEdit("http://localhost:11434")
        box_ollama_l.addWidget(lbl_ollama_url)
        box_ollama_l.addWidget(self.txt_ollama_url)

        lbl_ollama_model = QLabel("Local Text Model")
        lbl_ollama_model.setObjectName("sectionTitle")
        ollama_model_row = QHBoxLayout()
        ollama_model_row.setSpacing(8)
        self.combo_ollama_model = QComboBox()
        self.combo_ollama_model.setEditable(True)
        self.btn_refresh_ollama = QPushButton("Refresh Models")
        self.btn_refresh_ollama.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_refresh_ollama.setToolTip("Probe local Ollama models")
        self.btn_refresh_ollama.clicked.connect(self._probe_ollama_models)
        ollama_model_row.addWidget(self.combo_ollama_model, 1)
        ollama_model_row.addWidget(self.btn_refresh_ollama)
        box_ollama_l.addWidget(lbl_ollama_model)
        box_ollama_l.addLayout(ollama_model_row)

        ai_layout.addWidget(self.box_ollama)

        # Cloud Card
        self.box_cloud = QFrame()
        self.box_cloud.setObjectName("settingsCard")
        box_cloud_l = QVBoxLayout(self.box_cloud)
        box_cloud_l.setContentsMargins(12, 10, 12, 10)
        box_cloud_l.setSpacing(8)

        key_header_row = QHBoxLayout()
        self.lbl_cloud_key = QLabel("API Key")
        self.lbl_cloud_key.setObjectName("sectionTitle")
        self.btn_get_free_key = QPushButton("Get Free Key")
        self.btn_get_free_key.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_get_free_key.clicked.connect(self._open_key_signup_url)
        key_header_row.addWidget(self.lbl_cloud_key)
        key_header_row.addStretch()
        key_header_row.addWidget(self.btn_get_free_key)
        box_cloud_l.addLayout(key_header_row)

        self.txt_cloud_key = QLineEdit()
        self.txt_cloud_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.txt_cloud_key.setPlaceholderText("Paste API key (stored locally in .env)")
        box_cloud_l.addWidget(self.txt_cloud_key)

        lbl_presets = QLabel("Recommended Models")
        lbl_presets.setObjectName("sectionTitle")
        self.combo_cloud_presets = QComboBox()
        self.combo_cloud_presets.currentIndexChanged.connect(self._on_preset_model_selected)
        box_cloud_l.addWidget(lbl_presets)
        box_cloud_l.addWidget(self.combo_cloud_presets)

        self.lbl_cloud_model = QLabel("Model Name / ID")
        self.lbl_cloud_model.setObjectName("sectionTitle")
        self.txt_cloud_model = QLineEdit()
        box_cloud_l.addWidget(self.lbl_cloud_model)
        box_cloud_l.addWidget(self.txt_cloud_model)

        self.lbl_cloud_base = QLabel("Base URL (optional)")
        self.lbl_cloud_base.setObjectName("sectionTitle")
        self.txt_cloud_base = QLineEdit()
        box_cloud_l.addWidget(self.lbl_cloud_base)
        box_cloud_l.addWidget(self.txt_cloud_base)

        self.cloud_tip_box = QFrame()
        self.cloud_tip_box.setObjectName("infoBanner")
        tip_l = QHBoxLayout(self.cloud_tip_box)
        tip_l.setContentsMargins(10, 6, 10, 6)
        self.lbl_cloud_tip = QLabel("")
        self.lbl_cloud_tip.setObjectName("infoBannerText")
        self.lbl_cloud_tip.setWordWrap(True)
        tip_l.addWidget(self.lbl_cloud_tip)
        box_cloud_l.addWidget(self.cloud_tip_box)

        ai_layout.addWidget(self.box_cloud)
        ai_layout.addStretch()
        self.tabs.addTab(self._wrap_tab_scroll(tab_ai), "AI Provider")

        # --- TAB 2: Resume Context & Career Profiles ---
        tab_resume = QWidget()
        res_layout = QVBoxLayout(tab_resume)
        res_layout.setContentsMargins(6, 8, 6, 6)
        res_layout.setSpacing(10)

        profile_card = QFrame()
        profile_card.setObjectName("settingsCard")
        prof_l = QVBoxLayout(profile_card)
        prof_l.setContentsMargins(10, 8, 10, 8)
        prof_l.setSpacing(6)
        lbl_prof_hdr = QLabel("Career Profiles & Knowledge Base")
        lbl_prof_hdr.setObjectName("sectionTitle")
        prof_l.addWidget(lbl_prof_hdr)

        profile_bar = QHBoxLayout()
        profile_bar.setSpacing(6)
        self.combo_profiles = QComboBox()
        self.combo_profiles.setMinimumWidth(90)
        self.combo_profiles.setToolTip("Load a saved Resume + Target Job preset")
        self.combo_profiles.currentIndexChanged.connect(self._on_profile_selected)
        self.txt_profile_name = QLineEdit()
        self.txt_profile_name.setPlaceholderText("Profile name (e.g. ServiceNow Architect)")
        self.btn_save_profile = QPushButton("Save")
        self.btn_save_profile.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_save_profile.clicked.connect(self._save_current_profile)
        self.btn_delete_profile = QPushButton("")
        self.btn_delete_profile.setFixedWidth(32)
        self.btn_delete_profile.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_delete_profile.setToolTip("Delete selected profile")
        self.btn_delete_profile.clicked.connect(self._delete_selected_profile)
        self.btn_add_kb_doc = QPushButton("Add KB Doc")
        self.btn_add_kb_doc.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_add_kb_doc.setToolTip("Index a .md, .txt, .pdf, or .docx document directly into local Knowledge Base")
        self.btn_add_kb_doc.clicked.connect(self._browse_kb_doc_file)
        profile_bar.addWidget(self.combo_profiles)
        profile_bar.addWidget(self.txt_profile_name, 1)
        profile_bar.addWidget(self.btn_save_profile)
        profile_bar.addWidget(self.btn_delete_profile)
        profile_bar.addWidget(self.btn_add_kb_doc)
        prof_l.addLayout(profile_bar)
        res_layout.addWidget(profile_card)

        res_card = QFrame()
        res_card.setObjectName("settingsCard")
        res_card_l = QVBoxLayout(res_card)
        res_card_l.setContentsMargins(10, 8, 10, 10)
        res_card_l.setSpacing(8)
        res_header = QHBoxLayout()
        self._lbl_res_desc = QLabel("Candidate Career History (grounds STAR & behavioral answers)")
        self._lbl_res_desc.setObjectName("sectionTitle")
        self._lbl_res_desc.setMinimumWidth(0)
        self.btn_load_resume = QPushButton("Load File (PDF/DOCX/TXT)")
        self.btn_load_resume.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_load_resume.setToolTip("Click to browse or drag & drop a PDF, DOCX, TXT, or MD resume directly into the box below")
        self.btn_load_resume.clicked.connect(self._browse_resume_file)
        res_header.addWidget(self._lbl_res_desc, 1)
        res_header.addWidget(self.btn_load_resume)
        res_card_l.addLayout(res_header)

        self.txt_resume = DropPlainTextEdit(
            "Paste your resume here, or drag & drop a .pdf/.docx/.txt file here..."
        )
        self.txt_resume.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.txt_resume.file_dropped.connect(lambda p: self._start_file_extraction(p, "resume"))
        res_card_l.addWidget(self.txt_resume, 1)
        res_layout.addWidget(res_card, 1)
        self.tabs.addTab(tab_resume, "Resume")

        # --- TAB 3: Job Description ---
        tab_job = QWidget()
        job_layout = QVBoxLayout(tab_job)
        job_layout.setContentsMargins(6, 8, 6, 6)
        job_layout.setSpacing(10)

        job_card = QFrame()
        job_card.setObjectName("settingsCard")
        job_card_l = QVBoxLayout(job_card)
        job_card_l.setContentsMargins(10, 8, 10, 10)
        job_card_l.setSpacing(8)
        job_header = QHBoxLayout()
        self._lbl_job_desc = QLabel("Target Job Description / Role Expectations")
        self._lbl_job_desc.setObjectName("sectionTitle")
        self._lbl_job_desc.setMinimumWidth(0)
        self.btn_load_job = QPushButton("Load File (PDF/DOCX/TXT)")
        self.btn_load_job.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_load_job.setToolTip("Click to browse or drag & drop a job description file")
        self.btn_load_job.clicked.connect(self._browse_job_file)
        job_header.addWidget(self._lbl_job_desc, 1)
        job_header.addWidget(self.btn_load_job)
        job_card_l.addLayout(job_header)

        self.txt_job = DropPlainTextEdit(
            "Paste the target job description or role requirements here, or drag & drop a file here..."
        )
        self.txt_job.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.txt_job.file_dropped.connect(lambda p: self._start_file_extraction(p, "job"))
        job_card_l.addWidget(self.txt_job, 1)
        job_layout.addWidget(job_card, 1)
        self.tabs.addTab(tab_job, "Target Job")

        # --- TAB 4: Audio Capture Device ---
        tab_audio = QWidget()
        aud_layout = QVBoxLayout(tab_audio)
        aud_layout.setContentsMargins(6, 8, 6, 6)
        aud_layout.setSpacing(10)

        aud_banner = QFrame()
        aud_banner.setObjectName("infoBanner")
        aud_banner_l = QVBoxLayout(aud_banner)
        aud_banner_l.setContentsMargins(12, 8, 12, 8)
        aud_intro = QLabel(
            "Capture loopback audio from speakers or headphones. "
            "Budie filters self-voice echo and streams interviewer questions cleanly."
        )
        aud_intro.setObjectName("infoBannerText")
        aud_intro.setWordWrap(True)
        aud_banner_l.addWidget(aud_intro)
        aud_layout.addWidget(aud_banner)

        aud_dev_card = QFrame()
        aud_dev_card.setObjectName("settingsCard")
        aud_dev_l = QVBoxLayout(aud_dev_card)
        aud_dev_l.setContentsMargins(12, 10, 12, 10)
        aud_dev_l.setSpacing(6)
        lbl_aud_dev = QLabel("Audio Output Device to Capture")
        lbl_aud_dev.setObjectName("sectionTitle")
        aud_dev_l.addWidget(lbl_aud_dev)
        aud_device_row = QHBoxLayout()
        aud_device_row.setSpacing(8)
        self.combo_audio_device = QComboBox()
        self.combo_audio_device.setEditable(True)
        self.btn_refresh_audio = QPushButton("Refresh Devices")
        self.btn_refresh_audio.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_refresh_audio.clicked.connect(self._refresh_audio_devices)
        aud_device_row.addWidget(self.combo_audio_device, 1)
        aud_device_row.addWidget(self.btn_refresh_audio)
        aud_dev_l.addLayout(aud_device_row)
        aud_note = QLabel(
            "Leave empty to auto-select the default speaker. Loopback capture records remote meeting audio."
        )
        aud_note.setObjectName("mutedHint")
        aud_note.setWordWrap(True)
        aud_dev_l.addWidget(aud_note)
        aud_layout.addWidget(aud_dev_card)

        vad_card = QFrame()
        vad_card.setObjectName("settingsCard")
        vad_l = QVBoxLayout(vad_card)
        vad_l.setContentsMargins(12, 10, 12, 10)
        vad_l.setSpacing(8)

        lbl_vad_hdr = QLabel("Voice Sensitivity (RMS Threshold)")
        lbl_vad_hdr.setObjectName("sectionTitle")
        vad_l.addWidget(lbl_vad_hdr)
        vad_row = QHBoxLayout()
        vad_row.setSpacing(10)
        self.slider_vad = QSlider(Qt.Orientation.Horizontal)
        self.slider_vad.setRange(1, 100)  # mapped to 0.001..0.100
        self.lbl_vad_value = QLabel("0.015")
        self.lbl_vad_value.setMinimumWidth(58)
        self.lbl_vad_value.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.slider_vad.valueChanged.connect(
            lambda v: self.lbl_vad_value.setText(f"{v / 1000:.3f}")
        )
        vad_row.addWidget(self.slider_vad, 1)
        vad_row.addWidget(self.lbl_vad_value)
        vad_l.addLayout(vad_row)
        vad_hint = QLabel("Lower = more sensitive to quiet speech. Higher = ignores background room noise.")
        vad_hint.setObjectName("mutedHint")
        vad_hint.setWordWrap(True)
        vad_l.addWidget(vad_hint)

        lbl_sil_hdr = QLabel("Silence Before Answering (seconds)")
        lbl_sil_hdr.setObjectName("sectionTitle")
        vad_l.addWidget(lbl_sil_hdr)
        self.spin_silence = QDoubleSpinBox()
        self.spin_silence.setRange(0.5, 10.0)
        self.spin_silence.setSingleStep(0.1)
        self.spin_silence.setDecimals(1)
        self.spin_silence.setSuffix(" s")
        self.spin_silence.setValue(1.2)
        vad_l.addWidget(self.spin_silence)
        sil_hint = QLabel("Pause duration required before committing the interviewer's question and streaming an answer.")
        sil_hint.setObjectName("mutedHint")
        sil_hint.setWordWrap(True)
        vad_l.addWidget(sil_hint)
        aud_layout.addWidget(vad_card)

        aud_layout.addStretch()
        self.tabs.addTab(self._wrap_tab_scroll(tab_audio), "Audio")

        # --- TAB 5: Target Window (for screen solving) ---
        tab_win = QWidget()
        win_layout = QVBoxLayout(tab_win)
        win_layout.setContentsMargins(6, 8, 6, 6)
        win_layout.setSpacing(10)

        win_banner = QFrame()
        win_banner.setObjectName("infoBanner")
        win_banner_l = QVBoxLayout(win_banner)
        win_banner_l.setContentsMargins(12, 8, 12, 8)
        win_intro = QLabel(
            "Select a browser or assessment window to target directly. "
            "Budie captures only that window instead of scanning your whole monitor."
        )
        win_intro.setObjectName("infoBannerText")
        win_intro.setWordWrap(True)
        win_banner_l.addWidget(win_intro)
        win_layout.addWidget(win_banner)

        win_card = QFrame()
        win_card.setObjectName("settingsCard")
        win_card_l = QVBoxLayout(win_card)
        win_card_l.setContentsMargins(12, 10, 12, 10)
        win_card_l.setSpacing(8)

        lbl_win_app = QLabel("Application Window")
        lbl_win_app.setObjectName("sectionTitle")
        win_card_l.addWidget(lbl_win_app)
        win_row = QHBoxLayout()
        win_row.setSpacing(8)
        self.combo_window = QComboBox()
        self.combo_window.setEditable(True)
        self.btn_refresh_windows = QPushButton("Refresh Windows")
        self.btn_refresh_windows.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_refresh_windows.clicked.connect(self._refresh_windows)
        win_row.addWidget(self.combo_window, 1)
        win_row.addWidget(self.btn_refresh_windows)
        win_card_l.addLayout(win_row)

        win_hint = QLabel(
            "Leave empty or pick Full Screen Monitor to capture everything. Partial titles match dynamically."
        )
        win_hint.setObjectName("mutedHint")
        win_hint.setWordWrap(True)
        win_card_l.addWidget(win_hint)
        win_layout.addWidget(win_card)

        solver_card = QFrame()
        solver_card.setObjectName("settingsCard")
        solver_l = QVBoxLayout(solver_card)
        solver_l.setContentsMargins(12, 10, 12, 10)
        solver_l.setSpacing(8)

        lbl_solver = QLabel("Question Solver Mode")
        lbl_solver.setObjectName("sectionTitle")
        solver_l.addWidget(lbl_solver)
        self.combo_solver_mode = QComboBox()
        self.combo_solver_mode.addItem("Auto-Detect (MCQ, Single Option, Topic Brief, or Code)", "auto")
        self.combo_solver_mode.addItem("Multiple Choice Questions (MCQ / Single Option)", "mcq")
        self.combo_solver_mode.addItem("Brief on Particular Topic / Short Note", "brief")
        self.combo_solver_mode.addItem("Single Short Answer / Fill in Blanks", "single")
        self.combo_solver_mode.addItem("Coding / Algorithm Challenge", "coding")
        solver_l.addWidget(self.combo_solver_mode)

        lbl_beh = QLabel("Answer Behaviour")
        lbl_beh.setObjectName("sectionTitle")
        solver_l.addWidget(lbl_beh)
        self.chk_concise = QCheckBox("Return concise answer only (no verbose analysis)")
        self.chk_concise.setToolTip(
            "When enabled, the AI returns only the correct answer (e.g. just the option letter for MCQ) "
            "instead of a full explanation with distractor analysis."
        )
        solver_l.addWidget(self.chk_concise)

        self.chk_auto_click = QCheckBox("Auto-click correct MCQ option in the target window")
        self.chk_auto_click.setToolTip(
            "When enabled, after determining the correct answer Budie will automatically move the mouse "
            "and click the correct option in the test window. Use with caution."
        )
        solver_l.addWidget(self.chk_auto_click)
        win_layout.addWidget(solver_card)

        opacity_card = QFrame()
        opacity_card.setObjectName("settingsCard")
        opacity_l = QVBoxLayout(opacity_card)
        opacity_l.setContentsMargins(12, 10, 12, 10)
        opacity_l.setSpacing(8)

        lbl_opacity = QLabel("Window Transparency (Opacity)")
        lbl_opacity.setObjectName("sectionTitle")
        opacity_l.addWidget(lbl_opacity)
        opacity_row = QHBoxLayout()
        opacity_row.setSpacing(10)
        self.slider_opacity = QSlider(Qt.Orientation.Horizontal)
        self.slider_opacity.setRange(30, 100)  # 0.30 .. 1.00
        self.slider_opacity.setValue(int(round(float(getattr(self.config.ui, "opacity", 0.94)) * 100)))
        self.lbl_opacity_value = QLabel(f"{self.slider_opacity.value()}%")
        self.lbl_opacity_value.setMinimumWidth(58)
        self.lbl_opacity_value.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.slider_opacity.valueChanged.connect(self._on_opacity_slider_changed)
        opacity_row.addWidget(self.slider_opacity, 1)
        opacity_row.addWidget(self.lbl_opacity_value)
        opacity_l.addLayout(opacity_row)

        opacity_hint = QLabel(
            "Lower = more see-through overlay, higher = more solid. Applies to the main window live; "
            "press Save to keep it after restarting."
        )
        opacity_hint.setObjectName("mutedHint")
        opacity_hint.setWordWrap(True)
        opacity_l.addWidget(opacity_hint)
        win_layout.addWidget(opacity_card)

        win_layout.addStretch()
        self.tabs.addTab(self._wrap_tab_scroll(tab_win), "Window")

        # --- TAB 6: Knowledge Base (Stream / Area / Tech Stack Indexing) ---
        tab_kb = QWidget()
        kb_layout = QVBoxLayout(tab_kb)
        kb_layout.setContentsMargins(6, 8, 6, 6)
        kb_layout.setSpacing(10)

        kb_banner = QFrame()
        kb_banner.setObjectName("infoBanner")
        kb_banner_l = QVBoxLayout(kb_banner)
        kb_banner_l.setContentsMargins(12, 8, 12, 8)
        kb_intro = QLabel(
            "Load documentation folders or files (.md, .txt, .pdf, .docx) for a specific Stream, Area, or Tech Stack. "
            "Budie indexes them automatically and prioritizes matching passages across all call, manual, and exam answers."
        )
        kb_intro.setObjectName("infoBannerText")
        kb_intro.setWordWrap(True)
        kb_banner_l.addWidget(kb_intro)
        kb_layout.addWidget(kb_banner)

        kb_stream_card = QFrame()
        kb_stream_card.setObjectName("settingsCard")
        kb_s_l = QVBoxLayout(kb_stream_card)
        kb_s_l.setContentsMargins(12, 10, 12, 10)
        kb_s_l.setSpacing(8)

        self.chk_kb_enabled = QCheckBox("Enable Document-First Knowledge Base Optimization")
        self.chk_kb_enabled.setToolTip("Prioritize matching indexed documents before answering interview calls, manual questions, and quizzes")
        kb_s_l.addWidget(self.chk_kb_enabled)

        lbl_stream = QLabel("Stream / Area / Tech Stack (pick preset or type custom name)")
        lbl_stream.setObjectName("sectionTitle")
        kb_s_l.addWidget(lbl_stream)

        stream_row = QHBoxLayout()
        stream_row.setSpacing(8)
        self.combo_kb_stream = QComboBox()
        self.combo_kb_stream.setEditable(True)
        self.combo_kb_stream.addItems(self._KB_STREAM_PRESETS)
        self.btn_activate_kb_stream = QPushButton("Activate Stream")
        self.btn_activate_kb_stream.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_activate_kb_stream.clicked.connect(self._activate_selected_kb_stream)
        stream_row.addWidget(self.combo_kb_stream, 1)
        stream_row.addWidget(self.btn_activate_kb_stream)
        kb_s_l.addLayout(stream_row)

        load_row = QHBoxLayout()
        load_row.setSpacing(8)
        self.btn_load_kb_folder = QPushButton("Load & Index Folder...")
        self.btn_load_kb_folder.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_load_kb_folder.setToolTip("Recursively index all .md/.txt/.pdf/.docx files in a folder under this Stream and load immediately")
        self.btn_load_kb_folder.clicked.connect(self._browse_kb_folder)

        self.btn_load_kb_files = QPushButton("Load & Index Files...")
        self.btn_load_kb_files.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_load_kb_files.setToolTip("Select one or more documents to index under this Stream")
        self.btn_load_kb_files.clicked.connect(self._browse_kb_files)

        load_row.addWidget(self.btn_load_kb_folder)
        load_row.addWidget(self.btn_load_kb_files)
        load_row.addStretch()
        kb_s_l.addLayout(load_row)

        self.lbl_kb_progress = QLabel("")
        self.lbl_kb_progress.setObjectName("mutedHint")
        self.lbl_kb_progress.setWordWrap(True)
        kb_s_l.addWidget(self.lbl_kb_progress)
        kb_layout.addWidget(kb_stream_card)

        kb_list_card = QFrame()
        kb_list_card.setObjectName("settingsCard")
        kb_list_l = QVBoxLayout(kb_list_card)
        kb_list_l.setContentsMargins(12, 10, 12, 10)
        kb_list_l.setSpacing(6)

        list_hdr = QHBoxLayout()
        self._lbl_idx_streams = QLabel("Indexed Knowledge Base Streams")
        self._lbl_idx_streams.setObjectName("sectionTitle")
        self._lbl_idx_streams.setMinimumWidth(0)
        self.btn_refresh_kb_stats = QPushButton("Refresh")
        self.btn_refresh_kb_stats.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_refresh_kb_stats.setToolTip("Refresh indexed stream counts")
        self.btn_refresh_kb_stats.clicked.connect(self._refresh_kb_streams_ui)
        self.btn_delete_kb_stream = QPushButton("Remove Stream")
        self.btn_delete_kb_stream.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_delete_kb_stream.setToolTip("Remove selected stream from index")
        self.btn_delete_kb_stream.clicked.connect(self._delete_selected_kb_stream)
        list_hdr.addWidget(self._lbl_idx_streams, 1)
        list_hdr.addWidget(self.btn_refresh_kb_stats)
        list_hdr.addWidget(self.btn_delete_kb_stream)
        kb_list_l.addLayout(list_hdr)

        self.list_kb_streams = QListWidget()
        self.list_kb_streams.setMinimumHeight(85)
        self.list_kb_streams.itemClicked.connect(self._on_kb_stream_item_clicked)
        kb_list_l.addWidget(self.list_kb_streams, 1)
        kb_layout.addWidget(kb_list_card, 1)

        self.tabs.addTab(self._wrap_tab_scroll(tab_kb), "Knowledge Base")

        # Allow all QComboBox widgets to shrink below their longest item string
        for cb in (
            self.combo_provider,
            self.combo_ollama_model,
            self.combo_cloud_presets,
            self.combo_profiles,
            self.combo_audio_device,
            self.combo_window,
            self.combo_solver_mode,
            self.combo_kb_stream,
        ):
            cb.setMinimumContentsLength(8)
            cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            if cb is not self.combo_profiles:
                cb.setMinimumWidth(0)

        layout.addWidget(self.tabs, 1)

        # Bottom Footer Bar
        btn_bar = QHBoxLayout()
        btn_bar.setSpacing(8)
        self.lbl_status = QLabel("")
        self.lbl_status.setStyleSheet("color: #10B981; font-size: 11px; font-weight: 500;")
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_cancel.clicked.connect(self.close)
        self.btn_save = QPushButton("Save && Activate Context")
        self.btn_save.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_save.clicked.connect(self._save_and_close)

        btn_bar.addWidget(self.lbl_status)
        btn_bar.addStretch()
        btn_bar.addWidget(self.btn_cancel)
        btn_bar.addWidget(self.btn_save)
        layout.addLayout(btn_bar)

    def _load_current_values(self) -> None:
        """Populate widgets with current AppConfig values."""
        self.txt_resume.setPlainText(self.config.resume_text)
        self.txt_job.setPlainText(self.config.job_description_text)

        # Audio settings
        audio_cfg = self.config.audio
        current_device = (audio_cfg.device_name or "").strip()
        self._refresh_audio_devices(preselect=current_device)
        # VAD threshold: slider value = threshold * 1000 (range 1..100)
        vad_val = max(1, min(100, int(round(audio_cfg.rms_threshold * 1000))))
        self.slider_vad.setValue(vad_val)
        self.lbl_vad_value.setText(f"{audio_cfg.rms_threshold:.3f}")
        self.spin_silence.setValue(max(0.5, min(10.0, float(audio_cfg.silence_duration))))

        # Window settings
        target_window = getattr(self.config, "target_window", "") or ""
        self._refresh_windows(preselect=target_window)
        solver_mode = getattr(self.config, "solver_mode", "auto") or "auto"
        sm_idx = self.combo_solver_mode.findData(solver_mode)
        if sm_idx >= 0:
            self.combo_solver_mode.setCurrentIndex(sm_idx)

        # Auto-answer options
        self.chk_concise.setChecked(bool(getattr(self.config, "concise_answer", False)))
        self.chk_auto_click.setChecked(bool(getattr(self.config, "auto_click_answer", False)))

        provider = self.config.active_provider
        idx = 0
        if "ollama" in provider:
            idx = 0
        elif "groq" in provider:
            idx = 1
        elif "openai" in provider:
            idx = 2
        elif "anthropic" in provider:
            idx = 3
        elif "openrouter" in provider:
            idx = 4
        elif "opencode" in provider:
            idx = 5
        elif "ornith" in provider:
            idx = 6
        elif "nvidia" in provider:
            idx = 7
        elif "mock" in provider:
            idx = 8
        self.combo_provider.setCurrentIndex(idx)
        self._on_provider_changed(idx)
        self._probe_ollama_models()
        self._refresh_profiles()

        # Knowledge Base settings
        kb_cfg = getattr(self.config, "knowledge", None)
        if hasattr(self, "chk_kb_enabled") and kb_cfg is not None:
            self.chk_kb_enabled.setChecked(bool(kb_cfg.enabled))
            active_stream = (getattr(kb_cfg, "active_stream", "") or "").strip()
            self._refresh_kb_streams_ui(select_stream=active_stream)

    def _refresh_profiles(self, select_name: str = "") -> None:
        if not hasattr(self, "combo_profiles"):
            return
        self.combo_profiles.blockSignals(True)
        self.combo_profiles.clear()
        self.combo_profiles.addItem("-- Select Profile --", "")
        profiles = self.config.list_career_profiles() if hasattr(self.config, "list_career_profiles") else {}
        sel_idx = 0
        for name in sorted(profiles.keys()):
            self.combo_profiles.addItem(name, name)
            if select_name and name == select_name:
                sel_idx = self.combo_profiles.count() - 1
        self.combo_profiles.setCurrentIndex(sel_idx)
        self.combo_profiles.blockSignals(False)

    def _on_profile_selected(self, index: int) -> None:
        if index <= 0:
            return
        name = str(self.combo_profiles.itemData(index) or "").strip()
        if not name or not hasattr(self.config, "list_career_profiles"):
            return
        prof = self.config.list_career_profiles().get(name)
        if not prof:
            return
        self.txt_profile_name.setText(name)
        self.txt_resume.setPlainText(prof.get("resume_text", ""))
        self.txt_job.setPlainText(prof.get("job_description_text", ""))

    def _save_current_profile(self) -> None:
        name = self.txt_profile_name.text().strip() or self.combo_profiles.currentData() or ""
        name = str(name).strip()
        if not name or not hasattr(self.config, "save_career_profile"):
            return
        ok = self.config.save_career_profile(
            name,
            self.txt_resume.toPlainText().strip(),
            self.txt_job.toPlainText().strip(),
        )
        if ok:
            self._refresh_profiles(select_name=name)

    def _delete_selected_profile(self) -> None:
        name = str(self.combo_profiles.currentData() or self.txt_profile_name.text()).strip()
        if name and hasattr(self.config, "delete_career_profile"):
            self.config.delete_career_profile(name)
            self.txt_profile_name.clear()
            self._refresh_profiles()

    def _on_opacity_slider_changed(self, value: int) -> None:
        """Preview the overlay transparency live while the slider is dragged."""
        self.lbl_opacity_value.setText(f"{value}%")
        self.ui_opacity_changed.emit(value / 100.0)

    def _browse_kb_doc_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Document for Knowledge Base",
            str(self.config.root_dir or ""),
            "Documents (*.md *.txt *.pdf *.docx);;All Files (*)",
        )
        if path:
            self.kb_doc_added.emit(path)
            if self.retriever is not None or self._ensure_retriever(create_if_missing=False) is not None:
                QTimer.singleShot(250, self._refresh_kb_streams_ui)

    @staticmethod
    def _normalize_ui_stream(raw: str) -> str:
        text = (raw or "").strip()
        if text.lower() in ("", "all", "all streams", "all streams (unified)", "general / default", "default"):
            return ""
        return text

    def _ensure_retriever(self, create_if_missing: bool = True):
        if getattr(self, "retriever", None) is not None:
            return self.retriever
        try:
            try:
                from .document_retriever import DocumentRetriever
            except ImportError:
                from src.document_retriever import DocumentRetriever
            kb_cfg = getattr(self.config, "knowledge", None)
            root = Path(getattr(self.config, "root_dir", ".") or ".")
            idx_rel = getattr(kb_cfg, "index_path", "data/servicenow_docs.sqlite3") if kb_cfg else "data/servicenow_docs.sqlite3"
            docs_rel = getattr(kb_cfg, "docs_dir", "ServiceNowDocs/markdown") if kb_cfg else "ServiceNowDocs/markdown"
            idx_path = Path(idx_rel) if Path(idx_rel).is_absolute() else root / idx_rel
            docs_path = Path(docs_rel) if Path(docs_rel).is_absolute() else root / docs_rel
            if not create_if_missing and not idx_path.is_file():
                return None
            self.retriever = DocumentRetriever(
                index_path=idx_path,
                top_k=getattr(kb_cfg, "top_k", 3) if kb_cfg else 3,
                max_context_chars=getattr(kb_cfg, "max_context_chars", 3600) if kb_cfg else 3600,
                docs_dir=docs_path if docs_path.is_dir() else None,
                active_stream=getattr(kb_cfg, "active_stream", "") if kb_cfg else "",
            )
            return self.retriever
        except Exception as exc:
            logger.debug("Could not initialize DocumentRetriever in Settings: %s", exc)
            return None

    def _refresh_kb_streams_ui(self, select_stream: Optional[str] = None) -> None:
        if not hasattr(self, "list_kb_streams") or not hasattr(self, "combo_kb_stream"):
            return
        retriever = self._ensure_retriever(create_if_missing=False)
        streams = retriever.list_streams() if retriever is not None else []
        active_now = (
            select_stream
            if select_stream is not None
            else self._normalize_ui_stream(self.combo_kb_stream.currentText())
        )
        # Update stream combo options cleanly preserving presets + custom DB streams
        current_items = [self.combo_kb_stream.itemText(i) for i in range(self.combo_kb_stream.count())]
        for entry in streams:
            raw_s = str(entry.get("raw_stream", "") or "").strip()
            if raw_s and raw_s not in current_items:
                self.combo_kb_stream.addItem(raw_s)
                current_items.append(raw_s)
        if select_stream is not None:
            if active_now:
                idx = self.combo_kb_stream.findText(active_now)
                if idx >= 0:
                    self.combo_kb_stream.setCurrentIndex(idx)
                else:
                    self.combo_kb_stream.setEditText(active_now)
            else:
                self.combo_kb_stream.setCurrentIndex(0)

        self.list_kb_streams.clear()
        if not streams:
            item = QListWidgetItem("No streams indexed yet — pick a Stream above and load a folder or files.")
            item.setData(Qt.ItemDataRole.UserRole, None)
            self.list_kb_streams.addItem(item)
            return
        for entry in streams:
            disp = str(entry["stream"])
            raw_s = str(entry.get("raw_stream", "") or "")
            is_act = (not active_now and raw_s == "") or (active_now and raw_s.lower() == active_now.lower())
            tag = "  [ACTIVE]" if is_act else ""
            item = QListWidgetItem(
                f"{disp}  —  {entry['doc_count']} docs · {entry['passage_count']} sections{tag}"
            )
            item.setData(Qt.ItemDataRole.UserRole, raw_s)
            self.list_kb_streams.addItem(item)

    def _on_kb_stream_item_clicked(self, item: QListWidgetItem) -> None:
        raw_s = item.data(Qt.ItemDataRole.UserRole)
        if raw_s is None:
            return
        if raw_s:
            idx = self.combo_kb_stream.findText(raw_s)
            if idx >= 0:
                self.combo_kb_stream.setCurrentIndex(idx)
            else:
                self.combo_kb_stream.setEditText(raw_s)
        else:
            self.combo_kb_stream.setCurrentIndex(0)

    def _activate_selected_kb_stream(self) -> None:
        stream_name = self._normalize_ui_stream(self.combo_kb_stream.currentText())
        self.chk_kb_enabled.setChecked(True)
        retriever = self._ensure_retriever(create_if_missing=False)
        if retriever is not None:
            retriever.set_active_stream(stream_name)
            retriever.warmup()
        self.kb_settings_saved.emit(True, stream_name)
        self._refresh_kb_streams_ui(select_stream=stream_name)
        label = stream_name or "All Streams (Unified)"
        self.lbl_kb_progress.setText(f"Active Knowledge Base stream set to: {label}")
        self.lbl_status.setText(f"KB stream active: {label}")
        self.lbl_status.setStyleSheet(f"color: {self._theme_tokens()['accent_live']}; font-size: 11px; font-weight: 500;")

    def _browse_kb_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self,
            "Select Folder to Index into Knowledge Base",
            str(getattr(self.config, "root_dir", "") or ""),
        )
        if not folder:
            return
        stream_name = self._normalize_ui_stream(self.combo_kb_stream.currentText()) or Path(folder).name
        if stream_name and self.combo_kb_stream.findText(stream_name) < 0:
            self.combo_kb_stream.addItem(stream_name)
        self.combo_kb_stream.setEditText(stream_name)
        self._start_kb_indexing(stream_name=stream_name, folder_path=folder)

    def _browse_kb_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Documents to Index into Knowledge Base",
            str(getattr(self.config, "root_dir", "") or ""),
            "Documents (*.md *.txt *.pdf *.docx);;All Files (*)",
        )
        if not files:
            return
        stream_name = self._normalize_ui_stream(self.combo_kb_stream.currentText())
        self._start_kb_indexing(stream_name=stream_name, file_paths=files)

    def _start_kb_indexing(
        self,
        stream_name: str,
        folder_path: str = "",
        file_paths: Optional[list[str]] = None,
    ) -> None:
        retriever = self._ensure_retriever(create_if_missing=True)
        if retriever is None:
            self.lbl_kb_progress.setText("Error: Could not initialize Knowledge Base storage.")
            return
        t = self._theme_tokens()
        self.btn_load_kb_folder.setEnabled(False)
        self.btn_load_kb_files.setEnabled(False)
        self.lbl_kb_progress.setText(f"Indexing documents for '{stream_name or 'General'}'...")
        self.lbl_status.setText("Indexing Knowledge Base...")
        self.lbl_status.setStyleSheet(f"color: {t['primary']}; font-size: 11px; font-weight: 500;")

        self._active_workers = [w for w in self._active_workers if w.isRunning()]
        worker = KBIndexWorker(
            retriever=retriever,
            stream_name=stream_name,
            folder_path=folder_path,
            file_paths=file_paths,
            parent=self,
        )
        worker.progress.connect(self._on_kb_index_progress)
        worker.indexed.connect(self._on_kb_index_finished)
        worker.failed.connect(self._on_kb_index_failed)
        self._active_workers.append(worker)
        worker.start()

    def _on_kb_index_progress(self, done: int, total: int, filename: str) -> None:
        self.lbl_kb_progress.setText(f"Indexing {done}/{total}: {filename}")

    def _on_kb_index_finished(self, stream_name: str, docs_added: int, passages_added: int) -> None:
        self.btn_load_kb_folder.setEnabled(True)
        self.btn_load_kb_files.setEnabled(True)
        label = stream_name or "All Streams (Unified)"
        t = self._theme_tokens()
        if docs_added > 0:
            self.chk_kb_enabled.setChecked(True)
            self.lbl_kb_progress.setText(
                f"Ready: indexed {docs_added} doc(s) ({passages_added} searchable sections) into '{label}'."
            )
            self.lbl_status.setText(f"KB loaded: {label} ({docs_added} docs)")
            self.lbl_status.setStyleSheet(f"color: {t['accent_live']}; font-size: 11px; font-weight: 500;")
            self._refresh_kb_streams_ui(select_stream=stream_name)
            self.kb_settings_saved.emit(True, stream_name)
            self.kb_indexed.emit(stream_name, docs_added, passages_added)
        else:
            self.lbl_kb_progress.setText("No readable .md/.txt/.pdf/.docx content found in selection.")
            self.lbl_status.setText("No readable KB documents found")
            self.lbl_status.setStyleSheet(f"color: {t['accent_warn']}; font-size: 11px; font-weight: 500;")

    def _on_kb_index_failed(self, err: str) -> None:
        self.btn_load_kb_folder.setEnabled(True)
        self.btn_load_kb_files.setEnabled(True)
        self.lbl_kb_progress.setText(f"Indexing error: {err}")
        self.lbl_status.setText(f"KB indexing error: {err[:45]}")
        self.lbl_status.setStyleSheet(f"color: {self._theme_tokens()['accent_danger']}; font-size: 11px; font-weight: 500;")

    def _delete_selected_kb_stream(self) -> None:
        item = self.list_kb_streams.currentItem()
        if item is None:
            return
        raw_s = item.data(Qt.ItemDataRole.UserRole)
        if raw_s is None:
            return
        retriever = self._ensure_retriever(create_if_missing=False)
        if retriever is None:
            return
        removed = retriever.delete_stream("General / Default" if raw_s == "" else raw_s)
        self.lbl_kb_progress.setText(f"Removed {removed} doc(s) from '{raw_s or 'General / Default'}'.")
        self._refresh_kb_streams_ui(select_stream="")
        self.kb_settings_saved.emit(self.chk_kb_enabled.isChecked(), self._normalize_ui_stream(self.combo_kb_stream.currentText()))

    def _open_key_signup_url(self) -> None:
        idx = self.combo_provider.currentIndex()
        if idx == 1:  # Groq
            QDesktopServices.openUrl(QUrl("https://console.groq.com/keys"))
        elif idx == 2:  # OpenAI
            QDesktopServices.openUrl(QUrl("https://platform.openai.com/api-keys"))
        elif idx == 3:  # Anthropic
            QDesktopServices.openUrl(QUrl("https://console.anthropic.com/settings/keys"))
        elif idx == 4:  # OpenRouter
            QDesktopServices.openUrl(QUrl("https://openrouter.ai/keys"))
        elif idx == 5:  # OpenCode / HuggingFace
            QDesktopServices.openUrl(QUrl("https://huggingface.co/settings/tokens"))
        elif idx == 6:  # Ornith
            QDesktopServices.openUrl(QUrl("https://github.com/budie-ai/budie"))
        elif idx == 7:  # NVIDIA
            QDesktopServices.openUrl(QUrl("https://build.nvidia.com/"))
        else:
            QDesktopServices.openUrl(QUrl("https://openrouter.ai/keys"))

    def _on_preset_model_selected(self, index: int) -> None:
        if index >= 0 and hasattr(self, "combo_cloud_presets") and hasattr(self, "txt_cloud_model"):
            text = self.combo_cloud_presets.currentText().strip()
            if text:
                self.txt_cloud_model.setText(text)

    def _on_provider_changed(self, index: int) -> None:
        """Toggle UI controls based on selected provider."""
        if index == 0:  # Ollama
            self.box_ollama.show()
            self.box_cloud.hide()
        elif index in (1, 2, 3, 4, 5, 6, 7):  # Cloud / Free Providers
            self.box_ollama.hide()
            self.box_cloud.show()
            self.combo_cloud_presets.blockSignals(True)
            self.combo_cloud_presets.clear()

            if index == 1:  # Groq
                self.lbl_cloud_key.setText("Groq API Key (GROQ_API_KEY)")
                self.txt_cloud_key.setText(self.config.groq_api_key)
                self.btn_get_free_key.setText("Get Free Groq Key")
                self.btn_get_free_key.show()
                groq_models = [
                    "llama-3.3-70b-versatile",
                    "llama-3.1-8b-instant",
                    "mixtral-8x7b-32768",
                    "gemma2-9b-it",
                ]
                self.combo_cloud_presets.addItems(groq_models)
                self.txt_cloud_model.setText(self.config.llm.text_model if "groq" in self.config.active_provider else groq_models[0])
                self.lbl_cloud_base.hide()
                self.txt_cloud_base.hide()
                self.lbl_cloud_tip.setText("Groq delivers 300+ tokens/sec with sub-second answers. Free tier includes 14,400 requests/day at console.groq.com.")

            elif index == 2:  # OpenAI
                self.lbl_cloud_key.setText("OpenAI / Compatible API Key")
                self.txt_cloud_key.setText(self.config.openai_api_key)
                self.btn_get_free_key.setText("Get OpenAI Key")
                self.btn_get_free_key.show()
                openai_models = ["gpt-4o-mini", "gpt-4o", "o3-mini"]
                self.combo_cloud_presets.addItems(openai_models)
                self.txt_cloud_model.setText(self.config.llm.text_model if "openai" in self.config.active_provider else openai_models[0])
                self.lbl_cloud_base.show()
                self.txt_cloud_base.show()
                self.txt_cloud_base.setText(self.config.llm.base_url or "https://api.openai.com/v1")
                self.lbl_cloud_tip.setText("Connect official OpenAI API or any local OpenAI-compatible endpoint.")

            elif index == 3:  # Anthropic
                self.lbl_cloud_key.setText("Anthropic API Key")
                self.txt_cloud_key.setText(self.config.anthropic_api_key)
                self.btn_get_free_key.setText("Get Anthropic Key")
                self.btn_get_free_key.show()
                claude_models = ["claude-3-5-sonnet-20241022", "claude-3-5-haiku-20241022"]
                self.combo_cloud_presets.addItems(claude_models)
                self.txt_cloud_model.setText(self.config.llm.text_model if "anthropic" in self.config.active_provider else claude_models[0])
                self.lbl_cloud_base.hide()
                self.txt_cloud_base.hide()
                self.lbl_cloud_tip.setText("Claude 3.5 Sonnet provides strong reasoning for complex system design & coding.")

            elif index == 4:  # OpenRouter (FREE models)
                self.lbl_cloud_key.setText("OpenRouter API Key (FREE)")
                self.txt_cloud_key.setText(getattr(self.config, "openrouter_api_key", ""))
                self.btn_get_free_key.setText("Get Free OpenRouter Key")
                self.btn_get_free_key.show()
                openrouter_free_models = [
                    "meta-llama/llama-3.3-70b-instruct:free",
                    "deepseek/deepseek-r1:free",
                    "deepseek/deepseek-chat:free",
                    "google/gemini-2.0-flash-exp:free",
                    "qwen/qwen-2.5-72b-instruct:free",
                    "mistralai/mistral-7b-instruct:free",
                ]
                self.combo_cloud_presets.addItems(openrouter_free_models)
                self.txt_cloud_model.setText(
                    self.config.llm.text_model
                    if "openrouter" in self.config.active_provider
                    else openrouter_free_models[0]
                )
                self.lbl_cloud_base.show()
                self.txt_cloud_base.show()
                self.txt_cloud_base.setText(self.config.llm.base_url or "https://openrouter.ai/api/v1")
                self.lbl_cloud_tip.setText("Models ending in ':free' cost $0.00. Free key at openrouter.ai/keys without a credit card.")

            elif index == 5:  # OpenCode / HuggingFace
                self.lbl_cloud_key.setText("API Key / HF Token (optional)")
                self.txt_cloud_key.setText(getattr(self.config, "openrouter_api_key", "") or self.config.openai_api_key)
                self.btn_get_free_key.setText("Open HuggingFace")
                self.btn_get_free_key.show()
                hf_models = ["meta-llama/Llama-3.2-3B-Instruct", "Qwen/Qwen2.5-Coder-7B-Instruct"]
                self.combo_cloud_presets.addItems(hf_models)
                self.txt_cloud_model.setText(self.config.llm.text_model if "opencode" in self.config.active_provider else hf_models[0])
                self.lbl_cloud_base.show()
                self.txt_cloud_base.show()
                self.txt_cloud_base.setText(self.config.llm.base_url if "opencode" in self.config.active_provider else "https://api-inference.huggingface.co/v1")
                self.lbl_cloud_tip.setText("Connect any OpenAI-compatible server: HuggingFace Serverless, OpenCode, LM Studio, vLLM, or LocalAI.")

            elif index == 6:  # Ornith (ngrok / custom OpenAI-compatible endpoint)
                self.lbl_cloud_key.setText("API Key (optional)")
                self.txt_cloud_key.setText(self.config.openai_api_key or "")
                self.btn_get_free_key.setText("Ornith Info")
                self.btn_get_free_key.show()
                ornith_models = ["Ornith-1.5-35B-A3B", "Ornith-1.5-12B-A3B"]
                self.combo_cloud_presets.addItems(ornith_models)
                self.txt_cloud_model.setText(
                    self.config.llm.text_model if "ornith" in self.config.active_provider else ornith_models[0]
                )
                self.lbl_cloud_base.show()
                self.txt_cloud_base.show()
                self.txt_cloud_base.setText(
                    self.config.llm.base_url if "ornith" in self.config.active_provider
                    else "https://princess-guacamole-siding.ngrok-free.dev/v1"
                )
                self.lbl_cloud_tip.setText(
                    "Ornith runs on an OpenAI-compatible endpoint (e.g. ngrok tunnel to a local GPU). "
                    "Pre-filled with Ornith-1.5-35B-A3B."
                )

            elif index == 7:  # NVIDIA NIM
                self.lbl_cloud_key.setText("NVIDIA API Key (NVIDIA_API_KEY)")
                self.txt_cloud_key.setText(getattr(self.config, "nvidia_api_key", ""))
                self.btn_get_free_key.setText("Get NVIDIA Key")
                self.btn_get_free_key.show()
                nvidia_models = [
                    "nvidia/nemotron-3.5-super-vl-120b-a12b",
                    "nvidia/nemotron-3.5-lightning-30b-a3b",
                    "nvidia/nemotron-3.5-bolt-e4b",
                    "mistralai/mistral-large-4-1t-a52b",
                ]
                self.combo_cloud_presets.addItems(nvidia_models)
                self.txt_cloud_model.setText(
                    self.config.llm.text_model if "nvidia" in self.config.active_provider else nvidia_models[0]
                )
                self.lbl_cloud_base.show()
                self.txt_cloud_base.show()
                self.txt_cloud_base.setText(
                    self.config.llm.base_url if "nvidia" in self.config.active_provider
                    else "https://integrate.api.nvidia.com/v1"
                )
                self.lbl_cloud_tip.setText(
                    "NVIDIA NIM provides high-throughput enterprise models. Free developer keys available at build.nvidia.com."
                )

            self.combo_cloud_presets.blockSignals(False)
        else:  # Mock
            self.box_ollama.hide()
            self.box_cloud.hide()

    def _probe_ollama_models(self) -> None:
        """Poll Ollama to list available local models."""
        url = self.txt_ollama_url.text().strip() or "http://localhost:11434"
        models = list_ollama_models(url)
        self.combo_ollama_model.clear()
        if models:
            self.combo_ollama_model.addItems(models)
            # Default to qwen2.5-coder if present
            for m in models:
                if "coder" in m or "llama" in m:
                    self.combo_ollama_model.setCurrentText(m)
                    break
            self.lbl_status.setText(f"Connected to Ollama ({len(models)} models)")
            self.lbl_status.setStyleSheet(f"color: {self._theme_tokens()['accent_live']}; font-size: 11px; font-weight: 500;")
        else:
            self.combo_ollama_model.addItems(["qwen2.5-coder:latest", "llama3.2:latest", "mistral:latest"])
            self.lbl_status.setText("Ollama offline or no local models found")
            self.lbl_status.setStyleSheet(f"color: {self._theme_tokens()['on_surface_variant']}; font-size: 11px; font-weight: 500;")

    def _refresh_audio_devices(self, preselect: str = "") -> None:
        """Enumerate loopback-capable audio output devices and populate the combo."""
        devices = list_audio_loopback_devices()
        self.combo_audio_device.clear()
        self.combo_audio_device.addItem("")  # empty = auto-select default speaker
        for name in devices:
            self.combo_audio_device.addItem(name)
        if preselect:
            idx = self.combo_audio_device.findText(preselect)
            if idx >= 0:
                self.combo_audio_device.setCurrentIndex(idx)
            else:
                self.combo_audio_device.setEditText(preselect)

    def _refresh_windows(self, preselect: str = "") -> None:
        """Enumerate visible top-level windows and populate the combo."""
        windows = list_visible_windows()
        self.combo_window.clear()
        self.combo_window.addItem("[Auto-Detect Active Browser / Test Window]", "auto_browser")
        self.combo_window.addItem("[Full Screen Monitor]", "")
        for w in windows:
            label = w.title if len(w.title) <= 80 else w.title[:77] + "..."
            self.combo_window.addItem(label, w.title)
        if preselect:
            # 1. Try exact match by user data or label
            idx = self.combo_window.findData(preselect)
            if idx < 0:
                idx = self.combo_window.findText(preselect)
            # 2. Try fuzzy / dynamic-cleaned match among open windows (handling page transitions e.g. Page 4 -> Page 5)
            if idx < 0:
                best_s = 0.0
                best_i = -1
                for i in range(2, self.combo_window.count()):
                    val = str(self.combo_window.itemData(i) or "")
                    s = window_title_similarity(preselect, val)
                    if s > best_s:
                        best_s = s
                        best_i = i
                if best_i >= 2 and best_s >= 0.45:
                    idx = best_i
            if idx >= 0:
                self.combo_window.setCurrentIndex(idx)
            else:
                self.combo_window.setEditText(preselect)

    def _browse_resume_file(self) -> None:
        dialog = QFileDialog(
            self,
            "Open Resume File",
            "",
            "Resume Files (*.pdf *.docx *.txt *.md *.json *.rtf);;All Files (*)",
        )
        dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        if dialog.exec():
            selected = dialog.selectedFiles()
            if selected and selected[0]:
                self._start_file_extraction(selected[0], "resume")

    def _browse_job_file(self) -> None:
        dialog = QFileDialog(
            self,
            "Open Job Description File",
            "",
            "Job Description Files (*.pdf *.docx *.txt *.md *.json *.rtf);;All Files (*)",
        )
        dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        if dialog.exec():
            selected = dialog.selectedFiles()
            if selected and selected[0]:
                self._start_file_extraction(selected[0], "job")

    def _start_file_extraction(self, path: str, target: str) -> None:
        """Start async file extraction with loading feedback without freezing GUI."""
        fname = Path(path).name
        t = self._theme_tokens()
        self.lbl_status.setText(f"Extracting text from {fname}...")
        self.lbl_status.setStyleSheet(f"color: {t['primary']}; font-size: 11px; font-weight: 500;")

        if target == "resume":
            self.btn_load_resume.setEnabled(False)
            self.btn_load_resume.setText("Extracting...")
        else:
            self.btn_load_job.setEnabled(False)
            self.btn_load_job.setText("Extracting...")

        # Prune previously finished workers safely before starting a new one
        self._active_workers = [w for w in self._active_workers if w.isRunning()]

        worker = FileExtractWorker(path, target, self)
        worker.success.connect(self._on_extract_success)
        worker.error.connect(self._on_extract_error)
        self._active_workers.append(worker)
        worker.start()

    def _on_extract_success(self, target: str, content: str, filename: str) -> None:
        if target == "resume":
            self.txt_resume.setPlainText(content)
            self.btn_load_resume.setEnabled(True)
            self.btn_load_resume.setText("Load File (PDF/DOCX/TXT)")
        else:
            self.txt_job.setPlainText(content)
            self.btn_load_job.setEnabled(True)
            self.btn_load_job.setText("Load File (PDF/DOCX/TXT)")
        self.lbl_status.setText(f"Loaded {filename} ({len(content):,} chars)")
        self.lbl_status.setStyleSheet(f"color: {self._theme_tokens()['accent_live']}; font-size: 11px; font-weight: 500;")

    def _on_extract_error(self, target: str, error_msg: str, filename: str) -> None:
        if target == "resume":
            self.btn_load_resume.setEnabled(True)
            self.btn_load_resume.setText("Load File (PDF/DOCX/TXT)")
        else:
            self.btn_load_job.setEnabled(True)
            self.btn_load_job.setText("Load File (PDF/DOCX/TXT)")
        self.lbl_status.setText(f"Error: {error_msg}")
        self.lbl_status.setStyleSheet(f"color: {self._theme_tokens()['accent_danger']}; font-size: 11px; font-weight: 500;")

    def _save_and_close(self) -> None:
        resume_text = self.txt_resume.toPlainText().strip()
        job_text = self.txt_job.toPlainText().strip()
        p_idx = self.combo_provider.currentIndex()

        if p_idx == 0:
            provider = "ollama"
            model = self.combo_ollama_model.currentText().strip() or "qwen2.5-coder:latest"
            base_url = self.txt_ollama_url.text().strip() or "http://localhost:11434"
            api_key = ""
        elif p_idx == 1:
            provider = "groq"
            model = self.txt_cloud_model.text().strip() or "llama-3.3-70b-versatile"
            base_url = "https://api.groq.com/openai/v1"
            api_key = self.txt_cloud_key.text().strip()
        elif p_idx == 2:
            provider = "openai"
            model = self.txt_cloud_model.text().strip() or "gpt-4o-mini"
            base_url = self.txt_cloud_base.text().strip() or "https://api.openai.com/v1"
            api_key = self.txt_cloud_key.text().strip()
        elif p_idx == 3:
            provider = "anthropic"
            model = self.txt_cloud_model.text().strip() or "claude-3-5-sonnet-20241022"
            base_url = ""
            api_key = self.txt_cloud_key.text().strip()
        elif p_idx == 4:
            provider = "openrouter"
            model = self.txt_cloud_model.text().strip() or "meta-llama/llama-3.3-70b-instruct:free"
            base_url = self.txt_cloud_base.text().strip() or "https://openrouter.ai/api/v1"
            api_key = self.txt_cloud_key.text().strip()
        elif p_idx == 5:
            provider = "opencode"
            model = self.txt_cloud_model.text().strip() or "meta-llama/Llama-3.2-3B-Instruct"
            base_url = self.txt_cloud_base.text().strip() or "https://api-inference.huggingface.co/v1"
            api_key = self.txt_cloud_key.text().strip()
        elif p_idx == 6:
            provider = "ornith"
            model = self.txt_cloud_model.text().strip() or "Ornith-1.5-35B-A3B"
            base_url = self.txt_cloud_base.text().strip() or "https://princess-guacamole-siding.ngrok-free.dev/v1"
            api_key = self.txt_cloud_key.text().strip()
        elif p_idx == 7:
            provider = "nvidia"
            model = self.txt_cloud_model.text().strip() or "nvidia/nemotron-3.5-super-vl-120b-a12b"
            base_url = self.txt_cloud_base.text().strip() or "https://integrate.api.nvidia.com/v1"
            api_key = self.txt_cloud_key.text().strip()
        else:
            provider = "mock"
            model = "mock-model"
            base_url = ""
            api_key = ""

        self.context_saved.emit(resume_text, job_text, provider, model, base_url, api_key)

        # Emit audio capture settings (device name, VAD threshold, silence duration)
        device_name = self.combo_audio_device.currentText().strip()
        rms_threshold = self.slider_vad.value() / 1000.0
        silence_duration = float(self.spin_silence.value())
        self.audio_settings_saved.emit(device_name, rms_threshold, silence_duration)

        # Emit window capture settings (target window title, solver mode, auto-answer options).
        win_text = self.combo_window.currentText().strip()
        win_data = self.combo_window.currentData()
        if win_text == "[Auto-Detect Active Browser / Test Window]" or (win_data == "auto_browser" and win_text.startswith("[Auto")):
            target_window = "auto_browser"
        elif win_text == "[Full Screen Monitor]" or (win_data == "" and win_text.startswith("[Full")):
            target_window = ""
        else:
            # Check if currentText corresponds to an existing dropdown entry with full title in itemData
            idx = self.combo_window.findText(win_text)
            if idx >= 0 and self.combo_window.itemData(idx):
                target_window = str(self.combo_window.itemData(idx)).strip()
            else:
                target_window = win_text
        solver_mode = self.combo_solver_mode.currentData() or "auto"
        auto_click = self.chk_auto_click.isChecked()
        concise = self.chk_concise.isChecked()
        self.window_settings_saved.emit(target_window, solver_mode, auto_click, concise)

        # Persist the chosen window transparency/opacity.
        if hasattr(self, "slider_opacity"):
            self.ui_opacity_saved.emit(self.slider_opacity.value() / 100.0)

        if hasattr(self, "chk_kb_enabled") and hasattr(self, "combo_kb_stream"):
            kb_enabled = self.chk_kb_enabled.isChecked()
            active_stream = self._normalize_ui_stream(self.combo_kb_stream.currentText())
            if getattr(self, "retriever", None) is not None:
                self.retriever.set_active_stream(active_stream)
            self.kb_settings_saved.emit(kb_enabled, active_stream)

        self._finished_emitted = True
        self.finished.emit(1)
        self.close()

    @staticmethod
    def _wrap_tab_scroll(inner: QWidget) -> QScrollArea:
        """Wrap tab content in a borderless vertical QScrollArea so short dialog heights never crop controls."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(inner)
        return scroll

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_responsive_layout(event.size().width())

    def _update_responsive_layout(self, width: Optional[int] = None) -> None:
        """Adapt tab labels, button labels (icon+text vs compact/icon-only), and subtitles on resize."""
        w = int(width if width is not None else self.width())
        tier = "wide" if w >= 660 else ("medium" if w >= 520 else "compact")
        self._compact_tier = tier

        if getattr(self, "_header_sub", None) is not None:
            self._header_sub.setVisible(w >= 600)

        if getattr(self, "tabs", None) is not None:
            if w >= 660:
                labels = ["AI Provider", "Resume", "Target Job", "Audio", "Window", "Knowledge Base"]
            elif w >= 500:
                labels = ["AI", "Resume", "Job", "Audio", "Window", "KB"]
            else:
                labels = ["", "", "", "", "", ""]
                tips = ["AI Provider", "Resume", "Target Job", "Audio & Mic", "Target Window", "Knowledge Base"]
                for i, tip in enumerate(tips):
                    if i < self.tabs.count():
                        self.tabs.setTabToolTip(i, tip)
            for i, text in enumerate(labels):
                if i < self.tabs.count():
                    self.tabs.setTabText(i, text)

        if tier == "wide":
            mapping = {
                "btn_refresh_ollama": "Refresh Models",
                "btn_save_profile": "Save",
                "btn_add_kb_doc": "Add KB Doc",
                "btn_load_resume": "Load File (PDF/DOCX/TXT)",
                "btn_load_job": "Load File (PDF/DOCX/TXT)",
                "btn_refresh_audio": "Refresh Devices",
                "btn_refresh_windows": "Refresh Windows",
                "btn_activate_kb_stream": "Activate Stream",
                "btn_load_kb_folder": "Load & Index Folder...",
                "btn_load_kb_files": "Load & Index Files...",
                "btn_refresh_kb_stats": "Refresh",
                "btn_delete_kb_stream": "Remove Stream",
                "btn_save": "Save && Activate Context",
            }
            if getattr(self, "_lbl_res_desc", None) is not None:
                self._lbl_res_desc.setText("Candidate Career History (grounds STAR & behavioral answers)")
            if getattr(self, "_lbl_job_desc", None) is not None:
                self._lbl_job_desc.setText("Target Job Description / Role Expectations")
            if getattr(self, "_lbl_idx_streams", None) is not None:
                self._lbl_idx_streams.setText("Indexed Knowledge Base Streams")
        elif tier == "medium":
            mapping = {
                "btn_refresh_ollama": "Refresh",
                "btn_save_profile": "Save",
                "btn_add_kb_doc": "Add KB",
                "btn_load_resume": "Load File",
                "btn_load_job": "Load File",
                "btn_refresh_audio": "Refresh",
                "btn_refresh_windows": "Refresh",
                "btn_activate_kb_stream": "Activate",
                "btn_load_kb_folder": "Folder...",
                "btn_load_kb_files": "Files...",
                "btn_refresh_kb_stats": "Refresh",
                "btn_delete_kb_stream": "Remove",
                "btn_save": "Save Context",
            }
            if getattr(self, "_lbl_res_desc", None) is not None:
                self._lbl_res_desc.setText("Candidate Resume (STAR grounding)")
            if getattr(self, "_lbl_job_desc", None) is not None:
                self._lbl_job_desc.setText("Target Job Description")
            if getattr(self, "_lbl_idx_streams", None) is not None:
                self._lbl_idx_streams.setText("Indexed Streams")
        else:
            mapping = {
                "btn_refresh_ollama": "",
                "btn_save_profile": "",
                "btn_add_kb_doc": "",
                "btn_load_resume": "",
                "btn_load_job": "",
                "btn_refresh_audio": "",
                "btn_refresh_windows": "",
                "btn_activate_kb_stream": "",
                "btn_load_kb_folder": "Folder",
                "btn_load_kb_files": "Files",
                "btn_refresh_kb_stats": "",
                "btn_delete_kb_stream": "",
                "btn_save": "Save",
            }
            if getattr(self, "_lbl_res_desc", None) is not None:
                self._lbl_res_desc.setText("Candidate Resume")
            if getattr(self, "_lbl_job_desc", None) is not None:
                self._lbl_job_desc.setText("Target Job")
            if getattr(self, "_lbl_idx_streams", None) is not None:
                self._lbl_idx_streams.setText("Streams")

        for attr, txt in mapping.items():
            btn = getattr(self, attr, None)
            if btn is not None:
                btn.setText(txt)

    def showEvent(self, event) -> None:
        """Apply screen-share stealth and toolwindow styles to settings dialog."""
        super().showEvent(event)
        try:
            hwnd = int(self.winId())
            if hwnd:
                set_window_display_affinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
                add_extended_styles(hwnd, WS_EX_TOOLWINDOW)
        except Exception:
            pass

    def changeEvent(self, event) -> None:
        """Toggle always-on-top based on whether this window is active.

        While the settings window is active we keep it always-on-top so it
        stays above the (always-on-top) overlay.  As soon as the user switches
        to another application we drop always-on-top so the other app can come
        to the front.  When the user returns to this window it becomes
        always-on-top again.
        """
        super().changeEvent(event)
        if event.type() == event.Type.ActivationChange:
            active = self.isActiveWindow()
            self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, active)
            self.show()

    def closeEvent(self, event) -> None:
        """Safely terminate any active background extraction threads on dialog closure."""
        for w in list(self._active_workers):
            if w.isRunning():
                w.wait(1000)
        # Emit finished(0) when the user closes via the X button.  The Save
        # button emits finished(1) before calling close(), so guard here to
        # avoid emitting the signal twice.
        if not getattr(self, "_finished_emitted", False):
            self._finished_emitted = True
            self.finished.emit(0)
        super().closeEvent(event)


class ConversationHistoryDialog(QDialog):
    """Searchable database browser for past and ongoing call/test Q&A sessions."""

    load_session_requested = pyqtSignal(list)
    theme_changed = pyqtSignal(str)

    def __init__(self, store, parent: Optional[QWidget] = None, theme: str = "light") -> None:
        super().__init__(parent)
        self.store = store
        self._theme = "dark" if str(theme).lower().strip() == "dark" else "light"
        self.setWindowTitle("Budie · History")
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowMaximizeButtonHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.setMinimumSize(440, 360)
        self.resize(860, 560)
        self._current_turns: list = []
        self._last_heading: str = ""
        self._build_ui()
        self.apply_theme(self._theme)
        self._refresh_sessions()
        self._update_responsive_layout(self.width())

    def _theme_tokens(self) -> dict[str, str]:
        return TACTICAL_THEMES["dark" if getattr(self, "_theme", "light") == "dark" else "light"]

    def toggle_theme(self) -> str:
        next_theme = "dark" if self._theme == "light" else "light"
        self.apply_theme(next_theme)
        self.theme_changed.emit(self._theme)
        return self._theme

    def apply_theme(self, theme_name: str) -> str:
        """Apply Tactical Glass HUD theme tokens across ConversationHistoryDialog."""
        self._theme = "dark" if str(theme_name).lower().strip() == "dark" else "light"
        is_dark = self._theme == "dark"
        t = self._theme_tokens()

        self.setStyleSheet(
            f"ConversationHistoryDialog {{ background: {t['surface']}; color: {t['on_surface']}; "
            "font-family: 'Inter', 'Segoe UI', sans-serif; }}"
            f"QWidget {{ color: {t['on_surface']}; font-family: 'Inter', 'Segoe UI', sans-serif; }}"
            f"QLabel {{ color: {t['on_surface']}; background: transparent; border: none; }}"
            f"QLabel#paneCaption {{ color: {t['on_surface_variant']}; font-size: 10px; font-weight: 600; letter-spacing: 0.05em; }}"
            f"QListWidget {{ background: {t['surface_card']}; color: {t['on_surface']}; "
            f"border: 1px solid {t['outline_variant']}; border-radius: 10px; padding: 6px; outline: none; font-size: 12px; }}"
            f"QListWidget::item {{ padding: 8px 10px; margin-bottom: 4px; border-radius: 7px; border: 1px solid transparent; }}"
            f"QListWidget::item:hover {{ background: {t['surface_low']}; border-color: {t['outline_variant']}; }}"
            f"QListWidget::item:selected {{ background: {t['primary_container']}; color: {t['on_primary_container']}; "
            f"border: 1px solid {t['accent']}; font-weight: 600; }}"
            f"QTextBrowser {{ background: {t['surface']}; color: {t['on_surface']}; "
            f"border: 1px solid {t['outline_variant']}; border-radius: 10px; padding: 10px; }}"
            f"QSplitter::handle {{ background: transparent; width: 8px; }}"
            f"QScrollBar:vertical {{ background: transparent; width: 6px; margin: 2px 0; }}"
            f"QScrollBar::handle:vertical {{ background: {t['surface_highest']}; border-radius: 3px; min-height: 24px; }}"
            f"QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; }}"
        )

        if getattr(self, "brand_dot", None) is not None:
            self.brand_dot.setStyleSheet(f"color: {t['primary']}; font-size: 11px;")
        if getattr(self, "lbl_header_title", None) is not None:
            self.lbl_header_title.setStyleSheet(f"color: {t['on_surface']}; font-size: 15px; font-weight: 700;")
        if getattr(self, "lbl_session_count", None) is not None:
            self.lbl_session_count.setStyleSheet(
                f"background: {t['primary_container']}; color: {t['on_primary_container']}; "
                f"border: 1px solid {t['outline_variant']}; border-radius: 6px; padding: 2px 8px; "
                "font-family: 'JetBrains Mono', Consolas, monospace; font-size: 11px; font-weight: 600;"
            )

        if getattr(self, "search_shell", None) is not None:
            self.search_shell.setStyleSheet(
                f"QFrame {{ background: {t['surface_card']}; border: 1px solid {t['outline_variant']}; border-radius: 10px; }}"
            )
            self.lbl_search_icon.setPixmap(_make_svg_pixmap("search", t["outline"], 14))
            self.txt_search.setStyleSheet(
                f"QLineEdit {{ background: transparent; color: {t['on_surface']}; border: none; padding: 5px 4px; font-size: 13px; }}"
            )

        secondary_btn_css = (
            f"QPushButton {{ background: {t['surface_card']}; color: {t['on_surface']}; "
            f"border: 1px solid {t['outline_variant']}; border-radius: 8px; padding: 6px 12px; font-size: 12px; font-weight: 500; }} "
            f"QPushButton:hover {{ background: {t['surface_low']}; border-color: {t['outline']}; }}"
        )
        primary_btn_css = (
            f"QPushButton {{ background: {t['primary']}; color: {t['on_primary']}; border: none; "
            "border-radius: 8px; padding: 7px 14px; font-size: 12px; font-weight: 600; } "
            "QPushButton:hover { background: #4338CA; }"
        )
        danger_btn_css = (
            f"QPushButton {{ background: {t['danger_container']}; color: {t['on_danger_container']}; "
            f"border: 1px solid {t['outline_variant']}; border-radius: 8px; padding: 6px 12px; font-size: 12px; font-weight: 600; }} "
            f"QPushButton:hover {{ background: {t['accent_danger']}; color: #FFFFFF; border-color: {t['accent_danger']}; }}"
        )

        if getattr(self, "btn_theme", None) is not None:
            self.btn_theme.setIcon(_make_svg_icon("sun" if is_dark else "moon", t["on_surface_variant"], 14))
            self.btn_theme.setIconSize(QSize(14, 14))
            self.btn_theme.setStyleSheet(
                f"QPushButton {{ background: {t['surface_card']}; border: 1px solid {t['outline_variant']}; border-radius: 7px; }} "
                f"QPushButton:hover {{ background: {t['surface_low']}; }}"
            )
        if getattr(self, "btn_refresh", None) is not None:
            self.btn_refresh.setIcon(_make_svg_icon("refresh", t["on_surface_variant"], 13))
            self.btn_refresh.setIconSize(QSize(13, 13))
            self.btn_refresh.setStyleSheet(secondary_btn_css)

        if getattr(self, "btn_load_overlay", None) is not None:
            self.btn_load_overlay.setIcon(_make_svg_icon("download", "#FFFFFF", 13))
            self.btn_load_overlay.setIconSize(QSize(13, 13))
            self.btn_load_overlay.setStyleSheet(primary_btn_css)
        if getattr(self, "btn_copy", None) is not None:
            self.btn_copy.setIcon(_make_svg_icon("copy", t["on_surface_variant"], 13))
            self.btn_copy.setIconSize(QSize(13, 13))
            self.btn_copy.setStyleSheet(secondary_btn_css)
        if getattr(self, "btn_export_study", None) is not None:
            self.btn_export_study.setIcon(_make_svg_icon("file-text", t["on_surface_variant"], 13))
            self.btn_export_study.setIconSize(QSize(13, 13))
            self.btn_export_study.setStyleSheet(secondary_btn_css)
        if getattr(self, "btn_delete", None) is not None:
            self.btn_delete.setIcon(_make_svg_icon("trash", t["on_danger_container"], 13))
            self.btn_delete.setIconSize(QSize(13, 13))
            self.btn_delete.setStyleSheet(danger_btn_css)
        if getattr(self, "btn_close", None) is not None:
            self.btn_close.setStyleSheet(secondary_btn_css)

        if self._current_turns:
            self._render_turns(self._current_turns, heading=self._last_heading)
        return self._theme

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        # Header Strip matching OverlayWindow
        hdr_row = QHBoxLayout()
        hdr_row.setContentsMargins(2, 0, 2, 0)
        hdr_row.setSpacing(8)
        self.brand_dot = QLabel("●")
        self.lbl_header_title = QLabel("Budie · History")
        self.lbl_session_count = QLabel("0 Sessions")
        self.btn_theme = QPushButton("")
        self.btn_theme.setFixedSize(28, 26)
        self.btn_theme.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_theme.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_theme.setToolTip("Toggle Light / Dark Tactical Glass theme")
        self.btn_theme.clicked.connect(self.toggle_theme)
        self.btn_refresh = QPushButton("Refresh")
        self.btn_refresh.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_refresh.setToolTip("Refresh saved sessions list")
        self.btn_refresh.clicked.connect(self._refresh_sessions)
        hdr_row.addWidget(self.brand_dot)
        hdr_row.addWidget(self.lbl_header_title)
        hdr_row.addWidget(self.lbl_session_count)
        hdr_row.addStretch()
        hdr_row.addWidget(self.btn_theme)
        hdr_row.addWidget(self.btn_refresh)
        layout.addLayout(hdr_row)

        # Spotlight Search Shell
        self.search_shell = QFrame()
        search_l = QHBoxLayout(self.search_shell)
        search_l.setContentsMargins(10, 4, 10, 4)
        search_l.setSpacing(8)
        self.lbl_search_icon = QLabel("")
        self.lbl_search_icon.setFixedSize(16, 16)
        self.txt_search = QLineEdit()
        self.txt_search.setPlaceholderText("Search saved questions, answers, or indexed docs...")
        self.txt_search.setClearButtonEnabled(True)
        self.txt_search.textChanged.connect(self._on_search_changed)
        search_l.addWidget(self.lbl_search_icon)
        search_l.addWidget(self.txt_search, 1)
        layout.addWidget(self.search_shell)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        self.splitter = splitter

        left_pane = QWidget()
        self._left_pane = left_pane
        left_l = QVBoxLayout(left_pane)
        left_l.setContentsMargins(0, 2, 0, 0)
        left_l.setSpacing(5)
        lbl_left = QLabel("SAVED SESSIONS")
        lbl_left.setObjectName("paneCaption")
        left_l.addWidget(lbl_left)
        self.session_list = QListWidget()
        self.session_list.setMinimumWidth(140)
        self.session_list.setMinimumHeight(90)
        self.session_list.currentRowChanged.connect(self._on_session_selected)
        left_l.addWidget(self.session_list, 1)
        splitter.addWidget(left_pane)

        right_pane = QWidget()
        self._right_pane = right_pane
        right_l = QVBoxLayout(right_pane)
        right_l.setContentsMargins(0, 2, 0, 0)
        right_l.setSpacing(5)
        lbl_right = QLabel("SESSION TRANSCRIPT & ANSWERS")
        lbl_right.setObjectName("paneCaption")
        right_l.addWidget(lbl_right)
        self.detail_view = QTextBrowser()
        self.detail_view.setOpenExternalLinks(False)
        self.detail_view.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        right_l.addWidget(self.detail_view, 1)
        splitter.addWidget(right_pane)

        splitter.setSizes([270, 560])
        layout.addWidget(splitter, 1)

        # Action Bar
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.btn_load_overlay = QPushButton("Load into Overlay")
        self.btn_load_overlay.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_load_overlay.setToolTip("Load selected session into the main HUD overlay")
        self.btn_load_overlay.clicked.connect(self._load_selected_into_overlay)

        self.btn_copy = QPushButton("Copy Markdown")
        self.btn_copy.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_copy.setToolTip("Copy selected session Q&As as Markdown")
        self.btn_copy.clicked.connect(self._copy_markdown)

        self.btn_export_study = QPushButton("Export Study Sheet")
        self.btn_export_study.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_export_study.setToolTip("Export selected session as a Markdown post-interview study sheet")
        self.btn_export_study.clicked.connect(lambda: self.export_study_sheet())

        self.btn_delete = QPushButton("Delete Session")
        self.btn_delete.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_delete.setToolTip("Permanently delete the selected session")
        self.btn_delete.clicked.connect(self._delete_selected)

        self.lbl_hist_status = QLabel("")
        self.lbl_hist_status.setStyleSheet("color: #10B981; font-size: 11px; font-weight: 500;")

        self.btn_close = QPushButton("Close")
        self.btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_close.clicked.connect(self.close)

        btn_row.addWidget(self.btn_load_overlay)
        btn_row.addWidget(self.btn_copy)
        btn_row.addWidget(self.btn_export_study)
        btn_row.addWidget(self.btn_delete)
        btn_row.addWidget(self.lbl_hist_status)
        btn_row.addStretch()
        btn_row.addWidget(self.btn_close)
        layout.addLayout(btn_row)

    def _refresh_sessions(self) -> None:
        self.session_list.clear()
        if self.store is None:
            return
        t = self._theme_tokens()
        sessions = self.store.list_sessions(limit=50)
        if getattr(self, "lbl_session_count", None) is not None:
            self.lbl_session_count.setText(f"{len(sessions)} Session" + ("" if len(sessions) == 1 else "s"))
        for sess in sessions:
            label = f"{sess['title'][:45]}\n{sess['turn_count']} Q&A · {sess['updated_at']}"
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, sess["id"])
            self.session_list.addItem(item)
        if self.session_list.count() > 0:
            self.session_list.setCurrentRow(0)
        else:
            self._current_turns = []
            self._last_heading = ""
            self.detail_view.setHtml(
                f"<div style='color:{t['on_surface_variant']};padding:24px 16px;text-align:center;"
                "font-size:13px;'>No saved sessions yet. Turn on Call or ask a question in Budie to build your history.</div>"
            )

    def _on_search_changed(self, text: str) -> None:
        if self.store is None:
            return
        q = text.strip()
        if not q:
            self._on_session_selected(self.session_list.currentRow())
            return
        turns = self.store.search_turns(q, limit=50)
        self._current_turns = turns
        self._render_turns(turns, heading=f"Search matches for '{q}' ({len(turns)})")

    def _on_session_selected(self, row: int) -> None:
        if self.store is None or row < 0:
            return
        if self.txt_search.text().strip():
            return
        item = self.session_list.item(row)
        if item is None:
            return
        sid = item.data(Qt.ItemDataRole.UserRole)
        turns = self.store.get_session_turns(session_id=sid, limit=250)
        self._current_turns = turns
        self._render_turns(turns)

    def _render_turns(self, turns: list, heading: str = "") -> None:
        self._last_heading = heading
        t = self._theme_tokens()
        is_dark = self._theme == "dark"
        parts = []
        if heading:
            parts.append(
                f"<div style='color:{t['primary'] if not is_dark else t['on_primary_container']};"
                f"background:{t['primary_container']};border:1px solid {t['outline_variant']};"
                f"border-radius:7px;padding:6px 10px;font-weight:600;font-size:12px;margin-bottom:10px;'>"
                f"{html.escape(heading)}</div>"
            )
        for idx, turn in enumerate(turns, start=1):
            src = getattr(turn, "source_type", "call")
            if src == "manual":
                badge, b_bg, b_fg = "Manual", t["surface_low"], t["on_surface_variant"]
            elif src == "call":
                badge, b_bg, b_fg = "Call", t["live_container"], t["on_live_container"]
            elif src == "mock":
                badge, b_bg, b_fg = "Mock", t["warn_container"], t["on_warn_container"]
            else:
                badge, b_bg, b_fg = "Screen", t["primary_container"], t["on_primary_container"]
            ts = html.escape(getattr(turn, "created_at", ""))
            body_html = markdown_to_html(turn.answer, dark=is_dark)
            parts.append(
                f"<table width='100%' cellspacing='0' cellpadding='0' "
                f"style='background:{t['surface_card']};border:1px solid {t['outline_variant']};"
                f"border-left:3px solid {t['accent']};border-radius:10px;margin-bottom:10px;'>"
                f"<tr><td style='padding:10px 12px;'>"
                f"<div style='margin-bottom:5px;font-size:10px;'>"
                f"<span style='background:{t['primary_container']};color:{t['primary'] if not is_dark else t['on_primary_container']};"
                "font-family:\"JetBrains Mono\",Consolas,monospace;font-weight:600;padding:1px 6px;border-radius:4px;'>"
                f"#{idx}</span>&nbsp;"
                f"<span style='background:{b_bg};color:{b_fg};font-weight:600;padding:1px 6px;border-radius:4px;'>"
                f"{badge}</span>&nbsp;"
                f"<span style='color:{t['on_surface_variant']};font-family:\"JetBrains Mono\",Consolas,monospace;'>{ts}</span>"
                f"</div>"
                f"<div style='color:{t['on_surface']};font-weight:600;font-size:13px;line-height:1.45;margin-bottom:6px;'>"
                f"Q: {html.escape(turn.question)}</div>"
                f"<div style='border-top:1px solid {t['outline_variant']};padding-top:6px;'>"
                f"{body_html}</div>"
                f"</td></tr></table>"
            )
        if not parts:
            parts.append(
                f"<div style='color:{t['on_surface_variant']};padding:20px;text-align:center;font-size:13px;'>"
                "No matching turns found.</div>"
            )
        self.detail_view.setHtml("".join(parts))

    def _load_selected_into_overlay(self) -> None:
        if self._current_turns:
            self.load_session_requested.emit(list(self._current_turns))
            self.close()

    def _copy_markdown(self) -> None:
        if not self._current_turns:
            return
        md_lines = []
        for idx, t in enumerate(self._current_turns, start=1):
            md_lines.append(f"### #{idx} [{getattr(t, 'created_at', '')}] {t.question}")
            md_lines.append(t.answer)
            md_lines.append("")
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText("\n".join(md_lines))
        if getattr(self, "lbl_hist_status", None) is not None:
            self.lbl_hist_status.setText("Copied Markdown")

    def export_study_sheet(self, out_path: Optional[str] = None) -> str:
        """Export selected session as a Markdown study sheet and copy it to clipboard."""
        if self.store is None:
            return ""
        sid = None
        row = self.session_list.currentRow()
        if row >= 0 and self.session_list.item(row) is not None:
            sid = self.session_list.item(row).data(Qt.ItemDataRole.UserRole)
        md = self.store.export_session_markdown(sid)
        if not md:
            return ""
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(md)
        target = out_path
        if target is None:
            target, _ = QFileDialog.getSaveFileName(
                self,
                "Save Post-Interview Study Sheet",
                "study_sheet.md",
                "Markdown Files (*.md);;All Files (*)",
            )
        if target:
            try:
                Path(target).write_text(md, encoding="utf-8")
                if getattr(self, "lbl_hist_status", None) is not None:
                    self.lbl_hist_status.setText("Exported study sheet")
            except Exception as exc:
                logger.warning("Failed to write study sheet to %s: %s", target, exc)
        return md

    def _delete_selected(self) -> None:
        if self.store is None:
            return
        row = self.session_list.currentRow()
        if row < 0:
            return
        item = self.session_list.item(row)
        if item is None:
            return
        sid = item.data(Qt.ItemDataRole.UserRole)
        self.store.delete_session(sid)
        if getattr(self, "lbl_hist_status", None) is not None:
            self.lbl_hist_status.setText("Session deleted")
        self._refresh_sessions()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_responsive_layout(event.size().width())

    def _update_responsive_layout(self, width: Optional[int] = None) -> None:
        """Stack panes vertically on narrow widths and switch action buttons between icon+text and icon-only."""
        w = int(width if width is not None else self.width())
        if getattr(self, "splitter", None) is not None:
            want_vert = w < 600
            cur_ori = self.splitter.orientation()
            if want_vert and cur_ori != Qt.Orientation.Vertical:
                self.splitter.setOrientation(Qt.Orientation.Vertical)
                if getattr(self, "_left_pane", None) is not None:
                    self._left_pane.setMaximumHeight(175)
                self.splitter.setSizes([150, max(200, self.height() - 250)])
            elif not want_vert and cur_ori != Qt.Orientation.Horizontal:
                self.splitter.setOrientation(Qt.Orientation.Horizontal)
                if getattr(self, "_left_pane", None) is not None:
                    self._left_pane.setMaximumHeight(16777215)
                self.splitter.setSizes([min(270, int(w * 0.34)), max(300, int(w * 0.62))])

        if w >= 760:
            labels = {
                "btn_load_overlay": "Load into Overlay",
                "btn_copy": "Copy Markdown",
                "btn_export_study": "Export Study Sheet",
                "btn_delete": "Delete Session",
                "btn_refresh": "Refresh",
            }
        elif w >= 560:
            labels = {
                "btn_load_overlay": "Load",
                "btn_copy": "Copy MD",
                "btn_export_study": "Study Sheet",
                "btn_delete": "Delete",
                "btn_refresh": "Refresh",
            }
        else:
            labels = {
                "btn_load_overlay": "",
                "btn_copy": "",
                "btn_export_study": "",
                "btn_delete": "",
                "btn_refresh": "",
            }
        for attr, txt in labels.items():
            btn = getattr(self, attr, None)
            if btn is not None:
                btn.setText(txt)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._refresh_sessions()
        try:
            hwnd = int(self.winId())
            if hwnd:
                set_window_display_affinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
                add_extended_styles(hwnd, WS_EX_TOOLWINDOW)
        except Exception:
            pass


class TurnCardWidget(QFrame):
    """Individual Tactical Glass Q&A card with per-card Follow-up, Copy, and Copy-Code actions."""

    copy_requested = pyqtSignal(str)
    followup_requested = pyqtSignal(str)
    code_copy_requested = pyqtSignal(str)

    def __init__(
        self,
        index: int,
        question: str,
        answer: str,
        source_type: str = "call",
        timestamp: str = "",
        is_active: bool = False,
        placeholder: str = "",
        error_banner: str = "",
        theme_tokens: Optional[dict[str, str]] = None,
        dark: bool = False,
        font_size: int = 14,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.index = index
        self.question_text = question or ""
        self.answer_text = answer or ""
        self.source_type = source_type or "call"
        self.timestamp = timestamp or ""
        self.is_active = is_active
        self.placeholder = placeholder
        self.error_banner = error_banner
        self._dark = dark
        self._font_size = font_size
        self._code_blocks: list[str] = []

        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)

        # Card Header Row: #04 | Source Badge | Timestamp | Follow-up | Copy
        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        hdr.setSpacing(6)

        self.lbl_index = QLabel(f"#{index}")
        badge_map = {"manual": "Manual", "call": "Call", "screen": "Screen", "test": "Screen"}
        self.lbl_badge = QLabel(badge_map.get(self.source_type, "Call"))
        self.lbl_time = QLabel(self.timestamp)

        self.btn_card_followup = QPushButton("Follow-up")
        self.btn_card_followup.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_card_followup.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_card_followup.setToolTip("Use this turn as follow-up context")
        self.btn_card_followup.clicked.connect(lambda: self.followup_requested.emit(self.question_text))

        self.btn_card_copy = QPushButton("")
        self.btn_card_copy.setFixedSize(22, 22)
        self.btn_card_copy.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_card_copy.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_card_copy.setToolTip("Copy this answer")
        self.btn_card_copy.clicked.connect(lambda: self.copy_requested.emit(self.answer_text))

        hdr.addWidget(self.lbl_index)
        hdr.addWidget(self.lbl_badge)
        if self.timestamp:
            hdr.addWidget(self.lbl_time)
        hdr.addStretch()
        hdr.addWidget(self.btn_card_followup)
        hdr.addWidget(self.btn_card_copy)
        layout.addLayout(hdr)

        # Question Stem
        clean_q = OverlayWindow._clean_q_display(self.question_text)
        self.lbl_question = QLabel(clean_q)
        self.lbl_question.setWordWrap(True)
        self.lbl_question.setMinimumWidth(0)
        self.lbl_question.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.lbl_question.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.lbl_question.setVisible(bool(clean_q))
        layout.addWidget(self.lbl_question)

        # Answer Document (height-synced, zero inner scrollbar)
        self.txt_answer = QTextBrowser()
        self.txt_answer.setMinimumWidth(0)
        self.txt_answer.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.txt_answer.setOpenExternalLinks(False)
        self.txt_answer.setOpenLinks(False)
        self.txt_answer.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.txt_answer.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.txt_answer.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        self.txt_answer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.txt_answer.document().setDocumentMargin(0)
        self.txt_answer.document().documentLayout().documentSizeChanged.connect(lambda _sz: self._sync_height())
        self.txt_answer.anchorClicked.connect(self._on_anchor_clicked)
        layout.addWidget(self.txt_answer)

        self.apply_theme_tokens(theme_tokens or TACTICAL_THEMES["light"], dark=dark, is_active=is_active, font_size=font_size)
        self.set_answer_content(self.answer_text, placeholder=self.placeholder, error_banner=self.error_banner)

    def _on_anchor_clicked(self, url: QUrl) -> None:
        raw = url.toString()
        if raw.startswith("copycode:"):
            try:
                idx = int(raw.split(":", 1)[1])
                if 0 <= idx < len(self._code_blocks):
                    self.code_copy_requested.emit(self._code_blocks[idx])
            except Exception:
                pass

    def _sync_height(self, wrap_width: Optional[int] = None) -> None:
        has_body = bool(self.answer_text or self.placeholder or self.error_banner)
        self.txt_answer.setVisible(has_body)
        if not has_body:
            if self.txt_answer.maximumHeight() != 0:
                self.txt_answer.setFixedHeight(0)
            return
        if wrap_width is None:
            vp_w = self.txt_answer.viewport().width()
            card_w = (self.width() - 26) if self.width() > 100 else 0
            parent_w = (
                (self.parentWidget().width() - 34)
                if self.parentWidget() is not None and self.parentWidget().width() > 100
                else 0
            )
            if vp_w >= 140 and (card_w <= 0 or abs(vp_w - card_w) <= 12):
                wrap_width = vp_w
            elif card_w >= 140:
                wrap_width = card_w
            elif parent_w >= 140:
                wrap_width = parent_w
            else:
                wrap_width = max(vp_w, 320)
        w = max(140, int(wrap_width))
        if abs(self.txt_answer.document().textWidth() - w) >= 1.0:
            self.txt_answer.document().setTextWidth(w)
        doc_h = int(self.txt_answer.document().size().height() + 0.999)
        target_h = max(20, doc_h + 12)
        if self.txt_answer.minimumHeight() != target_h or self.txt_answer.maximumHeight() != target_h:
            self.txt_answer.setFixedHeight(target_h)
            self.updateGeometry()

    def _sync_card_header(self, card_w: Optional[int] = None) -> None:
        """Adapt card header actions cleanly between icon-only (narrow) and icon+text (wide)."""
        w = int(card_w if card_w is not None else self.width())
        if w <= 0:
            return
        if getattr(self, "lbl_time", None) is not None:
            self.lbl_time.setVisible(bool(self.timestamp) and w >= 310)
        if getattr(self, "btn_card_followup", None) is not None:
            self.btn_card_followup.setText("" if w < 360 else "Follow-up")
        if getattr(self, "btn_card_copy", None) is not None:
            if w >= 560:
                self.btn_card_copy.setMinimumSize(22, 22)
                self.btn_card_copy.setMaximumSize(16777215, 22)
                self.btn_card_copy.setText("Copy")
            else:
                self.btn_card_copy.setText("")
                self.btn_card_copy.setFixedSize(22, 22)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        w = event.size().width()
        self._sync_card_header(w)
        inner_w = max(140, w - 28)
        self._sync_height(wrap_width=inner_w)

    def set_answer_content(
        self,
        answer: str,
        placeholder: str = "",
        error_banner: str = "",
        theme_tokens: Optional[dict[str, str]] = None,
        dark: Optional[bool] = None,
    ) -> None:
        self.answer_text = answer or ""
        self.placeholder = placeholder or ""
        self.error_banner = error_banner or ""
        if dark is not None:
            self._dark = dark
        t = theme_tokens or TACTICAL_THEMES["dark" if self._dark else "light"]
        parts: list[str] = []
        if self.error_banner:
            parts.append(self.error_banner)
        if self.answer_text:
            body_html, blocks = render_markdown_with_code_blocks(self.answer_text, dark=self._dark)
            self._code_blocks = blocks
            parts.append(body_html)
        elif self.placeholder:
            self._code_blocks = []
            parts.append(
                f"<div style='color:{t['on_surface_variant']};font-size:12px;font-style:italic;padding:2px 0;'>"
                f"{html.escape(self.placeholder)}</div>"
            )
        else:
            self._code_blocks = []

        self.txt_answer.setUpdatesEnabled(False)
        try:
            self.txt_answer.setHtml("".join(parts))
            self._sync_height()
        finally:
            self.txt_answer.setUpdatesEnabled(True)

    def apply_theme_tokens(
        self,
        t: dict[str, str],
        dark: bool = False,
        is_active: Optional[bool] = None,
        font_size: Optional[int] = None,
    ) -> None:
        self._dark = dark
        if is_active is not None:
            self.is_active = is_active
        if font_size is not None:
            self._font_size = font_size

        border_col = t["accent"] if self.is_active else t["outline_variant"]
        border_w = "1.5px" if self.is_active else "1px"
        self.setStyleSheet(
            f"TurnCardWidget {{ background-color: {t['surface_card']}; "
            f"border: {border_w} solid {border_col}; border-radius: 10px; }}"
        )
        self.lbl_index.setStyleSheet(
            f"background: {t['primary_container']}; color: {t['primary'] if not dark else t['on_primary_container']}; "
            "font-family: 'JetBrains Mono', Consolas, monospace; font-size: 10px; font-weight: 600; "
            "padding: 2px 6px; border-radius: 5px; border: none;"
        )
        if self.source_type == "call":
            b_bg, b_fg = t["live_container"], t["on_live_container"]
        elif self.source_type == "manual":
            b_bg, b_fg = t["surface_low"], t["on_surface_variant"]
        else:
            b_bg, b_fg = t["primary_container"], t["on_primary_container"]
        self.lbl_badge.setStyleSheet(
            f"background: {b_bg}; color: {b_fg}; font-size: 10px; font-weight: 600; "
            "padding: 2px 7px; border-radius: 5px; border: none;"
        )
        self.lbl_time.setStyleSheet(
            f"color: {t['on_surface_variant']}; font-family: 'JetBrains Mono', Consolas, monospace; "
            "font-size: 10px; border: none; background: transparent;"
        )
        self.btn_card_followup.setIcon(_make_svg_icon("link", t["on_surface_variant"], 12))
        self.btn_card_followup.setIconSize(QSize(12, 12))
        self.btn_card_followup.setStyleSheet(
            f"QPushButton {{ background: transparent; color: {t['on_surface_variant']}; border: none; "
            "border-radius: 5px; padding: 2px 6px; font-size: 11px; font-weight: 500; } "
            f"QPushButton:hover {{ background: {t['surface_low']}; color: {t['primary']}; }}"
        )
        self.btn_card_copy.setIcon(_make_svg_icon("copy", t["on_surface_variant"], 13))
        self.btn_card_copy.setIconSize(QSize(13, 13))
        self.btn_card_copy.setStyleSheet(
            f"QPushButton {{ background: transparent; color: {t['on_surface_variant']}; border: none; "
            "border-radius: 5px; padding: 2px 6px; font-size: 11px; font-weight: 500; } "
            f"QPushButton:hover {{ background: {t['surface_low']}; color: {t['on_surface']}; }}"
        )
        self._sync_card_header()
        self.lbl_question.setStyleSheet(
            f"color: {t['on_surface_variant'] if not dark else t['on_surface']}; "
            f"font-size: {max(12, self._font_size - 1)}px; font-weight: 500; "
            "line-height: 1.4; border: none; background: transparent;"
        )
        self.txt_answer.setStyleSheet(
            f"background: transparent; color: {t['on_surface']}; font-size: {self._font_size}px; border: none;"
        )
        if self.answer_text or self.placeholder or self.error_banner:
            self.set_answer_content(self.answer_text, self.placeholder, self.error_banner, theme_tokens=t, dark=dark)

    def to_plain_text(self) -> str:
        badge_map = {"manual": "Manual", "call": "Call", "screen": "Screen", "test": "Screen"}
        b = badge_map.get(self.source_type, "Call")
        hdr = f"#{self.index} · {b}" + (f" · {self.timestamp}" if self.timestamp else "")
        body = self.txt_answer.toPlainText().strip()
        q = self.lbl_question.text().strip()
        parts = [hdr]
        if q:
            parts.append(f"Q: {q}")
        if body:
            parts.append(body)
        return "\n".join(parts)

    def to_html(self) -> str:
        badge_map = {"manual": "Manual", "call": "Call", "screen": "Screen", "test": "Screen"}
        b = badge_map.get(self.source_type, "Call")
        ts = f" · {html.escape(self.timestamp)}" if self.timestamp else ""
        q = self.lbl_question.text().strip()
        q_div = f"<div><b>Q:</b> {html.escape(q)}</div>" if q else ""
        return f"<div class='turn-card'><div>#{self.index} · {html.escape(b)}{ts}</div>{q_div}{self.txt_answer.toHtml()}</div>"


class CardFeedAdapter:
    """Compatibility proxy preserving QTextBrowser-like APIs (verticalScrollBar, toPlainText, clear) for OverlayWindow."""

    def __init__(self, overlay: "OverlayWindow", scroll_area: QScrollArea) -> None:
        self._overlay = overlay
        self._scroll = scroll_area

    def verticalScrollBar(self):
        return self._scroll.verticalScrollBar()

    def toPlainText(self) -> str:
        cards = getattr(self._overlay, "_turn_cards", [])
        if not cards:
            return ""
        return "\n\n".join(c.to_plain_text() for c in cards).strip()

    def toHtml(self) -> str:
        cards = getattr(self._overlay, "_turn_cards", [])
        return "\n".join(c.to_html() for c in cards)

    def clear(self) -> None:
        self._overlay._clear_feed_cards()

    def setStyleSheet(self, _css: str) -> None:
        pass

    def setUpdatesEnabled(self, enabled: bool) -> None:
        self._scroll.setUpdatesEnabled(enabled)

    def scrollToAnchor(self, _anchor: str) -> None:
        if getattr(self._overlay, "_active_card", None) is not None:
            self._scroll.ensureWidgetVisible(self._overlay._active_card, 0, 12)


class OverlayWindow(QMainWindow):
    """The main frameless, stealth overlay window."""

    # ---- Responsive breakpoints (logical px) -----------------------------
    # The top command bar packs the brand wordmark, status pill, a segmented
    # Call/Screen capsule and a nine-button icon dock.  Every textual label is
    # revealed only once the window is genuinely wide enough to render it, so
    # the HUD transitions cleanly between "icon only" and "icon + label" while
    # resizing instead of squeezing or clipping (cropping) neighbouring
    # controls.  Thresholds are derived from the bar's real size-hint metrics.
    _BP_MIN_W = 360       # enforced minimum: the icon-only command bar always fits
    _BP_ULTRA = 440       # ultra-narrow: 24px dock icons, tighter margins
    _BP_TITLE = 480       # brand wordmark "Budie"
    _BP_CAPSULE = 580     # "Call" / "Screen" text inside the centre capsule
    _BP_STATUS = 720      # status pill ("Listening" / "Paused")
    _BP_DOCK_LABELS = 1060 # "Clear" / "History" / "Mock" / "Settings" dock labels
    _BP_UTIL = 500        # "Follow-up" / "Copy Last" utility-strip labels
    _BP_CLICKTHRU = 1100  # "Click-Thru" dock label
    _BP_RESUME = 1300     # active-resume chip
    _BP_MODE = 1480       # provider / model chip

    request_context_dialog = pyqtSignal()
    request_history_dialog = pyqtSignal()
    request_mock_interview = pyqtSignal()
    request_analyze_media = pyqtSignal()
    request_screen_solve = pyqtSignal()
    request_manual_question = pyqtSignal(str)
    request_force_answer = pyqtSignal()
    request_toggle_concise = pyqtSignal(bool)
    theme_changed = pyqtSignal(str)
    history_cleared = pyqtSignal()

    def __init__(self, ui_config: UIConfig, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.ui_config = ui_config
        cfg_theme = str(getattr(ui_config, "theme", "light") or "light").lower().strip()
        self._theme: str = cfg_theme if cfg_theme in TACTICAL_THEMES else "light"
        self._click_through = ui_config.click_through
        self._click_through_suspended = False
        self._global_mouse_listener = None
        self._native_hotkeys_registered: list[int] = []
        self._drag_pos = QPoint()
        self._stealth_applied = False
        self._stealth_active: bool = bool(getattr(ui_config, "stealth", True))
        self._stealth_timer: Optional[QTimer] = None
        self._click_through_hover_timer: Optional[QTimer] = None
        # Fast hover monitor to allow interacting with the header bar even when click-through is ON
        self._click_through_hover_timer = QTimer(self)
        self._click_through_hover_timer.setInterval(40)
        self._click_through_hover_timer.timeout.connect(self._check_click_through_hover)

        # Window resizing & state management attributes
        self._resize_margin = 8
        self._resize_edge: Optional[str] = None
        self._resize_start_pos = QPoint()
        self._resize_start_geo = QRect()
        self._is_moving = False
        self._is_maximized_custom = False
        self._normal_geometry: Optional[QRect] = None
        self.setMinimumSize(self._BP_MIN_W, 220)

        # Toggle states for periodic features
        self._analyze_call_active = False
        self._analyze_test_active = False
        self._compact_mode = False
        self._last_resume_text = ""
        self._raw_caption_text = "Audio listening paused · Enable Call or ask below"
        self._conversation_turns: list[dict] = []
        self._turn_cards: list[TurnCardWidget] = []
        self._active_card: Optional[TurnCardWidget] = None
        self._current_question: str = ""
        self._current_doc_context: str = ""
        self._current_answer: str = ""
        self._current_source_type: str = "call"
        self._current_timestamp: str = ""
        self._active_turn_committed: bool = False
        self._hints_expanded: bool = False
        self._build_ui()
        self._apply_window_flags()
        self._apply_style()

    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("hudCentral")
        self.setCentralWidget(central)
        self.setMouseTracking(True)
        central.setMouseTracking(True)
        central.installEventFilter(self)

        root = QVBoxLayout(central)
        self._root_layout = root
        root.setContentsMargins(14, 10, 14, 10)
        root.setSpacing(8)

        # --- Top Command Bar (Left: Identity + Status | Center: Segmented Capsule | Right: Lucide Icon Dock) ---
        self.title_bar_widget = QWidget()
        self.title_bar_widget.setObjectName("titleBarWidget")
        title_bar = QHBoxLayout(self.title_bar_widget)
        self._title_bar_layout = title_bar
        title_bar.setContentsMargins(0, 0, 0, 0)
        title_bar.setSpacing(6)

        self.brand_dot = QLabel("●")
        self.title_label = QLabel("Budie")

        self.status_pill = QFrame()
        status_pill_l = QHBoxLayout(self.status_pill)
        status_pill_l.setContentsMargins(7, 2, 8, 2)
        status_pill_l.setSpacing(5)
        self.status_dot = QLabel("●")
        self.status_label = QLabel("Paused")
        status_pill_l.addWidget(self.status_dot)
        status_pill_l.addWidget(self.status_label)

        self.resume_label = QLabel("No resume")
        self.resume_label.setToolTip("Active candidate resume grounding context")
        self.mode_label = QLabel("MOCK")

        # Center Segmented Capsule: [ Call | Screen ]
        self.mode_capsule = QFrame()
        capsule_l = QHBoxLayout(self.mode_capsule)
        capsule_l.setContentsMargins(2, 2, 2, 2)
        capsule_l.setSpacing(2)

        self.btn_analyze = QPushButton("Call")
        self.btn_analyze.setCheckable(True)
        self.btn_analyze.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_analyze.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_analyze.clicked.connect(self.request_analyze_media.emit)
        self.btn_analyze.setToolTip("Toggle: Analyze Call / live speaker audio (Ctrl+Shift+M)")

        self.btn_solve = QPushButton("Screen")
        self.btn_solve.setCheckable(True)
        self.btn_solve.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_solve.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_solve.clicked.connect(self.request_screen_solve.emit)
        self.btn_solve.setToolTip("Toggle: Analyze Screen / test questionnaire every 4s (Ctrl+Shift+S)")

        capsule_l.addWidget(self.btn_analyze)
        capsule_l.addWidget(self.btn_solve)

        # Right Compact Lucide SVG Icon Dock
        self.btn_theme = QPushButton("")
        self.btn_theme.setObjectName("btnThemeToggle")
        self.btn_theme.setFixedSize(26, 24)
        self.btn_theme.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_theme.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_theme.setToolTip("Switch Light / Dark Tactical Glass HUD theme")
        self.btn_theme.clicked.connect(self.toggle_theme)

        self.btn_click_through = QPushButton("")
        self.btn_click_through.setCheckable(True)
        self.btn_click_through.setMinimumSize(26, 24)
        self.btn_click_through.setMaximumHeight(24)
        self.btn_click_through.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_click_through.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_click_through.clicked.connect(self.toggle_click_through)
        self.btn_click_through.setToolTip("Toggle Click-Thru pass-through (Ctrl+Shift+X)")

        self.stealth_badge = QLabel("")
        self.stealth_badge.setFixedSize(26, 24)
        self.stealth_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.stealth_badge.setCursor(Qt.CursorShape.PointingHandCursor)
        self.stealth_badge.setToolTip("Stealth ON — Invisible on screen share & focus-isolated. Click to toggle.")
        self.stealth_badge.mousePressEvent = self._on_stealth_badge_clicked

        self.btn_clear = QPushButton("")
        self.btn_clear.setObjectName("btnClear")
        self.btn_clear.setMinimumSize(26, 24)
        self.btn_clear.setMaximumHeight(24)
        self.btn_clear.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_clear.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_clear.setToolTip("Clear current conversation list (keeps DB archive) (Ctrl+Shift+C)")
        self.btn_clear.clicked.connect(self.clear)

        self.btn_history = QPushButton("")
        self.btn_history.setMinimumSize(26, 24)
        self.btn_history.setMaximumHeight(24)
        self.btn_history.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_history.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_history.setToolTip("Open saved conversation history & study sheet export")
        self.btn_history.clicked.connect(self.request_history_dialog.emit)

        self.btn_mock = QPushButton("")
        self.btn_mock.setMinimumSize(26, 24)
        self.btn_mock.setMaximumHeight(24)
        self.btn_mock.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_mock.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_mock.setToolTip("Practice an AI-powered mock interview for any role, area, or job description")
        self.btn_mock.clicked.connect(self.request_mock_interview.emit)

        self.btn_settings = QPushButton("")
        self.btn_settings.setMinimumSize(26, 24)
        self.btn_settings.setMaximumHeight(24)
        self.btn_settings.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_settings.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_settings.setToolTip("Resume & AI Settings, Career Profiles & Knowledge Base (Ctrl+Shift+P)")
        self.btn_settings.clicked.connect(self.request_context_dialog.emit)

        self.btn_minimize = QPushButton("—")
        self.btn_minimize.setObjectName("btnMinimize")
        self.btn_minimize.setFixedSize(22, 22)
        self.btn_minimize.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_minimize.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_minimize.setToolTip("Minimize application (Ctrl+Shift+H)")
        self.btn_minimize.clicked.connect(self.minimize_window)

        self.btn_maximize = QPushButton("□")
        self.btn_maximize.setObjectName("btnMaximize")
        self.btn_maximize.setFixedSize(22, 22)
        self.btn_maximize.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_maximize.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_maximize.setToolTip("Maximize / Restore application window")
        self.btn_maximize.clicked.connect(self.toggle_maximize_window)

        self.btn_close = QPushButton("✕")
        self.btn_close.setObjectName("btnClose")
        self.btn_close.setFixedSize(22, 22)
        self.btn_close.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_close.setToolTip("Close application")
        self.btn_close.clicked.connect(self.close)

        title_bar.addWidget(self.brand_dot)
        title_bar.addWidget(self.title_label)
        title_bar.addWidget(self.status_pill)
        title_bar.addWidget(self.resume_label)
        title_bar.addWidget(self.mode_label)
        title_bar.addStretch()
        title_bar.addWidget(self.mode_capsule)
        title_bar.addStretch()
        title_bar.addWidget(self.btn_theme)
        title_bar.addWidget(self.btn_click_through)
        title_bar.addWidget(self.stealth_badge)
        title_bar.addWidget(self.btn_clear)
        title_bar.addWidget(self.btn_history)
        title_bar.addWidget(self.btn_mock)
        title_bar.addWidget(self.btn_settings)
        title_bar.addWidget(self.btn_minimize)
        title_bar.addWidget(self.btn_maximize)
        title_bar.addWidget(self.btn_close)
        root.addWidget(self.title_bar_widget)
        self.title_bar_widget.installEventFilter(self)

        # --- Slim Audio Telemetry Strip ---
        self.telemetry_bar = QFrame()
        tel_l = QHBoxLayout(self.telemetry_bar)
        self._tel_layout = tel_l
        tel_l.setContentsMargins(8, 4, 6, 4)
        tel_l.setSpacing(6)

        self.telemetry_wave = QLabel("")
        self.telemetry_wave.setFixedSize(16, 16)
        self.telemetry_pill = QLabel("Paused")
        self.caption_label = QLabel("Audio listening paused · Enable Call or ask below")
        self.caption_label.setWordWrap(False)
        self.caption_label.setMinimumWidth(0)
        self.caption_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

        self.btn_flush_audio = QPushButton("Flush")
        self.btn_flush_audio.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_flush_audio.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_flush_audio.setToolTip("Immediately flush buffered call audio & answer (Ctrl+Shift+Space)")
        self.btn_flush_audio.clicked.connect(self.request_force_answer.emit)

        tel_l.addWidget(self.telemetry_wave)
        tel_l.addWidget(self.telemetry_pill)
        tel_l.addWidget(self.caption_label, 1)
        tel_l.addWidget(self.btn_flush_audio)
        root.addWidget(self.telemetry_bar)

        # --- Scrollable Card-Based Conversation Feed ---
        self.feed_scroll = QScrollArea()
        self.feed_scroll.setWidgetResizable(True)
        self.feed_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.feed_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.feed_scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.feed_container = QWidget()
        self.feed_layout = QVBoxLayout(self.feed_container)
        self.feed_layout.setContentsMargins(2, 2, 4, 2)
        self.feed_layout.setSpacing(10)
        self.feed_layout.addStretch(1)
        self.feed_scroll.setWidget(self.feed_container)
        self.answer_view = CardFeedAdapter(self, self.feed_scroll)
        root.addWidget(self.feed_scroll, 1)

        # --- Quick Utility Strip ( [Short | Deep]  Follow-up   [A- | A+]  [Copy Last] ) ---
        util_bar = QHBoxLayout()
        self._util_bar = util_bar
        util_bar.setContentsMargins(0, 0, 0, 0)
        util_bar.setSpacing(6)

        self.mode_seg_box = QFrame()
        mode_seg_l = QHBoxLayout(self.mode_seg_box)
        mode_seg_l.setContentsMargins(2, 2, 2, 2)
        mode_seg_l.setSpacing(2)

        self.btn_concise_mode = QPushButton("Short")
        self.btn_concise_mode.setCheckable(True)
        self.btn_concise_mode.setChecked(True)
        self.btn_concise_mode.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_concise_mode.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_concise_mode.setToolTip("Concise quick-speak bullets")
        self.btn_concise_mode.clicked.connect(lambda: self._select_concise_pill(True))

        self.btn_deep_mode = QPushButton("Deep")
        self.btn_deep_mode.setCheckable(True)
        self.btn_deep_mode.setChecked(False)
        self.btn_deep_mode.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_deep_mode.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_deep_mode.setToolTip("Detailed explanatory answer")
        self.btn_deep_mode.clicked.connect(lambda: self._select_concise_pill(False))

        mode_seg_l.addWidget(self.btn_concise_mode)
        mode_seg_l.addWidget(self.btn_deep_mode)

        self.btn_followup = QPushButton("Follow-up")
        self.btn_followup.setCheckable(True)
        self.btn_followup.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_followup.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_followup.setToolTip("Anchor next question as a follow-up to the previous answer")

        self.zoom_seg_box = QFrame()
        zoom_l = QHBoxLayout(self.zoom_seg_box)
        zoom_l.setContentsMargins(2, 1, 2, 1)
        zoom_l.setSpacing(2)
        self.btn_font_down = QPushButton("A-")
        self.btn_font_down.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_font_down.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_font_down.setToolTip("Decrease font size")
        self.btn_font_down.clicked.connect(lambda: self.adjust_font_size(-1))
        self.btn_font_up = QPushButton("A+")
        self.btn_font_up.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_font_up.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_font_up.setToolTip("Increase font size")
        self.btn_font_up.clicked.connect(lambda: self.adjust_font_size(1))
        zoom_l.addWidget(self.btn_font_down)
        zoom_l.addWidget(self.btn_font_up)

        self.btn_copy_latest = QPushButton("Copy Last")
        self.btn_copy_latest.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_copy_latest.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_copy_latest.setToolTip("Copy latest answer to clipboard")
        self.btn_copy_latest.clicked.connect(self.copy_latest_answer)

        util_bar.addWidget(self.mode_seg_box)
        util_bar.addWidget(self.btn_followup)
        util_bar.addStretch()
        util_bar.addWidget(self.zoom_seg_box)
        util_bar.addWidget(self.btn_copy_latest)
        root.addLayout(util_bar)

        # --- Spotlight Manual Question Input Shell (Input + embedded Ask CTA) ---
        self.input_shell = QFrame()
        in_l = QHBoxLayout(self.input_shell)
        in_l.setContentsMargins(10, 4, 4, 4)
        in_l.setSpacing(6)
        self.txt_manual_question = QLineEdit()
        self.txt_manual_question.setMinimumWidth(0)
        self.txt_manual_question.setPlaceholderText("Ask anything or paste follow-up constraint... (Ctrl+Shift+K)")
        self.txt_manual_question.setClearButtonEnabled(True)
        self.txt_manual_question.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.txt_manual_question.returnPressed.connect(self.submit_manual_question)
        self.txt_manual_question.installEventFilter(self)

        self.btn_ask_manual = QPushButton("Ask")
        self.btn_ask_manual.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_ask_manual.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_ask_manual.setToolTip("Submit manual question")
        self.btn_ask_manual.clicked.connect(self.submit_manual_question)

        in_l.addWidget(self.txt_manual_question, 1)
        in_l.addWidget(self.btn_ask_manual)
        root.addWidget(self.input_shell)

        # --- Understated Hint Footer + ? toggle ---
        footer_row = QHBoxLayout()
        footer_row.setContentsMargins(0, 0, 0, 0)
        footer_row.setSpacing(6)
        self.hint_label = QLabel(
            "Ctrl+Shift+M Call  ·  Ctrl+Shift+S Screen  ·  Ctrl+Shift+X Click-Thru  ·  Ctrl+Shift+K Focus"
        )
        self.hint_label.setWordWrap(True)
        self.hint_label.setMinimumWidth(0)
        self.btn_help_hints = QPushButton("?")
        self.btn_help_hints.setFixedSize(18, 18)
        self.btn_help_hints.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_help_hints.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_help_hints.setToolTip("Toggle full shortcut reference")
        self.btn_help_hints.clicked.connect(self._toggle_hints_expanded)
        footer_row.addWidget(self.hint_label, 1)
        footer_row.addWidget(self.btn_help_hints)
        root.addLayout(footer_row)
        self._update_responsive_layout(self.width())

    def _apply_window_flags(self) -> None:
        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setWindowFlags(flags)
        # Show without stealing focus from the foreground application (prevents
        # "application switched" detection during interviews/tests).
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, False)
        self.setWindowOpacity(self.ui_config.opacity)
        self.resize(self.ui_config.width, self.ui_config.height)
        self._update_click_through()

    def _theme_tokens(self) -> dict[str, str]:
        return TACTICAL_THEMES.get(getattr(self, "_theme", "light"), TACTICAL_THEMES["light"])

    @property
    def current_theme(self) -> str:
        return getattr(self, "_theme", "light")

    def toggle_theme(self) -> str:
        """Toggle between Light Tactical Glass HUD (default) and Obsidian Dark theme."""
        next_theme = "dark" if getattr(self, "_theme", "light") == "light" else "light"
        return self.apply_theme(next_theme)

    def apply_theme(self, theme_name: str) -> str:
        """Apply Tactical Glass HUD theme tokens across shell, cards, icons, and controls."""
        self._theme = "dark" if str(theme_name).lower().strip() == "dark" else "light"
        self.ui_config.theme = self._theme
        t = self._theme_tokens()
        self.ui_config.background_color = t["surface"]
        self.ui_config.text_color = t["on_surface"]
        self.ui_config.accent_color = t["primary"]
        self._apply_style()
        self._update_responsive_layout()
        if self._current_question or self._current_answer or self._conversation_turns:
            self._render_answer_html()
        self.theme_changed.emit(self._theme)
        return self._theme

    def _apply_style(self) -> None:
        t = self._theme_tokens()
        is_dark = self._theme == "dark"
        font_sz = int(getattr(self.ui_config, "font_size", 14))

        self.setStyleSheet(
            f"QMainWindow {{ background-color: {t['surface']}; font-family: 'Inter', 'Segoe UI', sans-serif; }}"
            f"QWidget {{ background-color: transparent; color: {t['on_surface']}; font-family: 'Inter', 'Segoe UI', sans-serif; }}"
            f"QScrollBar:vertical {{ background: transparent; width: 6px; margin: 2px 0; }}"
            f"QScrollBar::handle:vertical {{ background: {t['surface_highest']}; border-radius: 3px; min-height: 24px; }}"
            f"QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; }}"
        )
        if self.centralWidget() is not None:
            self.centralWidget().setStyleSheet(
                f"QWidget#hudCentral {{ background-color: {t['surface']}; border: 1px solid {t['outline_variant']}; border-radius: 12px; }}"
            )

        if getattr(self, "brand_dot", None) is not None:
            self.brand_dot.setStyleSheet(f"color: {t['primary']}; font-size: 11px; border: none;")
        if getattr(self, "title_label", None) is not None:
            self.title_label.setStyleSheet(f"color: {t['on_surface']}; font-weight: 700; font-size: 14px; border: none;")
        if getattr(self, "status_pill", None) is not None:
            live_active = bool(getattr(self, "_analyze_call_active", False))
            sp_bg = t["live_container"] if live_active else t["surface_low"]
            sp_fg = t["on_live_container"] if live_active else t["on_surface_variant"]
            self.status_pill.setStyleSheet(
                f"QFrame {{ background: {sp_bg}; border: 1px solid {t['outline_variant']}; border-radius: 11px; }}"
            )
            self.status_label.setStyleSheet(f"color: {sp_fg}; font-size: 11px; font-weight: 600; border: none;")

        if getattr(self, "mode_capsule", None) is not None:
            self.mode_capsule.setStyleSheet(
                f"QFrame {{ background: {t['surface_low']}; border: 1px solid {t['outline_variant']}; border-radius: 13px; }}"
            )

        if getattr(self, "telemetry_bar", None) is not None:
            self.telemetry_bar.setStyleSheet(
                f"QFrame {{ background: {t['surface_low']}; border: 1px solid {t['outline_variant']}; border-radius: 8px; }}"
            )
            live_call = bool(getattr(self, "_analyze_call_active", False))
            wave_col = t["accent_live"] if live_call else t["outline"]
            self.telemetry_wave.setPixmap(_make_svg_pixmap("waveform", wave_col, 14))
            self.telemetry_pill.setText("Listening" if live_call else "Paused")
            tp_bg = t["live_container"] if live_call else t["surface_high"]
            tp_fg = t["on_live_container"] if live_call else t["on_surface_variant"]
            self.telemetry_pill.setStyleSheet(
                f"background: {tp_bg}; color: {tp_fg}; border-radius: 5px; padding: 1px 6px; "
                "font-size: 10px; font-weight: 600; border: none;"
            )
            self.caption_label.setStyleSheet(
                f"color: {t['on_surface_variant']}; font-size: 12px; border: none; background: transparent;"
            )

        if getattr(self, "btn_flush_audio", None) is not None:
            self.btn_flush_audio.setIcon(_make_svg_icon("zap", t["primary"] if not is_dark else t["on_primary_container"], 12))
            self.btn_flush_audio.setIconSize(QSize(12, 12))
            self.btn_flush_audio.setStyleSheet(
                f"QPushButton {{ background: {t['primary_container']}; color: {t['on_primary_container']}; "
                f"border: 1px solid {t['outline_variant']}; border-radius: 6px; padding: 2px 8px; font-size: 11px; font-weight: 600; }} "
                f"QPushButton:hover {{ background: {t['primary']}; color: {t['on_primary']}; }}"
            )

        # Utility strip segmented pills
        if getattr(self, "mode_seg_box", None) is not None:
            self.mode_seg_box.setStyleSheet(
                f"QFrame {{ background: {t['surface_low']}; border: 1px solid {t['outline_variant']}; border-radius: 8px; }}"
            )
        concise_on = bool(getattr(self, "btn_concise_mode", None) and self.btn_concise_mode.isChecked())
        active_seg_css = (
            f"QPushButton {{ background: {t['primary']}; color: {t['on_primary']}; border: none; "
            "border-radius: 6px; padding: 3px 10px; font-size: 11px; font-weight: 600; }"
        )
        idle_seg_css = (
            f"QPushButton {{ background: transparent; color: {t['on_surface_variant']}; border: none; "
            "border-radius: 6px; padding: 3px 10px; font-size: 11px; font-weight: 500; } "
            f"QPushButton:hover {{ color: {t['on_surface']}; }}"
        )
        if getattr(self, "btn_concise_mode", None) is not None:
            self.btn_concise_mode.setStyleSheet(active_seg_css if concise_on else idle_seg_css)
        if getattr(self, "btn_deep_mode", None) is not None:
            self.btn_deep_mode.setStyleSheet(idle_seg_css if concise_on else active_seg_css)

        pill_css = (
            f"QPushButton {{ background: {t['surface_card']}; color: {t['on_surface_variant']}; "
            f"border: 1px solid {t['outline_variant']}; border-radius: 8px; padding: 3px 10px; font-size: 11px; font-weight: 500; }} "
            f"QPushButton:hover {{ background: {t['surface_low']}; color: {t['on_surface']}; }} "
            f"QPushButton:checked {{ background: {t['primary_container']}; color: {t['on_primary_container']}; border-color: {t['accent']}; font-weight: 600; }}"
        )
        if getattr(self, "btn_followup", None) is not None:
            self.btn_followup.setIcon(_make_svg_icon("link", t["on_primary_container"] if self.btn_followup.isChecked() else t["on_surface_variant"], 12))
            self.btn_followup.setIconSize(QSize(12, 12))
            self.btn_followup.setStyleSheet(pill_css)
        if getattr(self, "btn_copy_latest", None) is not None:
            self.btn_copy_latest.setIcon(_make_svg_icon("copy", t["on_surface_variant"], 12))
            self.btn_copy_latest.setIconSize(QSize(12, 12))
            self.btn_copy_latest.setStyleSheet(pill_css)

        if getattr(self, "zoom_seg_box", None) is not None:
            self.zoom_seg_box.setStyleSheet(
                f"QFrame {{ background: {t['surface_card']}; border: 1px solid {t['outline_variant']}; border-radius: 8px; }}"
            )
            z_css = (
                f"QPushButton {{ background: transparent; color: {t['on_surface_variant']}; border: none; "
                "border-radius: 5px; padding: 2px 7px; font-size: 11px; font-weight: 600; } "
                f"QPushButton:hover {{ background: {t['surface_low']}; color: {t['on_surface']}; }}"
            )
            self.btn_font_down.setStyleSheet(z_css)
            self.btn_font_up.setStyleSheet(z_css)

        # Unified Spotlight Input Shell
        if getattr(self, "input_shell", None) is not None:
            has_focus = bool(self.txt_manual_question.hasFocus())
            b_col = t["accent"] if has_focus else t["outline_variant"]
            b_w = "1.5px" if has_focus else "1px"
            self.input_shell.setStyleSheet(
                f"QFrame {{ background: {t['surface_card']}; border: {b_w} solid {b_col}; border-radius: 10px; }}"
            )
            self.txt_manual_question.setStyleSheet(
                f"QLineEdit {{ background: transparent; color: {t['on_surface']}; border: none; "
                "padding: 3px 4px; font-size: 13px; }}"
            )
        if getattr(self, "btn_ask_manual", None) is not None:
            self.btn_ask_manual.setIcon(_make_svg_icon("send", t["on_primary"], 12))
            self.btn_ask_manual.setIconSize(QSize(12, 12))
            self.btn_ask_manual.setStyleSheet(
                f"QPushButton {{ background: {t['primary']}; color: {t['on_primary']}; border: none; "
                "border-radius: 7px; padding: 5px 12px; font-size: 12px; font-weight: 600; } "
                f"QPushButton:hover {{ background: {t['accent']}; }}"
            )

        if getattr(self, "hint_label", None) is not None:
            self.hint_label.setStyleSheet(
                f"color: {t['on_surface_variant']}; font-family: 'JetBrains Mono', Consolas, monospace; font-size: 10px; border: none;"
            )
        if getattr(self, "btn_help_hints", None) is not None:
            self.btn_help_hints.setStyleSheet(
                f"QPushButton {{ background: {t['surface_card']}; color: {t['on_surface_variant']}; "
                f"border: 1px solid {t['outline_variant']}; border-radius: 9px; font-size: 10px; font-weight: 600; }} "
                f"QPushButton:hover {{ border-color: {t['accent']}; color: {t['primary']}; }}"
            )

        # Refresh card widgets inside feed without clearing content
        for idx, card in enumerate(getattr(self, "_turn_cards", [])):
            is_active = card is self._active_card
            card.apply_theme_tokens(t, dark=is_dark, is_active=is_active, font_size=font_sz)

        # Window controls
        win_css = (
            f"QPushButton {{ background: transparent; color: {t['on_surface_variant']}; "
            "border: none; border-radius: 6px; font-size: 11px; font-weight: 600; } "
            f"QPushButton:hover {{ background: {t['surface_high']}; color: {t['on_surface']}; }}"
        )
        for attr in ("btn_minimize", "btn_maximize"):
            btn = getattr(self, attr, None)
            if btn is not None:
                btn.setStyleSheet(win_css)
        if getattr(self, "btn_close", None) is not None:
            self.btn_close.setStyleSheet(
                f"QPushButton {{ background: transparent; color: {t['on_surface_variant']}; border: none; border-radius: 6px; font-size: 11px; }} "
                f"QPushButton:hover {{ background: {t['accent_danger']}; color: {t['on_primary']}; }}"
            )

    # ----------------------------------------------------------- Stealth
    def _native_hwnd(self) -> int:
        """Return the Win32 HWND for this window (0 if unavailable)."""
        try:
            return int(self.winId())
        except Exception:
            return 0

    def _apply_stealth(self) -> None:
        """Apply all anti-detection stealth features to the overlay.

        - Excludes the window from screen capture / screen sharing.
        - Hides it from taskbar and Alt+Tab.
        - Prevents focus stealing.
        - Forces always-on-top.
        """
        if not getattr(self.ui_config, "stealth", True):
            return
        hwnd = self._native_hwnd()
        if not hwnd:
            return
        ok = apply_stealth_window(hwnd, click_through=self._click_through)
        if ok:
            self._stealth_applied = True
            self._stealth_active = True
            logger.info("Stealth overlay applied (HWND=%d): excluded from screen capture, no taskbar, no focus-steal, always-on-top.", hwnd)
        else:
            logger.warning("Stealth overlay display-affinity call failed (HWND=%d).", hwnd)

    def _reassert_stealth(self) -> None:
        """Periodically re-assert topmost + display affinity.

        Windows and other applications can reset these properties, so we
        re-apply them on a timer to guarantee the overlay stays invisible to
        screen sharing and always on top.
        """
        hwnd = self._native_hwnd()
        if not hwnd:
            return
        if not getattr(self.ui_config, "stealth", True):
            return
        enforce_topmost(hwnd)
        if getattr(self, "_stealth_active", True):
            set_window_display_affinity(hwnd, WDA_EXCLUDEFROMCAPTURE)

    def _ensure_stealth_timer(self) -> None:
        if self._stealth_timer is not None:
            return
        self._stealth_timer = QTimer(self)
        self._stealth_timer.setInterval(2000)
        self._stealth_timer.timeout.connect(self._reassert_stealth)
        self._stealth_timer.start()

    def _register_native_hotkeys(self) -> None:
        if not _is_windows():
            return
        hwnd = self._native_hwnd()
        if not hwnd:
            return
        user32 = _get_user32()
        if not user32 or not hasattr(user32, "RegisterHotKey"):
            return

        from ctypes import wintypes
        MOD_CONTROL = 0x0002
        MOD_SHIFT = 0x0004
        MOD_NOREPEAT = 0x4000

        hotkeys = [
            (1001, ord('X')),  # Toggle click-through: Ctrl+Shift+X
            (1002, ord('S')),  # Analyze Test: Ctrl+Shift+S
            (1003, ord('P')),  # Settings: Ctrl+Shift+P
            (1004, ord('M')),  # Analyze Call: Ctrl+Shift+M
            (1005, ord('K')),  # Focus manual input: Ctrl+Shift+K
            (1006, ord('I')),  # Mock interview: Ctrl+Shift+I
        ]
        for hid, vk in hotkeys:
            if hid not in self._native_hotkeys_registered:
                ok = user32.RegisterHotKey(
                    wintypes.HWND(hwnd),
                    hid,
                    MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT,
                    vk,
                )
                if ok:
                    self._native_hotkeys_registered.append(hid)

    def _unregister_native_hotkeys(self) -> None:
        if not _is_windows():
            return
        hwnd = self._native_hwnd()
        if not hwnd:
            return
        user32 = _get_user32()
        if not user32 or not hasattr(user32, "UnregisterHotKey"):
            return
        from ctypes import wintypes
        for hid in list(self._native_hotkeys_registered):
            try:
                user32.UnregisterHotKey(wintypes.HWND(hwnd), hid)
            except Exception:
                pass
        self._native_hotkeys_registered.clear()

    def nativeEvent(self, eventType, message) -> tuple[bool, int]:
        if _is_windows() and (eventType == b"windows_generic_MSG" or eventType == "windows_generic_MSG"):
            try:
                if not message:
                    return (False, 0)
                from ctypes import wintypes
                import ctypes
                msg = wintypes.MSG.from_address(int(message))
                if msg.message == 0x0312:  # WM_HOTKEY
                    hid = int(msg.wParam)
                    if hid == 1001:  # Click-through toggle (Ctrl+Shift+X)
                        self.toggle_click_through()
                        return (True, 0)
                    elif hid == 1002:  # Screen solve (Ctrl+Shift+S)
                        self.request_screen_solve.emit()
                        return (True, 0)
                    elif hid == 1003:  # Settings (Ctrl+Shift+P)
                        self.request_context_dialog.emit()
                        return (True, 0)
                    elif hid == 1004:  # Analyze Media (Ctrl+Shift+M)
                        self.request_analyze_media.emit()
                        return (True, 0)
                    elif hid == 1005:  # Focus Manual Input (Ctrl+Shift+K)
                        self.focus_manual_question_input()
                        return (True, 0)
                    elif hid == 1006:  # Mock interview (Ctrl+Shift+I)
                        self.request_mock_interview.emit()
                        return (True, 0)
                elif msg.message == 0x0084:  # WM_NCHITTEST
                    if not getattr(self, "_is_maximized_custom", False) and not self._click_through:
                        x = ctypes.c_short(msg.lParam & 0xFFFF).value
                        y = ctypes.c_short((msg.lParam >> 16) & 0xFFFF).value
                        pt = self.mapFromGlobal(QPoint(x, y))
                        edge = self._get_resize_edge(pt)
                        if edge == "top_left":
                            return (True, 13)  # HTTOPLEFT
                        elif edge == "top_right":
                            return (True, 14)  # HTTOPRIGHT
                        elif edge == "bottom_left":
                            return (True, 16)  # HTBOTTOMLEFT
                        elif edge == "bottom_right":
                            return (True, 17)  # HTBOTTOMRIGHT
                        elif edge == "left":
                            return (True, 10)  # HTLEFT
                        elif edge == "right":
                            return (True, 11)  # HTRIGHT
                        elif edge == "top":
                            return (True, 12)  # HTTOP
                        elif edge == "bottom":
                            return (True, 15)  # HTBOTTOM
            except Exception as exc:
                logger.debug("nativeEvent error: %s", exc)
        return (False, 0)

    def showEvent(self, event) -> None:
        """Re-apply stealth and register native hotkeys whenever the overlay is shown."""
        super().showEvent(event)
        if getattr(self.ui_config, "stealth", True):
            # Apply immediately; the native handle is valid once shown.
            self._apply_stealth()
            self._ensure_stealth_timer()
        self._register_native_hotkeys()

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        if self._stealth_timer is not None:
            self._stealth_timer.stop()
        if self._click_through_hover_timer is not None:
            self._click_through_hover_timer.stop()
        self._stop_global_mouse_listener()
        self._unregister_native_hotkeys()

    def closeEvent(self, event) -> None:
        if self._stealth_timer is not None:
            self._stealth_timer.stop()
        if self._click_through_hover_timer is not None:
            self._click_through_hover_timer.stop()
        self._stop_global_mouse_listener()
        self._unregister_native_hotkeys()
        super().closeEvent(event)

    def resizeEvent(self, event) -> None:
        """Handle manual or programmatic window resizing with responsive layout adaptation."""
        super().resizeEvent(event)
        self._update_responsive_layout(event.size().width())
        self._sync_feed_geometry()

    def _update_responsive_layout(self, width: Optional[int] = None) -> None:
        """Dynamically adapt controls across width breakpoints between icon-only and icon+label modes."""
        if width is None:
            width = self.width()

        compact = width <= 460
        ultra_narrow = width < self._BP_ULTRA
        self._compact_mode = compact

        # Adaptive outer spacing so tiny HUD widths retain crisp margins without cropping controls
        if getattr(self, "_root_layout", None) is not None:
            self._root_layout.setContentsMargins(10 if ultra_narrow else 14, 8 if ultra_narrow else 10, 10 if ultra_narrow else 14, 8 if ultra_narrow else 10)
            self._root_layout.setSpacing(6 if ultra_narrow else 8)
        if getattr(self, "_title_bar_layout", None) is not None:
            # Tighter gaps below the wide tier so the command bar can host the
            # Capsule labels from the default window width upward.
            self._title_bar_layout.setSpacing(4 if width < 700 else 6)
        if getattr(self, "_util_bar", None) is not None:
            self._util_bar.setSpacing(4 if compact else 6)

        t = self._theme_tokens()
        is_dark = self._theme == "dark"
        pad = "3px 8px" if compact else "3px 11px"
        fsize = "11px"

        if getattr(self, "title_label", None) is not None:
            self.title_label.setVisible(width >= self._BP_TITLE)

        # Progressive disclosure flags for the command bar.  Each label only
        # appears once the bar is wide enough to host it without clipping.
        show_capsule_labels = width >= self._BP_CAPSULE
        show_util_labels = width >= self._BP_UTIL

        # 1. Center Segmented Capsule: Call | Screen (Lucide SVG icons + crisp labels)
        if getattr(self, "btn_analyze", None) is not None:
            if self._analyze_call_active:
                self.btn_analyze.setText("" if not show_capsule_labels else "Call")
                self.btn_analyze.setIcon(_make_svg_icon("headphones", t["on_live_container"], 13))
                self.btn_analyze.setIconSize(QSize(13, 13))
                self.btn_analyze.setStyleSheet(
                    f"QPushButton {{ background: {t['live_container']}; color: {t['on_live_container']}; "
                    f"border: 1px solid {t['accent_live']}; border-radius: 10px; padding: {pad}; font-size: {fsize}; font-weight: 600; }}"
                )
            else:
                self.btn_analyze.setText("" if not show_capsule_labels else "Call")
                self.btn_analyze.setIcon(_make_svg_icon("headphones", t["on_surface_variant"], 13))
                self.btn_analyze.setIconSize(QSize(13, 13))
                self.btn_analyze.setStyleSheet(
                    f"QPushButton {{ background: transparent; color: {t['on_surface_variant']}; "
                    f"border: none; border-radius: 10px; padding: {pad}; font-size: {fsize}; font-weight: 500; }} "
                    f"QPushButton:hover {{ background: {t['surface_card']}; color: {t['on_surface']}; }}"
                )

        if getattr(self, "btn_solve", None) is not None:
            if self._analyze_test_active:
                self.btn_solve.setText("" if not show_capsule_labels else "Screen")
                self.btn_solve.setIcon(_make_svg_icon("monitor", t["on_primary_container"], 13))
                self.btn_solve.setIconSize(QSize(13, 13))
                self.btn_solve.setStyleSheet(
                    f"QPushButton {{ background: {t['primary_container']}; color: {t['on_primary_container']}; "
                    f"border: 1px solid {t['accent']}; border-radius: 10px; padding: {pad}; font-size: {fsize}; font-weight: 600; }}"
                )
            else:
                self.btn_solve.setText("" if not show_capsule_labels else "Screen")
                self.btn_solve.setIcon(_make_svg_icon("monitor", t["on_surface_variant"], 13))
                self.btn_solve.setIconSize(QSize(13, 13))
                self.btn_solve.setStyleSheet(
                    f"QPushButton {{ background: transparent; color: {t['on_surface_variant']}; "
                    f"border: none; border-radius: 10px; padding: {pad}; font-size: {fsize}; font-weight: 500; }} "
                    f"QPushButton:hover {{ background: {t['surface_card']}; color: {t['on_surface']}; }}"
                )

        # 2. Right Lucide SVG Dock — labels revealed progressively so the dock
        #    never overflows the command bar while the window is resized.
        show_clear_label = width >= self._BP_DOCK_LABELS
        show_history_label = width >= self._BP_DOCK_LABELS
        show_mock_label = width >= self._BP_DOCK_LABELS
        show_settings_label = width >= self._BP_DOCK_LABELS
        show_ct_label = width >= self._BP_CLICKTHRU
        icon_btn_w = 24 if ultra_narrow else 26

        icon_btn_idle = (
            f"QPushButton {{ background: transparent; color: {t['on_surface_variant']}; border: 1px solid transparent; "
            f"border-radius: 6px; padding: 0px; font-size: 11px; font-weight: 500; }} "
            f"QPushButton:hover {{ background: {t['surface_low']}; border-color: {t['outline_variant']}; color: {t['on_surface']}; }}"
        )
        dock_label_idle = (
            f"QPushButton {{ background: transparent; color: {t['on_surface_variant']}; border: 1px solid transparent; "
            f"border-radius: 6px; padding: 2px 7px; font-size: 11px; font-weight: 500; }} "
            f"QPushButton:hover {{ background: {t['surface_low']}; border-color: {t['outline_variant']}; color: {t['on_surface']}; }}"
        )

        if getattr(self, "btn_theme", None) is not None:
            self.btn_theme.setFixedSize(icon_btn_w, 24)
            self.btn_theme.setIcon(_make_svg_icon("sun" if is_dark else "moon", t["on_surface_variant"], 14))
            self.btn_theme.setIconSize(QSize(14, 14))
            self.btn_theme.setStyleSheet(icon_btn_idle)

        if getattr(self, "btn_click_through", None) is not None:
            if show_ct_label:
                self.btn_click_through.setMinimumSize(26, 24)
                self.btn_click_through.setMaximumSize(16777215, 24)
                self.btn_click_through.setText("Click-Thru")
            else:
                self.btn_click_through.setText("")
                self.btn_click_through.setFixedSize(icon_btn_w, 24)
            if self._click_through:
                ct_pad = "2px 7px" if show_ct_label else "0px"
                self.btn_click_through.setIcon(_make_svg_icon("pointer", t["on_warn_container"], 14))
                self.btn_click_through.setIconSize(QSize(14, 14))
                self.btn_click_through.setStyleSheet(
                    f"QPushButton {{ background: {t['warn_container']}; color: {t['on_warn_container']}; "
                    f"border: 1px solid {t['accent_warn']}; border-radius: 6px; padding: {ct_pad}; font-size: 11px; font-weight: 600; }}"
                )
            else:
                self.btn_click_through.setIcon(_make_svg_icon("pointer", t["on_surface_variant"], 14))
                self.btn_click_through.setIconSize(QSize(14, 14))
                self.btn_click_through.setStyleSheet(dock_label_idle if show_ct_label else icon_btn_idle)

        if getattr(self, "btn_clear", None) is not None:
            if show_clear_label:
                self.btn_clear.setMinimumSize(26, 24)
                self.btn_clear.setMaximumSize(16777215, 24)
                self.btn_clear.setText("Clear")
                clr_pad = "2px 7px"
            else:
                self.btn_clear.setText("")
                self.btn_clear.setFixedSize(icon_btn_w, 24)
                clr_pad = "0px"
            self.btn_clear.setIcon(_make_svg_icon("trash", t["on_surface_variant"], 14))
            self.btn_clear.setIconSize(QSize(14, 14))
            self.btn_clear.setStyleSheet(
                f"QPushButton {{ background: transparent; color: {t['on_surface_variant']}; border: 1px solid transparent; "
                f"border-radius: 6px; padding: {clr_pad}; font-size: 11px; font-weight: 500; }} "
                f"QPushButton:hover {{ background: {t['danger_container']}; border-color: {t['accent_danger']}; color: {t['on_danger_container']}; }}"
            )

        if getattr(self, "btn_history", None) is not None:
            if show_history_label:
                self.btn_history.setMinimumSize(26, 24)
                self.btn_history.setMaximumSize(16777215, 24)
                self.btn_history.setText("History")
                self.btn_history.setStyleSheet(dock_label_idle)
            else:
                self.btn_history.setText("")
                self.btn_history.setFixedSize(icon_btn_w, 24)
                self.btn_history.setStyleSheet(icon_btn_idle)
            self.btn_history.setIcon(_make_svg_icon("history", t["on_surface_variant"], 14))
            self.btn_history.setIconSize(QSize(14, 14))

        if getattr(self, "btn_mock", None) is not None:
            if show_mock_label:
                self.btn_mock.setMinimumSize(26, 24)
                self.btn_mock.setMaximumSize(16777215, 24)
                self.btn_mock.setText("Mock")
                self.btn_mock.setStyleSheet(dock_label_idle)
            else:
                self.btn_mock.setText("")
                self.btn_mock.setFixedSize(icon_btn_w, 24)
                self.btn_mock.setStyleSheet(icon_btn_idle)
            self.btn_mock.setIcon(_make_svg_icon("briefcase", t["on_surface_variant"], 14))
            self.btn_mock.setIconSize(QSize(14, 14))

        if getattr(self, "btn_settings", None) is not None:
            if show_settings_label:
                self.btn_settings.setMinimumSize(26, 24)
                self.btn_settings.setMaximumSize(16777215, 24)
                self.btn_settings.setText("Settings")
                self.btn_settings.setStyleSheet(dock_label_idle)
            else:
                self.btn_settings.setText("")
                self.btn_settings.setFixedSize(icon_btn_w, 24)
                self.btn_settings.setStyleSheet(icon_btn_idle)
            self.btn_settings.setIcon(_make_svg_icon("settings", t["on_surface_variant"], 14))
            self.btn_settings.setIconSize(QSize(14, 14))

        # 3. Stealth shield SVG badge & Telemetry / Utility Strip / Input / Hint adaptation
        if getattr(self, "stealth_badge", None) is not None:
            self.stealth_badge.setFixedSize(icon_btn_w, 24)
            is_s = getattr(self, "_stealth_active", True)
            s_fg = t["accent_live"] if is_s else t["accent_warn"]
            s_bg = t["live_container"] if is_s else t["warn_container"]
            s_bd = t["accent_live"] if is_s else t["accent_warn"]
            self.stealth_badge.setPixmap(_make_svg_pixmap("shield", s_fg, 14))
            self.stealth_badge.setToolTip(
                "Stealth ON — Invisible on screen share & focus-isolated. Click to toggle."
                if is_s
                else "Stealth OFF — Visible in screen share. Click to re-enable."
            )
            self.stealth_badge.setStyleSheet(
                f"background: {s_bg}; border: 1px solid {s_bd}; border-radius: 6px; padding: 2px;"
            )

        if getattr(self, "telemetry_pill", None) is not None:
            self.telemetry_pill.setVisible(width >= 370)
        if getattr(self, "btn_flush_audio", None) is not None:
            self.btn_flush_audio.setText("" if compact else "Flush")
        if getattr(self, "btn_concise_mode", None) is not None:
            self.btn_concise_mode.setText("S" if width < 430 else "Short")
        if getattr(self, "btn_deep_mode", None) is not None:
            self.btn_deep_mode.setText("D" if width < 430 else "Deep")
        if getattr(self, "btn_followup", None) is not None:
            self.btn_followup.setText("" if not show_util_labels else "Follow-up")
        if getattr(self, "btn_copy_latest", None) is not None:
            if not show_util_labels:
                self.btn_copy_latest.setText("")
            elif width <= 540:
                self.btn_copy_latest.setText("Copy")
            else:
                self.btn_copy_latest.setText("Copy Last")
        if getattr(self, "txt_manual_question", None) is not None:
            self.txt_manual_question.setPlaceholderText(
                "Ask or follow up... (Ctrl+Shift+K)" if compact else "Ask anything or paste follow-up constraint... (Ctrl+Shift+K)"
            )
        if getattr(self, "btn_ask_manual", None) is not None:
            self.btn_ask_manual.setText("" if width <= 430 else "Ask")

        self._refresh_caption_elide(width)
        self._refresh_hint_label_text(width)

        if getattr(self, "resume_label", None) is not None:
            if width < self._BP_RESUME or not getattr(self, "_last_resume_text", "") or getattr(self, "_last_resume_text", "").lower() == "no resume loaded":
                self.resume_label.hide()
            else:
                self.resume_label.show()
                self._refresh_resume_label_text()

        if getattr(self, "status_pill", None) is not None:
            self.status_pill.setVisible(width >= self._BP_STATUS)

        if getattr(self, "mode_label", None) is not None:
            self.mode_label.setVisible(width >= self._BP_MODE)

    def _refresh_caption_elide(self, width: Optional[int] = None) -> None:
        """Elide live caption cleanly to fit telemetry_bar without forcing window width expansion."""
        if getattr(self, "caption_label", None) is None:
            return
        raw = getattr(self, "_raw_caption_text", "") or ""
        w = int(width if width is not None else self.width())
        pill_w = self.telemetry_pill.sizeHint().width() if (getattr(self, "telemetry_pill", None) and self.telemetry_pill.isVisible()) else 0
        flush_w = self.btn_flush_audio.sizeHint().width() if getattr(self, "btn_flush_audio", None) else 40
        avail = max(60, w - pill_w - flush_w - 84)
        elided = QFontMetrics(self.caption_label.font()).elidedText(raw, Qt.TextElideMode.ElideRight, avail)
        self.caption_label.setText(elided)

    def _refresh_hint_label_text(self, width: Optional[int] = None) -> None:
        if getattr(self, "hint_label", None) is None:
            return
        w = int(width if width is not None else self.width())
        if getattr(self, "_hints_expanded", False):
            self.hint_label.setText(
                "Ctrl+Shift+M Call · Ctrl+Shift+S Screen · Ctrl+Shift+X Click-Thru · Ctrl+Shift+K Focus · "
                "Ctrl+Shift+I Mock · Ctrl+Shift+Space Flush · Ctrl+Shift+P Settings · Ctrl+Shift+C Clear · Ctrl+Shift+H Hide"
            )
        elif w <= 460:
            self.hint_label.setText("Ctrl+Shift+M Call · S Screen · X Click-Thru · K Ask")
        else:
            self.hint_label.setText(
                "Ctrl+Shift+M Call  ·  Ctrl+Shift+S Screen  ·  Ctrl+Shift+X Click-Thru  ·  Ctrl+Shift+K Focus"
            )

    # ----------------------------------------------------------- State API
    def set_resume_context(self, summary: str) -> None:
        """Update the resume context indicator shown in the title bar."""
        self._last_resume_text = (summary or "").strip()
        self._refresh_resume_label_text()

    def _refresh_resume_label_text(self) -> None:
        text = getattr(self, "_last_resume_text", "")
        t = self._theme_tokens()
        if not text or text.lower() == "no resume loaded":
            self.resume_label.setText("No resume")
            self.resume_label.hide()
            self.resume_label.setToolTip("No resume loaded. Click Settings to add one.")
        else:
            display = text if len(text) <= 18 else text[:15] + "..."
            self.resume_label.setText(display)
            self.resume_label.setVisible(self.width() >= self._BP_RESUME)
            self.resume_label.setStyleSheet(
                f"color: {t['on_live_container']}; font-size: 10px; padding: 2px 7px; "
                f"background: {t['live_container']}; border: 1px solid {t['outline_variant']}; border-radius: 6px; font-weight: 600;"
            )
            self.resume_label.setToolTip(f"Active resume: {text}")

    def set_mode(self, is_mock: bool, provider_name: str = "MOCK", model_name: str = "") -> None:
        t = self._theme_tokens()
        if is_mock or provider_name.upper() == "MOCK":
            self.mode_label.setText("MOCK")
            self.mode_label.setStyleSheet(
                f"color: {t['on_warn_container']}; font-family: 'JetBrains Mono', Consolas, monospace; font-size: 10px; "
                f"padding: 2px 6px; background: {t['warn_container']}; border: 1px solid {t['outline_variant']}; border-radius: 6px; font-weight: 600;"
            )
        else:
            tag = f"{provider_name.upper()}"
            if model_name:
                short_m = model_name.split(":")[0]
                tag = f"{provider_name.upper()}:{short_m}"
            self.mode_label.setText(tag[:16])
            self.mode_label.setStyleSheet(
                f"color: {t['on_primary_container']}; font-family: 'JetBrains Mono', Consolas, monospace; font-size: 10px; "
                f"padding: 2px 6px; background: {t['primary_container']}; border: 1px solid {t['outline_variant']}; border-radius: 6px; font-weight: 600;"
            )

    def set_status(self, text: str, color: str = "#22c55e") -> None:
        self.status_label.setText(text)
        self.status_dot.setStyleSheet(f"color: {color}; font-size: 10px; border: none;")
        t = self._theme_tokens()
        low = (text or "").lower()
        is_live = bool(getattr(self, "_analyze_call_active", False)) and "paused" not in low and "off" not in low
        if getattr(self, "status_pill", None) is not None:
            sp_bg = t["live_container"] if is_live else t["surface_low"]
            sp_fg = t["on_live_container"] if is_live else t["on_surface_variant"]
            self.status_pill.setStyleSheet(
                f"QFrame {{ background: {sp_bg}; border: 1px solid {t['outline_variant']}; border-radius: 11px; }}"
            )
            self.status_label.setStyleSheet(f"color: {sp_fg}; font-size: 11px; font-weight: 600; border: none;")
        if getattr(self, "telemetry_pill", None) is not None and getattr(self, "telemetry_wave", None) is not None:
            wave_col = t["accent_live"] if is_live else t["outline"]
            self.telemetry_wave.setPixmap(_make_svg_pixmap("waveform", wave_col, 14))
            self.telemetry_pill.setText("Listening" if is_live else "Paused")
            tp_bg = t["live_container"] if is_live else t["surface_high"]
            tp_fg = t["on_live_container"] if is_live else t["on_surface_variant"]
            self.telemetry_pill.setStyleSheet(
                f"background: {tp_bg}; color: {tp_fg}; border-radius: 5px; padding: 1px 6px; "
                "font-size: 10px; font-weight: 600; border: none;"
            )

    def set_partial_transcript(self, text: str) -> None:
        if text:
            self._raw_caption_text = text.strip()
            self.caption_label.setToolTip(self._raw_caption_text)
        else:
            if getattr(self, "_analyze_call_active", False):
                self._raw_caption_text = "Listening for interviewer speech..."
            else:
                self._raw_caption_text = "Audio listening paused · Enable Call or ask below"
            self.caption_label.setToolTip(self._raw_caption_text)
        self._refresh_caption_elide()

    @staticmethod
    def _clean_q_display(question: str) -> str:
        return re.sub(
            r"^(?:(?:\d+[\.\)\:\-]\s*)?(?:q(?:uestion)?|test\s*q)\s*[:\.\-]?\s*)+",
            "",
            question.strip(),
            flags=re.IGNORECASE,
        ).strip()

    def _render_turn_block(
        self,
        index: int,
        question: str,
        doc_context: str,
        answer: str,
        source_type: str = "call",
        timestamp: str = "",
        accent: str = "#4F46E5",
        is_archived: bool = False,
        placeholder: str = "",
        error_banner: str = "",
    ) -> str:
        t = self._theme_tokens()
        is_dark = self._theme == "dark"
        badge = "Manual" if source_type == "manual" else ("Call" if source_type == "call" else "Test")
        ts_str = f" · {html.escape(timestamp)}" if timestamp else ""
        bg = t["surface_card"] if is_archived else t["primary_container"]
        border_col = t["outline_variant"] if is_archived else t["accent"]
        q_color = t["on_surface_variant"] if is_archived else t["on_primary_container"]
        parts = [
            f"<div style='background:{bg};border:1px solid {t['outline_variant']};"
            f"border-left:3px solid {border_col};border-radius:8px;padding:10px 12px;margin-bottom:10px;'>"
        ]
        parts.append(
            f"<div style='color:{t['on_surface_variant']};font-family:\"JetBrains Mono\",Consolas,monospace;"
            f"font-size:10px;font-weight:500;margin-bottom:4px;'>#{index} · {badge}{ts_str}</div>"
        )
        if question:
            q_disp = self._clean_q_display(question)
            parts.append(
                f"<div style='color:{q_color};font-weight:600;font-size:14px;line-height:1.45;"
                f"margin-bottom:6px;word-break:break-word;'>Q: {html.escape(q_disp)}</div>"
                f"<hr style='border:none;border-top:1px solid {t['outline_variant']};margin:6px 0;'>"
            )
        if error_banner:
            parts.append(error_banner)
        if answer:
            parts.append(markdown_to_html(answer, dark=is_dark))
        elif placeholder:
            parts.append(
                f"<div style='color:{t['on_surface_variant']};font-size:12px;font-style:italic;padding:4px 0;'>"
                f"{placeholder}</div>"
            )
        parts.append("</div>")
        return "".join(parts)

    def _clear_feed_cards(self) -> None:
        for card in self._turn_cards:
            self.feed_layout.removeWidget(card)
            card.deleteLater()
        self._turn_cards.clear()
        self._active_card = None

    def _create_turn_card(
        self,
        index: int,
        question: str,
        answer: str,
        source_type: str = "call",
        timestamp: str = "",
        is_active: bool = False,
        placeholder: str = "",
        error_banner: str = "",
    ) -> TurnCardWidget:
        t = self._theme_tokens()
        is_dark = self._theme == "dark"
        font_sz = int(getattr(self.ui_config, "font_size", 14))
        card = TurnCardWidget(
            index=index,
            question=question,
            answer=answer,
            source_type=source_type,
            timestamp=timestamp,
            is_active=is_active,
            placeholder=placeholder,
            error_banner=error_banner,
            theme_tokens=t,
            dark=is_dark,
            font_size=font_sz,
            parent=self.feed_container,
        )
        card.copy_requested.connect(self._copy_text_to_clipboard)
        card.code_copy_requested.connect(self._copy_text_to_clipboard)
        card.followup_requested.connect(self._on_card_followup)
        # Insert newest cards near the top? Mockup shows #04 active on top of #03 OR chronological —
        # keep newest active turn at top OR bottom cleanly: let's insert at index 0 (newest #04 above #03 just like mockup!)
        # wait: check if existing tests check chronological order or substring membership?
        # test_29 checks `#1`, `#2`, `#3`, `URL shortener`, `Coalesce`! Putting active/latest at index 0 matches the mockup (#04 above #03)!
        self.feed_layout.insertWidget(0, card)
        self._turn_cards.insert(0, card)
        card.show()
        return card

    def _copy_text_to_clipboard(self, text: str) -> None:
        clean = (text or "").strip()
        cb = QApplication.clipboard()
        if cb is not None and clean:
            cb.setText(clean)
            self.set_status("Copied to clipboard", "#10B981")

    def _on_card_followup(self, question: str) -> None:
        if getattr(self, "btn_followup", None) is not None:
            self.btn_followup.setChecked(True)
        self.focus_manual_question_input()
        self.set_status("Follow-up armed", "#4F46E5")

    def _render_answer_html(
        self,
        placeholder: str = "",
        error_banner: str = "",
        scroll_to_active: bool = False,
    ) -> None:
        t = self._theme_tokens()
        is_dark = self._theme == "dark"
        font_sz = int(getattr(self.ui_config, "font_size", 14))
        scrollbar = self.feed_scroll.verticalScrollBar()
        prev_val = scrollbar.value()

        has_active = bool(self._current_question or self._current_answer or self._current_doc_context or error_banner)
        expected_archived = len(self._conversation_turns)

        # Fast-path incremental update during token streaming: NEVER rebuild archived cards!
        archived_cards = [c for c in self._turn_cards if c is not self._active_card]
        if (
            not scroll_to_active
            and len(archived_cards) == expected_archived
            and ((has_active and self._active_card is not None) or (not has_active and self._active_card is None))
        ):
            if self._active_card is not None:
                self.feed_scroll.setUpdatesEnabled(False)
                try:
                    self._active_card.set_answer_content(
                        self._current_answer,
                        placeholder=placeholder,
                        error_banner=error_banner,
                        theme_tokens=t,
                        dark=is_dark,
                    )
                finally:
                    self.feed_scroll.setUpdatesEnabled(True)
                self._sync_feed_geometry()
                scrollbar.setValue(min(prev_val, scrollbar.maximum()))
            return

        # Full card list sync (on clear, load_conversation_turns, or new turn start)
        self.feed_scroll.setUpdatesEnabled(False)
        try:
            self._clear_feed_cards()
            for idx, turn in enumerate(self._conversation_turns, start=1):
                self._create_turn_card(
                    index=idx,
                    question=turn.get("question", ""),
                    answer=turn.get("answer", ""),
                    source_type=turn.get("source_type", "call"),
                    timestamp=turn.get("timestamp", ""),
                    is_active=False,
                )
            if has_active:
                active_idx = len(self._conversation_turns) + 1
                self._active_card = self._create_turn_card(
                    index=active_idx,
                    question=self._current_question,
                    answer=self._current_answer,
                    source_type=getattr(self, "_current_source_type", "call"),
                    timestamp=getattr(self, "_current_timestamp", ""),
                    is_active=True,
                    placeholder=placeholder,
                    error_banner=error_banner,
                )
        finally:
            self.feed_scroll.setUpdatesEnabled(True)
        self._sync_feed_geometry()
        if scroll_to_active and has_active:
            scrollbar.setValue(0)
        else:
            scrollbar.setValue(min(prev_val, scrollbar.maximum()))

    def _sync_feed_geometry(self) -> None:
        """Synchronize card widths, wrapped heights, and QScrollArea scrollbar range cleanly."""
        if getattr(self, "feed_scroll", None) is None or getattr(self, "feed_container", None) is None:
            return
        vp_w = self.feed_scroll.viewport().width()
        if vp_w < 120:
            vp_w = max(280, self.width() - 28)
        wrap_w = max(140, vp_w - 34)
        for card in self._turn_cards:
            card._sync_card_header(max(240, vp_w - 8))
            card._sync_height(wrap_width=wrap_w)
        if self.feed_container.layout() is not None:
            self.feed_container.layout().invalidate()
            self.feed_container.layout().activate()
        self.feed_container.updateGeometry()
        vp_h = max(120, self.feed_scroll.viewport().height())
        content_h = max(
            self.feed_container.sizeHint().height(),
            self.feed_container.minimumSizeHint().height(),
            self.feed_layout.minimumSize().height(),
        )
        self.feed_container.setMinimumHeight(content_h if content_h > vp_h else 0)
        self.feed_container.resize(vp_w, max(vp_h, content_h))
        self.feed_scroll.updateGeometry()
        sb_max = max(0, content_h - vp_h)
        self.feed_scroll.verticalScrollBar().setRange(0, sb_max)

    def _commit_active_turn(self) -> None:
        """Archive current active Q&A turn into the scrollable conversation list."""
        if getattr(self, "_active_turn_committed", False):
            return
        q = self._current_question.strip()
        a = self._current_answer.strip()
        if q and a:
            self._conversation_turns.append({
                "question": q,
                "doc_context": self._current_doc_context.strip(),
                "answer": a,
                "source_type": getattr(self, "_current_source_type", "call"),
                "timestamp": getattr(self, "_current_timestamp", "") or datetime.now().strftime("%H:%M:%S"),
            })
            self._active_turn_committed = True
            self._active_card = None

    def commit_current_turn(self) -> None:
        """Mark active turn complete in the conversation list."""
        if self._current_question.strip() and self._current_answer.strip():
            self._commit_active_turn()

    def load_conversation_turns(self, turns: list) -> None:
        """Load saved database turns into the scrollable overlay conversation list."""
        self._conversation_turns = []
        self._current_question = ""
        self._current_doc_context = ""
        self._current_answer = ""
        self._active_turn_committed = False
        self._active_card = None
        for t in turns:
            q = (getattr(t, "question", "") or "").strip()
            a = (getattr(t, "answer", "") or "").strip()
            if not q and not a:
                continue
            self._conversation_turns.append({
                "question": q,
                "doc_context": (getattr(t, "doc_context", "") or "").strip(),
                "answer": a,
                "source_type": getattr(t, "source_type", "call") or "call",
                "timestamp": str(getattr(t, "created_at", ""))[-8:],
            })
        self._render_answer_html()
        self.feed_scroll.verticalScrollBar().setValue(0)

    def append_answer_token(self, token: str) -> None:
        self._active_turn_committed = False
        self._current_answer += token
        self._render_answer_html()

    def set_answer(self, text: str) -> None:
        self._active_turn_committed = False
        self._current_answer = text
        self._render_answer_html()

    def set_answer_error(self, error_msg: str, fallback_text: str = "") -> None:
        t = self._theme_tokens()
        warn_html = (
            f"<div style='background:{t['danger_container']};border:1px solid {t['accent_danger']};"
            f"border-radius:6px;padding:6px 10px;margin:6px 0;color:{t['on_danger_container']};font-size:12px;'>"
            f"<b>AI Status:</b> {html.escape(error_msg)}</div>"
        )
        if fallback_text:
            self._current_answer = fallback_text
        self._render_answer_html(error_banner=warn_html)

    def clear(self) -> None:
        self._pending_tokens = 0
        self._conversation_turns = []
        self._current_question = ""
        self._current_doc_context = ""
        self._current_answer = ""
        self._active_turn_committed = False
        self._active_card = None
        self.caption_label.setText(
            "Listening for interviewer speech..." if getattr(self, "_analyze_call_active", False)
            else "Audio listening paused · Enable Call or ask below"
        )
        self._clear_feed_cards()
        self.history_cleared.emit()

    def set_answer_header(self, question: str, source_type: str = "call") -> None:
        clean_new = question.strip()
        if self._current_question and self._current_answer:
            self._commit_active_turn()
        self._pending_tokens = 0
        self._active_turn_committed = False
        self._active_card = None
        self._current_question = clean_new
        self._current_doc_context = ""
        self._current_answer = ""
        self._current_source_type = source_type
        self._current_timestamp = datetime.now().strftime("%H:%M:%S")
        self._render_answer_html(
            placeholder="Analyzing question & generating answer...",
            scroll_to_active=True,
        )

    def set_doc_context(self, doc_preview: str) -> None:
        """Store retrieved doc context internally for grounding without cluttering the displayed answer."""
        self._current_doc_context = (doc_preview or "").strip()
        if not self._current_answer:
            self._render_answer_html(placeholder="Generating concise answer...")

    # ----------------------------------------------------- Feature toggles
    def set_analyze_call_active(self, active: bool) -> None:
        """Toggle the Analyze Call button visual state and styling (does not emit the signal)."""
        self._analyze_call_active = bool(active)
        self._last_call_toggle_state = self._analyze_call_active
        self.btn_analyze.blockSignals(True)
        self.btn_analyze.setChecked(self._analyze_call_active)
        self.btn_analyze.blockSignals(False)
        self._update_responsive_layout()
        self.set_status("Live Call" if self._analyze_call_active else "Paused", "#10B981" if self._analyze_call_active else "#64748B")
        if self._analyze_call_active:
            self.btn_analyze.setToolTip("Call & audio speech analysis is ACTIVE. Click to DEACTIVATE (Ctrl+Shift+M)")
        else:
            self.btn_analyze.setToolTip("Call & audio speech analysis is PAUSED. Click to ACTIVATE (Ctrl+Shift+M)")

    def set_analyze_test_active(self, active: bool) -> None:
        """Toggle the Analyze Test button visual state and styling (does not emit the signal)."""
        self._analyze_test_active = bool(active)
        self.btn_solve.blockSignals(True)
        self.btn_solve.setChecked(self._analyze_test_active)
        self.btn_solve.blockSignals(False)
        self._update_responsive_layout()
        if self._analyze_test_active:
            self.btn_solve.setToolTip("Test monitoring is ACTIVE. Click to DEACTIVATE (Ctrl+Shift+S)")
        else:
            self.btn_solve.setToolTip("Click to ACTIVATE test question analysis on screen (Ctrl+Shift+S)")

    @property
    def analyze_call_active(self) -> bool:
        return self._analyze_call_active

    @property
    def analyze_test_active(self) -> bool:
        return self._analyze_test_active

    def _on_stealth_badge_clicked(self, event) -> None:
        """Safely handle mouse press on the stealth badge without crashing PyQt6."""
        if event is not None and hasattr(event, "button") and event.button() != Qt.MouseButton.LeftButton:
            return
        try:
            self.toggle_stealth_mode()
        except Exception as exc:
            logger.warning("Failed to toggle stealth mode: %s", exc)
        if event is not None and hasattr(event, "accept"):
            event.accept()

    # ----------------------------------------------------- Stealth Mode Toggle
    def toggle_stealth_mode(self) -> bool:
        self._stealth_active = not getattr(self, "_stealth_active", True)
        hwnd = self._native_hwnd()
        if hwnd:
            affinity = WDA_EXCLUDEFROMCAPTURE if self._stealth_active else WDA_NONE
            try:
                set_window_display_affinity(hwnd, affinity)
            except Exception as exc:
                logger.warning("set_window_display_affinity failed during toggle: %s", exc)
        self._update_responsive_layout()
        if self._stealth_active:
            self.set_status("Stealth Active (Invisible to Screen Share)", "#10b981")
        else:
            self.set_status("Stealth Deactivated (Visible in Screen Share)", "#f59e0b")
        return self._stealth_active

    # ----------------------------------------------------- Click-Through
    def toggle_click_through(self) -> bool:
        self._click_through = not self._click_through
        self._update_click_through()
        return self._click_through

    def set_click_through(self, enabled: bool) -> bool:
        self._click_through = bool(enabled)
        self._update_click_through()
        return self._click_through

    def _update_click_through(self) -> None:
        hwnd = self._native_hwnd()
        self._click_through_suspended = False

        if self._click_through:
            # Start hover monitor so user can hover over header bar and click buttons
            if self._click_through_hover_timer is not None and not self._click_through_hover_timer.isActive():
                self._click_through_hover_timer.start()
            # Start global mouse click listener fallback
            self._start_global_mouse_listener()

            # Apply transparent attributes
            self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            if hwnd:
                set_window_click_through(hwnd, True)
        else:
            # Stop hover monitor and mouse listener
            if self._click_through_hover_timer is not None and self._click_through_hover_timer.isActive():
                self._click_through_hover_timer.stop()
            self._stop_global_mouse_listener()

            # Revert transparent attributes
            self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
            if hwnd:
                set_window_click_through(hwnd, False)

        if hasattr(self, "btn_click_through"):
            self.btn_click_through.blockSignals(True)
            self.btn_click_through.setChecked(self._click_through)
            self.btn_click_through.blockSignals(False)
            self._update_responsive_layout()
            if self._click_through:
                self.btn_click_through.setToolTip(
                    "Click-Through is ON: Clicks pass directly to the window underneath.\n"
                    "• Hover over this header anytime to use buttons.\n"
                    "• Click this button or press Ctrl+Shift+X (or Esc) to turn OFF."
                )
            else:
                self.btn_click_through.setToolTip(
                    "Toggle: Mouse clicks pass directly through to the window underneath (Ctrl+Shift+X)"
                )

        if self._click_through:
            self.set_status("Click-Thru ON (Hover header / Ctrl+Shift+X to disable)", "#F59E0B")
        else:
            self.set_status("Live Call" if self._analyze_call_active else "Paused", "#10B981" if self._analyze_call_active else "#64748B")

    def _is_pos_in_title_bar(self, global_pos: QPoint) -> bool:
        """Check if a global screen coordinate is within the title/header bar area."""
        if hasattr(self, "title_bar_widget") and self.title_bar_widget.isVisible():
            try:
                tl = self.title_bar_widget.mapToGlobal(QPoint(0, 0))
                rect = QRect(tl, self.title_bar_widget.size()).adjusted(-4, -4, 4, 8)
                if rect.contains(global_pos):
                    return True
            except Exception:
                pass
        # Fallback to top 45 pixels of window frame geometry
        geo = self.frameGeometry()
        header_rect = QRect(geo.x(), geo.y(), geo.width(), 45)
        return header_rect.contains(global_pos)

    def _check_click_through_hover(self) -> None:
        """When click-through is enabled, check if mouse is over the header.

        If hovering the header, temporarily suspend pass-through so buttons can be clicked.
        When leaving the header, re-engage pass-through so underlying apps receive clicks.
        """
        if not self._click_through or not self.isVisible():
            return
        hwnd = self._native_hwnd()
        if not hwnd:
            return

        cursor_pos = QCursor.pos()
        in_header = self._is_pos_in_title_bar(cursor_pos)

        if in_header and not self._click_through_suspended:
            self._click_through_suspended = True
            self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
            set_window_click_through(hwnd, False)
        elif not in_header and self._click_through_suspended:
            self._click_through_suspended = False
            self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            set_window_click_through(hwnd, True)

    def _start_global_mouse_listener(self) -> None:
        """Background mouse hook to intercept clicks on the header/button even in pass-through mode."""
        if self._global_mouse_listener is not None:
            return
        try:
            from pynput import mouse

            def _on_click(x, y, button, pressed):
                if not pressed or button != mouse.Button.left:
                    return
                if not self._click_through:
                    return
                pt = QPoint(int(x), int(y))
                if self._is_pos_in_title_bar(pt):
                    # Trigger toggle on main Qt event loop
                    QTimer.singleShot(0, self.toggle_click_through)

            self._global_mouse_listener = mouse.Listener(on_click=_on_click)
            self._global_mouse_listener.daemon = True
            self._global_mouse_listener.start()
        except Exception as exc:
            logger.debug("Could not start global mouse click listener: %s", exc)

    def _stop_global_mouse_listener(self) -> None:
        if self._global_mouse_listener is not None:
            try:
                self._global_mouse_listener.stop()
            except Exception:
                pass
            self._global_mouse_listener = None

    def keyPressEvent(self, event) -> None:
        """Allow Escape key to quickly disable click-through if overlay has focus."""
        if event.key() == Qt.Key.Key_Escape and self._click_through:
            self.toggle_click_through()
            event.accept()
            return
        super().keyPressEvent(event)

    # ----------------------------------------------------- Window Sizing & Controls
    _CURSOR_MAP = {
        "left": Qt.CursorShape.SizeHorCursor,
        "right": Qt.CursorShape.SizeHorCursor,
        "top": Qt.CursorShape.SizeVerCursor,
        "bottom": Qt.CursorShape.SizeVerCursor,
        "top_left": Qt.CursorShape.SizeFDiagCursor,
        "bottom_right": Qt.CursorShape.SizeFDiagCursor,
        "top_right": Qt.CursorShape.SizeBDiagCursor,
        "bottom_left": Qt.CursorShape.SizeBDiagCursor,
    }

    def _get_resize_edge(self, pos: QPoint) -> Optional[str]:
        """Detect which border or corner the mouse is hovering over (8px margin)."""
        if getattr(self, "_is_maximized_custom", False):
            return None
        m = getattr(self, "_resize_margin", 8)
        w = self.width()
        h = self.height()
        x, y = pos.x(), pos.y()

        if x < -4 or y < -4 or x > w + 4 or y > h + 4:
            return None

        on_left = x <= m
        on_right = x >= w - m
        on_top = y <= m
        on_bottom = y >= h - m

        if on_top and on_left:
            return "top_left"
        if on_top and on_right:
            return "top_right"
        if on_bottom and on_left:
            return "bottom_left"
        if on_bottom and on_right:
            return "bottom_right"
        if on_left:
            return "left"
        if on_right:
            return "right"
        if on_top:
            return "top"
        if on_bottom:
            return "bottom"
        return None

    def minimize_window(self) -> None:
        """Minimize the application window."""
        self.showMinimized()

    def toggle_maximize_window(self) -> None:
        """Toggle between maximized full-workarea view and normal restored geometry."""
        if getattr(self, "_is_maximized_custom", False):
            self.restore_window()
        else:
            self.maximize_window()

    def maximize_window(self) -> None:
        """Maximize the application to the available screen work area."""
        self._normal_geometry = self.geometry()
        self._is_maximized_custom = True
        from PyQt6.QtGui import QGuiApplication
        screen = QGuiApplication.screenAt(self.geometry().center()) or QGuiApplication.primaryScreen()
        if screen:
            avail = screen.availableGeometry()
            self.setGeometry(avail)
        else:
            self.showMaximized()
        if hasattr(self, "btn_maximize"):
            self.btn_maximize.setText("❐")
            self.btn_maximize.setToolTip("Restore application window")

    def restore_window(self) -> None:
        """Restore the application to its normal pre-maximized geometry."""
        self._is_maximized_custom = False
        if getattr(self, "_normal_geometry", None) is not None and not self._normal_geometry.isNull():
            self.setGeometry(self._normal_geometry)
        else:
            self.showNormal()
        if hasattr(self, "btn_maximize"):
            self.btn_maximize.setText("□")
            self.btn_maximize.setToolTip("Maximize application window")

    def _set_manual_input_focus(self, active: bool) -> None:
        """Temporarily allow Win32 focus while typing in the manual input, then restore stealth focus isolation."""
        if _is_windows():
            hwnd = self._native_hwnd()
            user32 = _get_user32()
            if hwnd and user32:
                try:
                    get_long = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
                    set_long = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
                    GWL_EXSTYLE = -20
                    WS_EX_NOACTIVATE = 0x08000000
                    cur = get_long(hwnd, GWL_EXSTYLE)
                    new_style = (cur & ~WS_EX_NOACTIVATE) if active else (cur | WS_EX_NOACTIVATE)
                    if new_style != cur:
                        set_long(hwnd, GWL_EXSTYLE, new_style)
                        user32.SetWindowPos(hwnd, 0, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0004 | 0x0010 | 0x0020)
                    if active and hasattr(user32, "SetForegroundWindow"):
                        user32.SetForegroundWindow(hwnd)
                except Exception as exc:
                    logger.debug("Win32 manual input focus toggle error: %s", exc)
        if active:
            self.txt_manual_question.setFocus()
        else:
            self.txt_manual_question.clearFocus()

    def focus_manual_question_input(self) -> None:
        """Unlock click-through if active and focus the manual question field (Ctrl+Shift+K)."""
        if getattr(self, "_click_through", False):
            self.set_click_through(False)
        self.raise_()
        self._set_manual_input_focus(True)
        self.txt_manual_question.selectAll()

    def _select_concise_pill(self, concise: bool) -> None:
        self.set_concise_mode(concise)
        self.request_toggle_concise.emit(bool(concise))

    def _on_concise_toggled(self, checked: bool) -> None:
        self._select_concise_pill(bool(checked))

    def set_concise_mode(self, concise: bool) -> None:
        if getattr(self, "btn_concise_mode", None) is None:
            return
        c = bool(concise)
        self.btn_concise_mode.blockSignals(True)
        self.btn_concise_mode.setChecked(c)
        self.btn_concise_mode.blockSignals(False)
        if getattr(self, "btn_deep_mode", None) is not None:
            self.btn_deep_mode.blockSignals(True)
            self.btn_deep_mode.setChecked(not c)
            self.btn_deep_mode.blockSignals(False)
        self._apply_style()

    def _toggle_hints_expanded(self) -> None:
        self._hints_expanded = not getattr(self, "_hints_expanded", False)
        self._refresh_hint_label_text()

    def consume_followup_mode(self) -> bool:
        """Return True and reset Follow-up toggle if armed for the incoming question."""
        if getattr(self, "btn_followup", None) is not None and self.btn_followup.isChecked():
            self.btn_followup.blockSignals(True)
            self.btn_followup.setChecked(False)
            self.btn_followup.blockSignals(False)
            return True
        return False

    def adjust_font_size(self, delta: int) -> int:
        cur = int(getattr(self.ui_config, "font_size", 14))
        new_size = max(10, min(22, cur + int(delta)))
        self.ui_config.font_size = new_size
        self._apply_style()
        return new_size

    def copy_latest_answer(self) -> str:
        """Copy current or last completed answer to clipboard."""
        text = (self._current_answer or "").strip()
        if not text and self._conversation_turns:
            text = (self._conversation_turns[-1].get("answer", "") or "").strip()
        cb = QApplication.clipboard()
        if cb is not None and text:
            cb.setText(text)
            self.set_status("Copied to clipboard", "#10B981")
        return text

    def submit_manual_question(self) -> None:
        """Submit the manually typed question and restore focus isolation."""
        text = self.txt_manual_question.text().strip()
        self.txt_manual_question.clear()
        self._set_manual_input_focus(False)
        if text:
            self.request_manual_question.emit(text)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is getattr(self, "txt_manual_question", None):
            if event.type() == QEvent.Type.MouseButtonPress:
                self._set_manual_input_focus(True)
                return False
            if event.type() == QEvent.Type.FocusIn:
                self._apply_style()
                return False
            if event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Escape:
                self._set_manual_input_focus(False)
                self._apply_style()
                return True
            if event.type() == QEvent.Type.FocusOut:
                self._set_manual_input_focus(False)
                self._apply_style()
                return False

        if self._click_through:
            return super().eventFilter(watched, event)

        if event.type() == QEvent.Type.MouseMove:
            local_pos = self.mapFromGlobal(QCursor.pos())
            if self._resize_edge is not None:
                self._handle_resize_move(QCursor.pos())
                return True
            elif not getattr(self, "_is_maximized_custom", False):
                edge = self._get_resize_edge(local_pos)
                if edge and edge in self._CURSOR_MAP:
                    self.setCursor(self._CURSOR_MAP[edge])
                elif not getattr(self, "_is_moving", False):
                    self.unsetCursor()

        elif event.type() == QEvent.Type.MouseButtonPress:
            if event.button() == Qt.MouseButton.LeftButton:
                local_pos = self.mapFromGlobal(QCursor.pos())
                edge = self._get_resize_edge(local_pos)
                if edge is not None:
                    self._start_resize(edge, QCursor.pos())
                    return True

        elif event.type() == QEvent.Type.MouseButtonRelease:
            if event.button() == Qt.MouseButton.LeftButton:
                if self._resize_edge is not None:
                    self._stop_resize()
                    return True

        return super().eventFilter(watched, event)

    def _start_resize(self, edge: str, global_pos: QPoint) -> None:
        self._resize_edge = edge
        self._resize_start_pos = global_pos
        self._resize_start_geo = self.geometry()
        if edge in self._CURSOR_MAP:
            self.setCursor(self._CURSOR_MAP[edge])

    def _handle_resize_move(self, global_pos: QPoint) -> None:
        if not self._resize_edge or self._resize_start_geo.isNull():
            return

        delta = global_pos - self._resize_start_pos
        geo = QRect(self._resize_start_geo)
        min_w = self.minimumWidth() or 340
        min_h = self.minimumHeight() or 220

        # Horizontal resizing
        if "left" in self._resize_edge:
            new_w = max(min_w, geo.width() - delta.x())
            geo.setLeft(geo.right() - new_w + 1)
        elif "right" in self._resize_edge:
            new_w = max(min_w, geo.width() + delta.x())
            geo.setWidth(new_w)

        # Vertical resizing
        if "top" in self._resize_edge:
            new_h = max(min_h, geo.height() - delta.y())
            geo.setTop(geo.bottom() - new_h + 1)
        elif "bottom" in self._resize_edge:
            new_h = max(min_h, geo.height() + delta.y())
            geo.setHeight(new_h)

        self.setGeometry(geo)
        self._update_responsive_layout(geo.width())
        self._sync_feed_geometry()

    def _stop_resize(self) -> None:
        self._resize_edge = None
        self._is_moving = False
        self.unsetCursor()

    # ----------------------------------------------------- Mouse & Dragging
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and not self._click_through:
            edge = self._get_resize_edge(event.pos())
            if edge is not None:
                self._start_resize(edge, event.globalPosition().toPoint())
                event.accept()
                return

            if self._is_pos_in_title_bar(event.globalPosition().toPoint()):
                self._is_moving = True
                self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
                event.accept()
                return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._click_through:
            super().mouseMoveEvent(event)
            return

        if self._resize_edge is not None:
            self._handle_resize_move(event.globalPosition().toPoint())
            event.accept()
            return

        if getattr(self, "_is_moving", False) and (event.buttons() & Qt.MouseButton.LeftButton):
            if getattr(self, "_is_maximized_custom", False):
                self.restore_window()
                self._drag_pos = QPoint(self.width() // 2, 20)
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()
            return

        if not getattr(self, "_is_maximized_custom", False):
            edge = self._get_resize_edge(event.pos())
            if edge and edge in self._CURSOR_MAP:
                self.setCursor(self._CURSOR_MAP[edge])
            else:
                self.unsetCursor()

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            if self._resize_edge is not None:
                self._stop_resize()
                event.accept()
                return
            if getattr(self, "_is_moving", False):
                self._is_moving = False
                event.accept()
                return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        """Double clicking on the title bar toggles maximize / restore."""
        if event.button() == Qt.MouseButton.LeftButton and not self._click_through:
            if self._is_pos_in_title_bar(event.globalPosition().toPoint()):
                self.toggle_maximize_window()
                event.accept()
                return
        super().mouseDoubleClickEvent(event)


# Aliases for flexible imports
UIOverlay = OverlayWindow
markdown_to_styled_html = markdown_to_html

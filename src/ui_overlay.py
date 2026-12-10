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

from PyQt6.QtCore import Qt, QPoint, QRect, QTimer, pyqtSignal, pyqtSlot, QThread, QObject, QUrl, QEvent
from PyQt6.QtGui import QColor, QFont, QPalette, QDesktopServices, QCursor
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

logger = logging.getLogger(__name__)


def markdown_to_html(text: str) -> str:
    """Convert interview markdown into styled HTML for QTextBrowser."""
    if not text:
        return ""

    lines = text.splitlines()
    html_lines: list[str] = []
    in_code = False
    code_buffer: list[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            if in_code:
                html_lines.append(
                    "<pre style='background:#1e1e24;color:#7dd3fc;padding:8px;"
                    "border-radius:5px;font-family:Consolas,monospace;font-size:12px;margin:6px 0;'>"
                    + html.escape("\n".join(code_buffer))
                    + "</pre>"
                )
                code_buffer = []
                in_code = False
            else:
                in_code = True
            continue
        if in_code:
            code_buffer.append(line)
            continue

        # Bullet points
        if re.match(r"^[-*•]\s+", stripped):
            content = re.sub(r"^[-*•]\s+", "", stripped)
            html_lines.append(f"<li style='margin:3px 0;'>{_inline_format(content)}</li>")
            continue
        if stripped == "":
            html_lines.append("")
            continue
        html_lines.append(f"<p style='margin:4px 0;'>{_inline_format(stripped)}</p>")

    if in_code:
        html_lines.append(
            "<pre style='background:#1e1e24;color:#7dd3fc;padding:8px;"
            "border-radius:5px;font-family:Consolas,monospace;font-size:12px;margin:6px 0;'>"
            + html.escape("\n".join(code_buffer))
            + "</pre>"
        )

    body = "\n".join(html_lines)
    # Wrap consecutive <li> in <ul>
    body = re.sub(r"(<li[^>]*>.*?</li>\n?)+", lambda m: f"<ul style='margin:4px 0;padding-left:18px;'>{m.group(0)}</ul>", body)
    return body


def _inline_format(text: str) -> str:
    """Format bold keywords and inline code blocks with distinctive colors."""
    escaped = html.escape(text)

    # Highlight STAR & Technical Questionnaire Keywords
    star_keywords = [
        ("Situation", "#38bdf8"),
        ("Task", "#fbbf24"),
        ("Action", "#34d399"),
        ("Result & Reflection", "#a78bfa"),
        ("Result", "#a78bfa"),
        ("Reflection", "#a78bfa"),
        ("Direct Answer", "#60a5fa"),
        ("Direct Architecture", "#60a5fa"),
        ("Architecture", "#38bdf8"),
        ("Approach", "#38bdf8"),
        ("Complexity", "#f472b6"),
        ("Problem Summary", "#fbbf24"),
        ("Optimal Approach", "#34d399"),
        ("Clean Solution Code", "#a78bfa"),
        ("Key Edge Cases", "#f87171"),
        # Questionnaire & Online Assessment Keywords
        ("Question Detected", "#38bdf8"),
        ("Topic Detected", "#38bdf8"),
        ("Question Type", "#60a5fa"),
        ("Correct Option", "#10b981"),
        ("Correct Options", "#10b981"),
        ("Exact Answer to Enter", "#10b981"),
        ("Exact Answer", "#10b981"),
        ("Confidence", "#a78bfa"),
        ("Why It's Correct", "#34d399"),
        ("Distractor Analysis", "#f87171"),
        ("Option-by-Option Breakdown", "#fbbf24"),
        ("Core Definition", "#38bdf8"),
        ("Key Technical Pillars", "#fbbf24"),
        ("Real-World Example", "#c084fc"),
        ("Rationale", "#fbbf24"),
    ]
    for kw, color in star_keywords:
        kw_esc = html.escape(kw)
        pattern = rf"\*\*{re.escape(kw_esc)}(:?)\*\*"
        repl = rf"<b style='color:{color};font-size:13px;'>{kw_esc}\1</b>"
        escaped = re.sub(pattern, repl, escaped, flags=re.IGNORECASE)

    # Highlight Option letter headers in concise answers: Option A:, Option B:, etc.
    escaped = re.sub(r"^(Option\s+[A-H0-9]+:)", r"<b style='color:#10b981;font-size:13px;'>\1</b>", escaped, flags=re.IGNORECASE)

    # General bold
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b style='color:#f3f4f6;'>\1</b>", escaped)
    # Inline code
    escaped = re.sub(r"`([^`]+)`", r"<code style='background:#27272a;color:#93c5fd;padding:2px 4px;border-radius:3px;'>\1</code>", escaped)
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
    finished = pyqtSignal(int)  # emitted when the window is closed (1 = accepted/saved, 0 = rejected)

    def __init__(self, config: AppConfig, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.config = config
        self.setWindowTitle("Budie - Career Context & AI Model Settings")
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
        self.setMinimumSize(520, 420)
        self.resize(650, 520)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        # (No size grip needed — with the Window flag Windows provides native
        #  resize borders on all edges and corners, like any normal window.)
        self.setStyleSheet(
            "CareerContextDialog { background-color: #18181b; color: #e4e4e7; font-family: Segoe UI, sans-serif; }"
            "QLabel { color: #e4e4e7; font-size: 12px; }"
            "QLineEdit, QPlainTextEdit, QComboBox { background-color: #27272a; color: #f4f4f5; "
            "border: 1px solid #3f3f46; border-radius: 4px; padding: 6px; font-size: 12px; }"
            "QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus { border: 1px solid #3b82f6; }"
            "QPushButton { background-color: #2563eb; color: white; border: none; border-radius: 4px; "
            "padding: 6px 14px; font-weight: bold; font-size: 12px; }"
            "QPushButton:hover { background-color: #1d4ed8; }"
            "QPushButton:disabled { background-color: #3f3f46; color: #71717a; }"
            "QTabWidget::pane { border: 1px solid #3f3f46; background: #18181b; border-radius: 4px; }"
            "QTabBar::tab { background: #27272a; color: #a1a1aa; padding: 8px 16px; margin-right: 2px; border-top-left-radius: 4px; border-top-right-radius: 4px; }"
            "QTabBar::tab:selected { background: #3b82f6; color: white; font-weight: bold; }"
        )
        self._active_workers: list[FileExtractWorker] = []
        self._build_ui()
        self._load_current_values()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        header = QLabel("⚙ Career History Grounding & AI Provider Setup")
        header.setStyleSheet("font-size: 15px; font-weight: bold; color: #60a5fa;")
        layout.addWidget(header)

        tabs = QTabWidget()

        # --- TAB 1: AI Provider & Models ---
        tab_ai = QWidget()
        ai_layout = QVBoxLayout(tab_ai)
        ai_layout.setSpacing(10)

        ai_layout.addWidget(QLabel("<b>Select AI Provider:</b>"))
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
        ai_layout.addWidget(self.combo_provider)

        # Ollama Box
        self.box_ollama = QFrame()
        box_ollama_l = QVBoxLayout(self.box_ollama)
        box_ollama_l.setContentsMargins(8, 8, 8, 8)
        self.box_ollama.setStyleSheet("QFrame { background: #202024; border: 1px solid #333338; border-radius: 6px; }")
        
        lbl_ollama_url = QLabel("Ollama Server URL:")
        self.txt_ollama_url = QLineEdit("http://localhost:11434")
        box_ollama_l.addWidget(lbl_ollama_url)
        box_ollama_l.addWidget(self.txt_ollama_url)

        lbl_ollama_model = QLabel("Local Text Model:")
        ollama_model_row = QHBoxLayout()
        self.combo_ollama_model = QComboBox()
        self.combo_ollama_model.setEditable(True)
        self.btn_refresh_ollama = QPushButton("🔄 Refresh Local Models")
        self.btn_refresh_ollama.clicked.connect(self._probe_ollama_models)
        ollama_model_row.addWidget(self.combo_ollama_model, 1)
        ollama_model_row.addWidget(self.btn_refresh_ollama)
        box_ollama_l.addWidget(lbl_ollama_model)
        box_ollama_l.addLayout(ollama_model_row)

        ai_layout.addWidget(self.box_ollama)

        # Cloud Box (OpenRouter / Groq / OpenAI / Anthropic / OpenCode)
        self.box_cloud = QFrame()
        box_cloud_l = QVBoxLayout(self.box_cloud)
        box_cloud_l.setContentsMargins(8, 8, 8, 8)
        self.box_cloud.setStyleSheet("QFrame { background: #202024; border: 1px solid #333338; border-radius: 6px; }")

        key_header_row = QHBoxLayout()
        self.lbl_cloud_key = QLabel("API Key:")
        self.btn_get_free_key = QPushButton("🔑 Get Free Key")
        self.btn_get_free_key.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_get_free_key.setStyleSheet(
            "QPushButton { background: #2563eb; color: white; border: none; border-radius: 3px; padding: 2px 8px; font-size: 10px; font-weight: bold; } "
            "QPushButton:hover { background: #1d4ed8; }"
        )
        self.btn_get_free_key.clicked.connect(self._open_key_signup_url)
        key_header_row.addWidget(self.lbl_cloud_key)
        key_header_row.addStretch()
        key_header_row.addWidget(self.btn_get_free_key)
        box_cloud_l.addLayout(key_header_row)

        self.txt_cloud_key = QLineEdit()
        self.txt_cloud_key.setEchoMode(QLineEdit.EchoMode.Password)
        box_cloud_l.addWidget(self.txt_cloud_key)

        lbl_presets = QLabel("Recommended / Free Models:")
        self.combo_cloud_presets = QComboBox()
        self.combo_cloud_presets.currentIndexChanged.connect(self._on_preset_model_selected)
        box_cloud_l.addWidget(lbl_presets)
        box_cloud_l.addWidget(self.combo_cloud_presets)

        self.lbl_cloud_model = QLabel("Model Name / ID:")
        self.txt_cloud_model = QLineEdit()
        box_cloud_l.addWidget(self.lbl_cloud_model)
        box_cloud_l.addWidget(self.txt_cloud_model)

        self.lbl_cloud_base = QLabel("Base URL (optional):")
        self.txt_cloud_base = QLineEdit()
        box_cloud_l.addWidget(self.lbl_cloud_base)
        box_cloud_l.addWidget(self.txt_cloud_base)

        self.lbl_cloud_tip = QLabel("")
        self.lbl_cloud_tip.setStyleSheet("color: #94a3b8; font-size: 10px; padding: 2px 0;")
        self.lbl_cloud_tip.setWordWrap(True)
        box_cloud_l.addWidget(self.lbl_cloud_tip)

        ai_layout.addWidget(self.box_cloud)
        ai_layout.addStretch()
        tabs.addTab(tab_ai, "AI Model Provider")

        # --- TAB 2: Resume Context ---
        tab_resume = QWidget()
        res_layout = QVBoxLayout(tab_resume)
        res_layout.setSpacing(6)

        res_header = QHBoxLayout()
        lbl_res_desc = QLabel("Candidate Career History (Grounds all STAR answers):")
        self.btn_load_resume = QPushButton("📁 Load File (PDF/DOCX/TXT)")
        self.btn_load_resume.setToolTip("Click to browse or drag & drop a PDF, DOCX, TXT, or MD resume directly into the box below")
        self.btn_load_resume.clicked.connect(self._browse_resume_file)
        res_header.addWidget(lbl_res_desc)
        res_header.addStretch()
        res_header.addWidget(self.btn_load_resume)
        res_layout.addLayout(res_header)

        self.txt_resume = DropPlainTextEdit(
            "Paste your resume here, or drag & drop a .pdf/.docx/.txt file here..."
        )
        self.txt_resume.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.txt_resume.file_dropped.connect(lambda p: self._start_file_extraction(p, "resume"))
        res_layout.addWidget(self.txt_resume)
        tabs.addTab(tab_resume, "Candidate Resume")

        # --- TAB 3: Job Description ---
        tab_job = QWidget()
        job_layout = QVBoxLayout(tab_job)
        job_layout.setSpacing(6)

        job_header = QHBoxLayout()
        lbl_job_desc = QLabel("Target Job Description / Role Expectations:")
        self.btn_load_job = QPushButton("📁 Load File (PDF/DOCX/TXT)")
        self.btn_load_job.setToolTip("Click to browse or drag & drop a job description file")
        self.btn_load_job.clicked.connect(self._browse_job_file)
        job_header.addWidget(lbl_job_desc)
        job_header.addStretch()
        job_header.addWidget(self.btn_load_job)
        job_layout.addLayout(job_header)

        self.txt_job = DropPlainTextEdit(
            "Paste the target job description or role requirements here, or drag & drop a file here..."
        )
        self.txt_job.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.txt_job.file_dropped.connect(lambda p: self._start_file_extraction(p, "job"))
        job_layout.addWidget(self.txt_job)
        tabs.addTab(tab_job, "Target Job")

        # --- TAB 4: Audio Capture Device ---
        tab_audio = QWidget()
        aud_layout = QVBoxLayout(tab_audio)
        aud_layout.setSpacing(10)

        aud_intro = QLabel(
            "🎧 Capture audio from speakers, headphones, or any connected output device.\n"
            "Budie analyzes ongoing calls, videos, and media and generates STAR answers."
        )
        aud_intro.setStyleSheet("color: #94a3b8; font-size: 11px; padding: 4px;")
        aud_intro.setWordWrap(True)
        aud_layout.addWidget(aud_intro)

        aud_layout.addWidget(QLabel("<b>Audio Output Device to Capture:</b>"))
        aud_device_row = QHBoxLayout()
        self.combo_audio_device = QComboBox()
        self.combo_audio_device.setEditable(True)
        self.btn_refresh_audio = QPushButton("🔄 Refresh Devices")
        self.btn_refresh_audio.clicked.connect(self._refresh_audio_devices)
        aud_device_row.addWidget(self.combo_audio_device, 1)
        aud_device_row.addWidget(self.btn_refresh_audio)
        aud_layout.addLayout(aud_device_row)

        aud_note = QLabel(
            "Leave empty to auto-select the default speaker. "
            "Loopback capture records what you hear (calls, videos, meetings)."
        )
        aud_note.setStyleSheet("color: #71717a; font-size: 10px;")
        aud_note.setWordWrap(True)
        aud_layout.addWidget(aud_note)

        # VAD sensitivity
        aud_layout.addWidget(QLabel("<b>Voice Sensitivity (RMS threshold):</b>"))
        vad_row = QHBoxLayout()
        self.slider_vad = QSlider(Qt.Orientation.Horizontal)
        self.slider_vad.setRange(1, 100)  # mapped to 0.001..0.100
        self.lbl_vad_value = QLabel("0.015")
        self.lbl_vad_value.setMinimumWidth(55)
        self.lbl_vad_value.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.slider_vad.valueChanged.connect(
            lambda v: self.lbl_vad_value.setText(f"{v / 1000:.3f}")
        )
        vad_row.addWidget(self.slider_vad, 1)
        vad_row.addWidget(self.lbl_vad_value)
        aud_layout.addLayout(vad_row)
        vad_hint = QLabel("Lower = more sensitive (picks up quiet speech). Higher = ignores background noise.")
        vad_hint.setStyleSheet("color: #71717a; font-size: 10px;")
        aud_layout.addWidget(vad_hint)

        # Silence duration
        aud_layout.addWidget(QLabel("<b>Silence before answering (seconds):</b>"))
        self.spin_silence = QDoubleSpinBox()
        self.spin_silence.setRange(0.5, 10.0)
        self.spin_silence.setSingleStep(0.1)
        self.spin_silence.setDecimals(1)
        self.spin_silence.setSuffix(" s")
        self.spin_silence.setValue(1.2)
        aud_layout.addWidget(self.spin_silence)
        sil_hint = QLabel("How long the interviewer must pause before Budie generates an answer.")
        sil_hint.setStyleSheet("color: #71717a; font-size: 10px;")
        aud_layout.addWidget(sil_hint)

        aud_layout.addStretch()
        tabs.addTab(tab_audio, "🎧 Audio Device")

        # --- TAB 5: Target Window (for screen solving) ---
        tab_win = QWidget()
        win_layout = QVBoxLayout(tab_win)
        win_layout.setSpacing(10)

        win_intro = QLabel(
            "🎯 Select a specific application window to analyze (e.g. an online test, "
            "quiz, or coding platform). Budie will capture only that window "
            "instead of the whole screen."
        )
        win_intro.setStyleSheet("color: #94a3b8; font-size: 11px; padding: 4px;")
        win_intro.setWordWrap(True)
        win_layout.addWidget(win_intro)

        win_layout.addWidget(QLabel("<b>Application Window:</b>"))
        win_row = QHBoxLayout()
        self.combo_window = QComboBox()
        self.combo_window.setEditable(True)
        self.btn_refresh_windows = QPushButton("🔄 Refresh Windows")
        self.btn_refresh_windows.clicked.connect(self._refresh_windows)
        win_row.addWidget(self.combo_window, 1)
        win_row.addWidget(self.btn_refresh_windows)
        win_layout.addLayout(win_row)

        win_hint = QLabel(
            "Leave empty to capture the full screen. Type a partial window title "
            "to match it dynamically (e.g. 'Chrome', 'LeetCode', 'Test')."
        )
        win_hint.setStyleSheet("color: #71717a; font-size: 10px;")
        win_hint.setWordWrap(True)
        win_layout.addWidget(win_hint)

        # Solver mode
        win_layout.addWidget(QLabel("<b>Question Solver Mode:</b>"))
        self.combo_solver_mode = QComboBox()
        self.combo_solver_mode.addItem("Auto-Detect (MCQ, Single Option, Topic Brief, or Code)", "auto")
        self.combo_solver_mode.addItem("Multiple Choice Questions (MCQ / Single Option)", "mcq")
        self.combo_solver_mode.addItem("Brief on Particular Topic / Short Note", "brief")
        self.combo_solver_mode.addItem("Single Short Answer / Fill in Blanks", "single")
        self.combo_solver_mode.addItem("Coding / Algorithm Challenge", "coding")
        win_layout.addWidget(self.combo_solver_mode)

        # Auto-answer options
        win_layout.addWidget(QLabel("<b>Answer Behaviour:</b>"))
        self.chk_concise = QCheckBox("Return concise answer only (no verbose analysis)")
        self.chk_concise.setStyleSheet("QCheckBox { color: #e4e4e7; font-size: 12px; }")
        self.chk_concise.setToolTip(
            "When enabled, the AI returns only the correct answer (e.g. just the option letter for MCQ) "
            "instead of a full explanation with distractor analysis."
        )
        win_layout.addWidget(self.chk_concise)

        self.chk_auto_click = QCheckBox("Auto-click correct MCQ option in the target window")
        self.chk_auto_click.setStyleSheet("QCheckBox { color: #e4e4e7; font-size: 12px; }")
        self.chk_auto_click.setToolTip(
            "When enabled, after determining the correct answer Budie will automatically move the mouse "
            "and click the correct option in the test window. Use with caution."
        )
        win_layout.addWidget(self.chk_auto_click)

        win_layout.addStretch()
        tabs.addTab(tab_win, "🎯 Target Window")

        layout.addWidget(tabs, 1)

        # Buttons
        btn_bar = QHBoxLayout()
        self.lbl_status = QLabel("")
        self.lbl_status.setStyleSheet("color: #10b981; font-size: 11px;")
        btn_save = QPushButton("💾 Save & Activate Context")
        btn_save.clicked.connect(self._save_and_close)
        btn_cancel = QPushButton("Cancel")
        btn_cancel.setStyleSheet("background-color: #3f3f46; color: white;")
        btn_cancel.clicked.connect(self.close)

        btn_bar.addWidget(self.lbl_status)
        btn_bar.addStretch()
        btn_bar.addWidget(btn_cancel)
        btn_bar.addWidget(btn_save)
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
                self.lbl_cloud_key.setText("Groq API Key (GROQ_API_KEY):")
                self.txt_cloud_key.setText(self.config.groq_api_key)
                self.btn_get_free_key.setText("🔑 Get Free Groq Key")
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
                self.lbl_cloud_tip.setText("💡 Groq delivers 300+ tokens/sec with sub-second answers. Free tier includes 14,400 requests/day at console.groq.com.")

            elif index == 2:  # OpenAI
                self.lbl_cloud_key.setText("OpenAI / Compatible API Key:")
                self.txt_cloud_key.setText(self.config.openai_api_key)
                self.btn_get_free_key.setText("🔑 Get OpenAI Key")
                self.btn_get_free_key.show()
                openai_models = ["gpt-4o-mini", "gpt-4o", "o3-mini"]
                self.combo_cloud_presets.addItems(openai_models)
                self.txt_cloud_model.setText(self.config.llm.text_model if "openai" in self.config.active_provider else openai_models[0])
                self.lbl_cloud_base.show()
                self.txt_cloud_base.show()
                self.txt_cloud_base.setText(self.config.llm.base_url or "https://api.openai.com/v1")
                self.lbl_cloud_tip.setText("💡 Connect official OpenAI API or any local OpenAI-compatible endpoint.")

            elif index == 3:  # Anthropic
                self.lbl_cloud_key.setText("Anthropic API Key:")
                self.txt_cloud_key.setText(self.config.anthropic_api_key)
                self.btn_get_free_key.setText("🔑 Get Anthropic Key")
                self.btn_get_free_key.show()
                claude_models = ["claude-3-5-sonnet-20241022", "claude-3-5-haiku-20241022"]
                self.combo_cloud_presets.addItems(claude_models)
                self.txt_cloud_model.setText(self.config.llm.text_model if "anthropic" in self.config.active_provider else claude_models[0])
                self.lbl_cloud_base.hide()
                self.txt_cloud_base.hide()
                self.lbl_cloud_tip.setText("💡 Claude 3.5 Sonnet provides unmatched reasoning for complex system design & coding.")

            elif index == 4:  # OpenRouter (FREE models)
                self.lbl_cloud_key.setText("OpenRouter API Key (FREE):")
                self.txt_cloud_key.setText(getattr(self.config, "openrouter_api_key", ""))
                self.btn_get_free_key.setText("🔑 Get Free OpenRouter Key")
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
                self.lbl_cloud_tip.setText("💡 Free models have ':free' suffix and cost $0.00. Free key at openrouter.ai/keys (no credit card needed).")

            elif index == 5:  # OpenCode / HuggingFace
                self.lbl_cloud_key.setText("API Key / HF Token (optional):")
                self.txt_cloud_key.setText(getattr(self.config, "openrouter_api_key", "") or self.config.openai_api_key)
                self.btn_get_free_key.setText("🔑 Open HuggingFace")
                self.btn_get_free_key.show()
                hf_models = ["meta-llama/Llama-3.2-3B-Instruct", "Qwen/Qwen2.5-Coder-7B-Instruct"]
                self.combo_cloud_presets.addItems(hf_models)
                self.txt_cloud_model.setText(self.config.llm.text_model if "opencode" in self.config.active_provider else hf_models[0])
                self.lbl_cloud_base.show()
                self.txt_cloud_base.show()
                self.txt_cloud_base.setText(self.config.llm.base_url if "opencode" in self.config.active_provider else "https://api-inference.huggingface.co/v1")
                self.lbl_cloud_tip.setText("💡 Connect any free OpenAI-compatible server: HuggingFace Serverless, OpenCode, LM Studio, vLLM, or LocalAI.")

            elif index == 6:  # Ornith (ngrok / custom OpenAI-compatible endpoint)
                self.lbl_cloud_key.setText("API Key (optional — ngrok/local endpoints usually need none):")
                self.txt_cloud_key.setText(self.config.openai_api_key or "")
                self.btn_get_free_key.setText("🔑 Ornith Info")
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
                    "💡 Ornith runs on an OpenAI-compatible endpoint (e.g. ngrok tunnel to a local GPU). "
                    "Pre-filled with the default Ornith-1.5-35B-A3B model and ngrok URL."
                )

            elif index == 7:  # NVIDIA NIM
                self.lbl_cloud_key.setText("NVIDIA API Key (NVIDIA_API_KEY):")
                self.txt_cloud_key.setText(getattr(self.config, "nvidia_api_key", ""))
                self.btn_get_free_key.setText("🔑 Get NVIDIA Key")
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
                    "💡 NVIDIA NIM provides ultra-high performance enterprise models. Get API key from build.nvidia.com."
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
            self.lbl_status.setText(f"✓ Connected to Ollama ({len(models)} model(s) found)")
        else:
            self.combo_ollama_model.addItems(["qwen2.5-coder:latest", "llama3.2:latest", "mistral:latest"])
            self.lbl_status.setText("Note: Ollama offline or no models found (check localhost:11434)")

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
        self.lbl_status.setText(f"⏳ Extracting text from {fname}...")
        self.lbl_status.setStyleSheet("color: #60a5fa; font-size: 11px;")

        if target == "resume":
            self.btn_load_resume.setEnabled(False)
            self.btn_load_resume.setText("⏳ Extracting...")
        else:
            self.btn_load_job.setEnabled(False)
            self.btn_load_job.setText("⏳ Extracting...")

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
            self.btn_load_resume.setText("📁 Load File (PDF/DOCX/TXT)")
        else:
            self.txt_job.setPlainText(content)
            self.btn_load_job.setEnabled(True)
            self.btn_load_job.setText("📁 Load File (PDF/DOCX/TXT)")
        self.lbl_status.setText(f"✓ Loaded {filename} ({len(content):,} chars)")
        self.lbl_status.setStyleSheet("color: #10b981; font-size: 11px;")

    def _on_extract_error(self, target: str, error_msg: str, filename: str) -> None:
        if target == "resume":
            self.btn_load_resume.setEnabled(True)
            self.btn_load_resume.setText("📁 Load File (PDF/DOCX/TXT)")
        else:
            self.btn_load_job.setEnabled(True)
            self.btn_load_job.setText("📁 Load File (PDF/DOCX/TXT)")
        self.lbl_status.setText(f"⚠ {error_msg}")
        self.lbl_status.setStyleSheet("color: #ef4444; font-size: 11px;")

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

        self._finished_emitted = True
        self.finished.emit(1)
        self.close()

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

    def __init__(self, store, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.store = store
        self.setWindowTitle("Budie — Saved Conversation History")
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowMaximizeButtonHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.resize(780, 520)
        self.setStyleSheet(
            "QDialog { background: #141418; color: #e4e4e7; }"
            "QListWidget { background: #1c1c22; color: #e4e4e7; border: 1px solid #3f3f46; border-radius: 6px; padding: 4px; }"
            "QListWidget::item:selected { background: #312e81; color: white; border-radius: 4px; }"
            "QTextBrowser { background: #18181d; color: #e4e4e7; border: 1px solid #3f3f46; border-radius: 6px; padding: 8px; }"
            "QLineEdit { background: #1c1c22; color: #f4f4f5; border: 1px solid #3f3f46; border-radius: 4px; padding: 6px 8px; }"
            "QPushButton { background: #27272a; color: #e4e4e7; border: 1px solid #3f3f46; border-radius: 5px; padding: 6px 12px; font-weight: bold; }"
            "QPushButton:hover { background: #3f3f46; }"
        )
        self._current_turns: list = []
        self._build_ui()
        self._refresh_sessions()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        top_row = QHBoxLayout()
        self.txt_search = QLineEdit()
        self.txt_search.setPlaceholderText("🔍 Search all saved questions, answers, or ServiceNowDocs...")
        self.txt_search.textChanged.connect(self._on_search_changed)
        top_row.addWidget(self.txt_search, 1)

        btn_refresh = QPushButton("↻ Refresh")
        btn_refresh.clicked.connect(self._refresh_sessions)
        top_row.addWidget(btn_refresh)
        layout.addLayout(top_row)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.session_list = QListWidget()
        self.session_list.setMinimumWidth(230)
        self.session_list.currentRowChanged.connect(self._on_session_selected)
        splitter.addWidget(self.session_list)

        self.detail_view = QTextBrowser()
        self.detail_view.setOpenExternalLinks(False)
        splitter.addWidget(self.detail_view)
        splitter.setSizes([250, 520])
        layout.addWidget(splitter, 1)

        btn_row = QHBoxLayout()
        self.btn_load_overlay = QPushButton("📥 Load into Overlay")
        self.btn_load_overlay.setStyleSheet(
            "QPushButton { background: #4f46e5; color: white; border: none; border-radius: 5px; padding: 6px 14px; font-weight: bold; }"
            "QPushButton:hover { background: #4338ca; }"
        )
        self.btn_load_overlay.clicked.connect(self._load_selected_into_overlay)

        self.btn_copy = QPushButton("📋 Copy Markdown")
        self.btn_copy.clicked.connect(self._copy_markdown)

        self.btn_delete = QPushButton("🗑 Delete Session")
        self.btn_delete.setStyleSheet(
            "QPushButton { background: #3f1d24; color: #fca5a5; border: 1px solid #7f1d1d; border-radius: 5px; padding: 6px 12px; font-weight: bold; }"
            "QPushButton:hover { background: #991b1b; color: white; }"
        )
        self.btn_delete.clicked.connect(self._delete_selected)

        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.close)

        btn_row.addWidget(self.btn_load_overlay)
        btn_row.addWidget(self.btn_copy)
        btn_row.addWidget(self.btn_delete)
        btn_row.addStretch()
        btn_row.addWidget(btn_close)
        layout.addLayout(btn_row)

    def _refresh_sessions(self) -> None:
        self.session_list.clear()
        if self.store is None:
            return
        sessions = self.store.list_sessions(limit=50)
        for sess in sessions:
            label = f"{sess['title'][:45]}\n({sess['turn_count']} Q&A · {sess['updated_at']})"
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, sess["id"])
            self.session_list.addItem(item)
        if self.session_list.count() > 0:
            self.session_list.setCurrentRow(0)
        else:
            self._current_turns = []
            self.detail_view.setHtml("<div style='color:#9ca3af;padding:12px;'>No conversation history saved yet.</div>")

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
        parts = []
        if heading:
            parts.append(f"<div style='color:#38bdf8;font-weight:bold;margin-bottom:8px;'>{html.escape(heading)}</div>")
        for idx, t in enumerate(turns, start=1):
            src = getattr(t, "source_type", "call")
            badge = "✍️ Manual" if src == "manual" else ("📞 Call" if src == "call" else "📝 Test")
            ts = html.escape(getattr(t, "created_at", ""))
            parts.append(
                f"<div style='margin-bottom:12px;padding:8px 10px;background:rgba(255,255,255,0.03);"
                f"border-left:3px solid #6366f1;border-radius:5px;'>"
                f"<div style='color:#9ca3af;font-size:10px;margin-bottom:3px;'>#{idx} · {badge} · {ts}</div>"
                f"<div style='color:#818cf8;font-weight:bold;font-size:13px;margin-bottom:5px;'>Q: {html.escape(t.question)}</div>"
            )
            parts.append(f"{markdown_to_html(t.answer)}</div>")
        if not parts:
            parts.append("<div style='color:#9ca3af;padding:12px;'>No matching turns found.</div>")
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
        self._refresh_sessions()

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


class OverlayWindow(QMainWindow):
    """The main frameless, stealth overlay window."""

    request_context_dialog = pyqtSignal()
    request_history_dialog = pyqtSignal()
    request_analyze_media = pyqtSignal()
    request_screen_solve = pyqtSignal()
    request_manual_question = pyqtSignal(str)
    history_cleared = pyqtSignal()

    def __init__(self, ui_config: UIConfig, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.ui_config = ui_config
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
        self.setMinimumSize(380, 200)

        # Toggle states for periodic features
        self._analyze_call_active = False
        self._analyze_test_active = False
        self._compact_mode = False
        self._last_resume_text = ""
        self._conversation_turns: list[dict] = []
        self._current_question: str = ""
        self._current_doc_context: str = ""
        self._current_answer: str = ""
        self._current_source_type: str = "call"
        self._current_timestamp: str = ""
        self._active_turn_committed: bool = False
        self._build_ui()
        self._apply_window_flags()
        self._apply_style()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        self.setMouseTracking(True)
        central.setMouseTracking(True)
        central.installEventFilter(self)

        root = QVBoxLayout(central)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # --- Title / Status bar ---
        self.title_bar_widget = QWidget()
        self.title_bar_widget.setObjectName("titleBarWidget")
        title_bar = QHBoxLayout(self.title_bar_widget)
        title_bar.setContentsMargins(0, 0, 0, 0)
        title_bar.setSpacing(6)

        self.title_label = QLabel("Budie")
        title_font = QFont()
        title_font.setPointSize(11)
        title_font.setBold(True)
        self.title_label.setFont(title_font)
        self.title_label.setStyleSheet(f"color: {self.ui_config.accent_color};")

        self.status_dot = QLabel("●")
        self.status_dot.setStyleSheet("color: #22c55e;")
        self.status_label = QLabel("Listening")
        self.status_label.setStyleSheet("color: #9ca3af; font-size: 11px;")

        self.mode_label = QLabel("MOCK")
        self.mode_label.setStyleSheet(
            "color: #f59e0b; font-size: 10px; padding: 2px 6px; "
            "background: rgba(245,158,11,0.15); border-radius: 3px; font-weight: bold;"
        )

        # Analyze Media / Call button (toggleable)
        self.btn_analyze = QPushButton("🎧 Analyze Call")
        self.btn_analyze.setCheckable(True)
        self.btn_analyze.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_analyze.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_analyze.setStyleSheet(
            "QPushButton { background: #1e293b; color: #38bdf8; border: 1px solid #0284c7; "
            "border-radius: 4px; padding: 2px 8px; font-size: 10px; font-weight: bold; } "
            "QPushButton:hover { background: #0284c7; color: white; }"
            "QPushButton:checked { background: #0284c7; color: white; border-color: #38bdf8; }"
        )
        self.btn_analyze.clicked.connect(self.request_analyze_media.emit)
        self.btn_analyze.setToolTip("Toggle: Analyze ongoing call or media audio playing on speakers (Ctrl+Shift+M)")

        # Analyze Test / Questionnaire window button (toggleable)
        self.btn_solve = QPushButton("📝 Analyze Test")
        self.btn_solve.setCheckable(True)
        self.btn_solve.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_solve.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_solve.setStyleSheet(
            "QPushButton { background: #1e293b; color: #a78bfa; border: 1px solid #7c3aed; "
            "border-radius: 4px; padding: 2px 8px; font-size: 10px; font-weight: bold; } "
            "QPushButton:hover { background: #7c3aed; color: white; }"
            "QPushButton:checked { background: #7c3aed; color: white; border-color: #c4b5fd; }"
        )
        self.btn_solve.clicked.connect(self.request_screen_solve.emit)
        self.btn_solve.setToolTip(
            "Toggle: Capture and analyze ongoing test/questionnaire window (MCQ, single answer, brief topic) (Ctrl+Shift+S)"
        )

        # Stealth status badge (clickable toggle)
        self.stealth_badge = QLabel("🛡 Stealth ON")
        self.stealth_badge.setCursor(Qt.CursorShape.PointingHandCursor)
        self.stealth_badge.setStyleSheet(
            "color: #10b981; font-size: 10px; padding: 2px 6px; "
            "background: rgba(16,185,129,0.12); border-radius: 3px; font-weight: bold;"
        )
        self.stealth_badge.setToolTip(
            "🛡 Stealth & Anti-Tracking Protection Active:\n"
            "• Screen Share Invisible: Excluded from Zoom, Teams, Meet, Discord, WebRTC, and proctoring screenshots.\n"
            "• Focus Protected: Clicking or dragging never steals focus, preventing test tab-switch warnings.\n"
            "• Taskbar Isolated: Hidden from Windows Taskbar and Alt+Tab.\n"
            "Click to toggle stealth mode ON/OFF."
        )
        self.stealth_badge.mousePressEvent = self._on_stealth_badge_clicked

        # Click-Through button (toggleable)
        self.btn_click_through = QPushButton("🖱️ Click-Thru")
        self.btn_click_through.setCheckable(True)
        self.btn_click_through.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_click_through.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_click_through.setStyleSheet(
            "QPushButton { background: #27272a; color: #a1a1aa; border: 1px solid #3f3f46; "
            "border-radius: 4px; padding: 2px 8px; font-size: 10px; } "
            "QPushButton:hover { background: #3b82f6; color: white; }"
        )
        self.btn_click_through.clicked.connect(self.toggle_click_through)
        self.btn_click_through.setToolTip(
            "Toggle: Mouse clicks pass directly through to the window underneath (Ctrl+Shift+X)"
        )

        # Clear current conversation list button
        self.btn_clear = QPushButton("🧹 Clear")
        self.btn_clear.setObjectName("btnClear")
        self.btn_clear.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_clear.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_clear.setStyleSheet(
            "QPushButton { background: #27272a; color: #a1a1aa; border: 1px solid #3f3f46; "
            "border-radius: 4px; padding: 2px 8px; font-size: 10px; } "
            "QPushButton:hover { background: #ef4444; color: white; border-color: #dc2626; }"
        )
        self.btn_clear.setToolTip("Clear current displayed list of questions & answers (keeps DB archive) (Ctrl+Shift+C)")
        self.btn_clear.clicked.connect(self.clear)

        # Context button
        self.btn_settings = QPushButton("⚙ Resume & AI")
        self.btn_settings.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_settings.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_settings.setStyleSheet(
            "QPushButton { background: #27272a; color: #a1a1aa; border: 1px solid #3f3f46; "
            "border-radius: 4px; padding: 2px 8px; font-size: 10px; } "
            "QPushButton:hover { background: #3b82f6; color: white; }"
        )
        self.btn_settings.clicked.connect(self.request_context_dialog.emit)

        # History database viewer button
        self.btn_history = QPushButton("📜 History")
        self.btn_history.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_history.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_history.setStyleSheet(
            "QPushButton { background: #27272a; color: #a1a1aa; border: 1px solid #3f3f46; "
            "border-radius: 4px; padding: 2px 8px; font-size: 10px; } "
            "QPushButton:hover { background: #3b82f6; color: white; }"
        )
        self.btn_history.setToolTip("Open saved conversation history database (sessions, Q&A search, export)")
        self.btn_history.clicked.connect(self.request_history_dialog.emit)

        # Resume context indicator
        self.resume_label = QLabel("📄 No resume")
        self.resume_label.setStyleSheet(
            "color: #94a3b8; font-size: 10px; padding: 2px 8px; "
            "background: rgba(148,163,184,0.10); border-radius: 3px;"
        )
        self.resume_label.setToolTip("Active candidate resume grounding context")

        # Window control buttons: Minimize, Maximize / Restore, Close
        # Minimize and Maximize are placed on the left side of Close
        self.btn_minimize = QPushButton("-")
        self.btn_minimize.setObjectName("btnMinimize")
        self.btn_minimize.setFixedSize(20, 20)
        self.btn_minimize.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_minimize.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_minimize.setStyleSheet(
            "QPushButton { background: #27272a; color: #a1a1aa; border: none; border-radius: 3px; font-size: 11px; font-weight: bold; } "
            "QPushButton:hover { background: #3f3f46; color: white; }"
        )
        self.btn_minimize.setToolTip("Minimize application (Ctrl+Shift+H to toggle/restore)")
        self.btn_minimize.clicked.connect(self.minimize_window)

        self.btn_maximize = QPushButton("□")
        self.btn_maximize.setObjectName("btnMaximize")
        self.btn_maximize.setFixedSize(20, 20)
        self.btn_maximize.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_maximize.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_maximize.setStyleSheet(
            "QPushButton { background: #27272a; color: #a1a1aa; border: none; border-radius: 3px; font-size: 11px; } "
            "QPushButton:hover { background: #3f3f46; color: white; }"
        )
        self.btn_maximize.setToolTip("Maximize / Restore application window")
        self.btn_maximize.clicked.connect(self.toggle_maximize_window)

        self.btn_close = QPushButton("✕")
        self.btn_close.setObjectName("btnClose")
        self.btn_close.setFixedSize(20, 20)
        self.btn_close.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_close.setStyleSheet(
            "QPushButton { background: #27272a; color: #ef4444; border: none; border-radius: 3px; font-size: 11px; } "
            "QPushButton:hover { background: #dc2626; color: white; }"
        )
        self.btn_close.setToolTip("Close application")
        self.btn_close.clicked.connect(self.close)

        title_bar.addWidget(self.title_label)
        title_bar.addWidget(self.status_dot)
        title_bar.addWidget(self.status_label)
        title_bar.addStretch()
        title_bar.addWidget(self.stealth_badge)
        title_bar.addWidget(self.resume_label)
        title_bar.addWidget(self.mode_label)
        title_bar.addWidget(self.btn_analyze)
        title_bar.addWidget(self.btn_solve)
        title_bar.addWidget(self.btn_click_through)
        title_bar.addWidget(self.btn_clear)
        title_bar.addWidget(self.btn_history)
        title_bar.addWidget(self.btn_settings)
        title_bar.addWidget(self.btn_minimize)
        title_bar.addWidget(self.btn_maximize)
        title_bar.addWidget(self.btn_close)
        root.addWidget(self.title_bar_widget)
        self.title_bar_widget.installEventFilter(self)

        # --- Live transcript caption ---
        self.caption_label = QLabel("Awaiting interviewer speech...")
        self.caption_label.setWordWrap(True)
        self.caption_label.setStyleSheet(
            f"color: {self.ui_config.text_color}; font-size: {self.ui_config.font_size - 1}px; "
            "background: rgba(255,255,255,0.04); padding: 8px 10px; border-radius: 6px; "
            "border-left: 3px solid " + self.ui_config.accent_color + ";"
        )
        root.addWidget(self.caption_label)

        # --- Answer pane (markdown, scrollable) ---
        self.answer_view = QTextBrowser()
        self.answer_view.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.answer_view.setOpenExternalLinks(False)
        self.answer_view.setStyleSheet(
            f"background: rgba(0,0,0,0.0); color: {self.ui_config.text_color}; "
            f"font-size: {self.ui_config.font_size}px; border: none;"
        )
        self.answer_view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        scroll = QScrollArea()
        scroll.setWidget(self.answer_view)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("background: transparent; border: none;")
        root.addWidget(scroll, 1)

        # --- Manual Question Input Bar ---
        manual_bar = QHBoxLayout()
        manual_bar.setContentsMargins(0, 0, 0, 0)
        manual_bar.setSpacing(6)
        self.txt_manual_question = QLineEdit()
        self.txt_manual_question.setPlaceholderText("✍️ Type a question manually and press Enter...")
        self.txt_manual_question.setClearButtonEnabled(True)
        self.txt_manual_question.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.txt_manual_question.setStyleSheet(
            f"QLineEdit {{ background: rgba(255,255,255,0.06); color: {self.ui_config.text_color}; "
            "border: 1px solid #374151; border-radius: 5px; padding: 5px 8px; font-size: 12px; }} "
            f"QLineEdit:focus {{ border-color: {self.ui_config.accent_color}; background: rgba(255,255,255,0.09); }}"
        )
        self.txt_manual_question.returnPressed.connect(self.submit_manual_question)
        self.txt_manual_question.installEventFilter(self)

        self.btn_ask_manual = QPushButton("Ask")
        self.btn_ask_manual.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_ask_manual.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_ask_manual.setToolTip("Submit manual question (also checks ServiceNowDocs first)")
        self.btn_ask_manual.setStyleSheet(
            f"QPushButton {{ background: {self.ui_config.accent_color}; color: white; border: none; "
            "border-radius: 5px; padding: 5px 12px; font-size: 11px; font-weight: bold; } "
            "QPushButton:hover { background: #6366f1; }"
        )
        self.btn_ask_manual.clicked.connect(self.submit_manual_question)

        manual_bar.addWidget(self.txt_manual_question, 1)
        manual_bar.addWidget(self.btn_ask_manual)
        root.addLayout(manual_bar)

        # --- Hotkey hint footer ---
        self.hint_label = QLabel(
            "Ctrl+Shift+Space: answer · Ctrl+Shift+S: analyze test · Ctrl+Shift+M: analyze call · "
            "Ctrl+Shift+P: settings · Ctrl+Shift+C: clear · Ctrl+Shift+X: click-through"
        )
        self.hint_label.setStyleSheet("color: #6b7280; font-size: 9px;")
        self.hint_label.setWordWrap(True)
        root.addWidget(self.hint_label)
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

    def _apply_style(self) -> None:
        self.setStyleSheet(
            f"QMainWindow, QWidget {{ background-color: {self.ui_config.background_color}; }}"
            f"QScrollBar:vertical {{ background: transparent; width: 6px; }}"
            f"QScrollBar::handle:vertical {{ background: #374151; border-radius: 3px; }}"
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

    def _update_responsive_layout(self, width: Optional[int] = None) -> None:
        """Dynamically adapt action buttons between icon-based and text-based for responsive design."""
        if width is None:
            width = self.width()

        # Breakpoint: <= 520px switches action buttons to clean icon-based mode
        compact = width <= 520
        self._compact_mode = compact

        pad = "2px 4px" if compact else "2px 8px"
        fsize = "11px" if compact else "10px"

        # 1. Analyze Call button
        if getattr(self, "btn_analyze", None) is not None:
            if self._analyze_call_active:
                self.btn_analyze.setText("🟢 🎧" if compact else "🟢 Call Analysis (ON)")
                self.btn_analyze.setStyleSheet(
                    "QPushButton { background: #0c4a6e; color: #38bdf8; border: 1px solid #0284c7; "
                    f"border-radius: 4px; padding: {pad}; font-size: {fsize}; font-weight: bold; }} "
                    "QPushButton:hover { background: #0284c7; color: white; }"
                )
            else:
                if compact:
                    call_text = "🎧"
                else:
                    call_text = "🎧 Analyze Call (OFF)" if getattr(self, "_last_call_toggle_state", None) is False else "🎧 Analyze Call"
                self.btn_analyze.setText(call_text)
                self.btn_analyze.setStyleSheet(
                    "QPushButton { background: #1e293b; color: #94a3b8; border: 1px solid #475569; "
                    f"border-radius: 4px; padding: {pad}; font-size: {fsize}; font-weight: bold; }} "
                    "QPushButton:hover { background: #334155; color: white; }"
                )

        # 2. Analyze Test button
        if getattr(self, "btn_solve", None) is not None:
            if self._analyze_test_active:
                self.btn_solve.setText("🟢 📝" if compact else "🟢 Test Analysis (ON)")
                self.btn_solve.setStyleSheet(
                    "QPushButton { background: #5b21b6; color: #c4b5fd; border: 1px solid #8b5cf6; "
                    f"border-radius: 4px; padding: {pad}; font-size: {fsize}; font-weight: bold; }} "
                    "QPushButton:hover { background: #7c3aed; color: white; }"
                )
            else:
                self.btn_solve.setText("📝" if compact else "📝 Analyze Test")
                self.btn_solve.setStyleSheet(
                    "QPushButton { background: #1e293b; color: #a78bfa; border: 1px solid #7c3aed; "
                    f"border-radius: 4px; padding: {pad}; font-size: {fsize}; font-weight: bold; }} "
                    "QPushButton:hover { background: #7c3aed; color: white; }"
                )

        # 3. Click-Through button
        if getattr(self, "btn_click_through", None) is not None:
            if self._click_through:
                self.btn_click_through.setText("🖱️" if compact else "🖱️ Click-Thru (ON)")
                self.btn_click_through.setStyleSheet(
                    "QPushButton { background: #b45309; color: white; border: 1px solid #f59e0b; "
                    f"border-radius: 4px; padding: {pad}; font-size: {fsize}; font-weight: bold; }} "
                    "QPushButton:hover { background: #d97706; color: white; }"
                )
            else:
                self.btn_click_through.setText("🖱️" if compact else "🖱️ Click-Thru")
                self.btn_click_through.setStyleSheet(
                    "QPushButton { background: #27272a; color: #a1a1aa; border: 1px solid #3f3f46; "
                    f"border-radius: 4px; padding: {pad}; font-size: {fsize}; }} "
                    "QPushButton:hover { background: #3b82f6; color: white; }"
                )

        # 4. Clear, History & Settings buttons
        if getattr(self, "btn_clear", None) is not None:
            self.btn_clear.setText("🧹" if compact else "🧹 Clear")
            self.btn_clear.setStyleSheet(
                "QPushButton { background: #27272a; color: #a1a1aa; border: 1px solid #3f3f46; "
                f"border-radius: 4px; padding: {pad}; font-size: {fsize}; }} "
                "QPushButton:hover { background: #ef4444; color: white; border-color: #dc2626; }"
            )
        if getattr(self, "btn_history", None) is not None:
            self.btn_history.setText("📜" if compact else "📜 History")
            self.btn_history.setStyleSheet(
                "QPushButton { background: #27272a; color: #a1a1aa; border: 1px solid #3f3f46; "
                f"border-radius: 4px; padding: {pad}; font-size: {fsize}; }} "
                "QPushButton:hover { background: #3b82f6; color: white; }"
            )
        if getattr(self, "btn_settings", None) is not None:
            self.btn_settings.setText("⚙" if compact else "⚙ Resume & AI")
            self.btn_settings.setStyleSheet(
                "QPushButton { background: #27272a; color: #a1a1aa; border: 1px solid #3f3f46; "
                f"border-radius: 4px; padding: {pad}; font-size: {fsize}; }} "
                "QPushButton:hover { background: #3b82f6; color: white; }"
            )

        # Auxiliary header items: stealth badge, resume label, status label, mode label
        if getattr(self, "stealth_badge", None) is not None:
            if compact:
                self.stealth_badge.setText("🛡" if width <= 460 else ("🛡 ON" if getattr(self, "_stealth_active", True) else "🛡 OFF"))
            else:
                self.stealth_badge.setText("🛡 Stealth ON" if getattr(self, "_stealth_active", True) else "🛡 Stealth OFF")

        if getattr(self, "resume_label", None) is not None:
            if compact:
                if width <= 420:
                    self.resume_label.hide()
                else:
                    self.resume_label.show()
                    self.resume_label.setText("📄")
            else:
                self.resume_label.show()
                self._refresh_resume_label_text()

        if getattr(self, "status_label", None) is not None:
            if compact and width <= 440:
                self.status_label.hide()
            else:
                self.status_label.show()

        if getattr(self, "mode_label", None) is not None:
            if compact and width <= 460:
                self.mode_label.hide()
            else:
                self.mode_label.show()

    # ----------------------------------------------------------- State API
    def set_resume_context(self, summary: str) -> None:
        """Update the resume context indicator shown in the title bar."""
        self._last_resume_text = (summary or "").strip()
        self._refresh_resume_label_text()

    def _refresh_resume_label_text(self) -> None:
        text = getattr(self, "_last_resume_text", "")
        if getattr(self, "_compact_mode", False):
            self.resume_label.setText("📄")
            tip = f"Active resume: {text}" if text else "No resume loaded. Click ⚙ to add one."
            self.resume_label.setToolTip(tip)
            return

        if not text or text.lower() == "no resume loaded":
            self.resume_label.setText("📄 No resume")
            self.resume_label.setStyleSheet(
                "color: #94a3b8; font-size: 10px; padding: 2px 8px; "
                "background: rgba(148,163,184,0.10); border-radius: 3px;"
            )
            self.resume_label.setToolTip("No resume loaded. Click ⚙ Resume & AI to add one.")
        else:
            display = text if len(text) <= 32 else text[:29] + "..."
            self.resume_label.setText(f"📄 {display}")
            self.resume_label.setStyleSheet(
                "color: #34d399; font-size: 10px; padding: 2px 8px; "
                "background: rgba(52,211,153,0.12); border-radius: 3px; font-weight: bold;"
            )
            self.resume_label.setToolTip(f"Active resume: {text}")

    def set_mode(self, is_mock: bool, provider_name: str = "MOCK", model_name: str = "") -> None:
        if is_mock or provider_name.upper() == "MOCK":
            self.mode_label.setText("MOCK")
            self.mode_label.setStyleSheet(
                "color: #f59e0b; font-size: 10px; padding: 2px 6px; "
                "background: rgba(245,158,11,0.15); border-radius: 3px; font-weight: bold;"
            )
        else:
            tag = f"{provider_name.upper()}"
            if model_name:
                short_m = model_name.split(":")[0]
                tag = f"{provider_name.upper()}:{short_m}"
            self.mode_label.setText(tag[:16])
            self.mode_label.setStyleSheet(
                "color: #22c55e; font-size: 10px; padding: 2px 6px; "
                "background: rgba(34,197,94,0.15); border-radius: 3px; font-weight: bold;"
            )

    def set_status(self, text: str, color: str = "#22c55e") -> None:
        self.status_label.setText(text)
        self.status_dot.setStyleSheet(f"color: {color};")

    def set_partial_transcript(self, text: str) -> None:
        if text:
            self.caption_label.setText(f"🎙 {html.escape(text)}")
        else:
            self.caption_label.setText("Awaiting interviewer speech...")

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
        badge = "✍️ Manual" if source_type == "manual" else ("📞 Call" if source_type == "call" else "📝 Test")
        ts_str = f" · {html.escape(timestamp)}" if timestamp else ""
        bg = "rgba(255,255,255,0.025)" if is_archived else "rgba(79,70,229,0.06)"
        border_col = "#3f3f46" if is_archived else accent
        q_color = "#a5b4fc" if is_archived else accent
        parts = [
            f"<div style='background:{bg};border-left:3px solid {border_col};"
            f"border-radius:6px;padding:8px 10px;margin-bottom:10px;'>"
        ]
        parts.append(
            f"<div style='color:#9ca3af;font-size:10px;font-weight:bold;margin-bottom:3px;'>"
            f"#{index} · {badge}{ts_str}</div>"
        )
        if question:
            q_disp = self._clean_q_display(question)
            parts.append(
                f"<div style='color:{q_color};font-weight:bold;font-size:13px;line-height:1.4;"
                f"margin-bottom:5px;word-break:break-word;'>Q: {html.escape(q_disp)}</div>"
                f"<hr style='border:none;border-top:1px solid #374151;margin:5px 0;'>"
            )
        if error_banner:
            parts.append(error_banner)
        if answer:
            parts.append(markdown_to_html(answer))
        elif placeholder:
            parts.append(
                f"<div style='color:#9ca3af;font-size:12px;font-style:italic;padding:4px 0;'>"
                f"{placeholder}</div>"
            )
        parts.append("</div>")
        return "".join(parts)

    def _render_answer_html(
        self,
        placeholder: str = "",
        error_banner: str = "",
        scroll_to_active: bool = False,
    ) -> None:
        accent = getattr(self.ui_config, "accent_color", "#4F46E5")
        scrollbar = self.answer_view.verticalScrollBar()
        prev_val = scrollbar.value()

        parts: list[str] = []
        # 1. Render all archived conversation turns in chronological list order
        for idx, turn in enumerate(self._conversation_turns, start=1):
            parts.append(
                self._render_turn_block(
                    index=idx,
                    question=turn.get("question", ""),
                    doc_context=turn.get("doc_context", ""),
                    answer=turn.get("answer", ""),
                    source_type=turn.get("source_type", "call"),
                    timestamp=turn.get("timestamp", ""),
                    accent=accent,
                    is_archived=True,
                )
            )

        # 2. Render active / live-streaming Q&A at the bottom
        has_active = bool(self._current_question or self._current_answer or self._current_doc_context or error_banner)
        if has_active:
            active_idx = len(self._conversation_turns) + 1
            parts.append("<a name='active_turn'></a>")
            parts.append(
                self._render_turn_block(
                    index=active_idx,
                    question=self._current_question,
                    doc_context=self._current_doc_context,
                    answer=self._current_answer,
                    source_type=getattr(self, "_current_source_type", "call"),
                    timestamp=getattr(self, "_current_timestamp", ""),
                    accent=accent,
                    is_archived=False,
                    placeholder=placeholder,
                    error_banner=error_banner,
                )
            )

        self.answer_view.setUpdatesEnabled(False)
        try:
            self.answer_view.setHtml("".join(parts))
            if scroll_to_active and has_active:
                if self._conversation_turns:
                    self.answer_view.scrollToAnchor("active_turn")
                else:
                    scrollbar.setValue(0)
            else:
                scrollbar.setValue(min(prev_val, scrollbar.maximum()))
        finally:
            self.answer_view.setUpdatesEnabled(True)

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
        sb = self.answer_view.verticalScrollBar()
        sb.setValue(sb.maximum())

    def append_answer_token(self, token: str) -> None:
        self._active_turn_committed = False
        self._current_answer += token
        self._render_answer_html()

    def set_answer(self, text: str) -> None:
        self._active_turn_committed = False
        self._current_answer = text
        self._render_answer_html()

    def set_answer_error(self, error_msg: str, fallback_text: str = "") -> None:
        warn_html = (
            f"<div style='background:rgba(239,68,68,0.15);border:1px solid rgba(239,68,68,0.4);border-radius:4px;padding:6px 8px;margin:6px 0;color:#fca5a5;font-size:11px;'>"
            f"⚠️ <b>AI Status:</b> {html.escape(error_msg)}</div>"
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
        self.caption_label.setText("Awaiting interviewer speech...")
        self.answer_view.clear()
        self.history_cleared.emit()

    def set_answer_header(self, question: str, source_type: str = "call") -> None:
        clean_new = question.strip()
        # Preserve previous answered turn cleanly in the scrollable conversation list
        if self._current_question and self._current_answer:
            self._commit_active_turn()
        self._pending_tokens = 0
        self._active_turn_committed = False
        self._current_question = clean_new
        self._current_doc_context = ""
        self._current_answer = ""
        self._current_source_type = source_type
        self._current_timestamp = datetime.now().strftime("%H:%M:%S")
        self._render_answer_html(
            placeholder="⏳ Generating answer...",
            scroll_to_active=True,
        )

    def set_doc_context(self, doc_preview: str) -> None:
        """Store retrieved doc context internally for grounding without cluttering the displayed answer."""
        self._current_doc_context = (doc_preview or "").strip()
        if not self._current_answer:
            self._render_answer_html(placeholder="⏳ Generating concise answer...")

    # ----------------------------------------------------- Feature toggles
    def set_analyze_call_active(self, active: bool) -> None:
        """Toggle the Analyze Call button visual state and styling (does not emit the signal)."""
        self._analyze_call_active = bool(active)
        self._last_call_toggle_state = self._analyze_call_active
        self.btn_analyze.blockSignals(True)
        self.btn_analyze.setChecked(self._analyze_call_active)
        self.btn_analyze.blockSignals(False)
        self._update_responsive_layout()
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
            self.set_status("Click-Thru ON (Hover header / Ctrl+Shift+X to disable)", "#3b82f6")
        else:
            self.set_status("Listening", "#22c55e")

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
            if event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Escape:
                self._set_manual_input_focus(False)
                return True
            if event.type() == QEvent.Type.FocusOut:
                self._set_manual_input_focus(False)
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
        min_w = self.minimumWidth() or 380
        min_h = self.minimumHeight() or 200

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

"""AI-powered mock interview practice suite.

Provides a resizable, non-modal practice workspace that:

* Generates realistic, role/JD/skill-specific interview questions with the
  user's configured AI provider (reusing :class:`~src.llm_engine.LLMWorker`).
* Accepts answers typed directly or spoken via the microphone — the full
  transcript is inserted into the editable answer box for review before submit.
* Scores every answer, returns structured feedback, and shows a resume-grounded
  model STAR answer.
* Produces a final performance report that can be exported to Markdown.
* Persists each practised Q&A into the shared conversation history database.
"""

from __future__ import annotations

import html
import json
import logging
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np
from PyQt6.QtCore import Qt, QSize, QTimer, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

try:
    import soundcard as sc
except Exception:  # pragma: no cover - optional hardware dependency
    sc = None

try:
    from .config_loader import AppConfig
    from .conversation_store import ConversationStore
    from .llm_engine import ConversationHistory, LLMWorker
    from .transcriber import WhisperModel, transcribe_float_audio
    from .ui_overlay import (
        TACTICAL_THEMES,
        DropPlainTextEdit,
        _make_svg_icon,
        extract_text_from_file,
        markdown_to_html,
    )
except ImportError:  # pragma: no cover - direct script execution
    from src.config_loader import AppConfig
    from src.conversation_store import ConversationStore
    from src.llm_engine import ConversationHistory, LLMWorker
    from src.transcriber import WhisperModel, transcribe_float_audio
    from src.ui_overlay import (
        TACTICAL_THEMES,
        DropPlainTextEdit,
        _make_svg_icon,
        extract_text_from_file,
        markdown_to_html,
    )

logger = logging.getLogger(__name__)

_ROLE_PACE_SR = 16000


# --------------------------------------------------------------------------- prompts

def build_question_prompt(
    area: str,
    role: str,
    job_description: str,
    count: int,
    difficulty: str,
    resume_text: str = "",
) -> tuple[str, str]:
    """Return (system, user) prompts that ask the model for a JSON question list."""
    system = (
        "You are a senior technical interviewer and hiring manager who designs "
        "realistic, role-specific interview questions that probe hands-on depth, "
        "problem solving, and genuine experience. "
        "Respond with ONLY a JSON array of question strings — no prose, no markdown fences."
    )
    user = (
        f"Target role: {role or 'Software Engineer'}\n"
        f"Area / skills / tech stack: {area or 'General software engineering'}\n"
        f"Difficulty level: {difficulty}\n"
    )
    if job_description:
        user += f"Job description:\n{job_description[:2000]}\n"
    if resume_text:
        user += f"Candidate resume excerpt (tailor questions to their background):\n{resume_text[:1800]}\n"
    user += (
        f"\nGenerate exactly {count} distinct, high-quality interview questions for this role. "
        "Mix behavioral (STAR) questions with role-specific technical/domain questions. "
        "Return ONLY a JSON array of strings."
    )
    return system, user


def build_evaluation_prompt(
    question: str,
    answer: str,
    role: str,
    resume_text: str = "",
) -> tuple[str, str]:
    """Return (system, user) prompts that ask the model to score one answer."""
    system = (
        "You are an expert interview coach. You evaluate candidate answers "
        "objectively and constructively. Respond with ONLY a JSON object — "
        "no prose, no markdown fences."
    )
    user = (
        f"Role: {role or 'Software Engineer'}\n"
        f"Interview question: {question}\n\n"
        f"Candidate answer:\n{answer}\n\n"
    )
    if resume_text:
        user += f"Candidate background (resume excerpt):\n{resume_text[:2500]}\n\n"
    user += (
        "Evaluate the answer and return a JSON object with EXACTLY these keys:\n"
        '- "score": integer 0-100 (overall answer quality),\n'
        '- "strengths": short string describing what the candidate did well,\n'
        '- "improvements": short string with specific, actionable improvements,\n'
        '- "model_answer": a strong example answer using the STAR method, '
        "grounded in the candidate's real experience. Return ONLY the JSON object."
    )
    return system, user


def build_report_prompt(records: List[dict], role: str) -> tuple[str, str]:
    """Return (system, user) prompts that ask the model for a final report."""
    system = (
        "You are an expert interview coach writing a concise, encouraging, and "
        "actionable post-interview performance report in Markdown."
    )
    lines = [f"Role interviewed for: {role or 'Software Engineer'}", ""]
    for idx, rec in enumerate(records, start=1):
        score = rec.get("score")
        lines.append(f"Q{idx}: {rec.get('question', '')}")
        lines.append(f"Candidate answer: {rec.get('answer', '')}")
        lines.append(f"Score: {score if score is not None else 'n/a'}")
        if rec.get("improvements"):
            lines.append(f"Coach note: {rec['improvements']}")
        lines.append("")
    user = (
        "\n".join(lines)
        + "\nWrite a Markdown report with these sections:\n"
        "## Overall Assessment (include an overall score out of 100 and one-line verdict)\n"
        "## Strengths\n## Areas to Improve\n## Recommended Practice Plan\n"
        "Be specific, reference the questions, and keep it under 450 words."
    )
    return system, user


# --------------------------------------------------------------------------- parsing

def _strip_fences(text: str) -> str:
    clean = (text or "").strip()
    if clean.startswith("```"):
        clean = re.sub(r"^```[a-zA-Z0-9]*\s*", "", clean)
        clean = re.sub(r"```\s*$", "", clean).strip()
    return clean


def parse_question_list(text: str, count: int) -> List[str]:
    """Extract a list of questions from model output, tolerating prose and fences."""
    clean = _strip_fences(text)
    match = re.search(r"\[[\s\S]*\]", clean)
    if match:
        try:
            data = json.loads(match.group(0))
            questions: List[str] = []
            for item in data:
                if isinstance(item, dict):
                    item = item.get("question") or item.get("q") or ""
                q = str(item).strip()
                if q:
                    questions.append(q)
            if questions:
                return questions[:count]
        except Exception:
            pass

    # Fallback: numbered / bulleted lines.
    questions = []
    for line in clean.splitlines():
        stripped = re.sub(r"^\s*(?:\d+[\.\)\:\-]\s*|[-*•]\s*)", "", line).strip().strip('"')
        if len(stripped) < 8:
            continue
        if stripped.lower().startswith(("here are", "certainly", "sure", "of course", "```")):
            continue
        questions.append(stripped)
    return questions[:count]


def _coerce_score(value) -> Optional[int]:
    """Normalise a score expressed on a 0-1, 0-10, or 0-100 scale to 0-100."""
    if value is None:
        return None
    raw = str(value).lower()
    match = re.search(r"\d+(?:\.\d+)?", raw)
    if not match:
        return None
    num = float(match.group(0))
    if "/10" in raw or "out of 10" in raw:
        num = num / 10.0 * 100.0
    elif "/100" in raw:
        num = num / 100.0 * 100.0
    elif num <= 1.0:
        num = num * 100.0
    elif num <= 10.0:
        num = num * 10.0
    return int(round(max(0.0, min(100.0, num))))


def _score_from_text(text: str) -> Optional[int]:
    match = re.search(
        r"(?:score|rating|overall)[^\d]{0,12}(\d{1,3}(?:\.\d+)?)(?:\s*/\s*(\d{1,3}))?",
        text,
        re.IGNORECASE,
    )
    if match:
        token = f"{match.group(1)}/{match.group(2)}" if match.group(2) else match.group(1)
        return _coerce_score(token)
    match = re.search(r"(\d{1,3})\s*(?:/|out of)\s*100", text, re.IGNORECASE)
    if match:
        return _coerce_score(match.group(0))
    return None


def parse_evaluation(text: str) -> dict:
    """Parse the coach evaluation into a structured dict."""
    raw = _strip_fences(text)
    obj = None
    match = re.search(r"\{[\s\S]*\}", raw)
    if match:
        try:
            obj = json.loads(match.group(0))
        except Exception:
            obj = None

    if isinstance(obj, dict):
        score = _coerce_score(obj.get("score", obj.get("rating", obj.get("overall"))))
        strengths = str(obj.get("strengths") or obj.get("strength") or "").strip()
        improvements = str(
            obj.get("improvements") or obj.get("improvement") or obj.get("weaknesses") or ""
        ).strip()
        model_answer = str(
            obj.get("model_answer") or obj.get("ideal_answer") or obj.get("sample_answer") or ""
        ).strip()
        if not model_answer and not strengths and not improvements:
            model_answer = raw
        return {
            "score": score,
            "strengths": strengths,
            "improvements": improvements,
            "model_answer": model_answer,
            "raw": raw,
        }

    return {
        "score": _score_from_text(raw),
        "strengths": "",
        "improvements": "",
        "model_answer": raw,
        "raw": raw,
    }


def default_questions(area: str, role: str, count: int) -> List[str]:
    """Offline fallback question bank when the model output cannot be parsed."""
    subject = role or area or "this role"
    domain = area or "your technical domain"
    base = [
        f"Tell me about yourself and why you are a strong fit for the {subject} position.",
        f"Walk me through the most technically challenging project in {domain} and your specific contribution.",
        "Describe a time you disagreed with a teammate or stakeholder. How did you resolve it?",
        f"How would you design a scalable, highly available system relevant to {domain}?",
        "Tell me about a significant failure or production incident you owned. What did you learn?",
        f"Which tools and technologies in {domain} are you strongest in, and how do you keep them current?",
        "Describe a situation where you had to make an important decision with incomplete information.",
        "How do you prioritise and manage competing deadlines under pressure?",
    ]
    questions: List[str] = []
    idx = 0
    while len(questions) < max(1, count):
        questions.append(base[idx % len(base)])
        idx += 1
    return questions[: max(1, count)]


# --------------------------------------------------------------------------- workers

class MicRecorderWorker(threading.Thread):
    """Capture microphone audio for voice answers until :meth:`stop` is called."""

    def __init__(
        self,
        sample_rate: int = _ROLE_PACE_SR,
        frame_duration: float = 0.15,
        device_name: Optional[str] = None,
    ) -> None:
        super().__init__(name="MicRecorderWorker", daemon=True)
        self.sample_rate = sample_rate
        self.frame_duration = frame_duration
        self.device_name = device_name
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._frames: List[np.ndarray] = []
        self.available = sc is not None

    def stop(self) -> None:
        self._stop_event.set()

    def get_audio(self) -> np.ndarray:
        with self._lock:
            if not self._frames:
                return np.zeros(0, dtype=np.float32)
            return np.concatenate(self._frames)

    def run(self) -> None:  # pragma: no cover - hardware-dependent
        if sc is None:
            return
        frames = max(256, int(self.sample_rate * self.frame_duration))
        try:
            mic = None
            if self.device_name:
                try:
                    mic = sc.get_microphone(id=str(self.device_name))
                except Exception:
                    mic = None
            if mic is None:
                mic = sc.default_microphone()
            if mic is None:
                logger.warning("Mock interview: no microphone available for voice answers.")
                return
            with mic.recorder(samplerate=self.sample_rate, channels=1) as recorder:
                while not self._stop_event.is_set():
                    data = recorder.record(numframes=frames)
                    arr = np.asarray(data, dtype=np.float32)
                    if arr.ndim > 1:
                        arr = arr.mean(axis=1)
                    with self._lock:
                        self._frames.append(arr.copy())
        except Exception as exc:
            logger.warning("Mock interview microphone capture failed: %s", exc)


class _TranscribeJob(QThread):
    """Transcribe a captured audio buffer off the GUI thread."""

    finished_text = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, audio: np.ndarray, model_name: str = "base", parent=None) -> None:
        super().__init__(parent)
        self.audio = audio
        self.model_name = model_name or "base"

    def run(self) -> None:
        try:
            text = transcribe_float_audio(self.audio, model_name=self.model_name)
            self.finished_text.emit(text or "")
        except Exception as exc:  # pragma: no cover - hardware/model dependent
            logger.warning("Mock interview transcription failed: %s", exc)
            self.failed.emit(str(exc))


# --------------------------------------------------------------------------- dialog

class MockInterviewDialog(QWidget):
    """Practice interviews for any area, skill set, role, or job description."""

    theme_changed = pyqtSignal(str)
    finished = pyqtSignal(int)

    _TAG = "MockInterviewDialog"

    def __init__(
        self,
        config: AppConfig,
        store: Optional[ConversationStore] = None,
        parent: Optional[QWidget] = None,
        theme: Optional[str] = None,
    ) -> None:
        super().__init__(parent)
        self.config = config
        self.store = store
        cfg_theme = str(getattr(getattr(config, "ui", None), "theme", "light") or "light").lower().strip()
        self._theme = "dark" if (theme or cfg_theme) == "dark" else "light"

        self.setWindowTitle("Budie · AI Mock Interview")
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowMaximizeButtonHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)
        self.setMinimumSize(460, 420)
        self.resize(720, 620)
        self.setSizePolicy(self.sizePolicy().horizontalPolicy(), self.sizePolicy().verticalPolicy())

        # State
        self._questions: List[str] = []
        self._index = 0
        self._records: List[dict] = []
        self._session_id: Optional[int] = None
        self._expected_count = 5
        self._role = ""
        self._area = ""
        self._llm_worker: Optional[LLMWorker] = None
        self._mic: Optional[MicRecorderWorker] = None
        self._transcribe_job: Optional[_TranscribeJob] = None
        self._recording = False
        self._rec_seconds = 0
        self._closed = False
        self._report_markdown = ""
        self._last_feedback: Optional[dict] = None

        self._rec_timer = QTimer(self)
        self._rec_timer.setInterval(1000)
        self._rec_timer.timeout.connect(self._on_rec_tick)

        self._build_ui()
        self.apply_theme(self._theme)
        self._update_responsive_layout(self.width())

    # --------------------------------------------------------------- theme
    def _theme_tokens(self) -> dict:
        return TACTICAL_THEMES["dark" if getattr(self, "_theme", "light") == "dark" else "light"]

    def toggle_theme(self) -> str:
        nxt = "dark" if self._theme == "light" else "light"
        self.apply_theme(nxt)
        self.theme_changed.emit(self._theme)
        return self._theme

    def apply_theme(self, theme_name: str) -> str:
        self._theme = "dark" if str(theme_name).lower().strip() == "dark" else "light"
        is_dark = self._theme == "dark"
        t = self._theme_tokens()

        self.setStyleSheet(
            f"{self._TAG} {{ background-color: {t['surface']}; color: {t['on_surface']}; "
            "font-family: 'Inter', 'Segoe UI', sans-serif; }}"
            f"QWidget {{ color: {t['on_surface']}; font-family: 'Inter', 'Segoe UI', sans-serif; }}"
            f"QLabel {{ color: {t['on_surface']}; background: transparent; border: none; }}"
            f"QLabel#miTitle {{ color: {t['on_surface']}; font-size: 15px; font-weight: 700; }}"
            f"QLabel#miSubtitle {{ color: {t['on_surface_variant']}; font-size: 11px; }}"
            f"QLabel#sectionTitle {{ color: {t['on_surface']}; font-size: 12px; font-weight: 600; }}"
            f"QLabel#mutedHint {{ color: {t['on_surface_variant']}; font-size: 11px; }}"
            f"QLabel#miQuestion {{ color: {t['on_surface']}; font-size: 15px; font-weight: 600; }}"
            f"QFrame#miCard {{ background-color: {t['surface_card']}; border: 1px solid {t['outline_variant']}; border-radius: 10px; }}"
            f"QFrame#miBanner {{ background-color: {t['primary_container']}; border: 1px solid {t['outline_variant']}; border-radius: 8px; }}"
            f"QLabel#miBannerText {{ color: {t['on_primary_container']}; font-size: 11px; }}"
            f"QLineEdit, QPlainTextEdit, QComboBox, QSpinBox {{ background-color: {t['surface_low']}; color: {t['on_surface']}; "
            f"border: 1px solid {t['outline_variant']}; border-radius: 8px; padding: 6px 10px; font-size: 12px; "
            f"selection-background-color: {t['primary']}; }}"
            f"QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QSpinBox:focus {{ border: 1.5px solid {t['accent']}; background-color: {t['surface_card']}; }}"
            f"QComboBox::drop-down {{ border: none; width: 22px; }}"
            f"QComboBox QAbstractItemView {{ background-color: {t['surface_card']}; color: {t['on_surface']}; "
            f"border: 1px solid {t['outline_variant']}; selection-background-color: {t['primary_container']}; selection-color: {t['on_primary_container']}; }}"
            f"QCheckBox {{ color: {t['on_surface']}; font-size: 12px; spacing: 8px; }}"
            f"QCheckBox::indicator {{ width: 16px; height: 16px; border-radius: 4px; border: 1.5px solid {t['outline']}; background: {t['surface_low']}; }}"
            f"QCheckBox::indicator:checked {{ background: {t['primary']}; border: 1.5px solid {t['primary']}; }}"
            f"QTextBrowser {{ background: {t['surface']}; color: {t['on_surface']}; "
            f"border: 1px solid {t['outline_variant']}; border-radius: 10px; padding: 10px; }}"
            f"QScrollArea {{ border: none; background: transparent; }}"
            f"QScrollBar:vertical {{ background: transparent; width: 6px; margin: 2px 0; }}"
            f"QScrollBar::handle:vertical {{ background: {t['surface_highest']}; border-radius: 3px; min-height: 24px; }}"
            f"QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; }}"
        )

        self._primary_btn_css = (
            f"QPushButton {{ background: {t['primary']}; color: {t['on_primary']}; border: none; "
            "border-radius: 8px; padding: 8px 16px; font-size: 12px; font-weight: 600; } "
            "QPushButton:hover { background: #4338CA; } "
            f"QPushButton:disabled {{ background: {t['surface_high']}; color: {t['on_surface_variant']}; }}"
        )
        self._secondary_btn_css = (
            f"QPushButton {{ background: {t['surface_card']}; color: {t['on_surface']}; "
            f"border: 1px solid {t['outline_variant']}; border-radius: 8px; padding: 7px 14px; font-size: 12px; font-weight: 500; }} "
            f"QPushButton:hover {{ background: {t['surface_low']}; border-color: {t['outline']}; }} "
            f"QPushButton:disabled {{ color: {t['on_surface_variant']}; }}"
        )
        self._danger_record_css = (
            f"QPushButton {{ background: {t['danger_container']}; color: {t['on_danger_container']}; "
            f"border: 1px solid {t['accent_danger']}; border-radius: 8px; padding: 7px 14px; font-size: 12px; font-weight: 600; }} "
            f"QPushButton:hover {{ background: {t['accent_danger']}; color: #FFFFFF; }}"
        )

        if getattr(self, "lbl_report", None) is not None and self._report_markdown:
            self._render_report(self._report_markdown)
        if self._last_feedback is not None:
            self._render_feedback(self._last_feedback)

        for btn in (getattr(self, "btn_start", None), getattr(self, "btn_submit", None)):
            if btn is not None:
                btn.setStyleSheet(self._primary_btn_css)
        for btn in (
            getattr(self, "btn_next", None),
            getattr(self, "btn_export", None),
            getattr(self, "btn_restart", None),
            getattr(self, "btn_close_report", None),
        ):
            if btn is not None:
                btn.setStyleSheet(self._secondary_btn_css)
        if getattr(self, "btn_theme", None) is not None:
            self.btn_theme.setIcon(_make_svg_icon("sun" if is_dark else "moon", t["on_surface_variant"], 14))
            self.btn_theme.setIconSize(QSize(14, 14))
            self.btn_theme.setStyleSheet(self._secondary_btn_css)
        if getattr(self, "btn_record", None) is not None:
            self._style_record_button()
        if getattr(self, "btn_close", None) is not None:
            self.btn_close.setStyleSheet(self._secondary_btn_css)
        if getattr(self, "btn_start", None) is not None:
            self.btn_start.setIcon(_make_svg_icon("zap", "#FFFFFF", 14))
            self.btn_start.setIconSize(QSize(14, 14))
        if getattr(self, "btn_submit", None) is not None:
            self.btn_submit.setIcon(_make_svg_icon("send", "#FFFFFF", 13))
            self.btn_submit.setIconSize(QSize(13, 13))
        if getattr(self, "btn_export", None) is not None:
            self.btn_export.setIcon(_make_svg_icon("download", t["on_surface_variant"], 13))
            self.btn_export.setIconSize(QSize(13, 13))
        if getattr(self, "btn_restart", None) is not None:
            self.btn_restart.setIcon(_make_svg_icon("refresh", t["on_surface_variant"], 13))
            self.btn_restart.setIconSize(QSize(13, 13))

        self._apply_card_styles()
        return self._theme

    def _apply_card_styles(self) -> None:
        t = self._theme_tokens()
        if getattr(self, "question_card", None) is not None:
            self.question_card.setStyleSheet(
                f"QFrame#miCard {{ background: {t['surface_card']}; border: 1px solid {t['outline_variant']}; "
                f"border-left: 3px solid {t['accent']}; border-radius: 10px; }}"
            )

    # --------------------------------------------------------------- ui build
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # Header
        header = QHBoxLayout()
        header.setSpacing(8)
        self.brand_dot = QLabel("●")
        self.lbl_title = QLabel("Budie · AI Mock Interview")
        self.lbl_title.setObjectName("miTitle")
        self.btn_theme = QPushButton("")
        self.btn_theme.setFixedSize(28, 26)
        self.btn_theme.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_theme.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_theme.setToolTip("Toggle Light / Dark theme")
        self.btn_theme.clicked.connect(self.toggle_theme)
        self.btn_close = QPushButton("Close")
        self.btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_close.clicked.connect(self.close)
        header.addWidget(self.brand_dot)
        header.addWidget(self.lbl_title)
        header.addStretch()
        header.addWidget(self.btn_theme)
        header.addWidget(self.btn_close)
        root.addLayout(header)

        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_setup_page())
        self.stack.addWidget(self._build_interview_page())
        self.stack.addWidget(self._build_report_page())
        root.addWidget(self.stack, 1)

        self.lbl_status = QLabel("")
        self.lbl_status.setObjectName("mutedHint")
        self.lbl_status.setWordWrap(True)
        root.addWidget(self.lbl_status)

        # Prefill from career context
        try:
            jd = getattr(self.config, "job_description_text", "") or ""
            if jd and not jd.startswith("Senior Software Engineer role"):
                self.txt_jd.setPlainText(jd)
        except Exception:
            pass

    def _build_setup_page(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        scroll.setWidget(inner)
        outer.addWidget(scroll)

        lay = QVBoxLayout(inner)
        lay.setContentsMargins(2, 2, 8, 2)
        lay.setSpacing(10)

        subtitle = QLabel(
            "Practise a realistic, AI-driven interview tailored to any area, skill set, role, or job "
            "description. Answer by typing or speaking, then get instant scoring and model answers."
        )
        subtitle.setObjectName("miSubtitle")
        subtitle.setWordWrap(True)
        lay.addWidget(subtitle)

        card = QFrame()
        card.setObjectName("miCard")
        card_l = QVBoxLayout(card)
        card_l.setContentsMargins(14, 12, 14, 12)
        card_l.setSpacing(9)

        lbl_area = QLabel("Area / Skills / Tech Stack")
        lbl_area.setObjectName("sectionTitle")
        self.txt_area = QLineEdit()
        self.txt_area.setPlaceholderText("e.g. ServiceNow Glide APIs, CMDB, system design, Kafka")
        card_l.addWidget(lbl_area)
        card_l.addWidget(self.txt_area)

        lbl_role = QLabel("Target Role")
        lbl_role.setObjectName("sectionTitle")
        self.txt_role = QLineEdit()
        self.txt_role.setPlaceholderText("e.g. Senior ServiceNow Developer / Backend Engineer")
        card_l.addWidget(lbl_role)
        card_l.addWidget(self.txt_role)

        lbl_jd = QLabel("Job Description (optional)")
        lbl_jd.setObjectName("sectionTitle")
        self.txt_jd = DropPlainTextEdit(placeholder="Paste the job description, or drag a .txt/.pdf/.docx file here...")
        self.txt_jd.setMinimumHeight(90)
        self.txt_jd.file_dropped.connect(self._on_jd_file_dropped)
        card_l.addWidget(lbl_jd)
        card_l.addWidget(self.txt_jd)

        row = QHBoxLayout()
        row.setSpacing(10)
        col_count = QVBoxLayout()
        lbl_count = QLabel("Questions")
        lbl_count.setObjectName("sectionTitle")
        self.spin_count = QSpinBox()
        self.spin_count.setRange(3, 15)
        self.spin_count.setValue(5)
        col_count.addWidget(lbl_count)
        col_count.addWidget(self.spin_count)

        col_diff = QVBoxLayout()
        lbl_diff = QLabel("Difficulty")
        lbl_diff.setObjectName("sectionTitle")
        self.combo_difficulty = QComboBox()
        self.combo_difficulty.addItems(["Screening", "Mid-level", "Senior", "Lead / Staff", "Expert"])
        self.combo_difficulty.setCurrentText("Senior")
        col_diff.addWidget(lbl_diff)
        col_diff.addWidget(self.combo_difficulty)

        row.addLayout(col_count, 1)
        row.addLayout(col_diff, 1)
        card_l.addLayout(row)

        self.chk_voice = QCheckBox("Enable voice answers (microphone)")
        voice_ok = sc is not None and WhisperModel is not None
        self.chk_voice.setChecked(voice_ok)
        self.chk_voice.setEnabled(voice_ok)
        self.chk_voice.setToolTip(
            "Record answers with your microphone; the transcript is inserted into the answer box for you to edit."
            if voice_ok
            else "Voice answers require a microphone and the 'faster-whisper' package."
        )
        card_l.addWidget(self.chk_voice)

        lay.addWidget(card)

        provider = getattr(self.config, "active_provider", "mock")
        model = getattr(getattr(self.config, "llm", None), "text_model", "")
        banner = QFrame()
        banner.setObjectName("miBanner")
        banner_l = QHBoxLayout(banner)
        banner_l.setContentsMargins(10, 6, 10, 6)
        banner_lbl = QLabel(f"AI engine: {provider.upper()} · {model}")
        banner_lbl.setObjectName("miBannerText")
        banner_lbl.setWordWrap(True)
        banner_l.addWidget(banner_lbl)
        lay.addWidget(banner)

        lay.addStretch()

        self.btn_start = QPushButton("Start Interview")
        self.btn_start.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_start.clicked.connect(self._start_interview)
        lay.addWidget(self.btn_start)
        return page

    def _build_interview_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        top = QHBoxLayout()
        self.lbl_progress = QLabel("Question 1 / 5")
        self.lbl_progress.setObjectName("sectionTitle")
        self.lbl_avg_score = QLabel("")
        self.lbl_avg_score.setObjectName("mutedHint")
        top.addWidget(self.lbl_progress)
        top.addStretch()
        top.addWidget(self.lbl_avg_score)
        lay.addLayout(top)

        self.question_card = QFrame()
        self.question_card.setObjectName("miCard")
        qc_l = QVBoxLayout(self.question_card)
        qc_l.setContentsMargins(14, 12, 14, 12)
        self.lbl_question = QLabel("")
        self.lbl_question.setObjectName("miQuestion")
        self.lbl_question.setWordWrap(True)
        qc_l.addWidget(self.lbl_question)
        lay.addWidget(self.question_card)

        ans_card = QFrame()
        ans_card.setObjectName("miCard")
        ac_l = QVBoxLayout(ans_card)
        ac_l.setContentsMargins(14, 12, 14, 12)
        ac_l.setSpacing(8)
        lbl_ans = QLabel("Your Answer")
        lbl_ans.setObjectName("sectionTitle")
        ac_l.addWidget(lbl_ans)
        self.txt_answer = QPlainTextEdit()
        self.txt_answer.setPlaceholderText(
            "Type your answer here — or press Record and speak; the transcript will appear here for you to edit before submitting."
        )
        self.txt_answer.setMinimumHeight(120)
        ac_l.addWidget(self.txt_answer)

        voice_row = QHBoxLayout()
        voice_row.setSpacing(8)
        self.btn_record = QPushButton("Record")
        self.btn_record.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_record.setEnabled(self.chk_voice.isEnabled() if hasattr(self, "chk_voice") else True)
        self.btn_record.clicked.connect(self._toggle_recording)
        self.lbl_rec_hint = QLabel("")
        self.lbl_rec_hint.setObjectName("mutedHint")
        voice_row.addWidget(self.btn_record)
        voice_row.addWidget(self.lbl_rec_hint, 1)
        ac_l.addLayout(voice_row)

        submit_row = QHBoxLayout()
        self.btn_submit = QPushButton("Submit Answer")
        self.btn_submit.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_submit.clicked.connect(self._submit_answer)
        submit_row.addStretch()
        submit_row.addWidget(self.btn_submit)
        ac_l.addLayout(submit_row)
        lay.addWidget(ans_card)

        self.feedback_card = QFrame()
        self.feedback_card.setObjectName("miCard")
        fc_l = QVBoxLayout(self.feedback_card)
        fc_l.setContentsMargins(12, 10, 12, 10)
        self.lbl_feedback = QTextBrowser()
        self.lbl_feedback.setOpenExternalLinks(False)
        self.lbl_feedback.setMinimumHeight(120)
        fc_l.addWidget(self.lbl_feedback)
        self.feedback_card.setVisible(False)
        lay.addWidget(self.feedback_card, 1)

        self.btn_next = QPushButton("Next Question")
        self.btn_next.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_next.setEnabled(False)
        self.btn_next.clicked.connect(self._on_next)
        lay.addWidget(self.btn_next)
        return page

    def _build_report_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        self.lbl_report = QTextBrowser()
        self.lbl_report.setOpenExternalLinks(False)
        lay.addWidget(self.lbl_report, 1)

        row = QHBoxLayout()
        row.setSpacing(8)
        self.btn_export = QPushButton("Export Report")
        self.btn_export.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_export.clicked.connect(self._export_report)
        self.btn_restart = QPushButton("New Interview")
        self.btn_restart.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_restart.clicked.connect(self._restart)
        self.btn_close_report = QPushButton("Close")
        self.btn_close_report.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_close_report.clicked.connect(self.close)
        row.addWidget(self.btn_export)
        row.addWidget(self.btn_restart)
        row.addStretch()
        row.addWidget(self.btn_close_report)
        lay.addLayout(row)
        return page

    # --------------------------------------------------------------- helpers
    def _set_status(self, message: str, error: bool = False) -> None:
        color = "#EF4444" if error else self._theme_tokens()["on_surface_variant"]
        self.lbl_status.setStyleSheet(f"color: {color}; font-size: 11px;")
        self.lbl_status.setText(message)

    def _style_record_button(self) -> None:
        if self._recording:
            self.btn_record.setStyleSheet(self._danger_record_css)
        else:
            self.btn_record.setStyleSheet(self._secondary_btn_css)

    def _on_jd_file_dropped(self, path: str) -> None:
        QTimer.singleShot(0, lambda: self._load_jd_file(path))

    def _load_jd_file(self, path: str) -> None:
        try:
            text = extract_text_from_file(path)
        except Exception as exc:
            self._set_status(f"Could not read {Path(path).name}: {exc}", error=True)
            return
        if text:
            self.txt_jd.setPlainText(text)
            self._set_status(f"Loaded job description from {Path(path).name}")

    # --------------------------------------------------------------- LLM
    def _stop_llm(self) -> None:
        worker = self._llm_worker
        self._llm_worker = None
        if worker is None:
            return
        try:
            worker.blockSignals(True)
        except Exception:
            pass
        try:
            if worker.isRunning():
                worker.stop()
                worker.wait(1500)
        except Exception:
            pass

    def _run_llm(self, system_prompt: str, user_prompt: str, on_done: Callable[[str], None]) -> None:
        self._stop_llm()
        llm_cfg = self.config.llm
        worker = LLMWorker(
            provider=self.config.active_provider,
            base_url=self.config.provider_base_url,
            api_key=self.config.provider_api_key,
            system_prompt=system_prompt,
            model=llm_cfg.text_model,
            temperature=llm_cfg.temperature,
            max_tokens=llm_cfg.max_tokens,
            history=ConversationHistory(),
            document_retriever=None,
            fallback_providers=self.config.get_fallback_providers()
            if hasattr(self.config, "get_fallback_providers")
            else [],
        )

        def _finished(text: str) -> None:
            if self._closed:
                return
            try:
                on_done(text or "")
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Mock interview callback error: %s", exc)
                self._set_status(f"Something went wrong: {exc}", error=True)

        worker.answer_finished.connect(_finished)
        worker.error.connect(lambda m: self._set_status(f"AI notice: {str(m)[:120]}", error=True))
        self._llm_worker = worker
        worker.ask(user_prompt)
        worker.start()

    # --------------------------------------------------------------- flow
    def _start_interview(self) -> None:
        area = self.txt_area.text().strip()
        role = self.txt_role.text().strip()
        jd = self.txt_jd.toPlainText().strip()
        count = self.spin_count.value()

        if not (area or role or jd):
            self._set_status("Please enter at least a target role, an area/skill set, or a job description.", error=True)
            return

        self._area = area
        self._role = role or area or "Software Engineer"
        self._expected_count = count
        self._questions = []
        self._records = []
        self._index = 0
        self._last_feedback = None

        self.btn_start.setEnabled(False)
        self.btn_start.setText("Generating questions...")
        self._set_status("Asking the AI to design your interview questions...")

        system, user = build_question_prompt(
            area, role, jd, count, self.combo_difficulty.currentText(), self.config.resume_text
        )
        self._run_llm(system, user, self._on_questions_ready)

    def _on_questions_ready(self, text: str) -> None:
        self.btn_start.setEnabled(True)
        self.btn_start.setText("Start Interview")

        questions = parse_question_list(text, self._expected_count)
        if not questions:
            questions = default_questions(self._area, self._role, self._expected_count)
            logger.info("Mock interview: using offline default questions (unparsed AI output).")

        self._questions = questions
        self._index = 0
        self._records = []

        # Persist into a dedicated history session without hijacking the live session.
        self._session_id = None
        if self.store is not None:
            try:
                title = f"Mock Interview · {self._role}"
                self._session_id = self.store.create_session(title=title)
            except Exception as exc:
                logger.warning("Mock interview: could not create history session: %s", exc)

        self.stack.setCurrentIndex(1)
        self.lbl_avg_score.setText("")
        self._show_question()
        self._set_status(f"Interview ready with {len(self._questions)} questions. Good luck!")

    def _show_question(self) -> None:
        if not self._questions:
            return
        question = self._questions[self._index]
        self.lbl_progress.setText(f"Question {self._index + 1} / {len(self._questions)}")
        self.lbl_question.setText(question)
        self.lbl_question.setStyleSheet("")
        self.txt_answer.clear()
        self._last_feedback = None
        self.feedback_card.setVisible(False)
        self.btn_submit.setEnabled(True)
        self.btn_submit.setText("Submit Answer")
        self.btn_next.setEnabled(False)
        self.btn_next.setText("Next Question")
        self._set_status("Type your answer, or press Record to speak it.")

    def _submit_answer(self) -> None:
        if not self._questions:
            return
        if self._recording:
            self._stop_recording(wait=True)
        answer = self.txt_answer.toPlainText().strip()
        if not answer:
            self._set_status("Please type or record an answer first.", error=True)
            return

        self.btn_submit.setEnabled(False)
        self.btn_next.setEnabled(False)
        self._set_status("Scoring your answer and preparing feedback...")
        question = self._questions[self._index]
        system, user = build_evaluation_prompt(question, answer, self._role, self.config.resume_text)
        self._run_llm(system, user, lambda text, q=question, a=answer: self._on_evaluation(text, q, a))

    def _on_evaluation(self, text: str, question: str, answer: str) -> None:
        evaluation = parse_evaluation(text)
        record = {
            "question": question,
            "answer": answer,
            "score": evaluation.get("score"),
            "strengths": evaluation.get("strengths", ""),
            "improvements": evaluation.get("improvements", ""),
            "model_answer": evaluation.get("model_answer", ""),
        }
        self._records.append(record)
        self._last_feedback = record
        self._render_feedback(record)
        self._persist_turn(record)
        self._update_avg_score()

        self.btn_submit.setText("Answer Submitted")
        self.btn_next.setEnabled(True)
        if self._index >= len(self._questions) - 1:
            self.btn_next.setText("Finish & Generate Report")
        else:
            self.btn_next.setText("Next Question")
        self._set_status("Feedback ready — review it, then continue.")

    def _render_feedback(self, record: dict) -> None:
        t = self._theme_tokens()
        is_dark = self._theme == "dark"
        parts: List[str] = []

        score = record.get("score")
        if score is not None:
            color = t["accent_live"] if score >= 70 else (t["accent_warn"] if score >= 45 else t["accent_danger"])
            parts.append(
                f"<div style='font-size:13px;font-weight:700;color:{color};margin-bottom:6px;'>"
                f"Score: {score}/100</div>"
            )
        if record.get("strengths"):
            parts.append(
                f"<div style='font-size:12px;font-weight:600;color:{t['on_surface']};margin-top:4px;'>Strengths</div>"
                f"<div style='font-size:12px;color:{t['on_surface_variant']};line-height:1.5;'>{html.escape(record['strengths'])}</div>"
            )
        if record.get("improvements"):
            parts.append(
                f"<div style='font-size:12px;font-weight:600;color:{t['on_surface']};margin-top:8px;'>Improvements</div>"
                f"<div style='font-size:12px;color:{t['on_surface_variant']};line-height:1.5;'>{html.escape(record['improvements'])}</div>"
            )
        if record.get("model_answer"):
            body = markdown_to_html(record["model_answer"], dark=is_dark)
            parts.append(
                f"<div style='font-size:12px;font-weight:600;color:{t['on_surface']};margin-top:10px;'>Model Answer</div>"
                f"<div style='border-top:1px solid {t['outline_variant']};margin-top:4px;padding-top:6px;'>{body}</div>"
            )
        if not parts:
            parts.append(f"<div style='font-size:12px;color:{t['on_surface_variant']};'>No feedback returned.</div>")

        self.lbl_feedback.setHtml("".join(parts))
        self.feedback_card.setVisible(True)

    def _update_avg_score(self) -> None:
        scores = [r["score"] for r in self._records if r.get("score") is not None]
        if scores:
            avg = sum(scores) / len(scores)
            self.lbl_avg_score.setText(f"Avg: {avg:.0f}/100")

    def _on_next(self) -> None:
        if self._index >= len(self._questions) - 1:
            self._finish()
            return
        self._index += 1
        self._show_question()

    def _finish(self) -> None:
        self._stop_recording(wait=True)
        self.btn_next.setEnabled(False)
        self._set_status("Generating your final performance report...")
        system, user = build_report_prompt(self._records, self._role)
        self._run_llm(system, user, self._on_report)

    def _on_report(self, text: str) -> None:
        scores = [r["score"] for r in self._records if r.get("score") is not None]
        avg = f"{sum(scores) / len(scores):.0f}/100" if scores else "n/a"
        header = (
            f"# Mock Interview Report\n\n"
            f"- **Role:** {self._role}\n"
            f"- **Questions:** {len(self._records)}\n"
            f"- **Average Score:** {avg}\n"
            f"- **Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        )
        self._report_markdown = (header + "\n" + (text or "")).strip() + "\n"
        self._render_report(self._report_markdown)
        self._persist_report(self._report_markdown)
        self.stack.setCurrentIndex(2)
        self._set_status("Report ready. Export it or start a new interview.")

    def _render_report(self, markdown_text: str) -> None:
        is_dark = self._theme == "dark"
        self.lbl_report.setHtml(markdown_to_html(markdown_text, dark=is_dark))

    # --------------------------------------------------------------- persistence
    def _persist_turn(self, record: dict) -> None:
        if self.store is None or self._session_id is None:
            return
        question = record.get("question", "")
        if not question:
            return
        answer_parts = ["CANDIDATE ANSWER:", record.get("answer", "")]
        if record.get("score") is not None:
            answer_parts.append(f"\nSCORE: {record['score']}/100")
        if record.get("strengths"):
            answer_parts.append(f"\nSTRENGTHS: {record['strengths']}")
        if record.get("improvements"):
            answer_parts.append(f"\nIMPROVEMENTS: {record['improvements']}")
        doc_context = f"MODEL ANSWER:\n{record.get('model_answer', '')}" if record.get("model_answer") else ""
        try:
            self.store.save_turn(
                question=question,
                answer="\n".join(answer_parts).strip(),
                doc_context=doc_context,
                source_type="mock",
                provider=self.config.active_provider,
                model=self.config.llm.text_model,
                session_id=self._session_id,
            )
        except Exception as exc:
            logger.warning("Mock interview: failed to persist turn: %s", exc)

    def _persist_report(self, report_markdown: str) -> None:
        if self.store is None or self._session_id is None or not report_markdown:
            return
        try:
            self.store.save_turn(
                question="📋 Final Interview Report",
                answer=report_markdown,
                source_type="mock",
                provider=self.config.active_provider,
                model=self.config.llm.text_model,
                session_id=self._session_id,
            )
        except Exception as exc:
            logger.warning("Mock interview: failed to persist report: %s", exc)

    # --------------------------------------------------------------- voice
    def _toggle_recording(self) -> None:
        if self._recording:
            self._stop_recording(wait=True)
        else:
            self._start_recording()

    def _start_recording(self) -> None:
        if sc is None or WhisperModel is None:
            self._set_status("Voice answers are unavailable (microphone or faster-whisper missing).", error=True)
            return
        self._mic = MicRecorderWorker(sample_rate=_ROLE_PACE_SR)
        self._mic.start()
        self._recording = True
        self._rec_seconds = 0
        self._rec_timer.start()
        self.btn_record.setText("Stop")
        self._style_record_button()
        self._set_status("Recording… speak your answer, then press Stop to insert the transcript.")

    def _on_rec_tick(self) -> None:
        self._rec_seconds += 1
        self.lbl_rec_hint.setText(f"● Recording {self._rec_seconds}s")

    def _stop_recording(self, wait: bool = False) -> None:
        if not self._recording:
            return
        self._recording = False
        self._rec_timer.stop()
        self.btn_record.setText("Record")
        self.lbl_rec_hint.setText("")
        self._style_record_button()

        mic = self._mic
        self._mic = None
        if mic is None:
            return
        mic.stop()
        if wait:
            mic.join(2.0)
        audio = mic.get_audio()

        min_samples = int(_ROLE_PACE_SR * 0.25)
        if audio.size < min_samples:
            self._set_status("Recording was too short — nothing to transcribe.", error=True)
            return

        self.btn_record.setEnabled(False)
        self._set_status("Transcribing your voice answer...")
        job = _TranscribeJob(audio, model_name=getattr(self.config.transcriber, "whisper_model", "base"), parent=self)
        job.finished_text.connect(self._on_voice_transcribed)
        job.failed.connect(self._on_voice_failed)
        self._transcribe_job = job
        job.start()

    def _on_voice_transcribed(self, text: str) -> None:
        self.btn_record.setEnabled(True)
        self._transcribe_job = None
        clean = (text or "").strip()
        if not clean:
            self._set_status("No speech detected. Please try again or type your answer.", error=True)
            return
        existing = self.txt_answer.toPlainText().strip()
        combined = f"{existing} {clean}".strip() if existing else clean
        self.txt_answer.setPlainText(combined)
        self.txt_answer.moveCursor(self.txt_answer.textCursor().MoveOperation.End)
        self._set_status("Transcript inserted — review and edit it, then Submit Answer.")

    def _on_voice_failed(self, message: str) -> None:
        self.btn_record.setEnabled(True)
        self._transcribe_job = None
        self._set_status(f"Transcription failed: {message[:100]}", error=True)

    # --------------------------------------------------------------- export / reset
    def _export_report(self) -> None:
        if not self._report_markdown:
            self._set_status("Generate a report before exporting.", error=True)
            return
        root = getattr(self.config, "root_dir", None) or Path.cwd()
        default_dir = Path(root) / "mock_interviews"
        try:
            default_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            default_dir = Path.cwd()
        safe_role = re.sub(r"[^A-Za-z0-9_-]+", "_", self._role or "interview")[:40]
        default_name = f"mock_interview_{safe_role}_{datetime.now().strftime('%Y%m%d_%H%M')}.md"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Interview Report",
            str(default_dir / default_name),
            "Markdown (*.md);;All Files (*)",
        )
        if not path:
            return
        try:
            Path(path).write_text(self._report_markdown, encoding="utf-8")
            self._set_status(f"Report exported to {Path(path).name}")
        except Exception as exc:
            self._set_status(f"Export failed: {exc}", error=True)

    def _restart(self) -> None:
        self._stop_recording(wait=True)
        self._questions = []
        self._records = []
        self._index = 0
        self._last_feedback = None
        self._report_markdown = ""
        self._session_id = None
        self.lbl_report.clear()
        self.stack.setCurrentIndex(0)
        self._set_status("Set up a new interview above.")

    # --------------------------------------------------------------- responsive
    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_responsive_layout(self.width())

    def _update_responsive_layout(self, width: int) -> None:
        compact = width < 520
        if getattr(self, "btn_record", None) is not None and not self._recording:
            self.btn_record.setText("Record" if not compact else "Rec")
        if getattr(self, "btn_close_report", None) is not None:
            self.btn_close_report.setVisible(not compact)

    # --------------------------------------------------------------- lifecycle
    def closeEvent(self, event) -> None:
        self._closed = True
        self._rec_timer.stop()
        self._stop_recording(wait=True)
        if self._transcribe_job is not None and self._transcribe_job.isRunning():
            self._transcribe_job.wait(1500)
        self._stop_llm()
        self.finished.emit(1)
        super().closeEvent(event)

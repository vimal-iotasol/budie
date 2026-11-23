"""Intelligent Assessment & Interview Agent for Budie.

Solves the infinite looping problem where the application continuously
re-analyzes the same question over and over every few seconds.

Core Capabilities:
1. Perception & Visual Difference Engine:
   - High-speed perceptual image difference calculation (<5ms).
   - Instant visual change detection before expensive OCR or LLM calls.
2. Semantic Question Deduplication:
   - Normalizes question stems (strips numbers, headers, noise).
   - SequenceMatcher and token similarity to distinguish identical vs new questions.
3. Session Memory & Solution Cache:
   - Retains previously solved questions within the active session.
   - When the user navigates back to review a question, instantly restores
     the solution with 0 latency and 0 token cost.
   - Never blanks out or wipes answers while the candidate is reading the screen.
4. Autonomous State Transitions:
   - Seamlessly monitors target windows and triggers AI solving ONLY when
     a genuine new question is presented.
5. Oral / Audio Transcript Deduplication:
   - Rejects speech repetitions, fragments, and echoes from ongoing calls.
"""

from __future__ import annotations

import difflib
import hashlib
import logging
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("budie.agent")


class AgentAction(str, Enum):
    SOLVE_NEW = "SOLVE_NEW"            # New un-solved question -> run solver
    SKIP_UNCHANGED = "SKIP_UNCHANGED"  # Same question still on screen -> preserve answer
    RESTORE_CACHED = "RESTORE_CACHED"  # Previously solved question in session -> restore
    IGNORE_NOISE = "IGNORE_NOISE"      # Screen has no readable question or is empty


@dataclass
class AgentDecision:
    action: AgentAction
    reason: str
    question_text: str = ""
    options: List[str] = field(default_factory=list)
    cached_answer: str = ""
    similarity: float = 0.0
    image_diff: float = 0.0


@dataclass
class QuestionRecord:
    question_key: str
    question_text: str
    answer: str
    options: List[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)
    image_hash: str = ""
    solve_count: int = 1


class IntelligentAssessmentAgent:
    """Intelligent autonomous agent governing screen monitoring and question resolution."""

    def __init__(
        self,
        image_diff_threshold: float = 0.02,     # 2% pixel change threshold
        text_similarity_threshold: float = 0.85, # 85% text similarity threshold
        cache_max_size: int = 100,
    ) -> None:
        self.image_diff_threshold = image_diff_threshold
        self.text_similarity_threshold = text_similarity_threshold
        self.cache_max_size = cache_max_size

        # Session memory
        self._memory_cache: Dict[str, QuestionRecord] = {}
        self._current_question_stem: str = ""
        self._current_options: List[str] = []
        self._current_answer: str = ""
        self._current_image_pixels: Optional[List[int]] = None
        self._current_image_hash: str = ""

        # Counters & stats
        self.solved_count: int = 0
        self.skipped_count: int = 0
        self.restored_count: int = 0
        self._last_evaluated_time: float = 0.0

        # Audio history (timestamp, normalized_transcript)
        self._audio_history: List[Tuple[float, str]] = []

    # --------------------------------------------------- Text Normalization
    @staticmethod
    def normalize_text(text: str) -> str:
        """Strip question numbering, exam noise, markdown, and formatting."""
        if not text:
            return ""
        s = text.lower().strip()
        # Remove markdown bold/italics
        s = re.sub(r"[\*_`#]", "", s)
        # Remove question prefixes: "question 1:", "q. 12", "problem 3:", "task:"
        s = re.sub(r"^(?:question|q\.?|problem|task)\s*\d*[\:\.\-]?\s*", "", s)
        # Normalize whitespace
        s = re.sub(r"\s+", " ", s).strip()
        # Remove non-alphanumeric except spaces
        s = re.sub(r"[^\w\s]", "", s)
        return s.strip()

    @staticmethod
    def compute_text_similarity(text1: str, text2: str) -> float:
        """Compute semantic text similarity between two strings."""
        norm1 = IntelligentAssessmentAgent.normalize_text(text1)
        norm2 = IntelligentAssessmentAgent.normalize_text(text2)
        if not norm1 or not norm2:
            return 0.0
        if norm1 == norm2:
            return 1.0
        return difflib.SequenceMatcher(None, norm1, norm2).ratio()

    # --------------------------------------------------- Image Perception
    @staticmethod
    def compute_image_fingerprint(pil_img) -> Tuple[str, List[int]]:
        """Compute downscaled 32x32 grayscale fingerprint and pixel array.

        Focuses on the central question content area (omitting top 12% and bottom 8%
        which are static browser/exam banners and navigation buttons) so subtle
        question text changes are magnified and detected reliably.
        """
        if pil_img is None:
            return "", []
        try:
            from PIL import Image
            w, h = pil_img.size
            if h > 100:
                top_cut = int(h * 0.12)
                bot_cut = int(h * 0.92)
                focus_area = pil_img.crop((0, top_cut, w, bot_cut))
            else:
                focus_area = pil_img
            thumb = focus_area.resize((32, 32), Image.Resampling.BILINEAR).convert("L")
            raw_bytes = thumb.tobytes()
            pixels = list(raw_bytes)
            img_hash = hashlib.md5(raw_bytes).hexdigest()
            return img_hash, pixels
        except Exception as exc:
            logger.debug("Failed to compute image fingerprint: %s", exc)
            return "", []

    @staticmethod
    def compute_image_diff(pixels1: Optional[List[int]], pixels2: Optional[List[int]]) -> float:
        """Compute normalized pixel difference between two 32x32 grayscale thumbnails [0.0 - 1.0]."""
        if not pixels1 or not pixels2 or len(pixels1) != len(pixels2) or len(pixels1) == 0:
            return 1.0  # complete difference
        diff_sum = sum(abs(p1 - p2) for p1, p2 in zip(pixels1, pixels2))
        return diff_sum / (len(pixels1) * 255.0)

    # --------------------------------------------------- Screen Evaluation
    def evaluate_screen_precheck(self, pil_img) -> Optional[AgentDecision]:
        """Ultra-fast pre-check (<3ms).

        If we already have an active solved question and the screen image has not
        visually changed, return SKIP_UNCHANGED immediately without running OCR or LLM.
        """
        if pil_img is None or not self._current_answer or self._current_image_pixels is None:
            return None

        _h, pixels = self.compute_image_fingerprint(pil_img)
        diff = self.compute_image_diff(pixels, self._current_image_pixels)

        # Use fine-grained threshold (0.5%) on focused question area
        threshold = min(self.image_diff_threshold, 0.005)
        if diff < threshold:
            self.skipped_count += 1
            return AgentDecision(
                action=AgentAction.SKIP_UNCHANGED,
                reason=f"Target window question area is visually unchanged (diff {diff:.2%} < {threshold:.2%})",
                question_text=self._current_question_stem,
                options=self._current_options,
                cached_answer=self._current_answer,
                similarity=1.0,
                image_diff=diff,
            )
        return None

    def evaluate_screen(
        self,
        pil_img,
        ocr_text: str,
        force_refresh: bool = False,
    ) -> AgentDecision:
        """Intelligently analyze the screen capture and decide whether to solve, skip, or restore."""
        self._last_evaluated_time = time.time()
        img_hash, pixels = self.compute_image_fingerprint(pil_img)

        # 1. Force Refresh: bypass all caches
        if force_refresh:
            logger.info("Agent: Force refresh requested by user.")
            return AgentDecision(
                action=AgentAction.SOLVE_NEW,
                reason="User manually requested re-analysis (force refresh)",
                image_diff=1.0,
            )

        # 2. Extract question text and options from OCR first (OCR text is ground truth)
        from .screen_solver import extract_test_question_and_options
        q_stem, options, _structured = extract_test_question_and_options(ocr_text)

        img_diff = self.compute_image_diff(pixels, self._current_image_pixels) if self._current_image_pixels else 1.0

        if not q_stem or len(q_stem.strip()) < 6:
            return AgentDecision(
                action=AgentAction.IGNORE_NOISE,
                reason="No legible test question detected in active window",
                image_diff=img_diff,
            )

        # 3. Compare text with currently displayed question
        if self._current_question_stem and self._current_answer:
            sim = self.compute_text_similarity(q_stem, self._current_question_stem)
            if sim >= self.text_similarity_threshold:
                # Also check options: if options are extracted and differ significantly, detect change
                options_differ = False
                if self._current_options and options:
                    norm_curr = [self.normalize_text(o) for o in self._current_options if self.normalize_text(o)]
                    norm_new = [self.normalize_text(o) for o in options if self.normalize_text(o)]
                    if norm_curr and norm_new:
                        overlap = len(set(norm_curr) & set(norm_new)) / max(len(norm_curr), len(norm_new))
                        if overlap < 0.6:  # substantial option difference means question changed
                            options_differ = True

                if not options_differ:
                    self.skipped_count += 1
                    return AgentDecision(
                        action=AgentAction.SKIP_UNCHANGED,
                        reason=f"Question stem matches currently displayed question ({sim:.1%} similarity)",
                        question_text=self._current_question_stem,
                        options=self._current_options or options,
                        cached_answer=self._current_answer,
                        similarity=sim,
                        image_diff=img_diff,
                    )
        else:
            sim = 0.0

        # 4. Check session memory cache (candidate navigated Back to an earlier question)
        cached_record = self._find_cached_question(q_stem)
        if cached_record is not None:
            # Verify options match if both have options
            cached_options_differ = False
            if cached_record.options and options:
                norm_cached = [self.normalize_text(o) for o in cached_record.options if self.normalize_text(o)]
                norm_new = [self.normalize_text(o) for o in options if self.normalize_text(o)]
                if norm_cached and norm_new:
                    overlap = len(set(norm_cached) & set(norm_new)) / max(len(norm_cached), len(norm_new))
                    if overlap < 0.6:  # options on screen differ significantly from cached options
                        cached_options_differ = True

            if not cached_options_differ:
                self.restored_count += 1
                # Update current state to the restored question
                self._current_question_stem = cached_record.question_text
                self._current_options = cached_record.options
                self._current_answer = cached_record.answer
                self._current_image_pixels = pixels
                self._current_image_hash = img_hash

                return AgentDecision(
                    action=AgentAction.RESTORE_CACHED,
                    reason=f"Restored previously solved question from session memory ({len(self._memory_cache)} cached)",
                    question_text=cached_record.question_text,
                    options=cached_record.options,
                    cached_answer=cached_record.answer,
                    similarity=1.0,
                    image_diff=img_diff,
                )

        # 6. New genuine question detected!
        return AgentDecision(
            action=AgentAction.SOLVE_NEW,
            reason=f"New question detected ({sim:.1%} similarity to previous)",
            question_text=q_stem,
            options=options,
            similarity=sim,
            image_diff=img_diff,
        )

    # --------------------------------------------------- Solution Recording
    def record_solution(
        self,
        question_text: str,
        answer: str,
        options: Optional[List[str]] = None,
        pil_img=None,
    ) -> None:
        """Store a verified solution in agent memory."""
        if not answer:
            return

        if not question_text or not question_text.strip():
            question_text = "Online Test Problem"

        norm_key = self.normalize_text(question_text) or "online_test_problem"

        img_hash, pixels = self.compute_image_fingerprint(pil_img)

        # Update active state
        self._current_question_stem = question_text
        self._current_options = options or []
        self._current_answer = answer
        self._current_image_pixels = pixels
        self._current_image_hash = img_hash
        self.solved_count += 1

        # Save to memory cache
        if norm_key in self._memory_cache:
            self._memory_cache[norm_key].answer = answer
            self._memory_cache[norm_key].solve_count += 1
        else:
            # Enforce max cache size
            if len(self._memory_cache) >= self.cache_max_size:
                # Remove oldest entry
                oldest_key = min(self._memory_cache.keys(), key=lambda k: self._memory_cache[k].timestamp)
                del self._memory_cache[oldest_key]

            self._memory_cache[norm_key] = QuestionRecord(
                question_key=norm_key,
                question_text=question_text,
                answer=answer,
                options=options or [],
                timestamp=time.time(),
                image_hash=img_hash,
            )
        logger.info("Agent: Stored question '%s' in memory (Total solved: %d)", norm_key[:40], self.solved_count)

    def _find_cached_question(self, question_text: str) -> Optional[QuestionRecord]:
        """Look up question in session memory using exact or fuzzy normalized match."""
        norm = self.normalize_text(question_text)
        if not norm:
            return None

        # Exact normalized match
        if norm in self._memory_cache:
            return self._memory_cache[norm]

        # Fuzzy match across cached questions
        best_match = None
        best_score = 0.0
        for record in self._memory_cache.values():
            score = difflib.SequenceMatcher(None, norm, record.question_key).ratio()
            if score > best_score:
                best_score = score
                best_match = record

        if best_match and best_score >= self.text_similarity_threshold:
            return best_match
        return None

    # --------------------------------------------------- Audio Deduplication
    def evaluate_audio_transcript(self, transcript: str, force_refresh: bool = False) -> bool:
        """Evaluate if an incoming audio transcript is a genuine new question.

        Returns True if the LLM should answer, or False if it is a duplicate / echo.
        """
        clean = transcript.strip()
        if not clean:
            return False

        if force_refresh:
            return True

        norm = self.normalize_text(clean)
        if not norm or len(norm) < 6:
            return False

        now = time.time()
        # Purge audio entries older than 25 seconds (prevents dropping subsequent fast-paced questions)
        self._audio_history = [(t, h) for t, h in self._audio_history if now - t < 25.0]

        # Check against recent audio questions (only reject near-exact audio loopback echoes)
        for _ts, past_norm in self._audio_history:
            sim = difflib.SequenceMatcher(None, norm, past_norm).ratio()
            if sim >= 0.92:
                logger.debug("Agent: Audio transcript '%s' matches recent question (%s, sim=%.2f); skipping duplicate", norm[:30], past_norm[:30], sim)
                return False

        # Record into rolling audio history
        self._audio_history.append((now, norm))
        return True

    def reset_session(self) -> None:
        """Reset session memory (e.g. starting a new interview or exam)."""
        self._memory_cache.clear()
        self._current_question_stem = ""
        self._current_options = []
        self._current_answer = ""
        self._current_image_pixels = None
        self._current_image_hash = ""
        self._audio_history.clear()
        self.solved_count = 0
        self.skipped_count = 0
        self.restored_count = 0
        logger.info("Agent: Session memory reset.")

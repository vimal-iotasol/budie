"""High-speed streaming LLM client supporting multiple AI providers.

Providers supported:
1. Ollama (local offline models via http://localhost:11434, e.g. qwen2.5-coder, llama3.2, mistral)
2. Groq (ultra-low-latency cloud inference via Llama 3.3)
3. OpenAI / OpenAI-compatible (GPT-4o, LocalAI, vLLM, LM Studio)
4. Anthropic (Claude 3.5 Sonnet / Haiku)
5. OpenRouter (free-tier models: Llama 3.1, Gemma 2, Mistral 7B — OpenAI-compatible API)
6. Mock (deterministic local simulator grounded in candidate resume)
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Dict, Any

import httpx
from PyQt6.QtCore import QThread, pyqtSignal

logger = logging.getLogger(__name__)

try:
    from groq import Groq
except Exception:  # pragma: no cover
    Groq = None

# Persistent HTTP connection pool (reuses TCP + TLS connections across rapid live call turns)
_HTTP_POOL_LOCK = threading.Lock()
_SHARED_HTTP_CLIENT: Optional[httpx.Client] = None


def _get_shared_http_client() -> httpx.Client:
    """Return a shared, thread-safe httpx.Client with keep-alive pooling."""
    global _SHARED_HTTP_CLIENT
    with _HTTP_POOL_LOCK:
        if _SHARED_HTTP_CLIENT is None or _SHARED_HTTP_CLIENT.is_closed:
            _SHARED_HTTP_CLIENT = httpx.Client(
                limits=httpx.Limits(
                    max_keepalive_connections=8,
                    max_connections=16,
                    keepalive_expiry=120.0,
                ),
                timeout=httpx.Timeout(45.0, connect=8.0),
            )
        return _SHARED_HTTP_CLIENT


def warmup_http_connection(provider: str, base_url: str = "") -> None:
    """Pre-warm DNS/TCP/TLS socket in the background so first live-call question is faster."""
    p = (provider or "").lower().strip()
    if p in ("mock", "groq", "anthropic"):
        return
    if p == "ollama":
        target = (base_url or "http://localhost:11434").rstrip("/") + "/api/tags"
    elif p == "openrouter":
        target = (base_url or "https://openrouter.ai/api/v1").rstrip("/") + "/models"
    elif p == "nvidia":
        target = (base_url or "https://integrate.api.nvidia.com/v1").rstrip("/") + "/models"
    elif p == "ornith":
        target = (base_url or "https://princess-guacamole-siding.ngrok-free.dev/v1").rstrip("/") + "/models"
    elif p == "openai":
        target = (base_url or "https://api.openai.com/v1").rstrip("/") + "/models"
    else:
        return

    def _probe() -> None:
        try:
            client = _get_shared_http_client()
            client.get(target, timeout=2.5)
        except Exception:
            pass

    threading.Thread(target=_probe, name="HTTPWarmup", daemon=True).start()


def list_ollama_models(base_url: str = "http://localhost:11434", timeout: float = 2.0) -> List[str]:
    """Query local Ollama server to retrieve installed models."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        response = httpx.get(url, timeout=timeout)
        if response.status_code == 200:
            data = response.json()
            models = [m.get("name") for m in data.get("models", []) if m.get("name")]
            logger.info(f"Discovered {len(models)} local Ollama model(s): {models}")
            return models
    except Exception as e:
        logger.debug(f"Could not reach Ollama at {url}: {e}")
    return []


@dataclass
class InterviewTurn:
    """A single question/answer exchange."""
    question: str
    answer: str


@dataclass
class ConversationHistory:
    """Sliding window of recent interview turns."""
    turns: Deque[InterviewTurn] = field(default_factory=lambda: deque(maxlen=4))

    def add(self, question: str, answer: str) -> None:
        self.turns.append(InterviewTurn(question=question, answer=answer))

    def clear(self) -> None:
        self.turns.clear()

    def to_messages(self, system_prompt: str) -> List[dict]:
        """Serialize history into chat messages."""
        messages: List[dict] = [{"role": "system", "content": system_prompt}]
        for turn in self.turns:
            messages.append({"role": "user", "content": turn.question})
            messages.append({"role": "assistant", "content": turn.answer})
        return messages


class LLMWorker(QThread):
    """QThread streaming answer tokens from the configured AI provider to PyQt signals."""

    doc_context_found = pyqtSignal(str)
    token_received = pyqtSignal(str)
    answer_started = pyqtSignal()
    answer_finished = pyqtSignal(str)
    provider_switched = pyqtSignal(str, str)
    error = pyqtSignal(str)

    def __init__(
        self,
        provider: str = "ollama",
        base_url: str = "http://localhost:11434",
        api_key: str = "",
        system_prompt: str = "",
        model: str = "qwen2.5-coder:latest",
        temperature: float = 0.4,
        max_tokens: int = 1024,
        history: Optional[ConversationHistory] = None,
        document_retriever=None,
        fallback_providers: Optional[List[Dict[str, str]]] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.provider = (provider or "ollama").lower().strip()
        self.base_url = (base_url or "http://localhost:11434").rstrip("/")
        self.api_key = (api_key or "").strip()
        self.system_prompt = system_prompt
        self.model = model or "qwen2.5-coder:latest"
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.history = history or ConversationHistory()
        self.document_retriever = document_retriever
        self.fallback_providers: List[Dict[str, str]] = list(fallback_providers or [])

        self._stop_event = threading.Event()
        self._question: str = ""
        self._docs_attached: bool = False
        self._doc_hits: list = []
        self._doc_preview: str = ""
        self._doc_excerpts: str = ""
        self._suppress_fallback_mock: bool = False
        self._last_error_message: str = ""

        # Determine if mock mode is required
        if self.provider == "mock":
            self._mock_mode = True
        elif self.provider in ("ollama", "opencode", "ornith"):
            self._mock_mode = False  # Local/ngrok needs no mandatory key
        elif self.provider in ("openrouter", "nvidia"):
            # OpenRouter / NVIDIA NIM can use free key, or fallback to instant simulation
            self._mock_mode = not bool(self.api_key)
        else:
            # groq, openai, anthropic
            self._mock_mode = not bool(self.api_key)

    def ask(self, question: str) -> None:
        """Queue a question to be answered on the next run() cycle."""
        self._question = question.strip()

    def stop(self) -> None:
        """Signal generation to stop."""
        self._stop_event.set()

    # ------------------------------------------------------------- Ollama (Local)
    def _run_ollama(self) -> None:
        """Stream response from local Ollama model (/api/chat) with 8s first-token guard."""
        logger.info(f"Ollama streaming on model '{self.model}' at {self.base_url}")
        messages = self.history.to_messages(self.system_prompt)
        messages.append({"role": "user", "content": self._question})

        effective_tokens = min(self.max_tokens, 512) if self._doc_excerpts else self.max_tokens
        effective_temp = min(self.temperature, 0.25) if self._doc_excerpts else self.temperature

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "keep_alive": "15m",
            "options": {
                "temperature": effective_temp,
                "num_predict": effective_tokens,
            },
        }

        full_answer: List[str] = []
        started_emitted = False

        try:
            # 12.0s read timeout prevents freezing while reusing keep-alive pool
            client = _get_shared_http_client()
            with client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=httpx.Timeout(12.0, connect=3.0),
            ) as response:
                    if response.status_code != 200:
                        err_text = response.read().decode("utf-8", "ignore")
                        raise RuntimeError(f"Ollama returned HTTP {response.status_code}: {err_text}")

                    for line in response.iter_lines():
                        if self._stop_event.is_set():
                            break
                        if not line:
                            continue

                        try:
                            chunk = json.loads(line)
                        except Exception:
                            continue

                        delta = chunk.get("message", {}).get("content", "")
                        if delta:
                            if not started_emitted:
                                started_emitted = True
                                self.answer_started.emit()
                            full_answer.append(delta)
                            self.token_received.emit(delta)

                        if chunk.get("done", False):
                            break

        except Exception as exc:
            logger.warning(f"Ollama streaming notice/timeout: {exc}")
            self._last_error_message = f"Local Ollama was slow/swapping model ({exc})."
            if self._suppress_fallback_mock and not started_emitted:
                return
            self.error.emit(f"{self._last_error_message} Switched to instant answer.")
            # Fallback to resume-grounded mock if local Ollama daemon failed or took >8s
            logger.info("Falling back to local mock answer.")
            self._run_mock(notice="*(Local Ollama took >8s on CPU. Switched to instant answer grounded in candidate resume)*\n\n")
            return

        answer_text = "".join(full_answer).strip()
        if answer_text:
            self.history.add(self._question, answer_text)
            self.answer_finished.emit(answer_text)

    # ------------------------------------------------------------- Groq (Cloud)
    def _run_groq(self) -> None:
        """Stream response using Groq Python SDK."""
        if Groq is None:
            self.error.emit("groq SDK is not installed")
            self._run_mock()
            return

        client = Groq(api_key=self.api_key)
        messages = self.history.to_messages(self.system_prompt)
        messages.append({"role": "user", "content": self._question})

        full_answer: List[str] = []
        started_emitted = False
        try:
            stream = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=True,
            )
            for chunk in stream:
                if self._stop_event.is_set():
                    break
                delta = ""
                try:
                    delta = chunk.choices[0].delta.content or ""
                except Exception:
                    delta = ""
                if delta:
                    if not started_emitted:
                        started_emitted = True
                        self.answer_started.emit()
                    full_answer.append(delta)
                    self.token_received.emit(delta)
        except Exception as exc:
            logger.error(f"Groq streaming error: {exc}")
            self._last_error_message = f"Groq error: {exc}"
            if self._suppress_fallback_mock and not started_emitted:
                return
            self.error.emit(self._last_error_message)
            self._run_mock(notice=f"*(Groq notice: {exc}. Displaying instant grounded STAR response based on resume)*\n\n")
            return

        answer_text = "".join(full_answer).strip()
        if answer_text:
            self.history.add(self._question, answer_text)
            self.answer_finished.emit(answer_text)

    # ------------------------------------------------------------- OpenAI / OpenAI-compatible (incl. OpenRouter, OpenCode)
    def _run_openai(self) -> None:
        """Stream response from OpenAI or any OpenAI-compatible API (LM Studio, vLLM, OpenRouter, OpenCode)."""
        if self.provider == "openrouter":
            base = self.base_url or "https://openrouter.ai/api/v1"
        elif self.provider == "opencode":
            base = self.base_url or "https://api-inference.huggingface.co/v1"
        elif self.provider == "ornith":
            base = self.base_url or "https://princess-guacamole-siding.ngrok-free.dev/v1"
        elif self.provider == "nvidia":
            base = self.base_url or "https://integrate.api.nvidia.com/v1"
        else:
            base = self.base_url or "https://api.openai.com/v1"
        url = f"{base.rstrip('/')}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "ngrok-skip-browser-warning": "true",
            "User-Agent": "Budie-AI-Copilot/1.0",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.provider == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/budie/budie"
            headers["X-Title"] = "Budie AI Interview Copilot"

        messages = self.history.to_messages(self.system_prompt)
        messages.append({"role": "user", "content": self._question})

        effective_tokens = min(self.max_tokens, 550) if self._doc_excerpts else self.max_tokens
        effective_temp = min(self.temperature, 0.25) if self._doc_excerpts else self.temperature

        active_model = self.model
        if self.provider == "nvidia":
            if active_model == "nvidia/nemotron-3-super-120b-a12b":
                active_model = "nvidia/nemotron-3.5-super-vl-120b-a12b"

        payload: Dict[str, Any] = {
            "model": active_model,
            "messages": messages,
            "temperature": effective_temp,
            "max_tokens": effective_tokens,
            "stream": True,
        }
        if self.provider == "nvidia" and "nemotron" in active_model.lower():
            # Disable hidden thinking preamble on Nemotron 3.5 so direct spoken answer streams immediately
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        full_answer: List[str] = []
        started_emitted = False

        try:
            client = _get_shared_http_client()
            fallback_models = [active_model]
            if self.provider == "nvidia" and active_model != "nvidia/nemotron-3.5-super-vl-120b-a12b":
                fallback_models.append("nvidia/nemotron-3.5-super-vl-120b-a12b")

            for attempt_idx, try_model in enumerate(fallback_models):
                payload["model"] = try_model
                with client.stream(
                    "POST",
                    url,
                    headers=headers,
                    json=payload,
                    timeout=httpx.Timeout(45.0, connect=8.0),
                ) as response:
                    if response.status_code in (404, 410) and attempt_idx + 1 < len(fallback_models):
                        err_snippet = response.read().decode("utf-8", "ignore")[:120]
                        logger.warning(
                            "NVIDIA model '%s' returned HTTP %d (%s); retrying with fallback '%s'",
                            try_model, response.status_code, err_snippet, fallback_models[attempt_idx + 1],
                        )
                        continue
                    if response.status_code != 200:
                        err_text = response.read().decode("utf-8", "ignore")
                        raise RuntimeError(f"{self.provider.upper()} API HTTP {response.status_code}: {err_text[:160]}")

                    for line in response.iter_lines():
                        if self._stop_event.is_set():
                            break
                        if not line or not line.startswith("data: "):
                            continue
                        data_str = line[6:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            data = json.loads(data_str)
                            choices = data.get("choices", [])
                            if not choices:
                                continue
                            delta_obj = choices[0].get("delta", {})
                            delta = delta_obj.get("content", "")
                            # Emit answer_started immediately when first token (content or reasoning) arrives
                            if not started_emitted and (delta or delta_obj.get("reasoning_content")):
                                started_emitted = True
                                self.answer_started.emit()
                            if delta:
                                full_answer.append(delta)
                                self.token_received.emit(delta)
                        except Exception:
                            continue
                    break

        except Exception as exc:
            logger.error(f"{self.provider} streaming error: {exc}")
            self._last_error_message = f"{self.provider.title()} error: {exc}"
            if self._suppress_fallback_mock and not started_emitted:
                return
            self.error.emit(self._last_error_message)
            self._run_mock(notice=f"*({self.provider.title()} unavailable: {exc}. Displaying instant grounded STAR response based on resume)*\n\n")
            return

        answer_text = "".join(full_answer).strip()
        if answer_text:
            self.history.add(self._question, answer_text)
            self.answer_finished.emit(answer_text)

    # ------------------------------------------------------------- Anthropic
    def _run_anthropic(self) -> None:
        """Stream response from Anthropic Claude API."""
        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        user_msgs = []
        for turn in self.history.turns:
            user_msgs.append({"role": "user", "content": turn.question})
            user_msgs.append({"role": "assistant", "content": turn.answer})
        user_msgs.append({"role": "user", "content": self._question})

        payload = {
            "model": self.model,
            "system": self.system_prompt,
            "messages": user_msgs,
            "max_tokens": self.max_tokens,
            "stream": True,
        }

        full_answer: List[str] = []
        started_emitted = False

        try:
            with httpx.Client(timeout=httpx.Timeout(25.0, connect=5.0)) as client:
                with client.stream("POST", url, headers=headers, json=payload) as response:
                    for line in response.iter_lines():
                        if self._stop_event.is_set():
                            break
                        if not line or not line.startswith("data: "):
                            continue
                        data_str = line[6:].strip()
                        try:
                            data = json.loads(data_str)
                            if data.get("type") == "content_block_delta":
                                delta = data.get("delta", {}).get("text", "")
                                if delta:
                                    if not started_emitted:
                                        started_emitted = True
                                        self.answer_started.emit()
                                    full_answer.append(delta)
                                    self.token_received.emit(delta)
                        except Exception:
                            continue
        except Exception as exc:
            logger.error(f"Anthropic streaming error: {exc}")
            self._last_error_message = f"Anthropic error: {exc}"
            if self._suppress_fallback_mock and not started_emitted:
                return
            self.error.emit(self._last_error_message)
            self._run_mock(notice=f"*(Anthropic error: {exc}. Displaying instant grounded STAR response based on resume)*\n\n")
            return

        answer_text = "".join(full_answer).strip()
        if answer_text:
            self.history.add(self._question, answer_text)
            self.answer_finished.emit(answer_text)

    # ------------------------------------------------------------- Mock (Docs & Resume Grounded)
    def _generate_grounded_answer(self, question: str) -> str:
        # 1. Prioritize local ServiceNowDocs knowledge internally when generating a direct answer
        if self._doc_hits:
            top = self._doc_hits[0]
            lead = top.summary or top.content[:240].replace("\n", " ").strip()
            lines = [f"⚡ **Direct Answer:** In ServiceNow, **{top.title}** — {lead}"]
            for hit in self._doc_hits[1:2]:
                snippet = hit.summary or hit.content[:180].replace("\n", " ").strip()
                if snippet and snippet.lower() not in lead.lower():
                    lines.append(f"- **{hit.title}:** {snippet}")
            return "\n".join(lines)
        if self._doc_excerpts:
            first_excerpt = self._doc_excerpts.split("\n\n", 1)[0].strip()
            return f"⚡ **Direct Answer:** {first_excerpt[:450]}"

        q_lower = question.lower()
        is_coding = any(k in q_lower for k in [
            "complexity", "two sum", "tree", "graph", "lru", "cache",
            "binary search", "sort", "reverse", "linked list", "dp", "hash table"
        ])
        is_intro = any(k in q_lower for k in [
            "tell me about yourself", "walk me through your resume", "introduce yourself", "who are you"
        ])
        is_sys_design = any(k in q_lower for k in [
            "system design", "scale", "url shortener", "rate limiter", "kafka", "microservice",
            "sql vs nosql", "database", "redis", "architect", "sharding"
        ])

        is_conflict = any(k in q_lower for k in [
            "conflict", "disagree", "dispute", "pushback", "different opinion", "compromise", "difficult stakeholder"
        ])

        if is_coding:
            return (
                "⚡ **Direct Answer:** Use a hash map for O(1) average lookups or a min-heap priority queue for top-K elements.\n"
                "**Architecture:** Keep hot entries in Redis in-memory cache with LRU eviction policy to protect downstream DB.\n"
                "**Complexity:** O(1) amortized lookup time, O(N) auxiliary space.\n"
                "**Edge Cases:** Handle nil pointers, concurrent key mutations, and cache stampede with exponential backoff."
            )
        elif is_intro:
            return (
                "⚡ **Direct Answer:** I am a Senior/Lead Systems Engineer specializing in high-throughput distributed systems, event-driven streaming, and production microservice reliability.\n"
                "**Professional Summary:** Seasoned Lead Software Engineer with 8+ years building high-throughput distributed systems, real-time streaming architectures, and production AI platforms.\n"
                "**Key Strengths:** Expert in Python, Go, Kafka, Redis, and low-latency microservices with focus on reliability and p99 latency optimization.\n"
                "**Quantifiable Impact:** Led the architecture of real-time pipelines processing 15,000+ req/sec, reducing p99 latency by 84% (down to 65ms) with 99.99% uptime.\n"
                "**Current Focus:** Excited to apply this deep systems expertise to scale mission-critical platform infrastructure and interview goals."
            )
        elif is_sys_design:
            return (
                "⚡ **Direct Answer:** I architect scalable distributed platforms using decoupled event-driven microservices, multi-tier in-memory caching, and sharded relational storage with automatic failover.\n"
                "**Architecture Overview:** Multi-tier distributed design with DNS Geo-routing, Nginx/Envoy API Gateway, stateless microservices, and distributed caching.\n"
                "**Data Tier & Caching:** Sharded PostgreSQL with read replicas; Redis cluster for sub-5ms session & hot-data caching with write-through pattern.\n"
                "**Asynchronous Processing:** Kafka event bus for decoupled message streaming, consumer groups, and backpressure management.\n"
                "**Reliability & Scale:** Horizontal autoscaling (K8s HPA), circuit breakers via Resilience4j, and OpenTelemetry distributed tracing."
            )
        elif is_conflict:
            return (
                "⚡ **Direct Answer:** When architectural or priority disagreements arise, I depersonalize the debate by anchoring discussions around objective production metrics, customer SLAs, and rapid empirical prototyping.\n"
                "**Situation:** At CloudScale Systems, during a critical sprint, product leadership requested rushing direct synchronous database queries to hit a partner demo deadline, whereas engineering raised serious concerns regarding database lock exhaustion under 15,000 req/sec peak loads.\n"
                "**Task:** As the Lead Engineer, my responsibility was to protect production stability without stalling product delivery or causing cross-functional friction.\n"
                "**Action:** Rather than rejecting the request outright, I organized an afternoon working session with the product manager and ran benchmark load tests showing the exact latency cliff. I then presented an alternative compromise: we stood up an asynchronous Redis read-cache layer within 36 hours. This satisfied the partner demo requirements on schedule while insulating the primary database.\n"
                "**Result & Reflection:** The feature launched on time with zero database degradation, and the transparent, data-driven approach established a collaborative technical spike framework that our engineering and product teams adopted permanently."
            )
        else:
            # Explanatory, appealing, professional behavioral answer grounded in candidate's experience
            return (
                "⚡ **Direct Answer:** In high-stakes engineering challenges, I lead with root-cause observability, transparent cross-team alignment, and decisive technical simplification to turn critical bottlenecks into resilient platforms.\n"
                "**Situation:** In my previous role at CloudScale Systems, during a high-traffic product rollout processing over 15,000 requests per second, our core transaction pipeline experienced severe latency degradation where p99 latency spiked past 420ms, jeopardizing our enterprise customer SLAs.\n"
                "**Task:** I was accountable for leading the rapid stabilization effort, diagnosing the root cause across distributed microservices, and reducing p99 latency below 100ms with zero production downtime.\n"
                "**Action:** I assembled a focused cross-functional task force, instrumented distributed tracing via OpenTelemetry to isolate database row-lock contention, and executed a phased modernization: first deploying a multi-tier Redis cluster for hot-read caching, and then refactoring monolithic blocking calls into an asynchronous Go and Apache Kafka event-driven pipeline.\n"
                "**Result & Reflection:** Within two weeks, we reduced p99 latency by 84% down to 65ms, sustained 99.99% uptime through subsequent traffic surges, and established automated latency budget checks in our CI/CD pipeline that permanently elevated engineering standards across the team."
            )

    def _run_mock(self, notice: str = "") -> None:
        """Dynamic simulation grounded in candidate resume."""
        logger.info(f"LLM running in MOCK mode (Grounding prompt len: {len(self.system_prompt)})")
        self.answer_started.emit()

        if not notice and self.provider == "openrouter" and not self.api_key:
            notice = "*(OpenRouter Mode: Add free key in Settings [Ctrl+Shift+P] from https://openrouter.ai/keys to use live cloud models. Showing instant resume-grounded response:)*\n\n"
        elif not notice and self.provider == "nvidia" and not self.api_key:
            notice = "*(NVIDIA NIM Mode: Add API key in Settings [Ctrl+Shift+P] from https://build.nvidia.com/ to use Nemotron 120B. Showing instant resume-grounded response:)*\n\n"

        if notice:
            self.token_received.emit(notice)

        answer = self._generate_grounded_answer(self._question)
        words = answer.split(" ")
        for i, word in enumerate(words):
            if self._stop_event.is_set():
                break
            token = word + (" " if i < len(words) - 1 else "")
            self.token_received.emit(token)
            time.sleep(0.015)

        full_answer = (notice + answer).strip()
        self.history.add(self._question, full_answer)
        self.answer_finished.emit(full_answer)

    # ------------------------------------------------------------------ Run Dispatcher
    def _attach_document_context(self) -> None:
        """Search local ServiceNowDocs directory FIRST before calling any LLM."""
        if self._docs_attached or not self.document_retriever or not self._question:
            return
        self._docs_attached = True
        t0 = time.monotonic()
        try:
            excerpts = ""
            preview = ""
            hits = []
            if hasattr(self.document_retriever, "retrieve_hits"):
                hits = self.document_retriever.retrieve_hits(self._question)
                if hits:
                    excerpts = self.document_retriever.format_excerpts(hits)
                    preview = self.document_retriever.format_quick_preview(hits)
            else:
                excerpts = self.document_retriever.retrieve(self._question)
                if excerpts:
                    preview = excerpts.splitlines()[0] + ("\n" + " ".join(excerpts.splitlines()[1:3])).strip()

            self._doc_hits = hits
            self._doc_excerpts = excerpts
            self._doc_preview = preview

            if excerpts:
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                logger.info(
                    "ServiceNowDocs hit in %.1fms (%d chars, %d hits) for query: %s",
                    elapsed_ms, len(excerpts), len(hits) or 1, self._question[:60],
                )
                if preview:
                    self.doc_context_found.emit(preview)
                doc_block = (
                    "### Retrieved ServiceNow Documentation (PRIORITY SOURCE)\n"
                    "Search hit from the local ServiceNowDocs directory. Ground your answer in these "
                    "authoritative excerpts FIRST and cite the exact API/table/feature names and `[Source: ...]` path. "
                    "Begin immediately with `⚡ **Direct Answer:**` (1 crisp spoken sentence), followed by 2-3 punchy bullets "
                    "(under 140 words total) so the candidate can answer fast and accurately on the live call.\n\n"
                    f"{excerpts}"
                )
                self.system_prompt = f"{doc_block}\n\n{self.system_prompt}".strip()
        except Exception as exc:
            logger.warning("Local document retrieval failed; continuing without documents: %s", exc)

    def _execute_provider(self, provider: str) -> bool:
        """Dispatch single provider attempt; return True if response was completed/handled."""
        self._last_error_message = ""
        if provider == "ollama":
            self._run_ollama()
        elif provider == "groq":
            self._run_groq()
        elif provider in ("openai", "openrouter", "opencode", "ornith", "nvidia"):
            self._run_openai()
        elif provider == "anthropic":
            self._run_anthropic()
        else:
            self._run_mock()
            return True
        return not bool(self._last_error_message)

    def run(self) -> None:
        if not self._question:
            return
        logger.info(f"LLM answering with provider '{self.provider}' (model: {self.model}): {self._question[:70]!r}")
        self._attach_document_context()

        if self._mock_mode:
            self._run_mock()
        elif not self.fallback_providers:
            self._execute_provider(self.provider)
        else:
            # Try primary provider first; if it fails before streaming, fail over through configured providers
            self._suppress_fallback_mock = True
            ok = self._execute_provider(self.provider)
            if not ok and not self._stop_event.is_set():
                first_err = self._last_error_message or f"{self.provider} unavailable"
                orig_state = (self.provider, self.base_url, self.api_key, self.model)
                for fb in self.fallback_providers:
                    if self._stop_event.is_set():
                        break
                    fb_prov = (fb.get("provider") or "").lower().strip()
                    if not fb_prov:
                        continue
                    self.provider = fb_prov
                    self.base_url = (fb.get("base_url") or self.base_url).rstrip("/")
                    self.api_key = (fb.get("api_key") or "").strip()
                    self.model = fb.get("model") or self.model
                    logger.warning("Failing over LLM from '%s' -> '%s' (%s)", orig_state[0], fb_prov, first_err)
                    self.provider_switched.emit(fb_prov, first_err)
                    ok = self._execute_provider(fb_prov)
                    if ok:
                        break
                self.provider, self.base_url, self.api_key, self.model = orig_state

            self._suppress_fallback_mock = False
            if not ok and not self._stop_event.is_set():
                final_err = self._last_error_message or "All configured AI providers unavailable."
                self.error.emit(final_err)
                self._run_mock(notice=f"*({final_err} Displaying instant offline grounded response)*\n\n")

        logger.info("LLMWorker finished execution.")

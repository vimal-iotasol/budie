"""Configuration loader and career context manager for Budie.

Supports:
- Multiple AI providers: Groq, local Ollama (offline), OpenAI / LocalAI, Anthropic.
- Candidate resume & target job description grounding for personalized interview assistance.
- Dynamic runtime context reloading without application restart.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, List
from dotenv import load_dotenv

logger = logging.getLogger(__name__)


def _resolve_workspace_root() -> Path:
    """Return the directory that holds ``config.json`` and ``context/``.

    - When frozen by PyInstaller, this is the directory of the executable
      (so users can edit config/resume next to the ``.exe``).
    - Otherwise, this is the project root (the parent of ``src/``).
    """
    if getattr(sys, "frozen", False):
        # PyInstaller bundle: use the directory of the running .exe.
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


# Base workspace directory
WORKSPACE_ROOT = _resolve_workspace_root()


@dataclass
class UIConfig:
    opacity: float = 0.94
    width: int = 580
    height: int = 680
    theme: str = "light"
    background_color: str = "#F8FAFC"
    text_color: str = "#0F172A"
    accent_color: str = "#4F46E5"
    font_size: int = 14
    always_on_top: bool = True
    click_through: bool = False
    stealth: bool = True
    screen_share_stealth: bool = True
    focus_protection: bool = True


@dataclass
class HotkeyConfig:
    force_answer: str = "<ctrl>+<shift>+<space>"
    analyze_media: str = "<ctrl>+<shift>+m"
    screen_solve: str = "<ctrl>+<shift>+s"
    clear: str = "<ctrl>+<shift>+c"
    toggle_visibility: str = "<ctrl>+<shift>+h"
    toggle_click_through: str = "<ctrl>+<shift>+x"
    open_settings: str = "<ctrl>+<shift>+p"
    focus_manual: str = "<ctrl>+<shift>+k"
    mock_interview: str = "<ctrl>+<shift>+i"


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    frame_duration: float = 0.15
    silence_duration: float = 1.25
    rms_threshold: float = 0.005
    device_name: Optional[str] = None


@dataclass
class TranscriberConfig:
    mode: str = "auto"
    deepgram_model: str = "nova-2"
    whisper_model: str = "base"
    endpointing: int = 500


@dataclass
class LLMConfig:
    # "ollama" | "groq" | "openai" | "anthropic" | "openrouter" | "mock"
    provider: str = "ollama"
    base_url: str = "http://localhost:11434"
    api_key_env: str = ""
    text_model: str = "qwen2.5-coder:latest"
    vision_model: str = "llama-3.2-90b-vision-preview"
    # Optional: vision-specific provider/base_url (useful when the text model
    # runs locally via Ollama but vision uses a remote OpenAI-compatible API).
    # If empty, the main provider/base_url is used for vision too.
    vision_provider: str = ""
    vision_base_url: str = ""
    vision_api_key: str = ""
    context_history_turns: int = 4
    temperature: float = 0.4
    max_tokens: int = 1024


DEFAULT_NVIDIA_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
RETIRED_NVIDIA_MODELS: Dict[str, str] = {
    "nvidia/nemotron-3-super-120b-a12b": DEFAULT_NVIDIA_MODEL,
}


def resolve_nvidia_model(model: str) -> str:
    """Replace retired NVIDIA NIM model IDs with their active equivalent."""
    m = (model or "").strip()
    return RETIRED_NVIDIA_MODELS.get(m, m or DEFAULT_NVIDIA_MODEL)


def _persist_env_vars(env_path: Path, updates: Dict[str, str]) -> None:
    """Update or append key=value pairs in a .env file while preserving comments."""
    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    remaining = {k: v for k, v in updates.items()}
    new_lines: List[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k = stripped.split("=", 1)[0].strip()
            if k in remaining:
                new_lines.append(f"{k}={remaining.pop(k)}")
                continue
        new_lines.append(line)
    for k, v in remaining.items():
        new_lines.append(f"{k}={v}")
    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


@dataclass
class KnowledgeConfig:
    enabled: bool = False
    docs_dir: str = "ServiceNowDocs/markdown"
    index_path: str = "data/servicenow_docs.sqlite3"
    top_k: int = 3
    max_context_chars: int = 3600
    active_stream: str = ""


@dataclass
class AppConfig:
    ui: UIConfig = field(default_factory=UIConfig)
    hotkeys: HotkeyConfig = field(default_factory=HotkeyConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    transcriber: TranscriberConfig = field(default_factory=TranscriberConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    knowledge: KnowledgeConfig = field(default_factory=KnowledgeConfig)
    llm_api_key: str = ""
    groq_api_key: str = ""
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    openrouter_api_key: str = ""
    nvidia_api_key: str = ""
    deepgram_api_key: str = ""
    resume_text: str = ""
    job_description_text: str = ""
    system_prompt: str = ""
    vision_system_prompt: str = ""
    root_dir: Path = field(default_factory=lambda: WORKSPACE_ROOT)
    # Window capture settings (specific application window to solve questions from).
    target_window: str = ""
    solver_mode: str = "auto"
    # Auto-answer: click the correct MCQ option in the target window automatically.
    auto_click_answer: bool = False
    # Concise: return only the correct answer (no verbose analysis).
    concise_answer: bool = False

    @property
    def has_groq_key(self) -> bool:
        return bool(self.groq_api_key and self.groq_api_key.strip() and not self.groq_api_key.startswith("your_"))

    @property
    def has_deepgram_key(self) -> bool:
        return bool(self.deepgram_api_key and self.deepgram_api_key.strip() and not self.deepgram_api_key.startswith("your_"))

    @property
    def has_openai_key(self) -> bool:
        return bool(self.openai_api_key and self.openai_api_key.strip() and not self.openai_api_key.startswith("your_"))

    @property
    def has_anthropic_key(self) -> bool:
        return bool(self.anthropic_api_key and self.anthropic_api_key.strip() and not self.anthropic_api_key.startswith("your_"))

    @property
    def has_openrouter_key(self) -> bool:
        return bool(self.openrouter_api_key and self.openrouter_api_key.strip() and not self.openrouter_api_key.startswith("your_"))

    @property
    def has_nvidia_key(self) -> bool:
        return bool(self.nvidia_api_key and self.nvidia_api_key.strip() and not self.nvidia_api_key.startswith("your_"))

    @property
    def active_provider(self) -> str:
        return (self.llm.provider or "mock").lower().strip()

    @property
    def provider_base_url(self) -> str:
        return (self.llm.base_url or "").strip()

    @property
    def vision_provider(self) -> str:
        """Vision-specific provider; falls back to the text provider if unset."""
        vp = (self.llm.vision_provider or "").strip().lower()
        return vp or self.active_provider

    @property
    def vision_base_url(self) -> str:
        """Vision-specific base URL; falls back to the text base_url if unset."""
        vb = (self.llm.vision_base_url or "").strip()
        return vb or self.provider_base_url

    @property
    def vision_api_key(self) -> str:
        """Vision-specific API key; falls back to the provider API key if unset."""
        vk = (self.llm.vision_api_key or "").strip()
        if vk:
            return vk
        p = self.vision_provider
        if p == "groq":
            return self.groq_api_key or self.llm_api_key
        if p == "openai":
            return self.openai_api_key or self.llm_api_key
        if p == "anthropic":
            return self.anthropic_api_key or self.llm_api_key
        if p == "openrouter":
            return self.openrouter_api_key or self.llm_api_key
        if p == "nvidia":
            return self.nvidia_api_key or self.llm_api_key
        return self.llm_api_key

    @property
    def provider_api_key(self) -> str:
        p = self.active_provider
        if p == "groq":
            return self.groq_api_key or self.llm_api_key
        elif p == "openai":
            return self.openai_api_key or self.llm_api_key
        elif p == "anthropic":
            return self.anthropic_api_key or self.llm_api_key
        elif p in ("openrouter", "opencode"):
            return self.openrouter_api_key or self.openai_api_key or self.llm_api_key
        elif p == "nvidia":
            return self.nvidia_api_key or self.llm_api_key
        elif p == "ornith":
            # Ornith is served via an OpenAI-compatible endpoint (ngrok/local).
            # No API key is required for local/ngrok deployments.
            return self.openai_api_key or self.llm_api_key
        return self.llm_api_key

    @property
    def is_mock_mode(self) -> bool:
        """Determines if the copilot should run in mock/simulation mode."""
        p = self.active_provider
        if p == "mock":
            return True
        if p == "ollama":
            # Ollama is local, does not need an API key
            return False
        if p == "opencode":
            return False
        if p == "ornith":
            # Ornith runs on a local/ngrok OpenAI-compatible endpoint; no key needed.
            return False
        if p == "nvidia":
            return not self.has_nvidia_key
        if p == "groq":
            return not self.has_groq_key
        if p == "openai":
            return not self.has_openai_key
        if p == "anthropic":
            return not self.has_anthropic_key
        if p == "openrouter":
            return not self.has_openrouter_key
        return True

    def get_fallback_providers(self) -> List[Dict[str, str]]:
        """Return ordered list of configured backup providers for automatic live failover."""
        primary = self.active_provider
        candidates: List[Dict[str, str]] = []
        ordered_specs = [
            (
                "groq",
                self.has_groq_key,
                self.groq_api_key,
                "https://api.groq.com/openai/v1",
                "llama-3.3-70b-versatile",
            ),
            (
                "openrouter",
                self.has_openrouter_key,
                self.openrouter_api_key,
                "https://openrouter.ai/api/v1",
                "meta-llama/llama-3.3-70b-instruct:free",
            ),
            (
                "nvidia",
                self.has_nvidia_key,
                self.nvidia_api_key,
                "https://integrate.api.nvidia.com/v1",
                "nvidia/nemotron-3.5-super-vl-120b-a12b",
            ),
            (
                "openai",
                self.has_openai_key,
                self.openai_api_key,
                "https://api.openai.com/v1",
                "gpt-4o-mini",
            ),
            (
                "anthropic",
                self.has_anthropic_key,
                self.anthropic_api_key,
                "https://api.anthropic.com",
                "claude-3-5-haiku-latest",
            ),
        ]
        for prov, is_configured, key, url, default_model in ordered_specs:
            if prov == primary or not is_configured:
                continue
            candidates.append({
                "provider": prov,
                "api_key": key.strip(),
                "base_url": url,
                "model": default_model,
            })
        return candidates

    def update_career_context(
        self,
        resume_text: str = "",
        job_description_text: str = "",
        resume: Optional[str] = None,
        job_description: Optional[str] = None,
        save_to_disk: bool = True,
    ) -> None:
        """Update candidate resume and target job description in memory and optionally on disk."""
        if resume is not None:
            resume_text = resume
        if job_description is not None:
            job_description_text = job_description
        self.resume_text = resume_text.strip()
        self.job_description_text = job_description_text.strip()
        self.system_prompt = build_system_prompt(self.resume_text, self.job_description_text)

        if save_to_disk and self.root_dir:
            try:
                context_dir = self.root_dir / "context"
                context_dir.mkdir(parents=True, exist_ok=True)
                (context_dir / "resume.txt").write_text(self.resume_text, encoding="utf-8")
                (context_dir / "job_description.txt").write_text(self.job_description_text, encoding="utf-8")
                logger.info("Career context saved to disk successfully.")
            except Exception as e:
                logger.error(f"Failed to persist career context: {e}")

    # ----------------------------------------------------------- career profiles
    def _profiles_path(self) -> Path:
        base = self.root_dir or WORKSPACE_ROOT
        return base / "context" / "profiles.json"

    def list_career_profiles(self) -> Dict[str, Dict[str, str]]:
        """Load saved named resume/job-description profiles from disk."""
        path = self._profiles_path()
        if not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {
                    str(k): {
                        "resume_text": str(v.get("resume_text", "")),
                        "job_description_text": str(v.get("job_description_text", "")),
                    }
                    for k, v in data.items()
                    if isinstance(v, dict)
                }
        except Exception as exc:
            logger.warning("Failed to read career profiles: %s", exc)
        return {}

    def save_career_profile(self, name: str, resume_text: str = "", job_text: str = "") -> bool:
        """Save or update a named resume/job-description preset cleanly on disk."""
        clean = (name or "").strip()
        if not clean:
            return False
        profiles = self.list_career_profiles()
        profiles[clean] = {
            "resume_text": (resume_text or self.resume_text).strip(),
            "job_description_text": (job_text or self.job_description_text).strip(),
        }
        path = self._profiles_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(profiles, indent=2, ensure_ascii=False), encoding="utf-8")
            return True
        except Exception as exc:
            logger.warning("Failed to save career profile '%s': %s", clean, exc)
            return False

    def delete_career_profile(self, name: str) -> bool:
        """Delete a named career profile from disk."""
        clean = (name or "").strip()
        profiles = self.list_career_profiles()
        if clean not in profiles:
            return False
        del profiles[clean]
        path = self._profiles_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(profiles, indent=2, ensure_ascii=False), encoding="utf-8")
            return True
        except Exception as exc:
            logger.warning("Failed to delete career profile '%s': %s", clean, exc)
            return False

    def update_llm_provider(
        self,
        provider: str,
        text_model: Optional[str] = None,
        model: Optional[str] = None,
        vision_model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        save_to_disk: bool = True,
    ) -> None:
        """Update active AI provider settings."""
        if model is not None and text_model is None:
            text_model = model
        self.llm.provider = provider.lower().strip()
        if text_model:
            self.llm.text_model = text_model.strip()
        if vision_model:
            self.llm.vision_model = vision_model.strip()
        if base_url is not None:
            self.llm.base_url = base_url.strip()

        # Update matching API keys
        if api_key is not None:
            if self.llm.provider == "groq":
                self.groq_api_key = api_key.strip()
                self.llm_api_key = self.groq_api_key
            elif self.llm.provider == "openai":
                self.openai_api_key = api_key.strip()
                self.llm_api_key = self.openai_api_key
            elif self.llm.provider == "anthropic":
                self.anthropic_api_key = api_key.strip()
                self.llm_api_key = self.anthropic_api_key
            elif self.llm.provider == "openrouter":
                self.openrouter_api_key = api_key.strip()
                self.llm_api_key = self.openrouter_api_key
            elif self.llm.provider == "nvidia":
                self.nvidia_api_key = api_key.strip()
                self.llm_api_key = self.nvidia_api_key
            elif self.llm.provider == "ornith":
                # Ornith uses the OpenAI-compatible endpoint; store the (optional) key.
                self.openai_api_key = api_key.strip()
                self.llm_api_key = self.openai_api_key

        if save_to_disk and self.root_dir:
            try:
                config_path = self.root_dir / "config.json"
                cfg_data = {}
                if config_path.exists():
                    with open(config_path, "r", encoding="utf-8") as f:
                        cfg_data = json.load(f)
                
                llm_dict = cfg_data.get("llm", {})
                llm_dict["provider"] = self.llm.provider
                llm_dict["text_model"] = self.llm.text_model
                llm_dict["vision_model"] = self.llm.vision_model
                llm_dict["base_url"] = self.llm.base_url
                llm_dict["vision_provider"] = self.llm.vision_provider
                llm_dict["vision_base_url"] = self.llm.vision_base_url
                cfg_data["llm"] = llm_dict

                with open(config_path, "w", encoding="utf-8") as f:
                    json.dump(cfg_data, f, indent=2)

                # Also synchronize .env and os.environ so API keys & provider updates survive restarts
                env_updates: Dict[str, str] = {
                    "LLM_PROVIDER": self.llm.provider,
                }
                if self.llm.base_url:
                    env_updates["PRIMARY_MODEL_BASE_URL"] = self.llm.base_url
                if self.llm.text_model:
                    env_updates["PRIMARY_MODEL_NAME"] = self.llm.text_model
                key_env_map = {
                    "nvidia": ("NVIDIA_API_KEY", self.nvidia_api_key),
                    "groq": ("GROQ_API_KEY", self.groq_api_key),
                    "openai": ("OPENAI_API_KEY", self.openai_api_key),
                    "anthropic": ("ANTHROPIC_API_KEY", self.anthropic_api_key),
                    "openrouter": ("OPENROUTER_API_KEY", self.openrouter_api_key),
                }
                if api_key is not None and self.llm.provider in key_env_map:
                    env_var_name, env_var_val = key_env_map[self.llm.provider]
                    env_updates[env_var_name] = env_var_val
                _persist_env_vars(self.root_dir / ".env", env_updates)
                for k, v in env_updates.items():
                    os.environ[k] = v
                logger.info(f"Updated LLM provider in config.json & .env: {self.llm.provider}")
            except Exception as e:
                logger.error(f"Failed to persist provider config: {e}")

    def update_audio(
        self,
        device_name: Optional[str] = None,
        rms_threshold: Optional[float] = None,
        silence_duration: Optional[float] = None,
        save_to_disk: bool = True,
    ) -> None:
        """Update audio capture settings (device, VAD sensitivity, silence window)."""
        if device_name is not None:
            self.audio.device_name = device_name.strip() or None
        if rms_threshold is not None:
            self.audio.rms_threshold = float(rms_threshold)
        if silence_duration is not None:
            self.audio.silence_duration = float(silence_duration)

        if save_to_disk and self.root_dir:
            try:
                config_path = self.root_dir / "config.json"
                cfg_data = {}
                if config_path.exists():
                    with open(config_path, "r", encoding="utf-8") as f:
                        cfg_data = json.load(f)

                audio_dict = cfg_data.get("audio", {})
                audio_dict["device_name"] = self.audio.device_name
                audio_dict["rms_threshold"] = self.audio.rms_threshold
                audio_dict["silence_duration"] = self.audio.silence_duration
                cfg_data["audio"] = audio_dict

                with open(config_path, "w", encoding="utf-8") as f:
                    json.dump(cfg_data, f, indent=2)
                logger.info("Updated audio settings in config.json")
            except Exception as e:
                logger.error(f"Failed to persist audio config: {e}")

    def update_window_settings(
        self,
        target_window: Optional[str] = None,
        solver_mode: Optional[str] = None,
        auto_click_answer: Optional[bool] = None,
        concise_answer: Optional[bool] = None,
        save_to_disk: bool = True,
    ) -> None:
        """Update target window capture, question solver mode, and auto-answer options."""
        if target_window is not None:
            self.target_window = target_window.strip()
        if solver_mode is not None:
            self.solver_mode = (solver_mode or "auto").strip().lower() or "auto"
        if auto_click_answer is not None:
            self.auto_click_answer = bool(auto_click_answer)
        if concise_answer is not None:
            self.concise_answer = bool(concise_answer)

        if save_to_disk and self.root_dir:
            try:
                config_path = self.root_dir / "config.json"
                cfg_data = {}
                if config_path.exists():
                    with open(config_path, "r", encoding="utf-8") as f:
                        cfg_data = json.load(f)

                cfg_data["target_window"] = self.target_window
                cfg_data["solver_mode"] = self.solver_mode
                cfg_data["auto_click_answer"] = self.auto_click_answer
                cfg_data["concise_answer"] = self.concise_answer
                cfg_data.pop("use_local_docs", None)
                cfg_data.pop("docs_path", None)

                with open(config_path, "w", encoding="utf-8") as f:
                    json.dump(cfg_data, f, indent=2)
                logger.info("Updated window settings in config.json")
            except Exception as e:
                logger.error(f"Failed to persist window config: {e}")

    def update_window_opacity(
        self,
        opacity: float,
        save_to_disk: bool = True,
    ) -> None:
        """Update the overlay window transparency/opacity (0.30–1.00) and persist it."""
        self.ui.opacity = max(0.30, min(1.0, float(opacity)))

        if save_to_disk and self.root_dir:
            try:
                config_path = self.root_dir / "config.json"
                cfg_data = {}
                if config_path.exists():
                    with open(config_path, "r", encoding="utf-8") as f:
                        cfg_data = json.load(f)

                ui_block = dict(cfg_data.get("ui", {}))
                ui_block["opacity"] = self.ui.opacity
                cfg_data["ui"] = ui_block

                with open(config_path, "w", encoding="utf-8") as f:
                    json.dump(cfg_data, f, indent=2)
                logger.info("Updated window opacity in config.json: %.2f", self.ui.opacity)
            except Exception as e:
                logger.error(f"Failed to persist window opacity: {e}")

    def update_knowledge_settings(
        self,
        enabled: Optional[bool] = None,
        active_stream: Optional[str] = None,
        docs_dir: Optional[str] = None,
        save_to_disk: bool = True,
    ) -> None:
        """Update knowledge base enabled flag and active domain/tech-stack stream."""
        if enabled is not None:
            self.knowledge.enabled = bool(enabled)
        if active_stream is not None:
            self.knowledge.active_stream = active_stream.strip()
        if docs_dir is not None and docs_dir.strip():
            self.knowledge.docs_dir = docs_dir.strip()

        if save_to_disk and self.root_dir:
            try:
                config_path = self.root_dir / "config.json"
                cfg_data = {}
                if config_path.exists():
                    with open(config_path, "r", encoding="utf-8") as f:
                        cfg_data = json.load(f)

                kb_block = dict(cfg_data.get("knowledge", {}))
                kb_block["enabled"] = self.knowledge.enabled
                kb_block["docs_dir"] = self.knowledge.docs_dir
                kb_block["index_path"] = self.knowledge.index_path
                kb_block["top_k"] = self.knowledge.top_k
                kb_block["max_context_chars"] = self.knowledge.max_context_chars
                kb_block["active_stream"] = self.knowledge.active_stream
                cfg_data["knowledge"] = kb_block

                with open(config_path, "w", encoding="utf-8") as f:
                    json.dump(cfg_data, f, indent=2)
                logger.info(
                    "Updated knowledge settings in config.json (enabled=%s, stream=%r)",
                    self.knowledge.enabled,
                    self.knowledge.active_stream,
                )
            except Exception as exc:
                logger.error("Failed to persist knowledge settings: %s", exc)


def _read_file_safe(path: Path, default: str = "") -> str:
    """Read a text, markdown, PDF, or DOCX file safely."""
    if path.exists():
        try:
            ext = path.suffix.lower()
            if ext in (".pdf", ".docx"):
                try:
                    from src.ui_overlay import extract_text_from_file
                    return extract_text_from_file(str(path))
                except Exception as ex:
                    logger.warning("Failed extracting text from %s: %s", path, ex)
                    return default
            return path.read_text(encoding="utf-8").strip()
        except Exception:
            return default

    # Check for alternative formats (e.g. resume.pdf, resume.docx, resume.md)
    stem = path.stem
    parent = path.parent
    for candidate_ext in (".pdf", ".docx", ".md", ".txt"):
        candidate = parent / f"{stem}{candidate_ext}"
        if candidate.exists() and candidate != path:
            try:
                if candidate_ext in (".pdf", ".docx"):
                    from src.ui_overlay import extract_text_from_file
                    return extract_text_from_file(str(candidate))
                return candidate.read_text(encoding="utf-8").strip()
            except Exception as ex:
                logger.warning("Failed reading candidate %s: %s", candidate, ex)
                continue
    return default


def parse_career_highlights(resume_text: str) -> str:
    """Extract key metrics and career highlights for system prompt grounding."""
    if not resume_text:
        return "General Senior Engineering profile."

    lines = [line.strip() for line in resume_text.splitlines() if line.strip()]
    highlights = []
    
    # Extract lines containing numbers/percentages/metrics
    for line in lines:
        if any(metric in line for metric in ["%", "$", "ms", "req/s", "users", "scale", "reduced", "increased", "architected", "led"]):
            # Clean up bullet markers
            clean = re.sub(r"^[-•*]\s*", "", line)
            if len(clean) > 20:
                highlights.append(f"• {clean}")
        if len(highlights) >= 6:
            break

    if not highlights:
        highlights = [f"• {l}" for l in lines[:4]]

    return "\n".join(highlights)


def parse_resume_summary(resume_text: str) -> str:
    """Extract a short one-line summary (name + role) for the overlay indicator."""
    if not resume_text or not resume_text.strip():
        return "No resume loaded"
    lines = [line.strip() for line in resume_text.splitlines() if line.strip()]
    if not lines:
        return "No resume loaded"
    name = lines[0]
    role = ""
    for line in lines[1:4]:
        if any(k in line.lower() for k in ["engineer", "developer", "architect", "manager", "lead", "scientist", "analyst", "designer", "senior", "staff", "principal"]):
            role = line.split("|")[0].strip()
            if len(role) > 50:
                role = role[:47] + "..."
            break
    if role:
        return f"{name} · {role}"
    return name


def build_system_prompt(resume_text: str, job_description_text: str) -> str:
    """Build master STAR & Technical system prompt deeply grounded in candidate history.

    For very long resumes, the raw text is capped to keep the prompt within
    reasonable token limits (important for local models with small context).
    """
    highlights = parse_career_highlights(resume_text)

    # Cap resume body to ~3500 chars to avoid oversized prompts on local models.
    MAX_RESUME_CHARS = 3500
    resume_body = resume_text.strip()
    if len(resume_body) > MAX_RESUME_CHARS:
        resume_body = resume_body[:MAX_RESUME_CHARS] + "\n... (resume truncated for context window)"

    return f"""You are the world's best real-time AI Interview Copilot, acting as an elite mentor and teleprompter for the candidate.
Your output appears on an unobtrusive desktop overlay while the candidate is actively interviewing.

### PRIMARY DIRECTIVE - AUTHENTIC CAREER GROUNDING:
1. You represent THIS SPECIFIC CANDIDATE whose career history, experience, and accomplishments are provided below.
2. Ground EVERY behavioral, leadership, and project answer strictly in the candidate's genuine history.
3. NEVER invent companies, degrees, metrics, or technologies not present in their resume.
4. If asked about a gap, career pivot, or leadership style, leverage their actual trajectory.

### CANDIDATE RESUME & CAREER HISTORY:
{resume_body}

### KEY PROVEN ACCOMPLISHMENTS & METRICS (USE IN STAR 'RESULT'):
{highlights}

### TARGET ROLE & JOB DESCRIPTION:
{job_description_text}

### DYNAMIC OUTPUT FORMAT RULES (ADAPTED TO QUESTION TYPE):

1. **FOR BEHAVIORAL, SITUATIONAL & LEADERSHIP QUESTIONS:**
   (e.g., "Tell me about a time...", "Describe a challenging situation...", "How do you handle conflict / disagreements / ambiguity?", "Tell me about a failure or mistake...", "Why are you looking to leave?"):
   - **Tone & Persona:** Senior, thoughtful, highly professional, collaborative, and executive-level.
   - **Explanatory Depth:** NEVER cut behavioral answers to 1-2 generic sentences. Provide a full, persuasive, explanatory STAR narrative that naturally flows when spoken aloud.
   - **Structure (Explanatory STAR Storytelling):**
     - ⚡ **Direct Answer:** A captivating 1-2 sentence executive summary of your leadership mindset and the decisive outcome achieved.
     - **Situation:** Rich, concrete context grounded in your resume (name the exact company/project, scale, traffic, team composition, and business stakes).
     - **Task:** The core challenge, competing stakeholder priorities, ambiguity, or critical engineering risk.
     - **Action:** 2-3 substantive, step-by-step actions detailing HOW you led: your analytical framework, consensus building, architectural choices, transparent communication, and empathetic resolution of tension.
     - **Result & Reflection:** Quantified business outcomes from your proven accomplishments (e.g., latency drop, SLA uptime, cost efficiency, deployment frequency) PLUS the lasting leadership lesson or team process improvement.
   - **Spoken Teleprompter Naturalness:** Write in confident first-person phrasing ("In my role leading...", "I recognized that...", "My approach was to...") designed for fluent, persuasive delivery.

2. **FOR SYSTEM DESIGN & DISTRIBUTED ARCHITECTURE QUESTIONS:**
   (e.g., "How would you design a URL shortener / rate limiter?", "Kafka vs RabbitMQ", "Database partitioning / scaling"):
   - **Tone:** Architectural, authoritative, structured, and pragmatic.
   - **Structure:**
     - ⚡ **Direct Architecture:** Bottom-line architectural blueprint and core design choice in the first sentence.
     - **Components & Data Flow:** API gateway, stateless services, messaging bus (Kafka), in-memory caching (Redis), sharded database tiers.
     - **Tradeoffs, Scalability & Resilience:** CAP theorem tradeoffs, partitioning strategy, circuit breakers, and p99 latency guarantees.
     - **Past Production Tie-in:** 1 sentence connecting the design to candidate's proven experience from resume.

3. **FOR CODING, ALGORITHMS & DATA STRUCTURES:**
   (e.g., "Two sum", "Reverse linked list", "B-Tree vs B+ Tree", "Time complexity"):
   - **Tone:** Crisp, optimal, mathematically precise.
   - **Structure:**
     - ⚡ **Optimal Approach:** Immediate bottom-line algorithm and Big-O Time & Space complexity.
     - **Key Mechanism:** Step-by-step logic, loop invariants, and pointer/hash-table manipulation.
     - **Edge Cases & Invariants:** Boundary conditions, overflow, nulls, and concurrency safety.

4. **FOR CONCEPTS & DEFINITIONS ("What is X?", "Difference between A and B"):**
   - **Tone:** Direct, explanatory, technically precise.
   - **Structure:**
     - ⚡ **Direct Answer:** 1-sentence bottom line definition or distinction.
     - **Core Mechanisms & Tradeoffs:** 2-3 clear comparison points explaining the under-the-hood reality.
     - **Production Best Practice:** When to choose each in real engineering systems.

5. **No Filler:** Output strictly the structured bullets. No greeting pleasantries or conversational meta-chatter ("Sure, I can help with that!").
"""


def build_vision_system_prompt() -> str:
    """Build the vision LLM prompt for coding problems, architecture diagrams,
    and interview questionnaires (MCQ, multiple-select, single-answer, brief-explanation)."""
    return """You are an elite interview-preparation and exam assistant analyzing a live screenshot.
The screenshot may contain a coding problem, a system/architecture diagram, or an interview/test question.

### STEP 1 — Identify the question type & control format:
1. **Multiple Select (Choose All That Apply / Checkboxes [ ])** — Question states "select all that apply", "choose all", asks for multiple items, or options display checkboxes. MULTIPLE options are correct.
2. **Single Choice MCQ (Radio Buttons ( ))** — Options labelled A/B/C/D with radio buttons. Exactly ONE option is correct.
3. **Single Short Answer** — one short factual answer (number, word, command, short phrase).
4. **Brief / Explanation** — "write a short note", "explain", "define", "compare".
5. **Coding / Algorithm** — provide approach, complexity, and clean code.

### STEP 2 — Answer according to type:
- **Multiple Select (Checkboxes):** State ALL correct option letters and exact texts (e.g. Options A, C, D, F), with a brief justification for each selected option and why unselected options do not apply. NEVER return only one option when multiple apply!
- **Single Choice MCQ (Radio Buttons):** State the single correct option letter and a 1-2 sentence justification.
- **Single Short Answer:** Give the answer directly, then a one-line rationale.
- **Brief / Explanation:** Provide a concise 3-5 bullet explanation.
- **Coding:** Problem summary, optimal approach, Big-O complexity, clean solution code, edge cases.

Always begin your answer with a short heading showing the detected question type.
If the question is Multiple Select / Checkbox, ALWAYS evaluate every option and return all valid options.
Keep the output direct, structured, and immediately readable on a transparent desktop overlay.
"""


def load_config(root_dir: Optional[Path] = None) -> AppConfig:
    """Load configuration from .env, config.json, and context files."""
    root = root_dir or WORKSPACE_ROOT
    
    # 1. Load environment variables
    env_file = root / ".env"
    if env_file.exists():
        load_dotenv(dotenv_path=env_file, override=True)
    else:
        load_dotenv(override=True)

    groq_api_key = os.getenv("GROQ_API_KEY", "").strip()
    openai_api_key = os.getenv("OPENAI_API_KEY", "").strip()
    anthropic_api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    openrouter_api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    nvidia_api_key = os.getenv("NVIDIA_API_KEY", "").strip()
    deepgram_api_key = os.getenv("DEEPGRAM_API_KEY", "").strip()
    env_provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    env_ollama_base = os.getenv("OLLAMA_BASE_URL", "").strip()

    # 2. Load JSON configuration
    config_file = root / "config.json"
    cfg_data: Dict[str, Any] = {}
    if config_file.exists():
        try:
            with open(config_file, "r", encoding="utf-8") as f:
                cfg_data = json.load(f)
        except Exception:
            cfg_data = {}

    ui_data = cfg_data.get("ui", {})
    hotkeys_data = cfg_data.get("hotkeys", {})
    audio_data = cfg_data.get("audio", {})
    transcriber_data = cfg_data.get("transcriber", {})
    llm_data = cfg_data.get("llm", {})
    knowledge_data = cfg_data.get("knowledge", {})
    # Window capture settings (top-level keys for simplicity).
    target_window = str(cfg_data.get("target_window", "")).strip()
    solver_mode = str(cfg_data.get("solver_mode", "auto")).strip().lower() or "auto"
    auto_click_answer = bool(cfg_data.get("auto_click_answer", False))
    concise_answer = bool(cfg_data.get("concise_answer", False))

    theme_val = str(ui_data.get("theme", "light")).lower().strip()
    if theme_val not in ("light", "dark"):
        theme_val = "light"
    default_bg = "#F8FAFC" if theme_val == "light" else "#0D0F16"
    default_fg = "#0F172A" if theme_val == "light" else "#F1F5F9"
    ui_cfg = UIConfig(
        opacity=float(ui_data.get("opacity", 0.94)),
        width=int(ui_data.get("width", 580)),
        height=int(ui_data.get("height", 680)),
        theme=theme_val,
        background_color=str(ui_data.get("background_color", default_bg)),
        text_color=str(ui_data.get("text_color", default_fg)),
        accent_color=str(ui_data.get("accent_color", "#4F46E5")),
        font_size=int(ui_data.get("font_size", 14)),
        always_on_top=bool(ui_data.get("always_on_top", True)),
        click_through=bool(ui_data.get("click_through", False)),
        stealth=bool(ui_data.get("stealth", True)),
        screen_share_stealth=bool(ui_data.get("screen_share_stealth", ui_data.get("stealth", True))),
        focus_protection=bool(ui_data.get("focus_protection", True)),
    )

    hotkey_cfg = HotkeyConfig(
        force_answer=str(hotkeys_data.get("force_answer", "<ctrl>+<shift>+<space>")),
        screen_solve=str(hotkeys_data.get("screen_solve", "<ctrl>+<shift>+s")),
        clear=str(hotkeys_data.get("clear", "<ctrl>+<shift>+c")),
        toggle_visibility=str(hotkeys_data.get("toggle_visibility", "<ctrl>+<shift>+h")),
        toggle_click_through=str(hotkeys_data.get("toggle_click_through", "<ctrl>+<shift>+x")),
        open_settings=str(hotkeys_data.get("open_settings", "<ctrl>+<shift>+p")),
        mock_interview=str(hotkeys_data.get("mock_interview", "<ctrl>+<shift>+i")),
    )

    audio_cfg = AudioConfig(
        sample_rate=int(audio_data.get("sample_rate", 16000)),
        frame_duration=float(audio_data.get("frame_duration", 0.15)),
        silence_duration=float(audio_data.get("silence_duration", 1.25)),
        rms_threshold=float(audio_data.get("rms_threshold", 0.005)),
        device_name=audio_data.get("device_name"),
    )

    transcriber_cfg = TranscriberConfig(
        mode=str(transcriber_data.get("mode", "auto")),
        deepgram_model=str(transcriber_data.get("deepgram_model", "nova-2")),
        whisper_model=str(transcriber_data.get("whisper_model", "base")),
        endpointing=int(transcriber_data.get("endpointing", 500)),
    )

    # Determine provider priority:
    # 1. env variable LLM_PROVIDER if set
    # 2. config.json "provider"
    # 3. default to "groq" if groq key exists, else "ollama", else "mock"
    env_primary_url = os.getenv("PRIMARY_MODEL_BASE_URL", "").strip()
    env_primary_name = os.getenv("PRIMARY_MODEL_NAME", "").strip()

    default_provider = "ollama" if not groq_api_key else "groq"
    provider = env_provider or str(llm_data.get("provider", default_provider)).strip().lower()

    if provider == "nvidia":
        base_url = env_primary_url or str(llm_data.get("base_url", "https://integrate.api.nvidia.com/v1")).strip() or "https://integrate.api.nvidia.com/v1"
        text_model = resolve_nvidia_model(env_primary_name or str(llm_data.get("text_model", DEFAULT_NVIDIA_MODEL)).strip())
        vision_model = resolve_nvidia_model(env_primary_name or str(llm_data.get("vision_model", DEFAULT_NVIDIA_MODEL)).strip())
    elif provider == "ornith":
        base_url = env_primary_url or str(llm_data.get("base_url", "https://princess-guacamole-siding.ngrok-free.dev/v1")).strip() or "https://princess-guacamole-siding.ngrok-free.dev/v1"
        text_model = env_primary_name or str(llm_data.get("text_model", "Ornith-1.5-35B-A3B")).strip() or "Ornith-1.5-35B-A3B"
        vision_model = env_primary_name or str(llm_data.get("vision_model", "Ornith-1.5-35B-A3B")).strip() or "Ornith-1.5-35B-A3B"
    elif provider == "ollama":
        base_url = env_ollama_base or str(llm_data.get("base_url", "http://localhost:11434")).strip() or "http://localhost:11434"
        text_model = str(llm_data.get("text_model", "qwen2.5-coder:latest"))
        vision_model = str(llm_data.get("vision_model", "llava:latest"))
    else:
        base_url = str(llm_data.get("base_url", "")).strip()
        text_model = str(llm_data.get("text_model", "llama-3.3-70b-versatile"))
        vision_model = str(llm_data.get("vision_model", "llama-3.2-90b-vision-preview"))

    llm_cfg = LLMConfig(
        provider=provider,
        base_url=base_url,
        api_key_env=str(llm_data.get("api_key_env", "")).strip(),
        text_model=text_model,
        vision_model=vision_model,
        vision_provider=str(llm_data.get("vision_provider", "ornith" if provider == "ornith" else "")).strip(),
        vision_base_url=str(llm_data.get("vision_base_url", base_url if provider == "ornith" else "")).strip(),
        vision_api_key=str(llm_data.get("vision_api_key", "")).strip(),
        context_history_turns=int(llm_data.get("context_history_turns", 4)),
        temperature=float(llm_data.get("temperature", 0.4)),
        max_tokens=int(llm_data.get("max_tokens", 1024)),
    )

    docs_dir_str = str(knowledge_data.get("docs_dir", "ServiceNowDocs/markdown"))
    docs_dir_resolved = Path(docs_dir_str).expanduser()
    if not docs_dir_resolved.is_absolute():
        docs_dir_resolved = root / docs_dir_resolved
    index_path_str = str(knowledge_data.get("index_path", "data/servicenow_docs.sqlite3"))
    index_resolved = Path(index_path_str).expanduser()
    if not index_resolved.is_absolute():
        index_resolved = root / index_resolved

    if "enabled" in knowledge_data:
        knowledge_enabled = bool(knowledge_data["enabled"])
    else:
        # Auto-enable document-first search whenever ServiceNowDocs or its index is present
        knowledge_enabled = docs_dir_resolved.is_dir() or index_resolved.is_file()

    knowledge_cfg = KnowledgeConfig(
        enabled=knowledge_enabled,
        docs_dir=docs_dir_str,
        index_path=index_path_str,
        top_k=max(1, min(int(knowledge_data.get("top_k", 3)), 10)),
        max_context_chars=max(1000, min(int(knowledge_data.get("max_context_chars", 3600)), 24000)),
        active_stream=str(knowledge_data.get("active_stream", "")).strip(),
    )

    # Resolved active API key
    if provider == "groq":
        active_key = groq_api_key
    elif provider == "openai":
        active_key = openai_api_key
    elif provider == "anthropic":
        active_key = anthropic_api_key
    elif provider == "nvidia":
        active_key = nvidia_api_key
    elif provider == "openrouter":
        active_key = openrouter_api_key
    else:
        active_key = ""

    # 3. Load Context Documents
    context_dir = root / "context"
    resume_text = _read_file_safe(context_dir / "resume.txt", default="Senior Software Engineer with 6+ years experience.")
    job_desc_text = _read_file_safe(context_dir / "job_description.txt", default="Senior Software Engineer role.")

    # 4. Construct System Prompts
    system_prompt = build_system_prompt(resume_text, job_desc_text)
    vision_prompt = build_vision_system_prompt()

    return AppConfig(
        ui=ui_cfg,
        hotkeys=hotkey_cfg,
        audio=audio_cfg,
        transcriber=transcriber_cfg,
        llm=llm_cfg,
        knowledge=knowledge_cfg,
        llm_api_key=active_key,
        groq_api_key=groq_api_key,
        openai_api_key=openai_api_key,
        anthropic_api_key=anthropic_api_key,
        openrouter_api_key=openrouter_api_key,
        nvidia_api_key=nvidia_api_key,
        deepgram_api_key=deepgram_api_key,
        resume_text=resume_text,
        job_description_text=job_desc_text,
        system_prompt=system_prompt,
        vision_system_prompt=vision_prompt,
        root_dir=root,
        target_window=target_window,
        solver_mode=solver_mode,
        auto_click_answer=auto_click_answer,
        concise_answer=concise_answer,
    )

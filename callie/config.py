"""Persistent configuration management for Callie."""

from __future__ import annotations

import copy
import json
import os
import platform
import stat
import threading
from pathlib import Path
from typing import Any

CONFIG_DIR = Path(os.environ.get("CALLIE_CONFIG_DIR") or (Path.home() / ".config" / "callie"))
DATA_DIR = Path(os.environ.get("CALLIE_DATA_DIR") or (Path.home() / ".local" / "share" / "callie"))
CONFIG_PATH = CONFIG_DIR / "config.json"
BENCHMARKS_PATH = CONFIG_DIR / "benchmarks.json"
STT_BENCHMARK_REPORT_PATH = CONFIG_DIR / "stt_benchmark_report.json"
REGISTRY_PATH = DATA_DIR / "registry.json"
MEMORIES_PATH = DATA_DIR / "memories.json"
STT_BENCHMARK_DIR = DATA_DIR / "stt_benchmark_session"
WHISPER_MODEL_PATH = DATA_DIR / "models" / "whisper" / "ggml-base.en.bin"


def detect_host_os_name() -> str:
    """Return a clean spoken OS/distro name (e.g. 'Fedora Linux', 'Ubuntu Linux', or 'Linux')."""
    try:
        info = platform.freedesktop_os_release()
        raw = str(info.get("NAME") or "").strip()
        if raw:
            return raw if "linux" in raw.lower() else f"{raw} Linux"
    except OSError:
        pass
    return "Linux"


def default_runtime_dir() -> Path:
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if runtime:
        return Path(runtime)
    fallback = Path(f"/tmp/callie-runtime-{os.getuid()}")
    fallback.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(fallback, 0o700)
    except OSError:
        pass
    return fallback


def default_socket_path() -> Path:
    return default_runtime_dir() / "callie.sock"


DEFAULT_MODELS: list[dict[str, Any]] = [
    {
        "id": "ollama:qwen3:0.6b",
        "provider_id": "ollama",
        "model_name": "qwen3:0.6b",
        "label": "L1 · Reflex (qwen3:0.6b)",
        "level": 1,
        "tier_name": "Reflex",
        "enabled_in_menu": True,
        "benchmark_tok_s": None,
        "ttft_ms": None,
        "size_gb": 0.5,
        "disable_thinking": True,
        "num_ctx": 4096,
    },
    {
        "id": "ollama:qwen3:1.7b",
        "provider_id": "ollama",
        "model_name": "qwen3:1.7b",
        "label": "L2 · Nimble (qwen3:1.7b)",
        "level": 2,
        "tier_name": "Nimble",
        "enabled_in_menu": True,
        "benchmark_tok_s": None,
        "ttft_ms": None,
        "size_gb": 1.4,
        "disable_thinking": True,
        "num_ctx": 4096,
    },
    {
        "id": "ollama:qwen3:4b-instruct",
        "provider_id": "ollama",
        "model_name": "qwen3:4b-instruct",
        "label": "L3 · Balanced (qwen3:4b-instruct)",
        "level": 3,
        "tier_name": "Balanced",
        "enabled_in_menu": True,
        "benchmark_tok_s": None,
        "ttft_ms": None,
        "size_gb": 2.6,
        "disable_thinking": False,
        "num_ctx": 4096,
    },
    {
        "id": "ollama:qwen3:8b",
        "provider_id": "ollama",
        "model_name": "qwen3:8b",
        "label": "L4 · Capable (qwen3:8b)",
        "level": 4,
        "tier_name": "Capable",
        "enabled_in_menu": True,
        "benchmark_tok_s": None,
        "ttft_ms": None,
        "size_gb": 5.2,
        "disable_thinking": True,
        "num_ctx": 4096,
    },
    {
        "id": "ollama:qwen3:30b-instruct",
        "provider_id": "ollama",
        "model_name": "qwen3:30b-instruct",
        "label": "L5 · Max Ceiling (qwen3:30b-instruct)",
        "level": 5,
        "tier_name": "Max Ceiling",
        "enabled_in_menu": True,
        "benchmark_tok_s": None,
        "ttft_ms": None,
        "size_gb": 18.5,
        "disable_thinking": False,
        "num_ctx": 4096,
    },
]

DEFAULT_CONFIG: dict[str, Any] = {
    "version": 1,
    "active_model_id": "ollama:qwen3:4b-instruct",
    "providers": [
        {
            "id": "ollama",
            "name": "Local Ollama",
            "kind": "ollama",
            "base_url": "http://127.0.0.1:11434",
            "api_key": "",
        }
    ],
    "models": DEFAULT_MODELS,
    "sleep_timeout_sec": 30,
    "direct_pointers_in_sleep": False,
    "space_to_send": False,
    "earcons_enabled": True,
    "tts_voice_id": "piper:en_US-hfc_female-medium",
    "tts_speed": 1.0,
    "tts_rate": 0,
    "tts_volume": 90,
    "tts_noise_scale": 0.667,
    "tts_noise_w": 0.80,
    "tts_sentence_silence": 0.22,
    "wake_words": ["callie", "kaly"],
    "whisper_model_path": str(WHISPER_MODEL_PATH),
    "whisper_threads": 8,
    "stt_vad_threshold": 0.020,
    "stt_vad_multiplier": 2.8,
    "stt_onset_ms": 100,
    "stt_silence_end_ms": 700,
    "stt_highpass_hz": 85,
    "stt_noise_reduction": True,
    "stt_noise_reduction_strength": 0.70,
    "stt_spectral_vad": True,
    "stt_min_confidence": 0.45,
    "stt_no_speech_thold": 0.55,
    "stt_beam_size": 1,
    "stt_use_initial_prompt": True,
    "initial_call_state": "disconnected",
}


class ConfigManager:
    """Thread-safe atomic JSON configuration store."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or CONFIG_PATH
        self._lock = threading.RLock()
        self._data: dict[str, Any] = copy.deepcopy(DEFAULT_CONFIG)
        self.load()

    def load(self) -> dict[str, Any]:
        with self._lock:
            if self.path.exists():
                try:
                    loaded = json.loads(self.path.read_text(encoding="utf-8"))
                    merged = copy.deepcopy(DEFAULT_CONFIG)
                    for key, value in loaded.items():
                        merged[key] = value
                    if not merged.get("providers"):
                        merged["providers"] = copy.deepcopy(DEFAULT_CONFIG["providers"])
                    if not merged.get("models"):
                        merged["models"] = copy.deepcopy(DEFAULT_CONFIG["models"])
                    self._data = merged
                except Exception:
                    self._data = copy.deepcopy(DEFAULT_CONFIG)
            else:
                self._data = copy.deepcopy(DEFAULT_CONFIG)
                self.save()
            return copy.deepcopy(self._data)

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.path.with_suffix(".json.tmp")
            tmp_path.write_text(
                json.dumps(self._data, indent=2, sort_keys=False) + "\n",
                encoding="utf-8",
            )
            os.chmod(tmp_path, stat.S_IRUSR | stat.S_IWUSR)
            tmp_path.replace(self.path)

    def get(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._data)

    def get_value(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return copy.deepcopy(self._data.get(key, default))

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            for key, value in patch.items():
                if key == "sleep_timeout_sec":
                    value = max(5, min(600, int(value)))
                elif key == "tts_speed":
                    value = round(max(0.5, min(2.0, float(value))), 2)
                    self._data["tts_rate"] = max(-100, min(100, int(round((value - 1.0) * 100))))
                elif key == "tts_rate":
                    value = max(-100, min(100, int(value)))
                    if "tts_speed" not in patch:
                        self._data["tts_speed"] = round(max(0.5, min(2.0, 1.0 + value / 100.0)), 2)
                elif key == "tts_volume":
                    value = max(0, min(150, int(value)))
                elif key == "tts_noise_scale":
                    value = round(max(0.0, min(1.0, float(value))), 3)
                elif key == "tts_noise_w":
                    value = round(max(0.0, min(1.0, float(value))), 3)
                elif key == "tts_sentence_silence":
                    value = round(max(0.0, min(1.5, float(value))), 2)
                elif key == "stt_vad_threshold":
                    value = round(max(0.005, min(0.150, float(value))), 3)
                elif key == "stt_vad_multiplier":
                    value = round(max(1.5, min(6.0, float(value))), 2)
                elif key == "stt_onset_ms":
                    value = max(40, min(400, int(round(float(value)))))
                elif key == "stt_silence_end_ms":
                    value = max(250, min(2000, int(round(float(value)))))
                elif key == "stt_highpass_hz":
                    value = max(0, min(250, int(round(float(value)))))
                elif key == "stt_noise_reduction_strength":
                    value = round(max(0.0, min(1.0, float(value))), 2)
                elif key == "stt_min_confidence":
                    value = round(max(0.0, min(0.95, float(value))), 2)
                elif key == "stt_no_speech_thold":
                    value = round(max(0.10, min(0.95, float(value))), 2)
                elif key == "stt_beam_size":
                    value = max(1, min(5, int(round(float(value)))))
                elif key in (
                    "direct_pointers_in_sleep",
                    "space_to_send",
                    "earcons_enabled",
                    "stt_noise_reduction",
                    "stt_spectral_vad",
                    "stt_use_initial_prompt",
                ):
                    value = bool(value)
                self._data[key] = value

            # Ensure active_model_id remains valid if models changed
            model_ids = {m["id"] for m in self._data.get("models", [])}
            if model_ids and self._data.get("active_model_id") not in model_ids:
                enabled = [m["id"] for m in self._data["models"] if m.get("enabled_in_menu", True)]
                self._data["active_model_id"] = enabled[0] if enabled else next(iter(model_ids))

            self.save()
            return copy.deepcopy(self._data)

    def get_active_model(self) -> dict[str, Any]:
        with self._lock:
            active_id = self._data.get("active_model_id")
            for m in self._data.get("models", []):
                if m.get("id") == active_id:
                    return copy.deepcopy(m)
            models = self._data.get("models", [])
            if models:
                return copy.deepcopy(models[0])
            return copy.deepcopy(DEFAULT_MODELS[2])

    def get_provider(self, provider_id: str) -> dict[str, Any] | None:
        with self._lock:
            for p in self._data.get("providers", []):
                if p.get("id") == provider_id:
                    return copy.deepcopy(p)
            return None

    def get_menu_models(self) -> list[dict[str, Any]]:
        with self._lock:
            models = [copy.deepcopy(m) for m in self._data.get("models", []) if m.get("enabled_in_menu", True)]
            models.sort(key=lambda m: (int(m.get("level", 99)), str(m.get("label", ""))))
            return models

    def set_active_model(self, model_id_or_hint: str) -> dict[str, Any] | None:
        with self._lock:
            hint = model_id_or_hint.strip().lower()
            models = self._data.get("models", [])
            # Exact ID match first
            for m in models:
                if m["id"].lower() == hint or m["model_name"].lower() == hint:
                    self._data["active_model_id"] = m["id"]
                    self.save()
                    return copy.deepcopy(m)
            # Level / tier name / partial match
            for m in models:
                tier = str(m.get("tier_name", "")).lower()
                label = str(m.get("label", "")).lower()
                level = str(m.get("level", ""))
                if (
                    hint == f"level {level}"
                    or hint == f"l{level}"
                    or hint == tier
                    or (hint and (hint in label or hint in m["model_name"].lower()))
                ):
                    self._data["active_model_id"] = m["id"]
                    self.save()
                    return copy.deepcopy(m)
            return None

    def upsert_provider(self, provider: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            providers = self._data.setdefault("providers", [])
            for idx, existing in enumerate(providers):
                if existing["id"] == provider["id"]:
                    providers[idx] = copy.deepcopy(provider)
                    break
            else:
                providers.append(copy.deepcopy(provider))
            self.save()
            return copy.deepcopy(self._data)

    def remove_provider(self, provider_id: str) -> dict[str, Any]:
        with self._lock:
            if provider_id == "ollama":
                return copy.deepcopy(self._data)
            self._data["providers"] = [
                p for p in self._data.get("providers", []) if p.get("id") != provider_id
            ]
            self._data["models"] = [
                m for m in self._data.get("models", []) if m.get("provider_id") != provider_id
            ]
            return self.update({})

    def upsert_model(self, model: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            models = self._data.setdefault("models", [])
            for idx, existing in enumerate(models):
                if existing["id"] == model["id"]:
                    merged = {**existing, **model}
                    models[idx] = merged
                    break
            else:
                models.append(copy.deepcopy(model))
            self.save()
            return copy.deepcopy(self._data)

    def remove_model(self, model_id: str) -> dict[str, Any]:
        with self._lock:
            self._data["models"] = [m for m in self._data.get("models", []) if m.get("id") != model_id]
            return self.update({})

    def public_snapshot(self) -> dict[str, Any]:
        """Config safe for IPC broadcasts (redacts raw API keys)."""
        snap = self.get()
        for p in snap.get("providers", []):
            key = p.get("api_key", "")
            p["has_api_key"] = bool(key)
            p["api_key"] = "••••" + key[-4:] if len(key) >= 4 else ("••••" if key else "")
        return snap

"""Local Whisper.cpp speech-to-text wrapper with anti-hallucination filtering."""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .audio import SAMPLE_RATE, AudioSTTConfig, analyze_audio_clip, preprocess_audio_for_stt
from .config import WHISPER_MODEL_PATH

log = logging.getLogger(__name__)

DEFAULT_STT_PROMPT = "This is a conversation with Callie, a desktop voice assistant."

_ARTIFACT_RE = re.compile(
    r"^\s*(?:\[.*?\]|\(.*?\)|\*.*?\*|\.+|\s)*\s*$"
)
_INLINE_TAG_RE = re.compile(r"(?:\[[^\]]*\]|\([^)]*\))")

_PHANTOM_PHRASES = frozenset({
    "thanks for watching",
    "thank you for watching",
    "thanks for listening",
    "thank you for listening",
    "subscribe",
    "please subscribe",
    "like and subscribe",
    "blank audio",
    "blank_audio",
    "silence",
    "music",
    "applause",
    "laughter",
    "subtitles by",
    "transcribed by",
    "amara org",
    "captioned by",
})

_SHORT_HALLUCINATION_PHRASES = frozenset({
    "hey", "hi", "yeah", "yes", "no", "you", "oh", "uh", "um", "hm", "hmm",
    "huh", "ah", "okay", "ok", "bye", "thank you", "thanks", "so", "well",
    "mhm", "the", "a", "i", "ha", "heh", "mm",
})


@dataclass(slots=True)
class STTConfig:
    """Tunable Whisper decoding and hallucination-suppression parameters."""

    min_confidence: float = 0.45
    no_speech_thold: float = 0.55
    beam_size: int = 1
    use_initial_prompt: bool = True
    highpass_hz: int = 85
    noise_reduction: bool = True
    noise_reduction_strength: float = 0.70
    anti_hallucination: bool = True
    legacy_mode: bool = False

    @classmethod
    def from_config_dict(
        cls,
        cfg: dict[str, Any] | None,
        *,
        legacy_mode: bool = False,
    ) -> "STTConfig":
        data = cfg or {}
        if legacy_mode or bool(data.get("legacy_mode", False)):
            return cls(
                min_confidence=0.0,
                no_speech_thold=0.60,
                beam_size=1,
                use_initial_prompt=True,
                highpass_hz=0,
                noise_reduction=False,
                noise_reduction_strength=0.0,
                anti_hallucination=False,
                legacy_mode=True,
            )
        return cls(
            min_confidence=max(0.0, min(0.95, float(data.get("stt_min_confidence", 0.45)))),
            no_speech_thold=max(0.10, min(0.95, float(data.get("stt_no_speech_thold", 0.55)))),
            beam_size=max(1, min(5, int(round(float(data.get("stt_beam_size", 1)))))),
            use_initial_prompt=bool(data.get("stt_use_initial_prompt", True)),
            highpass_hz=max(0, min(250, int(round(float(data.get("stt_highpass_hz", 85)))))),
            noise_reduction=bool(data.get("stt_noise_reduction", True)),
            noise_reduction_strength=max(0.0, min(1.0, float(data.get("stt_noise_reduction_strength", 0.70)))),
            anti_hallucination=True,
            legacy_mode=False,
        )

    def to_audio_config(self) -> AudioSTTConfig:
        return AudioSTTConfig(
            highpass_hz=self.highpass_hz,
            noise_reduction=self.noise_reduction,
            noise_reduction_strength=self.noise_reduction_strength,
            legacy_mode=self.legacy_mode,
        )


@dataclass(slots=True)
class STTResult:
    """Structured Whisper transcription output with confidence and rejection metadata."""

    text: str
    raw_text: str = ""
    confidence: float | None = None
    latency_ms: float = 0.0
    rejected_reason: str = ""
    audio_stats: dict[str, float] = field(default_factory=dict)


def clean_whisper_text(raw: str) -> str:
    if not raw:
        return ""
    stripped = _INLINE_TAG_RE.sub(" ", raw)
    stripped = re.sub(r"\s+", " ", stripped).strip()
    if not stripped or _ARTIFACT_RE.match(stripped):
        return ""
    # Filter lone punctuation
    if not re.search(r"[A-Za-z0-9]", stripped):
        return ""
    return stripped


def _normalize_for_hallucination_check(text: str) -> str:
    norm = re.sub(r"[^a-z0-9\s']+", " ", (text or "").lower()).strip()
    return re.sub(r"\s+", " ", norm)


def filter_whisper_hallucination(
    cleaned: str,
    confidence: float | None,
    audio_stats: dict[str, float],
    cfg: STTConfig,
) -> tuple[str, str]:
    """Filter phantom Whisper hallucinations, repetition loops, and low-confidence static outputs."""
    if not cleaned:
        return "", "empty"
    if not cfg.anti_hallucination or cfg.legacy_mode:
        return cleaned, ""

    norm = _normalize_for_hallucination_check(cleaned)
    if not norm:
        return "", "empty"

    words = [w for w in norm.split() if w]
    if norm in _PHANTOM_PHRASES:
        return "", "phantom_phrase"
    if len(words) <= 8 and any(phrase in norm for phrase in _PHANTOM_PHRASES):
        return "", "phantom_phrase"

    # Repetition loop checks (e.g. "Hey, hey, hey" or "you you you")
    if len(words) >= 3 and len(set(words)) == 1:
        return "", "repetition_loop"
    if len(words) >= 3:
        for idx in range(len(words) - 2):
            if words[idx] == words[idx + 1] == words[idx + 2]:
                return "", "repetition_loop"
    if len(words) >= 6 and len(words) % 2 == 0:
        pair = (words[0], words[1])
        if all((words[i], words[i + 1]) == pair for i in range(0, len(words), 2)):
            return "", "repetition_loop"

    has_conf = confidence is not None and not math.isnan(confidence)
    if has_conf and float(confidence) < cfg.min_confidence:
        return "", "low_confidence"

    flatness = float(audio_stats.get("median_flatness", 0.0))
    speech_rms = float(audio_stats.get("speech_rms", 0.0))
    snr_db = float(audio_stats.get("estimated_snr_db", 12.0))

    if norm in _SHORT_HALLUCINATION_PHRASES:
        min_short_conf = max(cfg.min_confidence + 0.17, 0.62)
        if has_conf and float(confidence) < min_short_conf:
            return "", "short_filler_low_conf"
        if flatness > 0.45 or speech_rms < 0.012:
            return "", "short_filler_static"
        if snr_db < 5.5 and speech_rms < 0.025:
            return "", "short_filler_low_snr"

    if len(words) <= 2 and flatness > 0.48 and speech_rms < 0.015:
        return "", "static_noise"

    return cleaned, ""


def compute_adaptive_audio_ctx(n_samples: int, sample_rate: int = SAMPLE_RATE) -> int:
    """Size Whisper's encoder context window to utterance length (+2.5s headroom) for ~3x faster CPU decoding."""
    if n_samples <= 0 or sample_rate <= 0:
        return 0
    dur_sec = float(n_samples) / float(sample_rate)
    if dur_sec >= 18.0:
        return 0
    needed = int(math.ceil((dur_sec + 2.5) * 50.0))
    ctx = max(384, ((needed + 63) // 64) * 64)
    return 0 if ctx >= 1408 else ctx


class WhisperSTT:
    """Thread-safe local Whisper.cpp transcription engine."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        n_threads: int = 8,
        config: STTConfig | None = None,
    ) -> None:
        self.model_path = Path(model_path or WHISPER_MODEL_PATH)
        self.n_threads = max(1, int(n_threads))
        self._config = config or STTConfig()
        self._noise_floor: float | None = None
        self._noise_psd: np.ndarray | None = None
        self._lock = threading.Lock()
        self._model = None

    def configure(self, config: STTConfig) -> None:
        with self._lock:
            self._config = config

    def update_noise_context(
        self,
        *,
        noise_floor: float | None = None,
        noise_psd: np.ndarray | None = None,
    ) -> None:
        with self._lock:
            self._noise_floor = float(noise_floor) if noise_floor is not None else None
            self._noise_psd = noise_psd.copy() if noise_psd is not None else None

    def ensure_loaded(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            if not self.model_path.exists():
                raise FileNotFoundError(f"Whisper model missing: {self.model_path}")
            from pywhispercpp.model import Model

            log.info("Loading Whisper model %s (threads=%d)", self.model_path, self.n_threads)
            self._model = Model(
                model=str(self.model_path),
                redirect_whispercpp_logs_to=None,
                n_threads=self.n_threads,
                language="en",
                no_context=True,
                no_timestamps=False,
                single_segment=False,
                print_progress=False,
                print_realtime=False,
                print_timestamps=False,
                suppress_blank=True,
                suppress_nst=True,
                temperature=0.0,
                temperature_inc=0.0,
                no_speech_thold=self._config.no_speech_thold,
                entropy_thold=2.2,
                logprob_thold=-0.8,
            )

    def _apply_decode_params_locked(
        self,
        cfg: STTConfig,
        initial_prompt: str | None,
        audio_ctx: int = 0,
    ) -> None:
        """Apply explicit decoding params on every call so pywhispercpp state never leaks across runs."""
        assert self._model is not None
        import _pywhispercpp as pw

        params = self._model._params
        if not cfg.legacy_mode and cfg.beam_size > 1:
            params.strategy = pw.whisper_sampling_strategy.WHISPER_SAMPLING_BEAM_SEARCH
            params.beam_search = {"beam_size": int(cfg.beam_size), "patience": -1.0}
        else:
            params.strategy = pw.whisper_sampling_strategy.WHISPER_SAMPLING_GREEDY
            params.greedy = {"best_of": 5 if cfg.legacy_mode else 1}

        params.n_threads = self.n_threads
        params.language = "en"
        params.no_context = True
        params.single_segment = bool(cfg.legacy_mode)
        params.no_timestamps = bool(cfg.legacy_mode)
        params.temperature = 0.0
        params.temperature_inc = 0.2 if cfg.legacy_mode else 0.0
        params.no_speech_thold = 0.60 if cfg.legacy_mode else float(cfg.no_speech_thold)
        params.entropy_thold = 2.4 if cfg.legacy_mode else 2.2
        params.logprob_thold = -1.0 if cfg.legacy_mode else -0.8
        params.suppress_blank = True
        params.suppress_nst = True
        if hasattr(params, "audio_ctx"):
            params.audio_ctx = 0 if cfg.legacy_mode else int(audio_ctx)

        if cfg.use_initial_prompt:
            params.initial_prompt = initial_prompt if initial_prompt else DEFAULT_STT_PROMPT
        else:
            params.initial_prompt = ""

    def transcribe_detailed(
        self,
        audio_f32: np.ndarray,
        initial_prompt: str | None = None,
        *,
        settings: STTConfig | None = None,
        noise_psd: np.ndarray | None = None,
        noise_floor: float | None = None,
        already_preprocessed: bool = False,
    ) -> STTResult:
        """Transcribe 16 kHz float32 mono PCM and return filtered text, confidence, and stats."""
        cfg = settings or self._config
        if audio_f32 is None or len(audio_f32) < 1600:
            return STTResult(text="", rejected_reason="too_short")

        buf = np.ascontiguousarray(audio_f32, dtype=np.float32).ravel()
        audio_stats = analyze_audio_clip(
            buf,
            highpass_hz=0 if cfg.legacy_mode else cfg.highpass_hz,
            noise_floor=noise_floor,
        )

        if cfg.legacy_mode:
            if audio_stats["raw_rms"] < 0.002:
                return STTResult(text="", rejected_reason="silence", audio_stats=audio_stats)
        else:
            if audio_stats["speech_rms"] < 0.004:
                return STTResult(text="", rejected_reason="silence", audio_stats=audio_stats)

        proc_buf = (
            buf
            if (already_preprocessed or cfg.legacy_mode)
            else preprocess_audio_for_stt(buf, cfg.to_audio_config(), noise_psd=noise_psd)
        )

        self.ensure_loaded()
        assert self._model is not None

        audio_ctx = 0 if cfg.legacy_mode else compute_adaptive_audio_ctx(len(proc_buf))
        t0 = time.perf_counter()
        with self._lock:
            self._apply_decode_params_locked(cfg, initial_prompt, audio_ctx=audio_ctx)
            segments = self._model.transcribe(proc_buf, extract_probability=True)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        raw_text = " ".join(getattr(seg, "text", "") for seg in segments)
        probs = [
            float(getattr(seg, "probability", float("nan")))
            for seg in segments
        ]
        valid_probs = [p for p in probs if not math.isnan(p) and 0.0 <= p <= 1.0]
        confidence = float(sum(valid_probs) / len(valid_probs)) if valid_probs else None

        cleaned = clean_whisper_text(raw_text)
        if cfg.legacy_mode:
            if audio_stats["raw_rms"] < 0.004 and cleaned.lower().strip(".!?") in ("you", "thank you", "thanks", "bye"):
                return STTResult(
                    text="",
                    raw_text=cleaned,
                    confidence=confidence,
                    latency_ms=round(latency_ms, 1),
                    rejected_reason="legacy_low_rms_filler",
                    audio_stats=audio_stats,
                )
            return STTResult(
                text=cleaned,
                raw_text=cleaned,
                confidence=confidence,
                latency_ms=round(latency_ms, 1),
                audio_stats=audio_stats,
            )

        filtered, reason = filter_whisper_hallucination(cleaned, confidence, audio_stats, cfg)
        if reason and cleaned:
            log.debug(
                "Filtered STT hallucination (%s): %r [conf=%s, flat=%.3f, sp_rms=%.4f, snr=%.1fdB]",
                reason,
                cleaned,
                f"{confidence:.2f}" if confidence is not None else "n/a",
                audio_stats.get("median_flatness", 0.0),
                audio_stats.get("speech_rms", 0.0),
                audio_stats.get("estimated_snr_db", 0.0),
            )
        return STTResult(
            text=filtered,
            raw_text=cleaned,
            confidence=confidence,
            latency_ms=round(latency_ms, 1),
            rejected_reason=reason,
            audio_stats=audio_stats,
        )

    def transcribe_result(self, audio_f32: np.ndarray, initial_prompt: str | None = None) -> STTResult:
        """Transcribe and return the filtered text plus why it was kept or dropped."""
        with self._lock:
            nf = self._noise_floor
            npsd = self._noise_psd.copy() if self._noise_psd is not None else None
        return self.transcribe_detailed(
            audio_f32,
            initial_prompt=initial_prompt,
            noise_floor=nf,
            noise_psd=npsd,
        )

    def transcribe(self, audio_f32: np.ndarray, initial_prompt: str | None = None) -> str:
        """Transcribe 16 kHz float32 mono PCM into clean English text."""
        return self.transcribe_result(audio_f32, initial_prompt).text

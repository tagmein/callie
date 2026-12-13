"""Neural Piper ONNX TTS + Speech Dispatcher fallback engine for Callie."""

from __future__ import annotations

import io
import logging
import os
import re
import shutil
import stat
import subprocess
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable

from .config import default_runtime_dir
from .voices import get_voice_entry

log = logging.getLogger(__name__)

try:
    import speechd  # type: ignore
except ImportError:
    speechd = None

try:
    from piper.config import SynthesisConfig  # type: ignore
    from piper.voice import PiperVoice  # type: ignore
except ImportError:
    PiperVoice = None
    SynthesisConfig = None


_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL | re.IGNORECASE)
_CODEBLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_URL_RE = re.compile(r"https?://\S+")
_EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff\u2600-\u27bf]+")


def clean_math_for_speech(text: str) -> str:
    """Convert inline LaTeX math and overly long decimals into natural spoken phrasing."""
    if not text:
        return ""
    cleaned = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r" \1 over \2 ", text)
    cleaned = re.sub(r"\\pi\b", " pi ", cleaned)
    cleaned = re.sub(r"\\times\b|\\cdot\b", " times ", cleaned)
    cleaned = re.sub(r"\\div\b", " divided by ", cleaned)
    cleaned = re.sub(r"\\approx\b", " approximately ", cleaned)
    cleaned = re.sub(r"\\pm\b", " plus or minus ", cleaned)
    cleaned = re.sub(r"\\sqrt\b", " square root of ", cleaned)
    cleaned = cleaned.replace("$", " ").replace("{", "").replace("}", "").replace("\\", "")
    cleaned = re.sub(
        r"\b(\d+\.\d{3,})\b",
        lambda m: f"{float(m.group(0)):.2f}".rstrip("0").rstrip("."),
        cleaned,
    )
    return re.sub(r"\s+", " ", cleaned).strip()


def clean_text_for_speech(text: str) -> str:
    """Strip markdown, thinking tags, emojis, LaTeX, and noisy symbols for natural TTS."""
    if not text:
        return ""
    cleaned = _THINK_RE.sub(" ", text)
    cleaned = _CODEBLOCK_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" link ", cleaned)
    cleaned = _EMOJI_RE.sub(" ", cleaned)
    cleaned = clean_math_for_speech(cleaned)
    cleaned = cleaned.replace("`", "")
    cleaned = re.sub(r"[*_~#>]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _default_tts_wav_path() -> Path:
    return default_runtime_dir() / "callie-tts-out.wav"


class CallieTTSEngine:
    """Thread-safe local neural Piper TTS with Speech Dispatcher fallback."""

    def __init__(
        self,
        on_speech_start: Callable[[], None] | None = None,
        on_speech_end: Callable[[], None] | None = None,
    ) -> None:
        self.on_speech_start = on_speech_start
        self.on_speech_end = on_speech_end
        self.on_wav: Callable[[bytes], None] | None = None
        self._lock = threading.Lock()
        self._speaking = threading.Event()
        self._stop_requested = threading.Event()

        self._voice_id = "piper:en_US-hfc_female-medium"
        self._speed = 1.0
        self._rate = 0
        self._volume = 90
        self._noise_scale = 0.667
        self._noise_w = 0.80
        self._sentence_silence = 0.22

        self._loaded_voice_id: str | None = None
        self._loaded_piper: Any = None
        self._play_proc: subprocess.Popen | None = None
        self._client = None

    @property
    def is_speaking(self) -> bool:
        return self._speaking.is_set()

    def configure(
        self,
        voice_id: str | None = None,
        speed: float | None = None,
        rate: int | None = None,
        volume: int | None = None,
        noise_scale: float | None = None,
        noise_w: float | None = None,
        sentence_silence: float | None = None,
    ) -> None:
        with self._lock:
            if voice_id is not None:
                self._voice_id = str(voice_id)
            if speed is not None:
                self._speed = max(0.5, min(2.0, float(speed)))
                self._rate = max(-100, min(100, int(round((self._speed - 1.0) * 100))))
            elif rate is not None:
                self._rate = max(-100, min(100, int(rate)))
                self._speed = max(0.5, min(2.0, round(1.0 + self._rate / 100.0, 2)))
            if volume is not None:
                self._volume = max(0, min(150, int(volume)))
            if noise_scale is not None:
                self._noise_scale = max(0.0, min(1.0, float(noise_scale)))
            if noise_w is not None:
                self._noise_w = max(0.0, min(1.0, float(noise_w)))
            if sentence_silence is not None:
                self._sentence_silence = max(0.0, min(1.5, float(sentence_silence)))

            if self._client is not None:
                try:
                    self._client.set_rate(self._rate)
                    self._client.set_volume(min(100, self._volume))
                except Exception:
                    self._close_client_locked()

    def preload(self) -> None:
        """Load the selected Piper voice so the first reply does not wait on disk."""
        if str(self._voice_id).startswith("piper:"):
            self._get_piper_voice(self._voice_id)

    def _get_piper_voice(self, voice_id: str) -> Any | None:
        if PiperVoice is None:
            return None
        entry = get_voice_entry(voice_id)
        if not entry or entry.get("engine") != "piper" or not entry.get("installed"):
            return None
        with self._lock:
            if self._loaded_voice_id == entry["id"] and self._loaded_piper is not None:
                return self._loaded_piper
            log.info("Loading Piper neural voice %s (%s)", entry["id"], entry["onnx_path"])
            voice_obj = PiperVoice.load(
                entry["onnx_path"],
                config_path=entry["config_path"],
                use_cuda=False,
            )
            self._loaded_voice_id = entry["id"]
            self._loaded_piper = voice_obj
            return voice_obj

    def synthesize_wav_bytes(
        self,
        text: str,
        voice_id: str | None = None,
        speed: float | None = None,
        volume: int | None = None,
        noise_scale: float | None = None,
        noise_w: float | None = None,
        sentence_silence: float | None = None,
    ) -> bytes | None:
        """Synthesize cleaned speech into WAV bytes using the selected Piper neural voice."""
        spoken = clean_text_for_speech(text)
        if not spoken or PiperVoice is None or SynthesisConfig is None:
            return None

        vid = voice_id or self._voice_id
        voice_obj = self._get_piper_voice(vid)
        if voice_obj is None:
            return None

        spd = max(0.5, min(2.0, float(self._speed if speed is None else speed)))
        vol = max(0, min(150, int(self._volume if volume is None else volume)))
        ns = max(0.0, min(1.0, float(self._noise_scale if noise_scale is None else noise_scale)))
        nw = max(0.0, min(1.0, float(self._noise_w if noise_w is None else noise_w)))
        pause = max(0.0, min(1.5, float(self._sentence_silence if sentence_silence is None else sentence_silence)))

        syn_cfg = SynthesisConfig(
            length_scale=1.0 / spd,
            noise_scale=ns,
            noise_w_scale=nw,
            normalize_audio=True,
            volume=vol / 100.0,
        )

        buf = io.BytesIO()
        sample_rate = 22050
        sample_width = 2
        sample_channels = 1
        pcm_parts: list[bytes] = []

        for idx, chunk in enumerate(voice_obj.synthesize(spoken, syn_config=syn_cfg)):
            sample_rate = int(chunk.sample_rate)
            sample_width = int(chunk.sample_width)
            sample_channels = int(chunk.sample_channels)
            if idx > 0 and pause > 0.0:
                silence_frames = int(sample_rate * pause)
                pcm_parts.append(b"\x00" * (silence_frames * sample_width * sample_channels))
            pcm_parts.append(chunk.audio_int16_bytes)

        if not pcm_parts:
            return None

        with wave.open(buf, "wb") as wf:
            wf.setnchannels(sample_channels)
            wf.setsampwidth(sample_width)
            wf.setframerate(sample_rate)
            wf.writeframes(b"".join(pcm_parts))
        return buf.getvalue()

    def _ensure_client_locked(self):
        if speechd is None:
            return None
        if self._client is None:
            try:
                client = speechd.SSIPClient("callie")
                client.set_punctuation(speechd.PunctuationMode.NONE)
                client.set_rate(self._rate)
                client.set_volume(min(100, self._volume))
                self._client = client
            except Exception as exc:
                log.warning("Unable to connect to speech-dispatcher: %s", exc)
                self._client = None
        return self._client

    def _close_client_locked(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None

    def stop(self) -> None:
        self._stop_requested.set()
        with self._lock:
            if self._play_proc is not None and self._play_proc.poll() is None:
                try:
                    self._play_proc.terminate()
                except Exception:
                    pass
            if self._client is not None:
                try:
                    self._client.cancel()
                except Exception:
                    self._close_client_locked()
        self._speaking.clear()

    def speak_blocking(
        self,
        text: str,
        voice_id_override: str | None = None,
    ) -> None:
        spoken = clean_text_for_speech(text)
        if not spoken:
            return

        self._stop_requested.clear()
        self._speaking.set()
        if self.on_speech_start:
            try:
                self.on_speech_start()
            except Exception:
                pass

        try:
            vid = voice_id_override or self._voice_id
            wav_bytes = None
            if vid != "system:speech-dispatcher":
                try:
                    wav_bytes = self.synthesize_wav_bytes(spoken, voice_id=vid)
                except Exception as exc:
                    log.warning("Piper synthesis failed (%s); falling back to Speech Dispatcher", exc)

            if wav_bytes is not None and not self._stop_requested.is_set():
                listener = self.on_wav
                if listener is not None:
                    try:
                        listener(wav_bytes)
                    except Exception:
                        log.debug("TTS audio listener failed", exc_info=True)
                self._play_wav_blocking(wav_bytes)
            elif not self._stop_requested.is_set():
                self._speak_speech_dispatcher(spoken)
        finally:
            self._speaking.clear()
            if self.on_speech_end:
                try:
                    self.on_speech_end()
                except Exception:
                    pass

    def _play_wav_blocking(self, wav_bytes: bytes) -> None:
        wav_path = _default_tts_wav_path()
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        wav_path.write_bytes(wav_bytes)
        os.chmod(wav_path, stat.S_IRUSR | stat.S_IWUSR)

        player = shutil.which("pw-play") or shutil.which("paplay")
        if not player:
            log.warning("Neither pw-play nor paplay found for Piper WAV playback.")
            return

        proc = subprocess.Popen(
            [player, str(wav_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with self._lock:
            self._play_proc = proc
        try:
            proc.wait(timeout=120.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
        finally:
            with self._lock:
                if self._play_proc is proc:
                    self._play_proc = None

    def _speak_speech_dispatcher(self, spoken: str) -> None:
        used_ssip = False
        done = threading.Event()
        with self._lock:
            client = self._ensure_client_locked()
            if client is not None:
                def _cb(callback_type, **_kwargs):
                    end_types = (
                        getattr(speechd.CallbackType, "END", None),
                        getattr(speechd.CallbackType, "CANCEL", None),
                    )
                    if callback_type in end_types:
                        done.set()

                try:
                    client.speak(spoken, callback=_cb)
                    used_ssip = True
                except Exception as exc:
                    log.warning("SSIP speak error (%s); reconnecting/falling back", exc)
                    self._close_client_locked()
                    done.set()

        if used_ssip:
            est_timeout = max(4.0, min(60.0, len(spoken.split()) * 0.65 + 3.0))
            done.wait(timeout=est_timeout)
        else:
            self._speak_spd_say(spoken)

    def _speak_spd_say(self, spoken: str) -> None:
        if shutil.which("spd-say"):
            subprocess.run(
                ["spd-say", "--wait", "-r", str(self._rate), "-i", str(min(100, self._volume)), spoken],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=45.0,
            )
            return
        if shutil.which("espeak-ng"):
            wpm = max(110, min(280, int(175 * self._speed)))
            subprocess.run(
                ["espeak-ng", "-s", str(wpm), spoken],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=45.0,
            )
            return
        time.sleep(0.05)

    def close(self) -> None:
        self.stop()
        with self._lock:
            self._close_client_locked()


# Backwards-compatible alias
SpeechDispatcherTTS = CallieTTSEngine

"""Pre-rendered non-verbal harmonic earcon chimes played via PipeWire."""

from __future__ import annotations

import math
import subprocess
import threading
import wave
from pathlib import Path
from typing import Callable

from .config import default_runtime_dir


def _default_earcon_dir() -> Path:
    return default_runtime_dir() / "callie-earcons"


def _render_chime(segments: list[tuple[float, float, float]], sample_rate: int = 48000) -> bytes:
    """Render soft sine+harmonic Hann-windowed chime segments to 16-bit PCM bytes.

    segments: list of (freq_hz, duration_sec, peak_amplitude)
    """
    frames = bytearray()
    for freq, duration, peak in segments:
        n_samples = max(1, int(sample_rate * duration))
        for i in range(n_samples):
            frac = (i + 0.5) / n_samples
            # Smooth raised-cosine envelope prevents clicks
            env = 0.5 * (1.0 - math.cos(2.0 * math.pi * frac))
            t = i / sample_rate
            tone = (
                0.78 * math.sin(2.0 * math.pi * freq * t)
                + 0.16 * math.sin(2.0 * math.pi * (2.0 * freq) * t)
                + 0.06 * math.sin(2.0 * math.pi * (3.0 * freq) * t)
            )
            sample = max(-0.95, min(0.95, tone * env * peak))
            val = int(sample * 32767.0)
            frames.extend(val.to_bytes(2, byteorder="little", signed=True))
    return bytes(frames)


EARCON_SPECS: dict[str, list[tuple[float, float, float]]] = {
    # Crisp ascending perfect fifth -> Callie woke up / connected
    "wake": [(440.0, 0.055, 0.22), (659.25, 0.075, 0.24)],
    # Gentle soft double-pulse -> utterance captured & processing
    "processing": [(523.25, 0.042, 0.14), (587.33, 0.050, 0.14)],
    # Ascending major triad -> pointer ("buckaboo") or new command learned
    "learned": [(392.0, 0.050, 0.18), (493.88, 0.050, 0.19), (587.33, 0.075, 0.21)],
    # Gentle descending fourth -> unset pointer or entering sleep
    "sleep": [(523.25, 0.055, 0.16), (349.23, 0.080, 0.15)],
    # Muted low pulse -> error or ignored
    "error": [(220.0, 0.085, 0.18)],
    # Alarm/timer double chime
    "timer": [(659.25, 0.08, 0.26), (880.0, 0.10, 0.28), (659.25, 0.08, 0.26), (880.0, 0.12, 0.28)],
}


class EarconPlayer:
    """Synthesizes and plays lightweight PipeWire harmonic feedback chimes."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        on_play: Callable[[float], None] | None = None,
    ) -> None:
        self.cache_dir = cache_dir or _default_earcon_dir()
        self.on_play = on_play
        self.on_wav: Callable[[bytes], None] | None = None
        self._enabled = True
        self._lock = threading.Lock()
        self._files: dict[str, Path] = {}
        self._durations: dict[str, float] = {}
        self._prepare()

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)

    def is_enabled(self) -> bool:
        return self._enabled

    def _prepare(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        for name, spec in EARCON_SPECS.items():
            wav_path = self.cache_dir / f"{name}.wav"
            total_dur = sum(seg[1] for seg in spec)
            self._durations[name] = total_dur
            if not wav_path.exists():
                pcm = _render_chime(spec)
                with wave.open(str(wav_path), "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(48000)
                    wf.writeframes(pcm)
            self._files[name] = wav_path

    def play(self, name: str) -> None:
        if not self._enabled:
            return
        wav_path = self._files.get(name)
        if not wav_path or not wav_path.exists():
            return
        dur = self._durations.get(name, 0.15)
        if self.on_play:
            try:
                self.on_play(dur)
            except Exception:
                pass
        if self.on_wav is not None:
            try:
                wav_bytes = wav_path.read_bytes()
            except OSError:
                wav_bytes = b""
            if wav_bytes:
                try:
                    self.on_wav(wav_bytes)
                except Exception:
                    pass
        threading.Thread(
            target=self._play_sync,
            args=(wav_path,),
            daemon=True,
            name=f"callie-earcon-{name}",
        ).start()

    def _play_sync(self, wav_path: Path) -> None:
        with self._lock:
            for cmd in (["pw-play", str(wav_path)], ["paplay", str(wav_path)]):
                try:
                    subprocess.run(
                        cmd,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                        timeout=3.0,
                    )
                    return
                except FileNotFoundError:
                    continue
                except Exception:
                    return

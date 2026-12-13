"""PipeWire 16 kHz audio capture, spectral DSP, adaptive VAD, and duplex echo gate."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

import numpy as np

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
FRAME_MS = 20
FRAME_SAMPLES = (SAMPLE_RATE * FRAME_MS) // 1000  # 320 samples
FRAME_BYTES = FRAME_SAMPLES * 2                  # 640 bytes (s16le)

_FREQS_320 = np.fft.rfftfreq(FRAME_SAMPLES, 1.0 / SAMPLE_RATE)
_WIN_320 = np.hanning(FRAME_SAMPLES).astype(np.float32)
_WIN_POWER_SUM_320 = float(np.sum(_WIN_320 ** 2))
_PARSEVAL_WEIGHTS_320 = np.full(len(_FREQS_320), 2.0 / (FRAME_SAMPLES * _WIN_POWER_SUM_320), dtype=np.float32)
_PARSEVAL_WEIGHTS_320[0] *= 0.5
_PARSEVAL_WEIGHTS_320[-1] *= 0.5
_SPEECH_BAND_MASK_320 = (_FREQS_320 >= 250.0) & (_FREQS_320 <= 3400.0)
_FLATNESS_BAND_MASK_320 = (_FREQS_320 >= 200.0) & (_FREQS_320 <= 4000.0)


@dataclass(slots=True)
class AudioSTTConfig:
    """Tunable audio pre-processing and voice activity detection parameters."""

    vad_threshold: float = 0.020
    vad_multiplier: float = 2.8
    onset_ms: int = 100
    silence_end_ms: int = 700
    highpass_hz: int = 85
    noise_reduction: bool = True
    noise_reduction_strength: float = 0.70
    spectral_vad: bool = True
    legacy_mode: bool = False

    @classmethod
    def from_config_dict(
        cls,
        cfg: dict[str, Any] | None,
        *,
        legacy_mode: bool = False,
    ) -> "AudioSTTConfig":
        data = cfg or {}
        if legacy_mode or bool(data.get("legacy_mode", False)):
            return cls(
                vad_threshold=0.015,
                vad_multiplier=2.6,
                onset_ms=60,
                silence_end_ms=480,
                highpass_hz=0,
                noise_reduction=False,
                noise_reduction_strength=0.0,
                spectral_vad=False,
                legacy_mode=True,
            )
        return cls(
            vad_threshold=max(0.005, min(0.150, float(data.get("stt_vad_threshold", 0.020)))),
            vad_multiplier=max(1.5, min(6.0, float(data.get("stt_vad_multiplier", 2.8)))),
            onset_ms=max(40, min(400, int(round(float(data.get("stt_onset_ms", 100)))))),
            silence_end_ms=max(250, min(2000, int(round(float(data.get("stt_silence_end_ms", 700)))))),
            highpass_hz=max(0, min(250, int(round(float(data.get("stt_highpass_hz", 85)))))),
            noise_reduction=bool(data.get("stt_noise_reduction", True)),
            noise_reduction_strength=max(0.0, min(1.0, float(data.get("stt_noise_reduction_strength", 0.70)))),
            spectral_vad=bool(data.get("stt_spectral_vad", True)),
            legacy_mode=False,
        )


def _pad_or_trim_frame(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32).ravel()
    if len(arr) == FRAME_SAMPLES:
        return arr
    if len(arr) > FRAME_SAMPLES:
        return arr[:FRAME_SAMPLES]
    out = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    out[:len(arr)] = arr
    return out


def analyze_frame(samples: np.ndarray, highpass_hz: int = 85) -> dict[str, Any]:
    """Compute RMS, speech-band RMS, speech energy ratio, spectral flatness, and PSD for one 20ms frame."""
    frame = _pad_or_trim_frame(samples)
    raw_rms = float(np.sqrt(np.mean(frame * frame)))
    if raw_rms < 1e-7:
        zero_psd = np.zeros(len(_FREQS_320), dtype=np.float32)
        return {
            "raw_rms": 0.0,
            "hp_rms": 0.0,
            "speech_rms": 0.0,
            "speech_ratio": 0.0,
            "spectral_flatness": 1.0,
            "psd": zero_psd,
        }

    centered = frame - float(np.mean(frame))
    spec = np.fft.rfft(centered * _WIN_320)
    pwr = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32) + 1e-12
    weighted = pwr * _PARSEVAL_WEIGHTS_320

    hp_cut = max(20.0, float(highpass_hz)) if highpass_hz > 0 else 20.0
    hp_mask = _FREQS_320 >= hp_cut
    hp_rms = float(np.sqrt(np.sum(weighted[hp_mask])))
    speech_rms = float(np.sqrt(np.sum(weighted[_SPEECH_BAND_MASK_320])))
    speech_ratio = float(speech_rms / (hp_rms + 1e-9)) if hp_rms >= 1e-6 else 0.0

    p_flat = pwr[_FLATNESS_BAND_MASK_320]
    mean_p = float(np.mean(p_flat))
    if mean_p <= 1e-11:
        flatness = 1.0
    else:
        flatness = float(np.exp(float(np.mean(np.log(p_flat)))) / mean_p)
        flatness = max(0.0, min(1.0, flatness))

    return {
        "raw_rms": raw_rms,
        "hp_rms": hp_rms,
        "speech_rms": speech_rms,
        "speech_ratio": speech_ratio,
        "spectral_flatness": flatness,
        "psd": pwr,
    }


def highpass_filter_audio(
    audio_f32: np.ndarray,
    cutoff_hz: int = 85,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Apply a smooth cosine-taper FFT high-pass filter to remove DC offset and 50/60 Hz hum."""
    buf = np.ascontiguousarray(audio_f32, dtype=np.float32).ravel()
    if len(buf) < 16 or cutoff_hz <= 0:
        return buf.copy()

    centered = buf - float(np.mean(buf))
    n = len(centered)
    freqs = np.fft.rfftfreq(n, 1.0 / sample_rate)
    spec = np.fft.rfft(centered)

    fc = float(cutoff_hz)
    low = fc * 0.70
    gain = np.ones_like(freqs, dtype=np.float32)
    gain[freqs <= low] = 0.0
    trans = (freqs > low) & (freqs < fc)
    if np.any(trans):
        phase = (freqs[trans] - low) / max(1e-6, fc - low)
        gain[trans] = (0.5 * (1.0 - np.cos(np.pi * phase))).astype(np.float32)

    filtered = np.fft.irfft(spec * gain, n=n).astype(np.float32)
    return np.ascontiguousarray(filtered, dtype=np.float32)


def reduce_stationary_noise(
    audio_f32: np.ndarray,
    noise_psd: np.ndarray | None = None,
    strength: float = 0.70,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Gentle 50%-overlap STFT Wiener spectral noise reduction without musical-noise artifacts."""
    buf = np.ascontiguousarray(audio_f32, dtype=np.float32).ravel()
    s = max(0.0, min(1.0, float(strength)))
    if len(buf) < FRAME_SAMPLES or s <= 0.0:
        return buf.copy()

    hop = FRAME_SAMPLES // 2  # 160 samples (50% overlap)
    pad_tail = (hop - ((len(buf) - FRAME_SAMPLES) % hop)) % hop
    padded = np.pad(buf, (0, pad_tail), mode="constant") if pad_tail else buf
    n_frames = ((len(padded) - FRAME_SAMPLES) // hop) + 1
    if n_frames <= 0:
        return buf.copy()

    frames = np.lib.stride_tricks.sliding_window_view(padded, FRAME_SAMPLES)[::hop]
    windowed = frames * _WIN_320[None, :]
    specs = np.fft.rfft(windowed, axis=1)
    pwrs = (specs.real * specs.real + specs.imag * specs.imag).astype(np.float32) + 1e-12

    if noise_psd is not None and len(noise_psd) == pwrs.shape[1]:
        n_psd = np.maximum(np.asarray(noise_psd, dtype=np.float32), 1e-12)
    else:
        n_psd = np.maximum(np.percentile(pwrs, 15, axis=0).astype(np.float32), 1e-12)

    # Preserve speech bins gently: keep a conservative gain floor and smooth in time & frequency
    gain_floor = max(0.12, 1.0 - 0.85 * s)
    oversub = 0.55 + 1.05 * s
    raw_gain = np.maximum(1.0 - oversub * (n_psd[None, :] / pwrs), gain_floor).astype(np.float32)

    # Gentle 3-tap frequency smoothing along spectrum bins
    freq_smoothed = raw_gain.copy()
    if raw_gain.shape[1] >= 3:
        freq_smoothed[:, 1:-1] = (
            0.20 * raw_gain[:, :-2] + 0.60 * raw_gain[:, 1:-1] + 0.20 * raw_gain[:, 2:]
        )

    # Temporal smoothing across frames to prevent musical chirp artifacts
    smoothed_gain = np.empty_like(freq_smoothed)
    prev = freq_smoothed[0]
    smoothed_gain[0] = prev
    for idx in range(1, n_frames):
        prev = 0.70 * freq_smoothed[idx] + 0.30 * prev
        smoothed_gain[idx] = prev

    cleaned_frames = np.fft.irfft(specs * smoothed_gain, n=FRAME_SAMPLES, axis=1).astype(np.float32)
    cleaned_frames *= _WIN_320[None, :]

    out = np.zeros(len(padded), dtype=np.float32)
    win_acc = np.zeros(len(padded), dtype=np.float32)
    win_sq = _WIN_320 * _WIN_320
    for idx in range(n_frames):
        start = idx * hop
        out[start : start + FRAME_SAMPLES] += cleaned_frames[idx]
        win_acc[start : start + FRAME_SAMPLES] += win_sq

    mask = win_acc > 1e-6
    out[mask] /= win_acc[mask]
    trimmed = np.clip(out[: len(buf)], -1.0, 1.0)
    return np.ascontiguousarray(trimmed, dtype=np.float32)


def preprocess_audio_for_stt(
    audio_f32: np.ndarray,
    cfg: AudioSTTConfig,
    noise_psd: np.ndarray | None = None,
) -> np.ndarray:
    """Preprocess an utterance clip before Whisper STT according to AudioSTTConfig."""
    buf = np.ascontiguousarray(audio_f32, dtype=np.float32).ravel()
    if len(buf) == 0 or cfg.legacy_mode:
        return buf
    if cfg.highpass_hz > 0:
        buf = highpass_filter_audio(buf, cutoff_hz=cfg.highpass_hz)
    if cfg.noise_reduction and cfg.noise_reduction_strength > 0.0:
        buf = reduce_stationary_noise(buf, noise_psd=noise_psd, strength=cfg.noise_reduction_strength)
    return np.ascontiguousarray(buf, dtype=np.float32)


def analyze_audio_clip(
    audio_f32: np.ndarray,
    highpass_hz: int = 85,
    noise_floor: float | None = None,
) -> dict[str, float]:
    """Compute speech-band energy, spectral flatness, and SNR statistics across a clip."""
    buf = np.ascontiguousarray(audio_f32, dtype=np.float32).ravel()
    if len(buf) == 0:
        return {
            "duration_sec": 0.0,
            "raw_rms": 0.0,
            "peak": 0.0,
            "speech_rms": 0.0,
            "p90_speech_rms": 0.0,
            "median_flatness": 1.0,
            "min_flatness": 1.0,
            "speech_ratio": 0.0,
            "estimated_snr_db": 0.0,
        }

    raw_rms = float(np.sqrt(np.mean(buf * buf)))
    peak = float(np.max(np.abs(buf)))
    duration_sec = float(len(buf)) / float(SAMPLE_RATE)

    speech_vals: list[float] = []
    flat_vals: list[float] = []
    ratio_vals: list[float] = []

    n_frames = len(buf) // FRAME_SAMPLES
    if n_frames == 0:
        info = analyze_frame(buf, highpass_hz=highpass_hz)
        speech_vals.append(info["speech_rms"])
        flat_vals.append(info["spectral_flatness"])
        ratio_vals.append(info["speech_ratio"])
    else:
        for idx in range(n_frames):
            seg = buf[idx * FRAME_SAMPLES : (idx + 1) * FRAME_SAMPLES]
            info = analyze_frame(seg, highpass_hz=highpass_hz)
            speech_vals.append(info["speech_rms"])
            flat_vals.append(info["spectral_flatness"])
            ratio_vals.append(info["speech_ratio"])

    sp_arr = np.asarray(speech_vals, dtype=np.float32)
    fl_arr = np.asarray(flat_vals, dtype=np.float32)
    ra_arr = np.asarray(ratio_vals, dtype=np.float32)

    speech_rms = float(np.sqrt(np.mean(sp_arr * sp_arr)))
    p90_speech = float(np.percentile(sp_arr, 90))
    p15_speech = float(np.percentile(sp_arr, 15))
    med_flat = float(np.median(fl_arr))
    min_flat = float(np.min(fl_arr))
    med_ratio = float(np.median(ra_arr))

    if noise_floor is not None and noise_floor > 0.0:
        ref_noise = max(float(noise_floor), 1e-6)
    elif med_flat > 0.35:
        ref_noise = max(p15_speech, 1e-6)
    else:
        ref_noise = max(min(p15_speech, 0.005), 1e-6)

    snr_db = float(20.0 * math.log10(max(p90_speech, 1e-6) / ref_noise))
    return {
        "duration_sec": round(duration_sec, 3),
        "raw_rms": round(raw_rms, 6),
        "peak": round(peak, 6),
        "speech_rms": round(speech_rms, 6),
        "p90_speech_rms": round(p90_speech, 6),
        "median_flatness": round(med_flat, 4),
        "min_flatness": round(min_flat, 4),
        "speech_ratio": round(med_ratio, 4),
        "estimated_snr_db": round(snr_db, 2),
    }


def measure_ambient_noise(
    audio_f32: np.ndarray,
    highpass_hz: int = 85,
) -> dict[str, Any]:
    """Measure ambient room/mic static baseline and compute recommended STT settings."""
    buf = np.ascontiguousarray(audio_f32, dtype=np.float32).ravel()
    stats = analyze_audio_clip(buf, highpass_hz=highpass_hz, noise_floor=None)
    n_frames = len(buf) // FRAME_SAMPLES
    psds: list[np.ndarray] = []
    for idx in range(n_frames):
        seg = buf[idx * FRAME_SAMPLES : (idx + 1) * FRAME_SAMPLES]
        psds.append(analyze_frame(seg, highpass_hz=highpass_hz)["psd"])

    if psds:
        noise_psd = np.median(np.stack(psds, axis=0), axis=0).astype(np.float32)
    else:
        noise_psd = np.zeros(len(_FREQS_320), dtype=np.float32)

    ambient_speech = max(0.003, float(stats["speech_rms"]))
    p90_speech = max(ambient_speech, float(stats["p90_speech_rms"]))

    rec_thresh = round(max(0.014, min(0.080, max(p90_speech * 1.45, ambient_speech * 2.0))), 3)
    rec_mult = 3.0 if stats["median_flatness"] > 0.35 or ambient_speech >= 0.012 else 2.6
    rec_nr = round(min(0.90, max(0.45, 0.45 + ambient_speech * 14.0)), 2)

    return {
        "duration_sec": stats["duration_sec"],
        "raw_rms": stats["raw_rms"],
        "speech_rms": stats["speech_rms"],
        "p90_speech_rms": stats["p90_speech_rms"],
        "median_flatness": stats["median_flatness"],
        "speech_ratio": stats["speech_ratio"],
        "noise_floor": round(ambient_speech, 6),
        "noise_psd": noise_psd,
        "recommended_patch": {
            "stt_vad_threshold": rec_thresh,
            "stt_vad_multiplier": rec_mult,
            "stt_noise_reduction": True,
            "stt_noise_reduction_strength": rec_nr,
            "stt_spectral_vad": True,
        },
    }


@dataclass(slots=True)
class VADFrameResult:
    level: float
    is_voiced: bool
    speech_rms: float
    flatness: float
    partial_audio: np.ndarray | None = None
    utterance_audio: np.ndarray | None = None


class VoiceActivityDetector:
    """Adaptive spectral-gated VAD with hysteresis and deadlock-free noise floor tracking."""

    def __init__(self, config: AudioSTTConfig | None = None) -> None:
        self.cfg = config or AudioSTTConfig()
        self.pre_roll_frames = 15        # 300 ms pre-roll so wake consonants aren't clipped
        self.max_utterance_frames = 750  # 15 s cap
        self.partial_interval_frames = 28  # ~560 ms partial emission cadence

        self._pre_roll: deque[np.ndarray] = deque(maxlen=self.pre_roll_frames)
        self._speech_frames: list[np.ndarray] = []
        self._in_speech: bool = False
        self._above_count: int = 0
        self._voiced_count: int = 0
        self._silence_count: int = 0
        self._frames_since_partial: int = 0

        self.noise_floor: float = 0.008
        self.noise_psd: np.ndarray | None = None
        self._frame_counter: int = 0
        self._bootstrap_remaining: int = 12
        self._recent_speech_rms: deque[float] = deque(maxlen=150)
        self._recent_flatness: deque[float] = deque(maxlen=150)

        self.speech_onset_frames: int = 5
        self.silence_end_frames: int = 35
        self.min_voiced_frames: int = 7
        self.configure(self.cfg)

    def configure(self, config: AudioSTTConfig) -> None:
        self.cfg = config
        if config.legacy_mode:
            self.speech_onset_frames = 3
            self.silence_end_frames = 24
            self.min_voiced_frames = 3
        else:
            self.speech_onset_frames = max(2, int(round(config.onset_ms / FRAME_MS)))
            self.silence_end_frames = max(12, int(round(config.silence_end_ms / FRAME_MS)))
            self.min_voiced_frames = max(6, self.speech_onset_frames + 2)

    def reset_stream(self, preserve_noise: bool = True) -> None:
        self._pre_roll.clear()
        self.reset_speech_buffer()
        self._frame_counter = 0
        self._recent_speech_rms.clear()
        self._recent_flatness.clear()
        if not preserve_noise:
            self.noise_floor = 0.008
            self.noise_psd = None
            self._bootstrap_remaining = 12

    def reset_speech_buffer(self) -> None:
        self._in_speech = False
        self._speech_frames.clear()
        self._above_count = 0
        self._voiced_count = 0
        self._silence_count = 0
        self._frames_since_partial = 0

    def discard_active_utterance(self) -> None:
        self.reset_speech_buffer()

    def set_ambient_baseline(
        self,
        noise_floor: float | None = None,
        noise_psd: np.ndarray | None = None,
    ) -> None:
        if noise_floor is not None and noise_floor > 0.0:
            self.noise_floor = max(0.002, min(0.10, float(noise_floor)))
            self._bootstrap_remaining = 0
        if noise_psd is not None:
            self.noise_psd = np.asarray(noise_psd, dtype=np.float32).copy()

    def pop_active_utterance(self, force: bool = False) -> np.ndarray | None:
        """Extract and reset buffered speech frames if enough voiced frames are present."""
        if not self._in_speech or not self._speech_frames:
            self.reset_speech_buffer()
            return None
        if not force and not self.cfg.legacy_mode and self._voiced_count < self.min_voiced_frames:
            self.reset_speech_buffer()
            return None
        trim = max(0, self._silence_count - 6)
        end_idx = len(self._speech_frames) - trim if trim < len(self._speech_frames) else len(self._speech_frames)
        final_audio = (
            np.concatenate(self._speech_frames[:end_idx])
            if end_idx > 0
            else np.empty(0, dtype=np.float32)
        )
        self.reset_speech_buffer()
        if len(final_audio) >= int(SAMPLE_RATE * 0.25):
            return np.ascontiguousarray(final_audio, dtype=np.float32)
        return None

    def _update_noise_estimate(self, energy: float, psd: np.ndarray, alpha: float = 0.03) -> None:
        self.noise_floor = (1.0 - alpha) * self.noise_floor + alpha * min(energy, 0.12)
        if self.noise_psd is None:
            self.noise_psd = psd.copy()
        else:
            self.noise_psd = (1.0 - alpha) * self.noise_psd + alpha * psd

    def process_frame(self, samples: np.ndarray) -> VADFrameResult:
        frame = _pad_or_trim_frame(samples)
        self._frame_counter += 1

        if self.cfg.legacy_mode:
            rms = float(np.sqrt(np.mean(frame * frame)))
            level = min(1.0, max(0.0, math.log10(1.0 + rms * 45.0) / 1.65))
            threshold = max(0.015, self.noise_floor * 2.6)
            is_voiced = rms >= threshold
            partial_audio = None
            utterance_audio = None

            if not self._in_speech:
                self._pre_roll.append(frame)
                if not is_voiced:
                    self.noise_floor = 0.98 * self.noise_floor + 0.02 * min(rms, 0.04)
                    self._above_count = 0
                else:
                    self._above_count += 1
                    if self._above_count >= self.speech_onset_frames:
                        self._in_speech = True
                        self._speech_frames = list(self._pre_roll)
                        self._pre_roll.clear()
                        self._silence_count = 0
                        self._voiced_count = self._above_count
                        self._frames_since_partial = 0
            else:
                self._speech_frames.append(frame)
                self._frames_since_partial += 1
                if is_voiced:
                    self._silence_count = 0
                    self._voiced_count += 1
                else:
                    self._silence_count += 1
                if (
                    self._frames_since_partial >= self.partial_interval_frames
                    and len(self._speech_frames) >= 15
                ):
                    self._frames_since_partial = 0
                    partial_audio = np.concatenate(self._speech_frames)
                if self._silence_count >= self.silence_end_frames or len(self._speech_frames) >= self.max_utterance_frames:
                    utterance_audio = self.pop_active_utterance(force=True)

            return VADFrameResult(
                level=level,
                is_voiced=is_voiced,
                speech_rms=rms,
                flatness=0.5,
                partial_audio=partial_audio,
                utterance_audio=utterance_audio,
            )

        info = analyze_frame(frame, highpass_hz=self.cfg.highpass_hz)
        energy = info["speech_rms"] if self.cfg.spectral_vad else info["hp_rms"]
        flatness = info["spectral_flatness"]
        speech_ratio = info["speech_ratio"]
        psd = info["psd"]
        level = min(1.0, max(0.0, math.log10(1.0 + energy * 45.0) / 1.65))

        self._recent_speech_rms.append(energy)
        self._recent_flatness.append(flatness)

        # Fast initial ambient bootstrap so elevated static doesn't trigger at stream start
        if self._bootstrap_remaining > 0:
            self._bootstrap_remaining -= 1
            if flatness >= 0.35 or speech_ratio < 0.45:
                self._update_noise_estimate(energy, psd, alpha=0.25)
                self._pre_roll.append(frame)
                return VADFrameResult(level=level, is_voiced=False, speech_rms=energy, flatness=flatness)

        # If the room gets noisier, raise the floor. Keep a real sentence instead of deleting it.
        recovered_audio = None
        if self._frame_counter % 25 == 0 and len(self._recent_speech_rms) >= 40:
            p20 = float(np.percentile(self._recent_speech_rms, 20))
            med_flat = float(np.median(self._recent_flatness))
            if med_flat > 0.40 and p20 > self.noise_floor * 1.15:
                self.noise_floor = min(0.12, 0.5 * self.noise_floor + 0.5 * p20)
                if self._in_speech and med_flat > 0.44:
                    if self._voiced_count >= self.min_voiced_frames:
                        recovered_audio = self.pop_active_utterance(force=True)
                    else:
                        self.reset_speech_buffer()
            elif not self.cfg.spectral_vad and len(self._speech_frames) >= 200 and p20 > self.noise_floor * 1.10:
                self.noise_floor = min(0.12, 0.7 * self.noise_floor + 0.3 * p20)

        onset_thresh = max(self.cfg.vad_threshold, self.noise_floor * self.cfg.vad_multiplier)
        cont_thresh = max(
            self.cfg.vad_threshold * 0.65,
            self.noise_floor * max(1.3, self.cfg.vad_multiplier * 0.65),
        )

        if self.cfg.spectral_vad:
            is_onset = (energy >= onset_thresh) and (flatness <= 0.44) and (speech_ratio >= 0.45)
            is_cont = (energy >= cont_thresh) and (flatness <= 0.56) and (speech_ratio >= 0.35)
        else:
            is_onset = energy >= onset_thresh
            is_cont = energy >= cont_thresh

        partial_audio = None
        utterance_audio = None

        if not self._in_speech:
            self._pre_roll.append(frame)
            if not is_onset:
                # Only update PSD/floor on clearly non-speech frames to preserve voice sensitivity
                if not self.cfg.spectral_vad or flatness >= 0.32 or energy < onset_thresh:
                    self._update_noise_estimate(energy, psd, alpha=0.03)
                self._above_count = 0
            else:
                self._above_count += 1
                if self._above_count >= self.speech_onset_frames:
                    self._in_speech = True
                    self._speech_frames = list(self._pre_roll)
                    self._pre_roll.clear()
                    self._silence_count = 0
                    self._voiced_count = self._above_count
                    self._frames_since_partial = 0
            return VADFrameResult(
                level=level,
                is_voiced=is_onset,
                speech_rms=energy,
                flatness=flatness,
                utterance_audio=recovered_audio,
            )

        self._speech_frames.append(frame)
        self._frames_since_partial += 1
        if is_cont:
            self._silence_count = 0
            self._voiced_count += 1
        else:
            self._silence_count += 1

        if (
            self._voiced_count >= self.min_voiced_frames
            and self._frames_since_partial >= self.partial_interval_frames
            and len(self._speech_frames) >= 15
        ):
            self._frames_since_partial = 0
            partial_audio = np.concatenate(self._speech_frames)

        if self._silence_count >= self.silence_end_frames or len(self._speech_frames) >= self.max_utterance_frames:
            utterance_audio = self.pop_active_utterance(force=False)
        elif recovered_audio is not None:
            utterance_audio = recovered_audio

        return VADFrameResult(
            level=level,
            is_voiced=is_cont,
            speech_rms=energy,
            flatness=flatness,
            partial_audio=partial_audio,
            utterance_audio=utterance_audio,
        )


class PipeWireAudioPipeline:
    """Streams 16 kHz mono PCM from PipeWire, segments speech via spectral VAD, and gates TTS echo."""

    def __init__(
        self,
        on_level: Callable[[float], Awaitable[None]] | None = None,
        on_partial: Callable[[np.ndarray], Awaitable[None]] | None = None,
        on_utterance: Callable[[np.ndarray], Awaitable[None]] | None = None,
        is_tts_speaking: Callable[[], bool] | None = None,
        stt_config: AudioSTTConfig | None = None,
    ) -> None:
        self.on_level = on_level
        self.on_partial = on_partial
        self.on_utterance = on_utterance
        self.is_tts_speaking = is_tts_speaking

        self.vad = VoiceActivityDetector(stt_config)
        self._proc: asyncio.subprocess.Process | None = None
        self._task: asyncio.Task | None = None
        self._partial_task: asyncio.Task | None = None
        self._utterance_queue: asyncio.Queue[np.ndarray] | None = None
        self._utterance_worker_task: asyncio.Task | None = None
        self._finals_waiting: int = 0
        self._running = False
        self._gated_until: float = 0.0
        self.vad_enabled = True

        # Raw capture tap used by mic calibration and benchmark recording
        self._raw_capturing: bool = False
        self._raw_frames: list[np.ndarray] = []
        self._raw_max_frames: int = 0
        self._raw_done_event: asyncio.Event | None = None
        self._raw_on_complete: Callable[[np.ndarray], Awaitable[None]] | None = None
        self._last_raw_clip: np.ndarray | None = None

    @property
    def _in_speech(self) -> bool:
        return self.vad._in_speech

    @_in_speech.setter
    def _in_speech(self, value: bool) -> None:
        self.vad._in_speech = bool(value)

    @property
    def _speech_frames(self) -> list[np.ndarray]:
        return self.vad._speech_frames

    @_speech_frames.setter
    def _speech_frames(self, frames: list[np.ndarray]) -> None:
        self.vad._speech_frames = list(frames)

    @property
    def _silence_count(self) -> int:
        return self.vad._silence_count

    @_silence_count.setter
    def _silence_count(self, count: int) -> None:
        self.vad._silence_count = int(count)

    @property
    def is_raw_capturing(self) -> bool:
        return self._raw_capturing

    def configure(self, stt_config: AudioSTTConfig) -> None:
        self.vad.configure(stt_config)

    def get_noise_floor(self) -> float:
        return float(self.vad.noise_floor)

    def get_noise_psd(self) -> np.ndarray | None:
        return self.vad.noise_psd.copy() if self.vad.noise_psd is not None else None

    def apply_ambient_calibration(
        self,
        noise_floor: float | None = None,
        noise_psd: np.ndarray | None = None,
    ) -> None:
        self.vad.set_ambient_baseline(noise_floor=noise_floor, noise_psd=noise_psd)

    def preprocess_for_stt(self, audio_f32: np.ndarray) -> np.ndarray:
        return preprocess_audio_for_stt(audio_f32, self.vad.cfg, noise_psd=self.vad.noise_psd)

    def gate_for(self, seconds: float) -> None:
        self._gated_until = max(self._gated_until, time.monotonic() + max(0.0, seconds))

    def discard_active_utterance(self) -> None:
        """Clear any in-progress speech frames without emitting an utterance."""
        self.vad.discard_active_utterance()

    def is_hearing_speech(self) -> bool:
        """True while the VAD is inside a not-yet-finished utterance."""
        return bool(self.vad._in_speech)

    def pop_active_utterance(self) -> np.ndarray | None:
        """Extract and reset the currently buffered speech utterance, if long enough."""
        return self.vad.pop_active_utterance(force=True)

    def start_raw_capture(
        self,
        max_sec: float = 15.0,
        on_complete: Callable[[np.ndarray], Awaitable[None]] | None = None,
    ) -> asyncio.Event:
        """Capture raw 16 kHz mic frames without invoking VAD/command callbacks."""
        self.vad.reset_speech_buffer()
        self._raw_frames = []
        self._raw_max_frames = max(10, int(round(max(0.5, float(max_sec)) * 1000.0 / FRAME_MS)))
        self._raw_done_event = asyncio.Event()
        self._raw_on_complete = on_complete
        self._raw_capturing = True
        return self._raw_done_event

    def stop_raw_capture(self) -> np.ndarray:
        """Stop raw capture and return the recorded float32 mono 16 kHz audio."""
        self._raw_capturing = False
        frames = list(self._raw_frames)
        self._raw_frames.clear()
        self._raw_on_complete = None
        clip = (
            np.ascontiguousarray(np.concatenate(frames), dtype=np.float32)
            if frames
            else np.empty(0, dtype=np.float32)
        )
        self._last_raw_clip = clip
        if self._raw_done_event is not None and not self._raw_done_event.is_set():
            self._raw_done_event.set()
        return clip

    def consume_last_raw_clip(self) -> np.ndarray | None:
        clip = self._last_raw_clip
        self._last_raw_clip = None
        return clip

    @property
    def is_running(self) -> bool:
        return self._running and self._task is not None and not self._task.done()

    async def start(self) -> None:
        if self.is_running:
            return
        self._running = True
        if self._utterance_queue is None:
            self._utterance_queue = asyncio.Queue(maxsize=6)
        if self._utterance_worker_task is None or self._utterance_worker_task.done():
            self._utterance_worker_task = asyncio.create_task(
                self._utterance_worker(),
                name="callie-utterance-worker",
            )
        self._task = asyncio.create_task(self._capture_loop(), name="callie-pw-capture")

    async def stop(self) -> None:
        self._running = False
        if self._raw_capturing:
            self.stop_raw_capture()
        if self._proc is not None and self._proc.returncode is None:
            try:
                self._proc.terminate()
            except ProcessLookupError:
                pass
        for task_attr in ("_task", "_partial_task", "_utterance_worker_task"):
            task = getattr(self, task_attr)
            if task is not None:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                setattr(self, task_attr, None)
        if self._utterance_queue is not None:
            while not self._utterance_queue.empty():
                try:
                    self._utterance_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
        self._proc = None
        self.vad.reset_speech_buffer()

    async def _utterance_worker(self) -> None:
        assert self._utterance_queue is not None
        try:
            while self._running:
                audio = await self._utterance_queue.get()
                if self.on_utterance and not self._raw_capturing:
                    try:
                        await self.on_utterance(audio)
                    except Exception as exc:
                        log.error("Utterance callback error: %s", exc)
                    finally:
                        self._finals_waiting = max(0, self._finals_waiting - 1)
        except asyncio.CancelledError:
            return

    def _enqueue_utterance(self, audio: np.ndarray) -> None:
        if self._utterance_queue is None:
            return
        if self._utterance_queue.full():
            try:
                self._utterance_queue.get_nowait()
                self._finals_waiting = max(0, self._finals_waiting - 1)
            except asyncio.QueueEmpty:
                pass
        try:
            self._utterance_queue.put_nowait(audio)
            self._finals_waiting += 1
        except asyncio.QueueFull:
            pass

    def _dispatch_partial(self, partial_audio: np.ndarray) -> None:
        if not self.on_partial or self._raw_capturing or self._finals_waiting:
            return
        if self._partial_task is not None and not self._partial_task.done():
            return
        self._partial_task = asyncio.create_task(
            self.on_partial(partial_audio),
            name="callie-partial-stt",
        )

    async def _capture_loop(self) -> None:
        while self._running:
            try:
                self._proc = await asyncio.create_subprocess_exec(
                    "pw-record",
                    "--raw",
                    "--rate", str(SAMPLE_RATE),
                    "--channels", "1",
                    "--format", "s16",
                    "--latency", "20ms",
                    "-",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
            except Exception as exc:
                log.error("Failed launching pw-record: %s", exc)
                await asyncio.sleep(1.5)
                continue

            self.vad.reset_stream(preserve_noise=True)
            level_tick = 0

            assert self._proc.stdout is not None
            try:
                while self._running:
                    try:
                        raw = await self._proc.stdout.readexactly(FRAME_BYTES)
                    except asyncio.IncompleteReadError:
                        break

                    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                    level_tick += 1

                    # Raw benchmark/calibration/push-to-talk capture bypasses VAD.
                    if self._raw_capturing:
                        now = time.monotonic()
                        tts_active = bool(self.is_tts_speaking and self.is_tts_speaking())
                        if tts_active or now < self._gated_until:
                            if tts_active:
                                self._gated_until = max(self._gated_until, now + 0.30)
                            if self.on_level and level_tick % 3 == 0:
                                await self.on_level(0.0)
                            continue
                        self._raw_frames.append(samples)
                        if self.on_level and level_tick % 3 == 0:
                            raw_rms = float(np.sqrt(np.mean(samples * samples)))
                            lvl = min(1.0, max(0.0, math.log10(1.0 + raw_rms * 45.0) / 1.65))
                            await self.on_level(lvl)
                        if len(self._raw_frames) >= self._raw_max_frames:
                            cb = self._raw_on_complete
                            clip = self.stop_raw_capture()
                            if cb is not None:
                                asyncio.create_task(cb(clip))
                        continue

                    if not self.vad_enabled:
                        if self.on_level and level_tick % 3 == 0:
                            raw_rms = float(np.sqrt(np.mean(samples * samples)))
                            lvl = min(1.0, max(0.0, math.log10(1.0 + raw_rms * 45.0) / 1.65))
                            await self.on_level(lvl)
                        continue

                    # Duplex echo gate: ignore mic frames during TTS or earcon decay
                    now = time.monotonic()
                    tts_active = bool(self.is_tts_speaking and self.is_tts_speaking())
                    if tts_active or now < self._gated_until:
                        if tts_active:
                            self._gated_until = max(self._gated_until, now + 0.30)
                        self.vad.reset_stream(preserve_noise=True)
                        if self.on_level and level_tick % 3 == 0:
                            await self.on_level(0.0)
                        continue

                    res = self.vad.process_frame(samples)
                    if self.on_level and level_tick % 3 == 0:
                        await self.on_level(res.level)

                    if res.partial_audio is not None:
                        self._dispatch_partial(res.partial_audio)

                    if res.utterance_audio is not None:
                        self._enqueue_utterance(res.utterance_audio)
            finally:
                self.vad.reset_speech_buffer()
                if self._proc is not None and self._proc.returncode is None:
                    try:
                        self._proc.terminate()
                        await asyncio.wait_for(self._proc.wait(), timeout=1.5)
                    except Exception:
                        try:
                            self._proc.kill()
                        except Exception:
                            pass
                self._proc = None

            if self._running:
                await asyncio.sleep(0.6)

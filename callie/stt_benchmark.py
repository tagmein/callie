"""Interactive sentence-reading benchmark and preset comparison engine for Callie STT & VAD."""

from __future__ import annotations

import copy
import datetime as dt
import json
import os
import re
import stat
import wave
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .audio import (
    FRAME_SAMPLES,
    SAMPLE_RATE,
    AudioSTTConfig,
    VoiceActivityDetector,
    analyze_audio_clip,
)
from .config import STT_BENCHMARK_DIR, STT_BENCHMARK_REPORT_PATH
from .stt import DEFAULT_STT_PROMPT, STTConfig

BENCHMARK_PROMPTS: list[dict[str, Any]] = [
    {
        "id": "silence_baseline",
        "kind": "silence",
        "title": "Silence / Mic Static Baseline",
        "instruction": "Stay quiet for 4 seconds so Callie can measure mic static & false triggers.",
        "text": "",
        "max_sec": 4.0,
    },
    {
        "id": "wake_time",
        "kind": "sentence",
        "title": "Sentence 1 · Wake Word & Time Query",
        "instruction": "Read aloud naturally:",
        "text": "Callie, what time is it right now?",
        "max_sec": 12.0,
    },
    {
        "id": "timer_numbers",
        "kind": "sentence",
        "title": "Sentence 2 · Timer & Spoken Numbers",
        "instruction": "Read aloud naturally:",
        "text": "Set a timer for two and a half minutes for coffee.",
        "max_sec": 12.0,
    },
    {
        "id": "natural_pause",
        "kind": "sentence",
        "title": "Sentence 3 · Long Sentence with Pause",
        "instruction": "Read aloud with your normal mid-sentence pause:",
        "text": "Remember that my favorite coffee is dark roast, and I usually drink it in the morning.",
        "max_sec": 15.0,
    },
    {
        "id": "sibilants_cmd",
        "kind": "sentence",
        "title": "Sentence 4 · Sibilants & Audio Command",
        "instruction": "Read aloud naturally:",
        "text": "Switch the volume down by fifteen percent and pause the music.",
        "max_sec": 12.0,
    },
    {
        "id": "technical_q",
        "kind": "sentence",
        "title": "Sentence 5 · Technical Vocabulary",
        "instruction": "Read aloud naturally:",
        "text": "Explain how quantum tunneling works in modern flash storage.",
        "max_sec": 14.0,
    },
]

STT_PRESETS: list[dict[str, Any]] = [
    {
        "id": "balanced",
        "name": "Balanced (Recommended)",
        "description": "Spectral static filtering, gentle noise reduction, and confidence gating.",
        "config": {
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
        },
    },
    {
        "id": "noisy_mic",
        "name": "Noisy / Static Mic",
        "description": "Higher speech gate, stronger noise reduction, and beam=2 to reject heavy static.",
        "config": {
            "stt_vad_threshold": 0.030,
            "stt_vad_multiplier": 3.4,
            "stt_onset_ms": 140,
            "stt_silence_end_ms": 750,
            "stt_highpass_hz": 110,
            "stt_noise_reduction": True,
            "stt_noise_reduction_strength": 0.85,
            "stt_spectral_vad": True,
            "stt_min_confidence": 0.52,
            "stt_no_speech_thold": 0.65,
            "stt_beam_size": 2,
            "stt_use_initial_prompt": True,
        },
    },
    {
        "id": "accurate",
        "name": "High Accuracy (Beam Search)",
        "description": "Beam search (beam=3) and longer pause tolerance for highest sentence accuracy.",
        "config": {
            "stt_vad_threshold": 0.020,
            "stt_vad_multiplier": 2.8,
            "stt_onset_ms": 100,
            "stt_silence_end_ms": 850,
            "stt_highpass_hz": 85,
            "stt_noise_reduction": True,
            "stt_noise_reduction_strength": 0.70,
            "stt_spectral_vad": True,
            "stt_min_confidence": 0.45,
            "stt_no_speech_thold": 0.55,
            "stt_beam_size": 3,
            "stt_use_initial_prompt": True,
        },
    },
    {
        "id": "quiet_fast",
        "name": "Quiet Room / Fast",
        "description": "Fast onset and minimal DSP overhead for clean, low-noise microphones.",
        "config": {
            "stt_vad_threshold": 0.015,
            "stt_vad_multiplier": 2.4,
            "stt_onset_ms": 80,
            "stt_silence_end_ms": 550,
            "stt_highpass_hz": 75,
            "stt_noise_reduction": False,
            "stt_noise_reduction_strength": 0.35,
            "stt_spectral_vad": True,
            "stt_min_confidence": 0.38,
            "stt_no_speech_thold": 0.50,
            "stt_beam_size": 1,
            "stt_use_initial_prompt": True,
        },
    },
]

_LEGACY_BASELINE_PROFILE: dict[str, Any] = {
    "id": "legacy",
    "name": "Legacy (Pre-Fix Baseline)",
    "description": "Previous raw-RMS VAD (0.015 threshold, 60ms onset) without spectral filtering or anti-hallucination.",
    "legacy_mode": True,
    "config": {
        "stt_vad_threshold": 0.015,
        "stt_vad_multiplier": 2.6,
        "stt_onset_ms": 60,
        "stt_silence_end_ms": 480,
        "stt_highpass_hz": 0,
        "stt_noise_reduction": False,
        "stt_noise_reduction_strength": 0.0,
        "stt_spectral_vad": False,
        "stt_min_confidence": 0.0,
        "stt_no_speech_thold": 0.60,
        "stt_beam_size": 1,
        "stt_use_initial_prompt": True,
    },
}


def get_preset_by_id(preset_id: str) -> dict[str, Any] | None:
    for preset in STT_PRESETS:
        if preset["id"] == preset_id:
            return copy.deepcopy(preset)
    return None


def detect_matching_preset(cfg: dict[str, Any]) -> str:
    """Return matching STT_PRESETS id for config dict, or 'custom' if modified."""
    for preset in STT_PRESETS:
        pcfg = preset["config"]
        matched = True
        for key, target in pcfg.items():
            cur = cfg.get(key)
            if cur is None:
                matched = False
                break
            if isinstance(target, bool):
                if bool(cur) != target:
                    matched = False
                    break
            elif isinstance(target, int):
                if int(round(float(cur))) != target:
                    matched = False
                    break
            elif isinstance(target, float):
                if abs(float(cur) - target) > 1e-3:
                    matched = False
                    break
            elif cur != target:
                matched = False
                break
        if matched:
            return str(preset["id"])
    return "custom"


def save_pcm_wav(path: Path, audio_f32: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Write float32 mono audio atomically as 16-bit PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = np.clip(np.asarray(audio_f32, dtype=np.float32).ravel(), -1.0, 1.0)
    pcm = (buf * 32767.0).astype("<i2")
    tmp_path = path.with_suffix(".wav.tmp")
    with wave.open(str(tmp_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    os.chmod(tmp_path, stat.S_IRUSR | stat.S_IWUSR)
    tmp_path.replace(path)


def load_pcm_wav(path: Path) -> tuple[np.ndarray, int]:
    """Load 16-bit PCM WAV into float32 mono array."""
    with wave.open(str(path), "rb") as wf:
        sr = int(wf.getframerate())
        channels = int(wf.getnchannels())
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    return np.ascontiguousarray(pcm, dtype=np.float32), sr


def clip_path_for_step(step_id: str, session_dir: Path | None = None) -> Path:
    base = session_dir or STT_BENCHMARK_DIR
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", step_id)
    return base / f"{safe_id}.wav"


def load_session_clips(session_dir: Path | None = None) -> dict[str, np.ndarray]:
    base = session_dir or STT_BENCHMARK_DIR
    clips: dict[str, np.ndarray] = {}
    for prompt in BENCHMARK_PROMPTS:
        p = clip_path_for_step(prompt["id"], base)
        if p.exists():
            audio, _sr = load_pcm_wav(p)
            if len(audio) > 0:
                clips[prompt["id"]] = audio
    return clips


def load_session_summary(session_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    base = session_dir or STT_BENCHMARK_DIR
    summary: dict[str, dict[str, Any]] = {}
    for prompt in BENCHMARK_PROMPTS:
        sid = prompt["id"]
        p = clip_path_for_step(sid, base)
        if not p.exists():
            summary[sid] = {"recorded": False}
            continue
        try:
            audio, _sr = load_pcm_wav(p)
            stats = analyze_audio_clip(audio)
            summary[sid] = {
                "recorded": len(audio) > 0,
                "path": str(p),
                **stats,
            }
        except Exception as exc:
            summary[sid] = {"recorded": False, "error": str(exc)}
    return summary


def clear_session_clips(session_dir: Path | None = None) -> int:
    base = session_dir or STT_BENCHMARK_DIR
    if not base.exists():
        return 0
    removed = 0
    for prompt in BENCHMARK_PROMPTS:
        p = clip_path_for_step(prompt["id"], base)
        if p.exists():
            p.unlink()
            removed += 1
    return removed


_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def _int_to_words(n: int) -> str:
    if n < 0 or n > 999:
        return str(n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _TENS[t] if r == 0 else f"{_TENS[t]} {_ONES[r]}"
    h, r = divmod(n, 100)
    return f"{_ONES[h]} hundred" if r == 0 else f"{_ONES[h]} hundred {_int_to_words(r)}"


def normalize_eval_text(text: str) -> str:
    s = (text or "").replace("’", "'").lower()
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"\1 percent", s)
    s = s.replace("%", " percent ")
    s = re.sub(
        r"(?<![\d.])(\d+)\.5\b",
        lambda m: m.group(0)
        if int(m.group(1)) > 999
        else ("half" if int(m.group(1)) == 0 else f"{_int_to_words(int(m.group(1)))} and a half"),
        s,
    )
    s = re.sub(
        r"(?<![\d.])(\d{1,3})(?![\d]|(?:\.\d))",
        lambda m: _int_to_words(int(m.group(1))),
        s,
    )
    cleaned = re.sub(r"[^a-z0-9\s']+", " ", s).strip()
    return re.sub(r"\s+", " ", cleaned)


def _levenshtein(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def compute_wer(expected: str, actual: str) -> float:
    ref = [w for w in normalize_eval_text(expected).split() if w]
    hyp = [w for w in normalize_eval_text(actual).split() if w]
    if not ref:
        return 0.0 if not hyp else 1.0
    dist = _levenshtein(ref, hyp)
    return min(1.0, float(dist) / float(len(ref)))


def compute_cer(expected: str, actual: str) -> float:
    ref = normalize_eval_text(expected)
    hyp = normalize_eval_text(actual)
    if not ref:
        return 0.0 if not hyp else 1.0
    dist = _levenshtein(ref, hyp)
    return min(1.0, float(dist) / float(len(ref)))


def _stream_clip_through_vad(
    clip: np.ndarray,
    vad: VoiceActivityDetector,
    *,
    flush_tail: bool,
) -> tuple[list[np.ndarray], bool]:
    chunks: list[np.ndarray] = []
    n_frames = len(clip) // FRAME_SAMPLES
    for idx in range(n_frames):
        frame = clip[idx * FRAME_SAMPLES : (idx + 1) * FRAME_SAMPLES]
        res = vad.process_frame(frame)
        if res.utterance_audio is not None:
            chunks.append(res.utterance_audio)

    was_locked_or_active = bool(vad._in_speech)
    if flush_tail and vad._in_speech:
        pad_frames = vad.silence_end_frames + 2
        zero_frame = np.zeros(FRAME_SAMPLES, dtype=np.float32)
        for _ in range(pad_frames):
            res = vad.process_frame(zero_frame)
            if res.utterance_audio is not None:
                chunks.append(res.utterance_audio)
                break
        if vad._in_speech:
            tail = vad.pop_active_utterance(force=True)
            if tail is not None:
                chunks.append(tail)
    elif not flush_tail and vad._in_speech:
        tail = vad.pop_active_utterance(force=True)
        if tail is not None:
            chunks.append(tail)

    return chunks, was_locked_or_active


def _transcribe_with_engine(
    stt_engine: Any,
    chunk: np.ndarray,
    *,
    initial_prompt: str,
    stt_cfg: STTConfig,
    noise_psd: np.ndarray | None,
    noise_floor: float | None,
) -> tuple[str, float, float | None]:
    if hasattr(stt_engine, "transcribe_detailed"):
        res = stt_engine.transcribe_detailed(
            chunk,
            initial_prompt=initial_prompt,
            settings=stt_cfg,
            noise_psd=noise_psd,
            noise_floor=noise_floor,
        )
        return str(res.text or ""), float(res.latency_ms or 0.0), res.confidence
    text = str(stt_engine.transcribe(chunk, initial_prompt) or "")
    return text, 0.0, None


def evaluate_preset_on_session(
    preset: dict[str, Any],
    session_clips: dict[str, np.ndarray],
    stt_engine: Any,
    initial_prompt: str = DEFAULT_STT_PROMPT,
) -> dict[str, Any]:
    """Evaluate one VAD+STT preset against recorded silence & sentence clips."""
    legacy_mode = bool(preset.get("legacy_mode", False))
    pcfg = dict(preset.get("config") or {})
    audio_cfg = AudioSTTConfig.from_config_dict(pcfg, legacy_mode=legacy_mode)
    stt_cfg = STTConfig.from_config_dict(pcfg, legacy_mode=legacy_mode)

    learned_floor: float | None = None
    learned_psd: np.ndarray | None = None
    silence_false_triggers = 0
    silence_hallucinations: list[str] = []
    silence_vad_locked = False

    silence_clip = session_clips.get("silence_baseline")
    if silence_clip is not None and len(silence_clip) >= FRAME_SAMPLES:
        sil_vad = VoiceActivityDetector(audio_cfg)
        sil_chunks, was_active = _stream_clip_through_vad(silence_clip, sil_vad, flush_tail=False)
        silence_vad_locked = was_active and len(sil_chunks) > 0
        silence_false_triggers = len(sil_chunks)
        for chunk in sil_chunks:
            txt, _lat, _conf = _transcribe_with_engine(
                stt_engine,
                chunk,
                initial_prompt=initial_prompt,
                stt_cfg=stt_cfg,
                noise_psd=sil_vad.noise_psd,
                noise_floor=sil_vad.noise_floor,
            )
            if txt.strip():
                silence_hallucinations.append(txt.strip())
        learned_floor = float(sil_vad.noise_floor)
        learned_psd = sil_vad.noise_psd.copy() if sil_vad.noise_psd is not None else None

    sentence_results: list[dict[str, Any]] = []
    wers: list[float] = []
    cers: list[float] = []
    latencies: list[float] = []
    confidences: list[float] = []
    smooth_scores: list[float] = []

    for prompt in BENCHMARK_PROMPTS:
        if prompt["kind"] != "sentence":
            continue
        clip = session_clips.get(prompt["id"])
        if clip is None or len(clip) < FRAME_SAMPLES:
            continue

        sent_vad = VoiceActivityDetector(audio_cfg)
        if learned_floor is not None or learned_psd is not None:
            sent_vad.set_ambient_baseline(learned_floor, learned_psd)

        chunks, _ = _stream_clip_through_vad(clip, sent_vad, flush_tail=True)
        heard_parts: list[str] = []
        total_lat = 0.0
        chunk_confs: list[float] = []
        eff_psd = learned_psd if learned_psd is not None else sent_vad.noise_psd
        eff_floor = learned_floor if learned_floor is not None else sent_vad.noise_floor

        for chunk in chunks:
            txt, lat_ms, conf = _transcribe_with_engine(
                stt_engine,
                chunk,
                initial_prompt=initial_prompt,
                stt_cfg=stt_cfg,
                noise_psd=eff_psd,
                noise_floor=eff_floor,
            )
            total_lat += lat_ms
            if txt.strip():
                heard_parts.append(txt.strip())
            if conf is not None:
                chunk_confs.append(float(conf))

        actual = " ".join(heard_parts).strip()
        wer = compute_wer(prompt["text"], actual)
        cer = compute_cer(prompt["text"], actual)
        avg_conf = round(sum(chunk_confs) / len(chunk_confs), 3) if chunk_confs else None

        if len(chunks) == 1 and actual:
            smooth = 1.0
        elif len(chunks) > 1 and actual:
            smooth = 0.6
        else:
            smooth = 0.0

        wers.append(wer)
        cers.append(cer)
        latencies.append(total_lat)
        if avg_conf is not None:
            confidences.append(avg_conf)
        smooth_scores.append(smooth)

        sentence_results.append({
            "step_id": prompt["id"],
            "title": prompt["title"],
            "expected": prompt["text"],
            "actual": actual,
            "wer_pct": round(wer * 100.0, 1),
            "word_accuracy_pct": round(max(0.0, (1.0 - wer) * 100.0), 1),
            "char_accuracy_pct": round(max(0.0, (1.0 - cer) * 100.0), 1),
            "latency_ms": round(total_lat, 1),
            "confidence": avg_conf,
            "chunks": len(chunks),
        })

    if sentence_results:
        mean_wer = sum(wers) / len(wers)
        mean_cer = sum(cers) / len(cers)
        word_acc_pct = round(max(0.0, (1.0 - mean_wer) * 100.0), 1)
        char_acc_pct = round(max(0.0, (1.0 - mean_cer) * 100.0), 1)
        smoothness_pct = round((sum(smooth_scores) / len(smooth_scores)) * 100.0, 1)
        avg_lat_ms = round(sum(latencies) / len(latencies), 1)
        lat_score = max(0.0, 100.0 - max(0.0, avg_lat_ms - 250.0) / 20.0)
        base_score = 0.65 * word_acc_pct + 0.20 * smoothness_pct + 0.15 * lat_score
        penalty = 12.0 * silence_false_triggers + 20.0 * len(silence_hallucinations)
        overall_score = round(max(0.0, min(100.0, base_score - penalty)), 1)
    else:
        word_acc_pct = 100.0 if silence_false_triggers == 0 else 0.0
        char_acc_pct = word_acc_pct
        smoothness_pct = 100.0 if silence_false_triggers == 0 else 0.0
        avg_lat_ms = 0.0
        overall_score = round(
            max(0.0, 100.0 - 20.0 * silence_false_triggers - 30.0 * len(silence_hallucinations)),
            1,
        )

    avg_confidence = round(sum(confidences) / len(confidences), 3) if confidences else None

    return {
        "preset_id": preset["id"],
        "name": preset["name"],
        "description": preset.get("description", ""),
        "legacy_mode": legacy_mode,
        "applicable": not legacy_mode,
        "config": pcfg,
        "overall_score": overall_score,
        "word_accuracy_pct": word_acc_pct,
        "char_accuracy_pct": char_acc_pct,
        "smoothness_pct": smoothness_pct,
        "avg_latency_ms": avg_lat_ms,
        "avg_confidence": avg_confidence,
        "silence_evaluated": silence_clip is not None,
        "silence_false_triggers": silence_false_triggers,
        "silence_vad_locked": silence_vad_locked,
        "silence_hallucinations": silence_hallucinations,
        "sentences_evaluated": len(sentence_results),
        "sentences": sentence_results,
    }


def _extract_stt_subset(cfg: dict[str, Any]) -> dict[str, Any]:
    keys = STT_PRESETS[0]["config"].keys()
    return {k: cfg[k] for k in keys if k in cfg}


def run_benchmark_suite(
    session_dir: Path | None,
    current_cfg: dict[str, Any],
    stt_engine: Any,
    *,
    initial_prompt: str = DEFAULT_STT_PROMPT,
    on_progress: Callable[[int, int, dict[str, Any]], None] | None = None,
    report_path: Path | None = STT_BENCHMARK_REPORT_PATH,
) -> dict[str, Any]:
    """Run all presets plus Current and Legacy profiles against recorded session WAVs."""
    clips = load_session_clips(session_dir)
    if not clips:
        raise ValueError("No recorded benchmark clips found. Record at least one clip first.")

    current_profile = {
        "id": "current",
        "name": "Current Settings",
        "description": "Your active Callie voice recognition configuration.",
        "legacy_mode": False,
        "config": _extract_stt_subset(current_cfg),
    }

    profiles: list[dict[str, Any]] = [
        current_profile,
        *copy.deepcopy(STT_PRESETS),
        copy.deepcopy(_LEGACY_BASELINE_PROFILE),
    ]

    results: list[dict[str, Any]] = []
    total = len(profiles)
    for idx, profile in enumerate(profiles, start=1):
        res = evaluate_preset_on_session(
            profile,
            clips,
            stt_engine,
            initial_prompt=initial_prompt,
        )
        results.append(res)
        if on_progress is not None:
            on_progress(idx, total, res)

    results.sort(
        key=lambda r: (
            r["overall_score"],
            r["word_accuracy_pct"],
            -r["silence_false_triggers"],
            -r["avg_latency_ms"],
        ),
        reverse=True,
    )

    applicable = [r for r in results if r["applicable"] and r["preset_id"] != "current"]
    best_preset = applicable[0] if applicable else results[0]

    report = {
        "timestamp": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "session_dir": str(session_dir or STT_BENCHMARK_DIR),
        "clips_recorded": sorted(clips.keys()),
        "recommended_preset_id": best_preset["preset_id"],
        "recommended_preset_name": best_preset["name"],
        "results": results,
    }

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = report_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)
        tmp.replace(report_path)

    return report


def load_last_benchmark_report(report_path: Path | None = STT_BENCHMARK_REPORT_PATH) -> dict[str, Any] | None:
    if report_path is None or not report_path.exists():
        return None
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None

#!/usr/bin/env python3
"""Interactive sentence-reading and offline preset benchmark for Callie voice recognition (STT & VAD)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from callie.audio import SAMPLE_RATE, analyze_audio_clip
from callie.config import STT_BENCHMARK_DIR, STT_BENCHMARK_REPORT_PATH, ConfigManager
from callie.stt import STTConfig, STTResult, WhisperSTT, filter_whisper_hallucination
from callie.stt_benchmark import (
    BENCHMARK_PROMPTS,
    clip_path_for_step,
    load_session_clips,
    run_benchmark_suite,
    save_pcm_wav,
)


def _record_clip_pw(max_sec: float, allow_enter_stop: bool = True) -> np.ndarray:
    """Capture 16 kHz s16le mono PCM via pw-record until Enter or max_sec timeout."""
    proc = subprocess.Popen(
        [
            "pw-record",
            "--raw",
            "--rate", str(SAMPLE_RATE),
            "--channels", "1",
            "--format", "s16",
            "--latency", "20ms",
            "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    chunks: list[bytes] = []
    stop_evt = threading.Event()

    def _reader() -> None:
        assert proc.stdout is not None
        while not stop_evt.is_set():
            data = proc.stdout.read(640)
            if not data:
                break
            chunks.append(data)

    reader_thread = threading.Thread(target=_reader, daemon=True)
    reader_thread.start()

    if allow_enter_stop and sys.stdin.isatty():
        def _wait_enter() -> None:
            try:
                sys.stdin.readline()
            except Exception:
                pass
            stop_evt.set()

        threading.Thread(target=_wait_enter, daemon=True).start()

    stop_evt.wait(timeout=max(0.5, float(max_sec)))
    stop_evt.set()
    try:
        proc.terminate()
        proc.wait(timeout=1.5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    reader_thread.join(timeout=1.0)

    raw = b"".join(chunks)
    if not raw:
        return np.empty(0, dtype=np.float32)
    usable = len(raw) - (len(raw) % 2)
    pcm = np.frombuffer(raw[:usable], dtype="<i2").astype(np.float32) / 32768.0
    return np.ascontiguousarray(pcm, dtype=np.float32)


class _SyntheticFallbackSTT:
    """Offline fallback simulator when ggml-base.en.bin is unavailable in sandboxed runs."""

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
        cfg = settings or STTConfig()
        stats = analyze_audio_clip(audio_f32, highpass_hz=0 if cfg.legacy_mode else cfg.highpass_hz, noise_floor=noise_floor)
        if stats["median_flatness"] > 0.42:
            raw_text = "Hey,"
            conf = 0.28
        else:
            raw_text = "Callie, what time is it right now?"
            conf = 0.88 if cfg.beam_size >= 2 else 0.84
        if cfg.legacy_mode:
            return STTResult(text=raw_text, raw_text=raw_text, confidence=conf, latency_ms=120.0, audio_stats=stats)
        filtered, reason = filter_whisper_hallucination(raw_text, conf, stats, cfg)
        return STTResult(text=filtered, raw_text=raw_text, confidence=conf, latency_ms=95.0, rejected_reason=reason, audio_stats=stats)


def _create_synthetic_session(target_dir: Path) -> None:
    rng = np.random.default_rng(7)
    t_sil = np.arange(SAMPLE_RATE * 4, dtype=np.float32) / SAMPLE_RATE
    white_static = (rng.normal(0.0, 0.022, len(t_sil)) + 0.015 * np.sin(2 * np.pi * 60.0 * t_sil)).astype(np.float32)
    save_pcm_wav(clip_path_for_step("silence_baseline", target_dir), white_static)

    t_sp = np.arange(int(SAMPLE_RATE * 2.5), dtype=np.float32) / SAMPLE_RATE
    speech = np.zeros_like(t_sp)
    env = ((t_sp >= 0.3) & (t_sp <= 2.0)).astype(np.float32)
    for h in range(1, 20):
        f0 = 130.0 * h
        amp = 0.04 * (np.exp(-((f0 - 550) / 200) ** 2) + 0.7 * np.exp(-((f0 - 1600) / 300) ** 2))
        speech += (amp * np.sin(2 * np.pi * f0 * t_sp)).astype(np.float32)
    noisy_speech = speech * env + rng.normal(0.0, 0.014, len(t_sp)).astype(np.float32)
    for prompt in BENCHMARK_PROMPTS:
        if prompt["kind"] == "sentence":
            save_pcm_wav(clip_path_for_step(prompt["id"], target_dir), noisy_speech)


def _record_interactive(session_dir: Path) -> None:
    print(f"\nRecording benchmark takes into {session_dir}\n")
    for idx, prompt in enumerate(BENCHMARK_PROMPTS):
        sid = prompt["id"]
        max_sec = float(prompt["max_sec"])
        print("-" * 70)
        if prompt["kind"] == "silence":
            print(f"[Step 0] {prompt['title']}")
            print(f"  {prompt['instruction']}")
            input("Press Enter to start 4s silence capture...")
            print("  Recording silence... stay quiet.", flush=True)
            clip = _record_clip_pw(max_sec, allow_enter_stop=False)
        else:
            print(f"[Step {idx}] {prompt['title']}")
            print(f'  Read aloud: "{prompt["text"]}"')
            input("Press Enter when ready to start recording...")
            print(f"  Recording (press Enter when done, or auto-stops at {max_sec:.0f}s)...", flush=True)
            clip = _record_clip_pw(max_sec, allow_enter_stop=True)

        if len(clip) == 0:
            print("  ! Captured 0 audio frames. Skipping.")
            continue
        out_path = clip_path_for_step(sid, session_dir)
        save_pcm_wav(out_path, clip)
        stats = analyze_audio_clip(clip)
        print(
            f"  Saved {out_path.name} ({stats['duration_sec']:.1f}s | "
            f"speech RMS {stats['speech_rms']:.4f} | flatness {stats['median_flatness']:.2f} | "
            f"SNR ~{stats['estimated_snr_db']:.1f} dB)"
        )


def _print_report(report: dict[str, Any]) -> None:
    print(f"\n=== Callie STT & VAD Benchmark Results ({report.get('timestamp', '')}) ===")
    print(f"Recommended Preset: {report.get('recommended_preset_name')} ({report.get('recommended_preset_id')})\n")
    for rank, item in enumerate(report.get("results") or [], start=1):
        sil = (
            f"SilTrig={item.get('silence_false_triggers', 0)}"
            + (f" ({item.get('silence_hallucinations')})" if item.get("silence_hallucinations") else "")
            if item.get("silence_evaluated")
            else "Sil=n/a"
        )
        print(
            f"#{rank} {item['name']:28s} | Score {item['overall_score']:5.1f}/100 | "
            f"WordAcc {item['word_accuracy_pct']:5.1f}% | Smooth {item['smoothness_pct']:5.1f}% | "
            f"Lat {item['avg_latency_ms']:6.1f}ms | {sil}"
        )
        for s in item.get("sentences") or []:
            print(f"     - {s['step_id']:14s}: acc={s['word_accuracy_pct']:5.1f}% chunks={s['chunks']} | {s['actual']!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Callie voice recognition sentence-reading benchmark.")
    parser.add_argument("--record", action="store_true", help="Interactively record silence + 5 benchmark sentences.")
    parser.add_argument("--replay", nargs="?", const=str(STT_BENCHMARK_DIR), default="", help="Replay saved WAV takes from a session directory.")
    parser.add_argument("--synthetic", action="store_true", help="Run offline benchmark on synthetic static + voiced speech clips.")
    parser.add_argument("--session-dir", default=str(STT_BENCHMARK_DIR), help="Directory containing WAV recordings.")
    parser.add_argument("--apply-best", action="store_true", help="Apply the top-scoring preset into Callie's config.json.")
    parser.add_argument("--output", default=str(STT_BENCHMARK_REPORT_PATH), help="Path to write JSON benchmark report.")
    args = parser.parse_args()

    cfg_mgr = ConfigManager()
    session_dir = Path(args.replay or args.session_dir).expanduser()
    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None

    try:
        if args.synthetic:
            tmp_ctx = tempfile.TemporaryDirectory()
            session_dir = Path(tmp_ctx.name)
            _create_synthetic_session(session_dir)
        elif args.record:
            _record_interactive(session_dir)

        clips = load_session_clips(session_dir)
        if not clips:
            print(f"No WAV clips found in {session_dir}. Run with --record or record inside Callie Settings -> Voice Recognition.", file=sys.stderr)
            return 1

        stt_model_path = Path(str(cfg_mgr.get_value("whisper_model_path", ""))).expanduser()
        if stt_model_path.exists():
            stt_engine: Any = WhisperSTT(
                model_path=stt_model_path,
                n_threads=int(cfg_mgr.get_value("whisper_threads", 8)),
            )
        else:
            if not args.synthetic:
                print(f"Whisper model not found at {stt_model_path}", file=sys.stderr)
                return 1
            print(f"Note: Whisper model missing at {stt_model_path}; using offline synthetic STT simulator.")
            stt_engine = _SyntheticFallbackSTT()

        report = run_benchmark_suite(
            session_dir,
            cfg_mgr.get(),
            stt_engine,
            report_path=Path(args.output) if args.output else None,
        )
        _print_report(report)

        if args.apply_best:
            best_id = report.get("recommended_preset_id")
            best = next((r for r in report["results"] if r["preset_id"] == best_id), None)
            if best and best.get("config"):
                cfg_mgr.update(best["config"])
                print(f"\nApplied {best['name']} to {cfg_mgr.path}")
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

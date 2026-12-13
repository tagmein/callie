"""Callie Voice Assistant Daemon (callied): Tri-state pipeline + Unix Socket IPC."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import os
import signal
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from .audio import SAMPLE_RATE, AudioSTTConfig, PipeWireAudioPipeline, analyze_audio_clip, measure_ambient_noise
from .builtin_commands import BUILTIN_COMMANDS, CommandContext, TimerManager
from .config import ConfigManager, default_socket_path, model_supports_thinking, normalize_companion_mode
from .decision_tree import evaluate_decision_tree
from .desk import DeskStore, parse_introduced_name, parse_pending_name
from .earcons import EarconPlayer
from .llm_client import LLMClient
from .memory import MemoryStore
from .ollama_binary import resolve_ollama_binary
from .registry import RegistryStore
from .router import HybridRouter, RouteResult
from .story import is_story_stop_phrase
from .stt import DEFAULT_STT_PROMPT, STTConfig, WhisperSTT
from .stt_benchmark import (
    BENCHMARK_PROMPTS,
    STT_PRESETS,
    clear_session_clips,
    clip_path_for_step,
    detect_matching_preset,
    load_last_benchmark_report,
    load_session_summary,
    run_benchmark_suite,
    save_pcm_wav,
)
from .tts import CallieTTSEngine
from .voices import download_piper_voice, get_voice_entry, list_voices_with_status, resolve_voice_hint
from .wake import detect_wake, greeting_without_command
from .web import WebCompanion

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("callie.daemon")

VALID_STATES = ("disconnected", "sleep", "connected")
# After an automatic sleep, the next thing you say still counts. An explicit
# "go to sleep" does not get this window.
_SLEEP_FOLLOWUP_SEC = 180.0


class CallieDaemon:
    """Orchestrates PipeWire audio, Whisper STT, tri-state call lifecycle, hybrid router, TTS, and IPC."""

    def __init__(
        self,
        config: ConfigManager | None = None,
        registry: RegistryStore | None = None,
        memories: MemoryStore | None = None,
        socket_path: Path | None = None,
        enable_audio: bool = True,
        enable_tts: bool = True,
        enable_web: bool | None = None,
    ) -> None:
        self.config = config or ConfigManager()
        self.registry = registry or RegistryStore()
        self.memories = memories or MemoryStore(path=self.registry.path.parent / "memories.json")
        self.desk = DeskStore(path=self.registry.path.parent / "desk.json")
        self.socket_path = socket_path or default_socket_path()
        self.enable_audio = enable_audio
        self.enable_tts = enable_tts
        self.enable_web = enable_web
        self.web: WebCompanion | None = None

        self._loop: asyncio.AbstractEventLoop | None = None
        self._server: asyncio.AbstractServer | None = None
        self._subscribers: set[asyncio.StreamWriter] = set()
        self._transcript_history: deque[dict[str, Any]] = deque(maxlen=150)
        self._transcript_seq = 0
        self._pending_output_id: str | None = None
        self._turn_committed = False
        self._healed_ids: set[str] = set()
        self._heal_task: asyncio.Task | None = None

        self.call_state: str = str(self.config.get_value("initial_call_state", "disconnected"))
        if self.call_state not in VALID_STATES:
            self.call_state = "disconnected"
        self.processing_state: str = "idle"  # idle | thinking | speaking

        self._last_activity_mono: float = time.monotonic()
        self._sleep_timer_task: asyncio.Task | None = None
        self._sleep_reason: str = ""
        self._sleep_entered_mono: float = 0.0
        self._last_partial_text: str = ""
        self._utterance_lock = asyncio.Lock()
        self._stt_lock = asyncio.Lock()
        self._story_cancel = asyncio.Event()
        self._pending_voice_chunks: list[str] = []
        self._submit_hold = ""
        self._submit_hold_task: asyncio.Task | None = None
        self._ptt_active = False
        self._ptt_lock = asyncio.Lock()
        self._partial_busy = False

        self.timer_manager = TimerManager()
        self.llm = LLMClient(self.config)
        self.earcons = EarconPlayer(on_play=self._on_earcon_play)
        self.earcons.set_enabled(bool(self.config.get_value("earcons_enabled", True)))

        self.tts = CallieTTSEngine(
            on_speech_start=self._on_tts_start,
            on_speech_end=self._on_tts_end,
        )
        self.tts.on_wav = self._on_playback_wav
        self.earcons.on_wav = self._on_playback_wav
        self._sync_tts_config()

        self.stt = WhisperSTT(
            model_path=self.config.get_value("whisper_model_path"),
            n_threads=int(self.config.get_value("whisper_threads", 8)),
        )

        self.audio = PipeWireAudioPipeline(
            on_level=self._on_mic_level,
            on_partial=self._on_partial_audio,
            on_utterance=self._on_utterance_audio,
            is_tts_speaking=lambda: self.tts.is_speaking,
        )
        self.benchmark_dir = self.registry.path.parent / "stt_benchmark_session"
        self.benchmark_report_path = self.config.path.parent / "stt_benchmark_report.json"
        self._benchmark_lock = asyncio.Lock()
        self._benchmark_recording_step: str | None = None
        self._benchmark_started_audio: bool = False
        self._benchmark_running: bool = False
        self._calibrating_mic: bool = False
        self._name_prompt_pending: bool = False
        self._last_calibration: dict[str, Any] | None = None
        self._sync_stt_and_audio_config()

        self.cmd_ctx = CommandContext(
            config=self.config,
            registry=self.registry,
            memories=self.memories,
            call_state_setter=self.set_call_state,
            notify_callback=self._on_timer_fired,
            open_ui_callback=self._open_ui,
            timer_manager=self.timer_manager,
            runtime_facts=self._about_runtime_facts,
            desk=self.desk,
        )
        self.router = HybridRouter(
            config=self.config,
            registry=self.registry,
            llm=self.llm,
            cmd_ctx=self.cmd_ctx,
            memories=self.memories,
        )
        self.router.on_generation_pending = self._announce_generation
        self._load_persisted_conversation()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        if self.socket_path.exists():
            try:
                self.socket_path.unlink()
            except OSError:
                pass

        self._server = await asyncio.start_unix_server(
            self._handle_client,
            path=str(self.socket_path),
        )
        os.chmod(self.socket_path, 0o600)
        log.info("Callie daemon listening on %s (initial state=%s)", self.socket_path, self.call_state)
        await self._start_web()

        if self.enable_tts:
            asyncio.create_task(asyncio.to_thread(self.tts.preload), name="callie-preload-tts")

        if self.call_state in ("connected", "sleep"):
            # The state is already connected, so set_call_state will not see a transition.
            speak_hello = self.call_state == "connected"
            await self.set_call_state(self.call_state, reason="startup")
            if speak_hello:
                await self._speak_opening()

    async def stop(self) -> None:
        if self._sleep_timer_task:
            self._sleep_timer_task.cancel()
            self._sleep_timer_task = None
        if self._submit_hold_task:
            self._submit_hold_task.cancel()
            self._submit_hold_task = None
        if self._heal_task:
            self._heal_task.cancel()
            self._heal_task = None
        self._ptt_active = False
        self.timer_manager.cancel_all()
        await self.audio.stop()
        self.tts.stop()
        self.tts.close()
        web = self.web
        self.web = None
        if web is not None:
            await web.stop()
        for writer in list(self._subscribers):
            try:
                writer.close()
            except Exception:
                pass
        self._subscribers.clear()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        if self.socket_path.exists():
            try:
                self.socket_path.unlink()
            except OSError:
                pass

    def _web_enabled(self) -> bool:
        if self.enable_web is not None:
            return bool(self.enable_web)
        return bool(self.config.get_value("web_enabled", True))

    async def _start_web(self) -> None:
        if not self._web_enabled():
            return
        host = str(self.config.get_value("web_host", "0.0.0.0") or "0.0.0.0")
        try:
            preferred = int(self.config.get_value("web_port", 8765) or 8765)
        except (TypeError, ValueError):
            preferred = 8765
        preferred = max(1, min(65535, preferred))
        candidates = [preferred]
        for extra in (8765, 8090, 8477, 8642):
            if extra not in candidates:
                candidates.append(extra)
        last_error = "no port was free"
        cert_dir = self.registry.path.parent / "web"
        for candidate in candidates:
            hub = WebCompanion(self, host=host, port=candidate, cert_dir=cert_dir)
            try:
                await hub.start()
            except OSError as exc:
                last_error = str(exc)
                log.warning("Callie web could not use port %s (%s)", candidate, exc)
                try:
                    await hub.stop()
                except Exception:
                    pass
                continue
            except Exception as exc:
                log.warning("Callie web did not start: %s", exc)
                try:
                    await hub.stop()
                except Exception:
                    pass
                return
            if candidate != preferred:
                log.warning("Callie web is using port %s because %s was already taken", candidate, preferred)
            self.web = hub
            return
        log.warning("Callie web did not start: %s", last_error)

    def _on_playback_wav(self, wav: bytes) -> None:
        web = self.web
        loop = self._loop
        if web is None or loop is None or not wav:
            return

        def _kick(data: bytes = wav, hub: WebCompanion = web) -> None:
            asyncio.create_task(hub.broadcast_wav(data))

        try:
            loop.call_soon_threadsafe(_kick)
        except RuntimeError:
            return

    # ------------------------------------------------------------------
    # Tri-State Machine & 30s Auto-Sleep Timer
    # ------------------------------------------------------------------

    def _about_runtime_facts(self) -> dict[str, Any]:
        return {
            "call_state": self.call_state,
            "processing_state": self.processing_state,
        }

    def _sleep_followup_open(self) -> bool:
        """True when automatic sleep should still accept the next sentence."""
        if self.call_state != "sleep" or self._sleep_reason != "inactivity_timeout":
            return False
        return (time.monotonic() - self._sleep_entered_mono) <= _SLEEP_FOLLOWUP_SEC

    def _sleep_remaining(self) -> float | None:
        if self.call_state != "connected":
            return None
        timeout = float(self.config.get_value("sleep_timeout_sec", 30))
        if (
            self.processing_state != "idle"
            or self._pending_voice_chunks
            or self._ptt_active
            or self._stt_lock.locked()
            or self.audio.is_hearing_speech()
        ):
            return timeout
        elapsed = time.monotonic() - self._last_activity_mono
        return max(0.0, timeout - elapsed)

    def _reset_activity_timer(self) -> None:
        self._last_activity_mono = time.monotonic()
        if self._sleep_timer_task:
            self._sleep_timer_task.cancel()
            self._sleep_timer_task = None
        if self.call_state == "connected" and self._loop is not None:
            self._sleep_timer_task = asyncio.create_task(self._sleep_watchdog(), name="callie-sleep-watchdog")

    async def _sleep_watchdog(self) -> None:
        try:
            while self.call_state == "connected":
                timeout = float(self.config.get_value("sleep_timeout_sec", 30))
                if (
                    self.processing_state != "idle"
                    or self._pending_voice_chunks
                    or self._ptt_active
                    or self._stt_lock.locked()
                    or self.audio.is_hearing_speech()
                ):
                    await asyncio.sleep(min(0.5, timeout / 4.0))
                    self._last_activity_mono = time.monotonic()
                    continue
                remaining = timeout - (time.monotonic() - self._last_activity_mono)
                if remaining <= 0.0:
                    log.info("Inactivity timeout (%.1fs) elapsed -> transitioning Connected -> Sleep", timeout)
                    self.earcons.play("sleep")
                    await self.set_call_state("sleep", reason="inactivity_timeout")
                    return
                await asyncio.sleep(min(1.0, max(0.05, remaining)))
        except asyncio.CancelledError:
            return

    async def set_call_state(self, new_state: str, reason: str = "manual") -> dict[str, Any]:
        if new_state not in VALID_STATES:
            raise ValueError(f"Invalid call_state: {new_state}")
        prev = self.call_state
        if new_state != "connected" and self._ptt_active:
            await self.cancel_push_to_talk()
        self.call_state = new_state
        if new_state == "sleep":
            self._sleep_reason = reason
            self._sleep_entered_mono = time.monotonic()
        elif new_state == "connected":
            self._sleep_reason = ""

        if new_state == "disconnected":
            if self._sleep_timer_task:
                self._sleep_timer_task.cancel()
                self._sleep_timer_task = None
            self._benchmark_recording_step = None
            self._benchmark_started_audio = False
            await self.audio.stop()
            self.tts.stop()
            self.processing_state = "idle"
            await self._clear_pending_voice_draft(broadcast=True)
            await self._broadcast("mic_level", {"level": 0.0})
        else:
            if self.enable_audio:
                # Preload Whisper in background so first wake utterance has zero cold-load stall
                asyncio.create_task(asyncio.to_thread(self.stt.ensure_loaded))
                await self.audio.start()
            if new_state == "connected":
                self._reset_activity_timer()
                if prev != "connected" and reason in ("manual", "wake"):
                    self.earcons.play("wake")
            else:
                if self._sleep_timer_task:
                    self._sleep_timer_task.cancel()
                    self._sleep_timer_task = None
                await self._clear_pending_voice_draft(broadcast=True)

        status = self.get_status_snapshot()
        await self._broadcast("status", status)
        if new_state == "connected" and prev != "connected" and reason in ("manual", "startup"):
            await self._speak_opening()
        return status

    def _opening_line(self) -> str:
        name = self.desk.user_name()
        if not name:
            self._name_prompt_pending = True
            return "Hi, I'm Callie. What should I call you?"
        self._name_prompt_pending = False
        return f"Hi {name}."

    async def _speak_opening(self) -> None:
        line = self._opening_line()
        await self._emit_output(line, "Opening")
        if self.enable_tts and line:
            self.processing_state = "speaking"
            await self._broadcast("status", self.get_status_snapshot())
            await asyncio.to_thread(self.tts.speak_blocking, line)
            self.processing_state = "idle"
        self._reset_activity_timer()
        await self._broadcast("status", self.get_status_snapshot())

    def _take_user_name(self, utterance: str) -> str | None:
        """Store a name the user just gave. Bare names count only after she asked."""
        introduced = parse_introduced_name(utterance)
        pending = ""
        if not introduced and self._name_prompt_pending and not self.desk.user_name():
            if evaluate_decision_tree(utterance, self.registry) is None:
                pending = parse_pending_name(utterance)
        chosen = introduced or pending
        if not chosen:
            return None
        try:
            stored = self.desk.set_user_name(chosen)
        except ValueError:
            return None
        self._name_prompt_pending = False
        return f"I'll call you {stored}."

    # ------------------------------------------------------------------
    # Audio / STT / TTS Callbacks
    # ------------------------------------------------------------------

    def _on_earcon_play(self, duration_sec: float) -> None:
        self.audio.gate_for(duration_sec + 0.20)

    def _on_tts_start(self) -> None:
        self.audio.gate_for(0.5)
        self.processing_state = "speaking"
        self._last_activity_mono = time.monotonic()
        if self._loop:
            self._loop.call_soon_threadsafe(
                lambda: asyncio.create_task(self._broadcast("status", self.get_status_snapshot()))
            )

    def _on_tts_end(self) -> None:
        self.audio.gate_for(0.32)
        self.processing_state = "idle"
        self._last_activity_mono = time.monotonic()
        if self._loop:
            self._loop.call_soon_threadsafe(
                lambda: asyncio.create_task(self._broadcast("status", self.get_status_snapshot()))
            )

    async def _on_mic_level(self, level: float) -> None:
        if self._subscribers:
            await self._broadcast("mic_level", {"level": round(level, 3)})

    def _build_stt_prompt(self) -> str:
        triggers = [p["trigger"] for p in self.registry.list_pointers()[:12] if p.get("trigger")]
        if triggers:
            return f"{DEFAULT_STT_PROMPT} Voice triggers: {', '.join(triggers)}."
        return DEFAULT_STT_PROMPT

    def _listen_mode(self) -> str:
        mode = str(self.config.get_value("listen_mode", "") or "").strip().lower()
        if mode in ("live", "push_to_talk", "space_to_send"):
            return mode
        return "space_to_send" if bool(self.config.get_value("space_to_send", False)) else "live"

    def _is_space_to_send(self) -> bool:
        return self._listen_mode() == "space_to_send"

    async def _on_partial_audio(self, audio: np.ndarray) -> None:
        if self._listen_mode() == "push_to_talk":
            return
        if (
            self._partial_busy
            or self.call_state != "connected"
            or self.audio._finals_waiting
            or self._stt_lock.locked()
            or self.audio.is_raw_capturing
            or self._benchmark_running
            or self._calibrating_mic
        ):
            return
        self._partial_busy = True
        try:
            if hasattr(self.stt, "update_noise_context"):
                self.stt.update_noise_context(
                    noise_floor=self.audio.get_noise_floor(),
                    noise_psd=self.audio.get_noise_psd(),
                )
            text = await asyncio.to_thread(self.stt.transcribe, audio, self._build_stt_prompt())
            if text:
                self._last_partial_text = text.strip()
                await self._broadcast("transcript_partial", {"text": text})
        except Exception as exc:
            log.debug("Partial STT skipped: %s", exc)
        finally:
            self._partial_busy = False

    def get_pending_voice_draft(self) -> str:
        return " ".join(c for c in self._pending_voice_chunks if c).strip()

    async def _clear_pending_voice_draft(self, broadcast: bool = True) -> bool:
        had_draft = bool(self._pending_voice_chunks)
        self._pending_voice_chunks.clear()
        self.audio.discard_active_utterance()
        if broadcast:
            await self._broadcast("transcript_partial", {"text": ""})
            await self._broadcast("voice_draft", {"text": "", "chunks": []})
        return had_draft

    async def _stage_voice_chunk(self, text: str) -> dict[str, Any]:
        chunk = (text or "").strip()
        if chunk:
            self._pending_voice_chunks.append(chunk)
        draft = self.get_pending_voice_draft()
        self._reset_activity_timer()
        await self._broadcast("transcript_partial", {"text": ""})
        await self._broadcast(
            "voice_draft",
            {"text": draft, "chunks": list(self._pending_voice_chunks)},
        )
        status = self.get_status_snapshot()
        await self._broadcast("status", status)
        return {
            "ok": True,
            "staged": True,
            "pending_voice_draft": draft,
            "call_state": self.call_state,
            "status": status,
        }

    async def _on_utterance_audio(self, audio: np.ndarray) -> None:
        if self._listen_mode() == "push_to_talk":
            return
        if self.call_state == "disconnected" or self.audio.is_raw_capturing or self._benchmark_running:
            return
        async with self._stt_lock:
            if self.call_state == "disconnected" or self.audio.is_raw_capturing or self._benchmark_running:
                return
            try:
                if hasattr(self.stt, "update_noise_context"):
                    self.stt.update_noise_context(
                        noise_floor=self.audio.get_noise_floor(),
                        noise_psd=self.audio.get_noise_psd(),
                    )
                result = await asyncio.to_thread(self.stt.transcribe_result, audio, self._build_stt_prompt())
            except Exception as exc:
                log.error("STT failure: %s", exc)
                return

            text = (result.text or "").strip()
            partial = self._last_partial_text.strip()
            self._last_partial_text = ""
            if not text and partial:
                log.info(
                    "Final transcript empty (%s); sending the live partial %r",
                    result.rejected_reason or "empty",
                    partial,
                )
                text = partial
            if not text:
                log.info(
                    "Dropped mic utterance (%s) raw=%r conf=%s",
                    result.rejected_reason or "empty",
                    (result.raw_text or "")[:160],
                    None if result.confidence is None else round(float(result.confidence), 2),
                )
                await self._broadcast("transcript_partial", {"text": ""})
                return

            if self.call_state == "connected" and self._is_space_to_send():
                cleaned = text.strip()
                if not cleaned:
                    await self._broadcast("transcript_partial", {"text": ""})
                    return
                if not self._pending_voice_chunks:
                    extra_wakes = list(self.config.get_value("wake_words", ["callie", "kaly"]))
                    wake = detect_wake(cleaned, extra_wake_words=extra_wakes)
                if wake.matched:
                    if not wake.remainder:
                        greeting = greeting_without_command(cleaned, extra_wake_words=extra_wakes)
                        if not greeting:
                            self._reset_activity_timer()
                            self.earcons.play("wake")
                            await self._emit_input(cleaned, "Wake refresh")
                            await self._broadcast("transcript_partial", {"text": ""})
                            return
                        cleaned = greeting
                    else:
                        cleaned = wake.remainder
                await self._stage_voice_chunk(cleaned)
                return

        if self.router.story_active and is_story_stop_phrase(text):
            self._story_cancel.set()
            await self._emit_input(text, "Stop story")
            await self._broadcast("transcript_partial", {"text": ""})
            return

        await self._hold_mic_utterance(text)

    def _voice_submit_delay_ms(self) -> int:
        try:
            return max(0, min(5000, int(round(float(self.config.get_value("voice_submit_delay_ms", 0) or 0)))))
        except (TypeError, ValueError):
            return 0

    async def _hold_mic_utterance(self, text: str) -> None:
        """Wait voice_submit_delay_ms after listening, joining a follow-on phrase into one send."""
        delay_ms = self._voice_submit_delay_ms()
        cleaned = (text or "").strip()
        if delay_ms <= 0 or not cleaned:
            if cleaned:
                await self.process_utterance(cleaned, source="mic", bypass_wake=False, speak=self.enable_tts)
            return
        self._submit_hold = f"{self._submit_hold} {cleaned}".strip()
        await self._broadcast("transcript_partial", {"text": self._submit_hold})
        if self._submit_hold_task is not None and not self._submit_hold_task.done():
            self._submit_hold_task.cancel()
        self._submit_hold_task = asyncio.create_task(self._flush_submit_hold(delay_ms))

    async def _flush_submit_hold(self, delay_ms: int) -> None:
        try:
            while True:
                await asyncio.sleep(delay_ms / 1000.0)
                if self.audio.is_hearing_speech():
                    continue
                break
        except asyncio.CancelledError:
            return
        if self._submit_hold_task is not asyncio.current_task():
            return
        text = self._submit_hold.strip()
        self._submit_hold = ""
        self._submit_hold_task = None
        await self._broadcast("transcript_partial", {"text": ""})
        if text:
            await self.process_utterance(text, source="mic", bypass_wake=False, speak=self.enable_tts)

    async def _on_timer_fired(self, label: str) -> None:
        self.earcons.play("timer")
        msg = f"Your {label} timer is up."
        await self._emit_output(msg, "Timer")
        if self.enable_tts:
            await asyncio.to_thread(self.tts.speak_blocking, msg)

    def _sync_tts_config(self) -> None:
        self.tts.configure(
            voice_id=str(self.config.get_value("tts_voice_id", "piper:en_US-hfc_female-medium")),
            speed=float(self.config.get_value("tts_speed", 1.0)),
            volume=int(self.config.get_value("tts_volume", 90)),
            noise_scale=float(self.config.get_value("tts_noise_scale", 0.667)),
            noise_w=float(self.config.get_value("tts_noise_w", 0.80)),
            sentence_silence=float(self.config.get_value("tts_sentence_silence", 0.22)),
        )

    def _sync_stt_and_audio_config(self) -> None:
        cfg = self.config.get()
        self.audio.configure(AudioSTTConfig.from_config_dict(cfg))
        ptt = self._listen_mode() == "push_to_talk"
        self.audio.vad_enabled = not ptt
        if ptt:
            self.audio.discard_active_utterance()
        if hasattr(self.stt, "configure"):
            self.stt.configure(STTConfig.from_config_dict(cfg))

    def _running_user_unit_exe(self, unit: str) -> str:
        try:
            proc = subprocess.run(
                ["systemctl", "--user", "show", unit, "-p", "MainPID", "--value"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            pid = (proc.stdout or "").strip()
            if not pid or pid == "0":
                return ""
            return os.path.realpath(f"/proc/{pid}/exe")
        except (OSError, subprocess.TimeoutExpired):
            return ""

    async def _restart_ollama_service_if_needed(self, previous: str) -> None:
        """Restart callie-ollama only when the selected binary is not the one already serving."""
        current = str(self.config.get_value("ollama_binary", "") or "")
        if current == previous:
            return

        def _target() -> str:
            return os.path.realpath(resolve_ollama_binary(current))

        new_path, running = await asyncio.gather(
            asyncio.to_thread(_target),
            asyncio.to_thread(self._running_user_unit_exe, "callie-ollama.service"),
        )
        if running == new_path:
            return
        log.info("Restarting callie-ollama to serve %s", new_path)
        proc = await asyncio.create_subprocess_exec(
            "systemctl",
            "--user",
            "restart",
            "callie-ollama.service",
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        _stdout, err = await proc.communicate()
        if proc.returncode != 0:
            log.warning("Could not restart callie-ollama: %s", (err or b"").decode("utf-8", "replace").strip())

    def _open_ui(self, view: str) -> None:
        ui_bin = Path.home() / ".local" / "bin" / "callie-ui"
        flag = (
            f"--{view}"
            if view in ("transcript", "memories", "profile", "tasks", "models", "commands", "voices", "stt")
            else "--transcript"
        )
        if ui_bin.exists():
            import subprocess
            subprocess.Popen(
                [str(ui_bin), flag],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )

    # ------------------------------------------------------------------
    # Utterance Handling (Tri-State + Wake + Hybrid Routing)
    # ------------------------------------------------------------------

    async def process_utterance(
        self,
        text: str,
        source: str = "mic",
        bypass_wake: bool = False,
        speak: bool = True,
        force_send: bool = False,
    ) -> dict[str, Any]:
        async with self._utterance_lock:
            cleaned = (text or "").strip()
            if not cleaned:
                return {"ok": False, "ignored": True, "reason": "empty"}
            if source == "phone":
                input_meta = "Phone"
            elif source == "mic":
                input_meta = "Input Audio"
            else:
                input_meta = "Text Input"

            # If disconnected and manually sent via SEND_TEXT, auto-connect
            if self.call_state == "disconnected" and bypass_wake:
                await self.set_call_state("connected", reason="text_input")

            should_stage = self._is_space_to_send() and source == "mic" and not force_send

            extra_wakes = list(self.config.get_value("wake_words", ["callie", "kaly"]))
            wake = detect_wake(cleaned, extra_wake_words=extra_wakes)

            if self.call_state == "sleep" and not bypass_wake:
                if wake.matched:
                    await self._emit_input(cleaned, f"Wake ({wake.wake_token})")
                    await self.set_call_state("connected", reason="wake")
                    if not wake.remainder:
                        greeting = greeting_without_command(cleaned, extra_wake_words=extra_wakes)
                        if not greeting:
                            # Wake-only ("Callie") -> chime played, stay connected listening for next phrase
                            return {"ok": True, "woke": True, "call_state": self.call_state}
                        cleaned = greeting
                    else:
                        cleaned = wake.remainder
                    if should_stage:
                        res = await self._stage_voice_chunk(cleaned)
                        res["woke"] = True
                        return res
                else:
                    # Check optional direct pointers in sleep setting
                    if bool(self.config.get_value("direct_pointers_in_sleep", False)):
                        ptr_match = self.registry.match_pointer(cleaned)
                        if ptr_match is not None:
                            await self._emit_input(cleaned, f"Sleep Direct Pointer ({ptr_match.pointer['trigger']})")
                            return await self._execute_and_respond(cleaned, speak=speak, play_processing=True)
                    if self._sleep_followup_open():
                        log.info("Continuing conversation after inactivity sleep: %r", cleaned)
                        await self.set_call_state("connected", reason="followup")
                        await self._emit_input(cleaned, input_meta)
                        if should_stage:
                            return await self._stage_voice_chunk(cleaned)
                        return await self._execute_and_respond(cleaned, speak=speak, play_processing=True)
                    log.info("Ignored speech while asleep: %r", cleaned)
                    await self._emit_input(cleaned, "Asleep — say Callie")
                    return {"ok": True, "ignored": True, "reason": "sleep_no_wake", "text": cleaned}
            else:
                # Already connected (or bypass_wake): strip optional leading wake word cleanly
                if wake.matched and not force_send and not (should_stage and self._pending_voice_chunks):
                    if not wake.remainder:
                        greeting = greeting_without_command(cleaned, extra_wake_words=extra_wakes)
                        if not greeting:
                            self._reset_activity_timer()
                            self.earcons.play("wake")
                            await self._emit_input(cleaned, "Wake refresh")
                            return {"ok": True, "woke": True, "call_state": self.call_state}
                        cleaned = greeting
                    else:
                        cleaned = wake.remainder

                if should_stage:
                    return await self._stage_voice_chunk(cleaned)

                await self._emit_input(cleaned, input_meta)

            return await self._execute_and_respond(cleaned, speak=speak, play_processing=True)

    async def ingest_remote_utterance(self, audio: np.ndarray) -> None:
        """Transcribe one finished phrase from the phone and handle it like live speech."""
        if audio is None or int(getattr(audio, "size", 0)) < int(SAMPLE_RATE * 0.25):
            return
        if self.call_state == "disconnected" or self._benchmark_running or self._calibrating_mic:
            return
        async with self._stt_lock:
            if self.call_state == "disconnected" or self._benchmark_running or self._calibrating_mic:
                return
            try:
                result = await asyncio.to_thread(
                    self.stt.transcribe_detailed,
                    np.ascontiguousarray(audio, dtype=np.float32),
                    self._build_stt_prompt(),
                )
            except Exception as exc:
                log.error("Phone STT failure: %s", exc)
                return
            text = (getattr(result, "text", "") or "").strip()
            if not text:
                log.info(
                    "Dropped phone utterance (%s)",
                    getattr(result, "rejected_reason", "") or "empty",
                )
                await self._broadcast("transcript_partial", {"text": ""})
                return
        if self.router.story_active and is_story_stop_phrase(text):
            self._story_cancel.set()
            await self._emit_input(text, "Stop story")
            await self._broadcast("transcript_partial", {"text": ""})
            return
        await self.process_utterance(text, source="phone", bypass_wake=False, speak=self.enable_tts)

    async def commit_voice_draft(self, speak: bool | None = None) -> dict[str, Any]:
        should_speak = self.enable_tts if speak is None else bool(speak)
        async with self._stt_lock:
            flushed = self.audio.pop_active_utterance()
            if flushed is not None and self.call_state != "disconnected":
                try:
                    if hasattr(self.stt, "update_noise_context"):
                        self.stt.update_noise_context(
                            noise_floor=self.audio.get_noise_floor(),
                            noise_psd=self.audio.get_noise_psd(),
                        )
                    tail = await asyncio.to_thread(self.stt.transcribe, flushed, self._build_stt_prompt())
                except Exception as exc:
                    log.error("Flush STT failure: %s", exc)
                    tail = ""
                tail = (tail or "").strip()
                if tail and not self._pending_voice_chunks:
                    extra_wakes = list(self.config.get_value("wake_words", ["callie", "kaly"]))
                    wake = detect_wake(tail, extra_wake_words=extra_wakes)
                    if wake.matched:
                        tail = wake.remainder.strip()
                if tail:
                    self._pending_voice_chunks.append(tail)

            combined = self.get_pending_voice_draft()
            self._pending_voice_chunks.clear()

        await self._broadcast("transcript_partial", {"text": ""})
        await self._broadcast("voice_draft", {"text": "", "chunks": []})

        if not combined:
            self._reset_activity_timer()
            status = self.get_status_snapshot()
            await self._broadcast("status", status)
            return {"ok": True, "empty": True, "status": status}

        extra_wakes = list(self.config.get_value("wake_words", ["callie", "kaly"]))
        wake = detect_wake(combined, extra_wake_words=extra_wakes)
        if wake.matched:
            if not wake.remainder:
                self._reset_activity_timer()
                self.earcons.play("wake")
                await self._emit_input(combined, "Wake refresh")
                status = self.get_status_snapshot()
                await self._broadcast("status", status)
                return {"ok": True, "woke": True, "call_state": self.call_state, "status": status}
            combined = wake.remainder

        res = await self.process_utterance(
            combined,
            source="mic",
            bypass_wake=True,
            speak=should_speak,
            force_send=True,
        )
        res["status"] = self.get_status_snapshot()
        return res

    async def discard_voice_draft(self) -> dict[str, Any]:
        async with self._stt_lock:
            had_draft = await self._clear_pending_voice_draft(broadcast=True)
        self._reset_activity_timer()
        status = self.get_status_snapshot()
        await self._broadcast("status", status)
        return {"ok": True, "discarded": had_draft, "status": status}

    async def begin_push_to_talk(self) -> dict[str, Any]:
        """Record only while Space is held. Ambient VAD audio is not used."""
        if self._listen_mode() != "push_to_talk":
            return {"ok": False, "error": "Push to talk is not the listening mode", "status": self.get_status_snapshot()}
        if self.call_state != "connected":
            return {"ok": False, "error": "Not connected", "status": self.get_status_snapshot()}
        if self.processing_state != "idle":
            return {"ok": False, "error": "Busy", "status": self.get_status_snapshot()}
        async with self._ptt_lock:
            if self._ptt_active:
                status = self.get_status_snapshot()
                return {"ok": True, "holding": True, "status": status}
            self.audio.discard_active_utterance()
            self._ptt_active = True
            self._reset_activity_timer()
            self.audio.start_raw_capture(max_sec=30.0, on_complete=self._on_ptt_capture_complete)
        status = self.get_status_snapshot()
        await self._broadcast("status", status)
        return {"ok": True, "holding": True, "status": status}

    async def end_push_to_talk(self, speak: bool | None = None) -> dict[str, Any]:
        """Stop the held recording and send only that clip."""
        should_speak = self.enable_tts if speak is None else bool(speak)
        async with self._ptt_lock:
            if not self._ptt_active:
                return {"ok": True, "ignored": True, "status": self.get_status_snapshot()}
            if not self.audio.is_raw_capturing:
                return {"ok": True, "ignored": True, "status": self.get_status_snapshot()}
            clip = self.audio.stop_raw_capture()
            self._ptt_active = False
        return await self._submit_ptt_clip(clip, speak=should_speak)

    async def cancel_push_to_talk(self) -> dict[str, Any]:
        """Drop a held recording without transcribing it."""
        async with self._ptt_lock:
            if self._ptt_active and self.audio.is_raw_capturing:
                self.audio.stop_raw_capture()
            self._ptt_active = False
        status = self.get_status_snapshot()
        await self._broadcast("status", status)
        return {"ok": True, "cancelled": True, "status": status}

    async def _on_ptt_capture_complete(self, clip: np.ndarray) -> None:
        async with self._ptt_lock:
            if not self._ptt_active:
                return
            self._ptt_active = False
        await self._submit_ptt_clip(clip, speak=self.enable_tts)

    async def _submit_ptt_clip(self, clip: np.ndarray, speak: bool) -> dict[str, Any]:
        await self._broadcast("status", self.get_status_snapshot())
        if clip is None or int(clip.size) < int(SAMPLE_RATE * 0.25):
            return {"ok": True, "ignored": True, "reason": "too_short", "status": self.get_status_snapshot()}
        async with self._stt_lock:
            try:
                if hasattr(self.stt, "update_noise_context"):
                    self.stt.update_noise_context(
                        noise_floor=self.audio.get_noise_floor(),
                        noise_psd=self.audio.get_noise_psd(),
                    )
                result = await asyncio.to_thread(self.stt.transcribe_result, clip, self._build_stt_prompt())
            except Exception as exc:
                log.error("Push-to-talk STT failure: %s", exc)
                status = self.get_status_snapshot()
                await self._broadcast("status", status)
                return {"ok": False, "error": str(exc), "status": status}
        text = (result.text or "").strip()
        if not text:
            await self._broadcast("transcript_partial", {"text": ""})
            return {"ok": True, "ignored": True, "reason": "empty", "status": self.get_status_snapshot()}
        if self.router.story_active and is_story_stop_phrase(text):
            self._story_cancel.set()
            await self._emit_input(text, "Stop story")
            await self._broadcast("transcript_partial", {"text": ""})
            return {"ok": True, "stopped_story": True, "status": self.get_status_snapshot()}
        res = await self.process_utterance(text, source="mic", bypass_wake=False, speak=speak)
        res["status"] = self.get_status_snapshot()
        return res

    async def _execute_and_respond(
        self,
        utterance: str,
        speak: bool,
        play_processing: bool,
    ) -> dict[str, Any]:
        self.processing_state = "thinking"
        self._turn_committed = False
        self._mark_expects_reply(utterance)
        self._reset_activity_timer()
        await self._broadcast("status", self.get_status_snapshot())

        if play_processing:
            self.earcons.play("processing")

        result: RouteResult | None = None
        try:
            named = self._take_user_name(utterance)
            if named:
                result = RouteResult(named, named, "profile", "Profile", 0.0, desk_changed=True)
            else:
                result = None
            self._story_cancel.clear()

            async def _on_story_event(kind: str, text: str, meta: str) -> None:
                if kind == "tool":
                    await self._emit_tool(text, meta)
                    return
                await self._emit_output(text, meta)
                if speak and self.enable_tts and text:
                    self.processing_state = "speaking"
                    await self._broadcast("status", self.get_status_snapshot())
                    await asyncio.to_thread(self.tts.speak_blocking, text)
                    self.processing_state = "thinking"
                    self._reset_activity_timer()
                    await self._broadcast("status", self.get_status_snapshot())

            self.router.on_story_event = _on_story_event
            self.router.story_should_stop = self._story_cancel.is_set
            try:
                for attempt in range(2):
                    if result is not None and result.tier == "profile":
                        break
                    try:
                        result = await self.router.route(utterance)
                    except Exception as exc:
                        log.warning("Model generation failed: %s", exc)
                        elapsed = 0.0
                        msg = f"Model generation failed ({exc.__class__.__name__})."
                        result = RouteResult(msg, f"{msg}\n[{exc}]", "error", "llm_error", elapsed, earcon="error")
                    if (
                        result.tier != "error"
                        or self._turn_committed
                        or result.tool_calls
                        or result.memories_changed
                        or attempt == 1
                    ):
                        break
                    log.info("Retrying model generation for %r", utterance)
            finally:
                self.router.on_story_event = None
                self.router.story_should_stop = None
            self._save_chat_history()

            if result.earcon:
                self.earcons.play(result.earcon)

            if result.config_changed:
                self.earcons.set_enabled(bool(self.config.get_value("earcons_enabled", True)))
                self._sync_tts_config()
                self._sync_stt_and_audio_config()
                if self._listen_mode() != "push_to_talk" and self._ptt_active:
                    await self.cancel_push_to_talk()
                if not self._is_space_to_send() and self._pending_voice_chunks:
                    await self._clear_pending_voice_draft(broadcast=True)
                    self._reset_activity_timer()
                await self._broadcast("config_updated", self.config.public_snapshot())

            if result.registry_changed:
                await self._broadcast("registry_updated", self._registry_payload())

            story_live = bool((result.extra or {}).get("story_live"))
            story_spoke = bool((result.extra or {}).get("story_spoke"))
            # Parts already went out live. If none did, still publish the final
            # line so the Generating placeholder is not left for the next turn.
            skip_final = story_live and story_spoke
            if not story_live:
                for tc in result.tool_calls:
                    if tc.get("display"):
                        await self._emit_tool(tc["display"], f"Tool · {tc.get('name', 'memory')}")

            if result.memories_changed:
                await self._broadcast("memories_updated", self._memories_payload())
            if result.desk_changed:
                await self._broadcast("desk_updated", self.desk.snapshot())

            meta = f"{result.route_label} · {result.latency_ms:.0f} ms"
            if result.display_text and not skip_final:
                await self._emit_output(result.display_text, meta)

            if speak and self.enable_tts and result.spoken_text and not skip_final:
                await asyncio.to_thread(self.tts.speak_blocking, result.spoken_text)

            if result.state_transition in VALID_STATES:
                await self.set_call_state(result.state_transition, reason="voice_command")
        finally:
            # Stay on Thinking until the reply is spoken, then show the sleep countdown.
            transitioned = result is not None and result.state_transition in VALID_STATES
            if self.processing_state == "thinking":
                self.processing_state = "idle"
            if not transitioned:
                self._reset_activity_timer()
                await self._broadcast("status", self.get_status_snapshot())

        assert result is not None
        return {
            "ok": True,
            "call_state": self.call_state,
            "spoken_text": result.spoken_text,
            "display_text": result.display_text,
            "tier": result.tier,
            "route_label": result.route_label,
            "model_used": result.model_used,
            "latency_ms": round(result.latency_ms, 2),
            "memories_changed": result.memories_changed,
            "tool_calls": result.tool_calls,
        }

    # ------------------------------------------------------------------
    # Event Broadcasts & Transcript History
    # ------------------------------------------------------------------

    def _conversation_dir(self) -> Path:
        return self.registry.path.parent

    def _write_json(self, path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.chmod(tmp, 0o600)
        tmp.replace(path)

    def _next_transcript_id(self) -> str:
        self._transcript_seq += 1
        return f"t{self._transcript_seq}"

    def _save_transcript(self) -> None:
        self._write_json(
            self._conversation_dir() / "transcript.json",
            {"version": 1, "next_id": self._transcript_seq, "items": list(self._transcript_history)},
        )

    def _save_chat_history(self) -> None:
        self._write_json(
            self._conversation_dir() / "chat_history.json",
            {"version": 1, "messages": list(self.router.history)},
        )

    def _load_persisted_conversation(self) -> None:
        transcript_path = self._conversation_dir() / "transcript.json"
        if transcript_path.exists():
            try:
                raw = json.loads(transcript_path.read_text(encoding="utf-8"))
                items = raw.get("items") if isinstance(raw, dict) else None
                if isinstance(items, list):
                    cleaned = [item for item in items if isinstance(item, dict) and item.get("role") and item.get("text")]
                    self._transcript_history.extend(cleaned[-150:])
                    self._transcript_seq = max(
                        int(raw.get("next_id") or 0),
                        self._transcript_seq,
                    )
                    for item in self._transcript_history:
                        ident = str(item.get("id") or "")
                        if ident.startswith("t") and ident[1:].isdigit():
                            self._transcript_seq = max(self._transcript_seq, int(ident[1:]))
            except Exception as exc:
                log.warning("Could not load transcript: %s", exc)
        history_path = self._conversation_dir() / "chat_history.json"
        if history_path.exists():
            try:
                raw = json.loads(history_path.read_text(encoding="utf-8"))
                messages = raw.get("messages") if isinstance(raw, dict) else None
                if isinstance(messages, list):
                    self.router.history.clear()
                    for msg in messages[-32:]:
                        if isinstance(msg, dict) and msg.get("role"):
                            self.router.history.append(msg)
            except Exception as exc:
                log.warning("Could not load chat history: %s", exc)
        self._adopt_pending_output()

    def _adopt_pending_output(self) -> None:
        self._pending_output_id = None
        for item in reversed(self._transcript_history):
            if item.get("role") == "tool":
                continue
            if item.get("role") == "output" and item.get("pending"):
                self._pending_output_id = str(item.get("id") or "") or None
            return

    def _mark_expects_reply(self, reply_text: str) -> None:
        cleaned = (reply_text or "").strip()
        if not cleaned:
            return
        for item in reversed(self._transcript_history):
            if item.get("role") != "input":
                continue
            item["expects_reply"] = True
            item["reply_text"] = cleaned
            self._save_transcript()
            return

    def _unanswered_user_turn(self) -> dict[str, Any] | None:
        for item in reversed(self._transcript_history):
            role = item.get("role")
            if role == "tool" or (role == "output" and item.get("pending")):
                continue
            if role == "output":
                return None
            if role == "input":
                text = str(item.get("reply_text") or item.get("text") or "").strip()
                if item.get("expects_reply") and text:
                    return item
                return None
        return None

    def _schedule_heal(self) -> None:
        if self._heal_task is not None and not self._heal_task.done():
            return
        if self.processing_state != "idle":
            return
        turn = self._unanswered_user_turn()
        if turn is None:
            return
        turn_id = str(turn.get("id") or "")
        if not turn_id or turn_id in self._healed_ids:
            return
        self._healed_ids.add(turn_id)
        self._heal_task = asyncio.create_task(self._heal_unanswered(dict(turn)), name="callie-heal-reply")

    async def _heal_unanswered(self, turn: dict[str, Any]) -> None:
        try:
            async with self._utterance_lock:
                current = self._unanswered_user_turn()
                if current is None or current.get("id") != turn.get("id"):
                    return
                if self.processing_state != "idle":
                    return
                text = str(turn.get("reply_text") or turn.get("text") or "").strip()
                if not text:
                    return
                self._adopt_pending_output()
                log.info("Answering the unanswered user message %r", text)
                await self._execute_and_respond(text, speak=self.enable_tts, play_processing=True)
        except asyncio.CancelledError:
            return
        except Exception as exc:
            log.warning("Could not answer the unanswered user message: %s", exc)

    async def _announce_generation(self, label: str) -> None:
        if self._pending_output_id:
            return
        item = {
            "id": self._next_transcript_id(),
            "role": "output",
            "text": "…",
            "meta": f"Generating · {label}",
            "pending": True,
            "timestamp": dt.datetime.now().strftime("%H:%M:%S"),
        }
        self._pending_output_id = item["id"]
        self._transcript_history.append(item)
        self._save_transcript()
        await self._broadcast("transcript_output", item)

    async def _emit_input(self, text: str, meta: str) -> None:
        item = {
            "id": self._next_transcript_id(),
            "role": "input",
            "text": text,
            "meta": meta,
            "timestamp": dt.datetime.now().strftime("%H:%M:%S"),
            "expects_reply": False,
        }
        self._transcript_history.append(item)
        self._save_transcript()
        await self._broadcast("transcript_input", item)

    async def _emit_output(self, text: str, meta: str) -> None:
        self._turn_committed = True
        now = dt.datetime.now().strftime("%H:%M:%S")
        if self._pending_output_id:
            item_id = self._pending_output_id
            self._pending_output_id = None
            for item in reversed(self._transcript_history):
                if item.get("id") == item_id:
                    item["text"] = text
                    item["meta"] = meta
                    item["pending"] = False
                    item["timestamp"] = now
                    self._save_transcript()
                    await self._broadcast("transcript_output", {**item, "replaces": item_id})
                    return
        item = {
            "id": self._next_transcript_id(),
            "role": "output",
            "text": text,
            "meta": meta,
            "pending": False,
            "timestamp": now,
        }
        self._transcript_history.append(item)
        self._save_transcript()
        await self._broadcast("transcript_output", item)

    async def _emit_tool(self, text: str, meta: str) -> None:
        self._turn_committed = True
        item = {
            "id": self._next_transcript_id(),
            "role": "tool",
            "text": text,
            "meta": meta,
            "timestamp": dt.datetime.now().strftime("%H:%M:%S"),
        }
        self._transcript_history.append(item)
        self._save_transcript()
        await self._broadcast("transcript_tool", item)

    async def _broadcast(self, event: str, data: Any) -> None:
        web = self.web
        if web is not None:
            try:
                await web.publish(event, data)
            except Exception:
                log.debug("Web publish failed", exc_info=True)
        if not self._subscribers:
            return
        line = (json.dumps({"event": event, "data": data}) + "\n").encode("utf-8")
        dead: list[asyncio.StreamWriter] = []
        for writer in list(self._subscribers):
            try:
                writer.write(line)
                await writer.drain()
            except Exception:
                dead.append(writer)
        for writer in dead:
            self._subscribers.discard(writer)
            try:
                writer.close()
            except Exception:
                pass

    def get_status_snapshot(self) -> dict[str, Any]:
        active = self.config.get_active_model()
        menu_models = self.config.get_menu_models()
        rem = self._sleep_remaining()
        active_voice_id = str(self.config.get_value("tts_voice_id", "piper:en_US-hfc_female-medium"))
        installed_voices = [v for v in list_voices_with_status() if v.get("installed")]
        active_voice_entry = next((v for v in installed_voices if v["id"] == active_voice_id), None)
        return {
            "call_state": self.call_state,
            "processing_state": self.processing_state,
            "sleep_timeout_sec": int(self.config.get_value("sleep_timeout_sec", 30)),
            "sleep_remaining_sec": round(rem, 1) if rem is not None else None,
            "direct_pointers_in_sleep": bool(self.config.get_value("direct_pointers_in_sleep", False)),
            "listen_mode": self._listen_mode(),
            "space_to_send": self._is_space_to_send(),
            "ptt_holding": self._ptt_active,
            "thinking_enabled": bool(self.config.get_value("thinking_enabled", False)),
            "thinking_supported": model_supports_thinking(active),
            "companion_mode": normalize_companion_mode(self.config.get_value("companion_mode", "companion")),
            "pending_voice_draft": self.get_pending_voice_draft(),
            "has_pending_voice_draft": bool(self._pending_voice_chunks),
            "earcons_enabled": bool(self.config.get_value("earcons_enabled", True)),
            "tts_rate": int(self.config.get_value("tts_rate", 0)),
            "tts_speed": float(self.config.get_value("tts_speed", 1.0)),
            "tts_volume": int(self.config.get_value("tts_volume", 90)),
            "tts_noise_scale": float(self.config.get_value("tts_noise_scale", 0.667)),
            "tts_noise_w": float(self.config.get_value("tts_noise_w", 0.80)),
            "tts_sentence_silence": float(self.config.get_value("tts_sentence_silence", 0.22)),
            "active_voice_id": active_voice_id,
            "active_voice_label": active_voice_entry["name"] if active_voice_entry else active_voice_id,
            "voices": [
                {
                    "id": v["id"],
                    "name": v["name"],
                    "accent": v.get("accent", ""),
                    "gender": v.get("gender", ""),
                    "quality": v.get("quality", ""),
                }
                for v in installed_voices
            ],
            "active_model_id": active.get("id", ""),
            "active_model_label": active.get("label") or active.get("model_name") or "",
            "models": [
                {
                    "id": m["id"],
                    "label": m.get("label") or m.get("model_name"),
                    "model_name": m.get("model_name"),
                    "level": m.get("level", 99),
                    "tier_name": m.get("tier_name", ""),
                    "provider_id": m.get("provider_id", ""),
                    "benchmark_tok_s": m.get("benchmark_tok_s"),
                }
                for m in menu_models
            ],
            "pointer_count": len(self.registry.list_pointers()),
            "command_count": len(BUILTIN_COMMANDS) + len(self.registry.list_user_commands()),
            "memory_count": self.memories.count(),
            "user_name": self.desk.user_name(),
            "open_task_count": len(self.desk.list_tasks(include_done=False)),
            "active_stt_preset": detect_matching_preset(self.config.get()),
            "stt_benchmark_recording": self._benchmark_recording_step,
            "stt_benchmark_running": self._benchmark_running,
            "stt_calibrating": self._calibrating_mic,
        }

    def _benchmark_state_payload(self) -> dict[str, Any]:
        return {
            "recording_step": self._benchmark_recording_step,
            "running": self._benchmark_running,
            "calibrating": self._calibrating_mic,
            "active_preset_id": detect_matching_preset(self.config.get()),
        }

    def _benchmark_status_payload(self) -> dict[str, Any]:
        return {
            "ok": True,
            "prompts": BENCHMARK_PROMPTS,
            "presets": STT_PRESETS,
            "active_preset_id": detect_matching_preset(self.config.get()),
            "session": load_session_summary(self.benchmark_dir),
            "recording_step": self._benchmark_recording_step,
            "running": self._benchmark_running,
            "calibrating": self._calibrating_mic,
            "last_calibration": self._last_calibration,
            "report": load_last_benchmark_report(self.benchmark_report_path),
        }

    async def _finalize_benchmark_recording(self, step_id: str, clip: np.ndarray) -> dict[str, Any]:
        async with self._benchmark_lock:
            if self._benchmark_recording_step != step_id:
                return {
                    "step_id": step_id,
                    "recorded": False,
                    "stats": {},
                    "session": load_session_summary(self.benchmark_dir),
                }
            path = clip_path_for_step(step_id, self.benchmark_dir)
            if len(clip) > 0:
                save_pcm_wav(path, clip)
                stats = analyze_audio_clip(clip)
            else:
                stats = {"duration_sec": 0.0, "raw_rms": 0.0, "speech_rms": 0.0, "median_flatness": 1.0}

            self._benchmark_recording_step = None
            if self._benchmark_started_audio:
                self._benchmark_started_audio = False
                if self.call_state == "disconnected" and not self._calibrating_mic:
                    await self.audio.stop()
                    await self._broadcast("mic_level", {"level": 0.0})

            session = load_session_summary(self.benchmark_dir)
            payload = {
                "step_id": step_id,
                "recorded": len(clip) > 0,
                "stats": stats,
                "session": session,
            }
            await self._broadcast("stt_benchmark_recorded", payload)
            await self._broadcast("stt_benchmark_state", self._benchmark_state_payload())
            await self._broadcast("status", self.get_status_snapshot())
            return payload

    def _registry_payload(self) -> dict[str, Any]:
        return {
            "pointers": self.registry.list_pointers(),
            "user_commands": self.registry.list_user_commands(),
            "builtin_commands": list(BUILTIN_COMMANDS.values()),
        }

    def _memories_payload(self) -> dict[str, Any]:
        return {
            "memories": self.memories.list_memories(limit=500, record_access=False),
            "total_count": self.memories.count(),
        }

    # ------------------------------------------------------------------
    # Unix Domain Socket RPC Server
    # ------------------------------------------------------------------

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        is_subscriber = False
        try:
            raw_line = await reader.readline()
            if not raw_line:
                return
            try:
                req = json.loads(raw_line.decode("utf-8").strip())
            except json.JSONDecodeError as exc:
                writer.write((json.dumps({"ok": False, "error": f"Invalid JSON: {exc}"}) + "\n").encode("utf-8"))
                await writer.drain()
                return

            cmd = str(req.get("cmd", "")).upper()

            if cmd == "SUBSCRIBE":
                is_subscriber = True
                self._subscribers.add(writer)
                init_evt = {"event": "status", "data": self.get_status_snapshot()}
                writer.write((json.dumps(init_evt) + "\n").encode("utf-8"))
                await writer.drain()
                self._schedule_heal()
                # Hold open until client disconnects
                while not reader.at_eof():
                    chunk = await reader.read(256)
                    if not chunk:
                        break
                return

            resp = await self._dispatch_rpc(cmd, req)
            writer.write((json.dumps(resp) + "\n").encode("utf-8"))
            await writer.drain()
        except Exception as exc:
            log.debug("Client handler closed: %s", exc)
        finally:
            if is_subscriber:
                self._subscribers.discard(writer)
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def _dispatch_rpc(self, cmd: str, req: dict[str, Any]) -> dict[str, Any]:
        if cmd == "STATUS":
            return {
                "ok": True,
                "status": self.get_status_snapshot(),
                "history": list(self._transcript_history),
                "memories": self.memories.list_memories(limit=500, record_access=False),
            }

        if cmd in ("START", "STOP", "SLEEP", "WAKE", "SET_STATE"):
            if cmd == "START" or cmd == "WAKE":
                target = "connected"
            elif cmd == "STOP":
                target = "disconnected"
            elif cmd == "SLEEP":
                target = "sleep"
            else:
                target = str(req.get("state", "")).lower()
            if target not in VALID_STATES:
                return {"ok": False, "error": f"Invalid state {target!r}"}
            status = await self.set_call_state(target, reason="manual")
            return {"ok": True, "status": status}

        if cmd == "SET_MODEL":
            model_id = str(req.get("model_id", "")).strip()
            chosen = self.config.set_active_model(model_id)
            if not chosen:
                return {"ok": False, "error": f"Unknown model {model_id!r}"}
            status = self.get_status_snapshot()
            await self._broadcast("config_updated", self.config.public_snapshot())
            await self._broadcast("status", status)
            return {"ok": True, "active_model": chosen, "status": status}

        if cmd == "SEND_TEXT":
            text = str(req.get("text", "")).strip()
            bypass_wake = bool(req.get("bypass_wake", True))
            speak = bool(req.get("speak", self.enable_tts))
            res = await self.process_utterance(text, source="text", bypass_wake=bypass_wake, speak=speak)
            res["status"] = self.get_status_snapshot()
            return res

        if cmd == "COMMIT_VOICE_DRAFT":
            return await self.commit_voice_draft(speak=req.get("speak"))

        if cmd == "DISCARD_VOICE_DRAFT":
            return await self.discard_voice_draft()

        if cmd == "PTT_BEGIN":
            return await self.begin_push_to_talk()

        if cmd == "PTT_END":
            return await self.end_push_to_talk(speak=req.get("speak"))

        if cmd == "PTT_CANCEL":
            return await self.cancel_push_to_talk()

        if cmd == "GET_CONFIG":
            return {"ok": True, "config": self.config.public_snapshot(), "status": self.get_status_snapshot()}

        if cmd == "UPDATE_CONFIG":
            patch = req.get("patch") or {}
            if not isinstance(patch, dict):
                return {"ok": False, "error": "patch must be an object"}
            # Preserve existing raw API keys if frontend sends redacted placeholder
            if "providers" in patch:
                existing_keys = {p["id"]: p.get("api_key", "") for p in self.config.get().get("providers", [])}
                for p in patch["providers"]:
                    if str(p.get("api_key", "")).startswith("••••"):
                        p["api_key"] = existing_keys.get(p.get("id", ""), "")
            previous_ollama_binary = str(self.config.get_value("ollama_binary", "") or "")
            self.config.update(patch)
            if "ollama_binary" in patch and self.socket_path == default_socket_path():
                await self._restart_ollama_service_if_needed(previous_ollama_binary)
            self.earcons.set_enabled(bool(self.config.get_value("earcons_enabled", True)))
            self._sync_tts_config()
            self._sync_stt_and_audio_config()
            if self._listen_mode() != "push_to_talk" and self._ptt_active:
                await self.cancel_push_to_talk()
            if not self._is_space_to_send() and self._pending_voice_chunks:
                await self._clear_pending_voice_draft(broadcast=True)
                self._reset_activity_timer()
            status = self.get_status_snapshot()
            await self._broadcast("config_updated", self.config.public_snapshot())
            await self._broadcast("status", status)
            return {"ok": True, "config": self.config.public_snapshot(), "status": status}

        if cmd == "LIST_VOICES":
            return {
                "ok": True,
                "active_voice_id": str(self.config.get_value("tts_voice_id", "piper:en_US-hfc_female-medium")),
                "voices": list_voices_with_status(),
            }

        if cmd == "SET_VOICE":
            hint = str(req.get("voice_id", "")).strip()
            entry = get_voice_entry(hint) or resolve_voice_hint(hint, installed_only=True)
            if not entry or not entry.get("installed"):
                return {"ok": False, "error": f"Unknown or uninstalled voice {hint!r}"}
            self.config.update({"tts_voice_id": entry["id"]})
            self._sync_tts_config()
            status = self.get_status_snapshot()
            await self._broadcast("config_updated", self.config.public_snapshot())
            await self._broadcast("status", status)
            return {"ok": True, "active_voice": entry, "status": status}

        if cmd == "PREVIEW_VOICE":
            vid = str(req.get("voice_id") or self.config.get_value("tts_voice_id", "piper:en_US-hfc_female-medium"))
            entry = get_voice_entry(vid)
            vname = entry["name"] if entry else vid
            sample_text = str(req.get("text") or f"Hello, I'm Callie using the {vname} voice.")
            if self.enable_tts:
                asyncio.create_task(asyncio.to_thread(self.tts.speak_blocking, sample_text, vid))
            return {"ok": True, "voice_id": vid, "text": sample_text}

        if cmd == "DOWNLOAD_VOICE":
            vid = str(req.get("voice_id", "")).strip()
            if not vid:
                return {"ok": False, "error": "Missing voice_id"}

            async def _on_vprog(chunk: dict[str, Any]) -> None:
                await self._broadcast("voice_download_progress", chunk)

            try:
                installed_entry = await download_piper_voice(vid, on_progress=_on_vprog)
                await self._broadcast("status", self.get_status_snapshot())
                return {"ok": True, "voice": installed_entry}
            except Exception as exc:
                await self._broadcast("voice_download_progress", {"voice_id": vid, "error": str(exc), "done": True})
                return {"ok": False, "error": str(exc)}

        if cmd == "GET_REGISTRY":
            return {"ok": True, **self._registry_payload()}

        if cmd == "DELETE_POINTER":
            trig = str(req.get("trigger", "")).strip()
            removed = self.registry.unset_pointer(trig)
            await self._broadcast("registry_updated", self._registry_payload())
            await self._broadcast("status", self.get_status_snapshot())
            return {"ok": bool(removed), "removed": removed}

        if cmd == "DELETE_COMMAND":
            cid = str(req.get("command_id", "")).strip()
            removed = self.registry.delete_user_command(cid)
            await self._broadcast("registry_updated", self._registry_payload())
            await self._broadcast("status", self.get_status_snapshot())
            return {"ok": bool(removed), "removed": removed}

        if cmd == "UPSERT_COMMAND":
            ok, msg, record = self.registry.upsert_user_command(req.get("command") or {})
            if ok:
                await self._broadcast("registry_updated", self._registry_payload())
                await self._broadcast("status", self.get_status_snapshot())
            return {"ok": ok, "message": msg, "command": record}

        if cmd == "GET_DESK":
            return {"ok": True, **self.desk.snapshot()}

        if cmd == "SET_USER_NAME":
            try:
                stored = self.desk.set_user_name(str(req.get("name") or ""))
            except ValueError as exc:
                return {"ok": False, "error": str(exc), **self.desk.snapshot()}
            self._name_prompt_pending = False
            await self._broadcast("desk_updated", self.desk.snapshot())
            await self._broadcast("status", self.get_status_snapshot())
            return {"ok": True, "user_name": stored, **self.desk.snapshot()}

        if cmd == "ADD_TASK":
            try:
                task = self.desk.add_task(
                    str(req.get("title") or ""),
                    str(req.get("assignee") or "user"),
                )
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            await self._broadcast("desk_updated", self.desk.snapshot())
            await self._broadcast("status", self.get_status_snapshot())
            return {"ok": True, "task": task, **self.desk.snapshot()}

        if cmd == "UPDATE_TASK":
            task_id = str(req.get("id") or req.get("task_id") or "").strip()
            if not task_id:
                return {"ok": False, "error": "id is required."}
            updated = self.desk.set_done(task_id, bool(req.get("done", True)))
            if updated is None:
                return {"ok": False, "error": "Task not found.", **self.desk.snapshot()}
            await self._broadcast("desk_updated", self.desk.snapshot())
            await self._broadcast("status", self.get_status_snapshot())
            return {"ok": True, "task": updated, **self.desk.snapshot()}

        if cmd == "START_TASK":
            task_id = str(req.get("id") or req.get("task_id") or "").strip()
            if not task_id:
                return {"ok": False, "error": "id is required."}
            task = self.desk.start_task(task_id)
            if task is None:
                return {"ok": False, "error": "Task not found.", **self.desk.snapshot()}
            await self._broadcast("desk_updated", self.desk.snapshot())
            await self._broadcast("status", self.get_status_snapshot())
            speak = self.enable_tts if req.get("speak") is None else bool(req.get("speak"))
            sent = await self.process_utterance(
                self.desk.work_utterance(task),
                source="text",
                bypass_wake=True,
                speak=speak,
            )
            return {"ok": True, "task": task, "sent": sent, **self.desk.snapshot()}

        if cmd == "DELETE_TASK":
            removed = self.desk.delete_task(task_id=str(req.get("id") or req.get("task_id") or "").strip())
            if removed is None:
                return {"ok": False, "error": "Task not found.", **self.desk.snapshot()}
            await self._broadcast("desk_updated", self.desk.snapshot())
            await self._broadcast("status", self.get_status_snapshot())
            return {"ok": True, "task": removed, **self.desk.snapshot()}

        if cmd == "LIST_MEMORIES":
            query = str(req.get("query") or "").strip()
            category = str(req.get("category") or "").strip() or None
            tag = str(req.get("tag") or "").strip() or None
            pinned_only = bool(req.get("pinned_only", False))
            limit = req.get("limit", 500)
            if query:
                items = self.memories.search_memories(
                    query=query,
                    category=category,
                    tag=tag,
                    limit=limit,
                    record_access=False,
                )
                if pinned_only:
                    items = [m for m in items if m.get("pinned")]
            else:
                items = self.memories.list_memories(
                    category=category,
                    tag=tag,
                    pinned_only=pinned_only,
                    limit=limit,
                    record_access=False,
                )
            return {
                "ok": True,
                "memories": items,
                "total_count": self.memories.count(),
            }

        if cmd == "SAVE_MEMORY":
            content = str(req.get("content") or "").strip()
            if not content:
                return {"ok": False, "error": "Memory content cannot be empty."}
            try:
                rec, dedup = self.memories.save_memory(
                    content=content,
                    category=str(req.get("category") or "general"),
                    tags=req.get("tags"),
                    pinned=bool(req.get("pinned", False)),
                    source=str(req.get("source") or "manual"),
                )
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            payload = self._memories_payload()
            await self._broadcast("memories_updated", payload)
            await self._broadcast("status", self.get_status_snapshot())
            return {"ok": True, "memory": rec, "deduplicated": dedup, **payload}

        if cmd == "UPDATE_MEMORY":
            memory_id = str(req.get("memory_id") or req.get("id") or "").strip()
            if not memory_id:
                return {"ok": False, "error": "memory_id is required."}
            content_arg = req["content"] if "content" in req and req["content"] is not None else None
            category_arg = req["category"] if "category" in req and req["category"] is not None else None
            tags_arg = req["tags"] if "tags" in req and req["tags"] is not None else None
            pinned_arg = bool(req["pinned"]) if "pinned" in req and req["pinned"] is not None else None
            try:
                rec = self.memories.update_memory(
                    memory_id=memory_id,
                    content=content_arg,
                    category=category_arg,
                    tags=tags_arg,
                    pinned=pinned_arg,
                )
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            payload = self._memories_payload()
            if rec is not None:
                await self._broadcast("memories_updated", payload)
                await self._broadcast("status", self.get_status_snapshot())
            return {"ok": rec is not None, "memory": rec, **payload}

        if cmd == "DELETE_MEMORY":
            memory_id = str(req.get("memory_id") or req.get("id") or "").strip() or None
            query = str(req.get("query") or "").strip() or None
            removed = self.memories.delete_memory(memory_id=memory_id, query=query)
            payload = self._memories_payload()
            if removed is not None:
                await self._broadcast("memories_updated", payload)
                await self._broadcast("status", self.get_status_snapshot())
            return {"ok": removed is not None, "deleted": removed, **payload}

        if cmd == "CLEAR_MEMORIES":
            category = str(req.get("category") or "").strip() or None
            deleted_count = self.memories.clear_memories(category=category)
            payload = self._memories_payload()
            await self._broadcast("memories_updated", payload)
            await self._broadcast("status", self.get_status_snapshot())
            return {"ok": True, "deleted_count": deleted_count, **payload}

        if cmd == "LIST_OLLAMA_MODELS":
            prov = self.config.get_provider("ollama") or {}
            try:
                models = await self.llm.list_ollama_models(prov.get("base_url", "http://127.0.0.1:11434"))
                return {"ok": True, "models": models}
            except Exception as exc:
                return {"ok": False, "error": str(exc), "models": []}

        if cmd == "PULL_OLLAMA_MODEL":
            tag = str(req.get("model", "")).strip()
            if not tag:
                return {"ok": False, "error": "Missing model tag"}
            prov = self.config.get_provider("ollama") or {}
            base_url = prov.get("base_url", "http://127.0.0.1:11434")

            async def _on_prog(chunk: dict[str, Any]) -> None:
                await self._broadcast("pull_progress", {"model": tag, **chunk, "done": False})

            try:
                await self.llm.pull_ollama_model(tag, base_url=base_url, on_progress=_on_prog)
                # Auto-register in config if new
                new_id = f"ollama:{tag}"
                if not any(m["id"] == new_id for m in self.config.get().get("models", [])):
                    self.config.upsert_model({
                        "id": new_id,
                        "provider_id": "ollama",
                        "model_name": tag,
                        "label": f"Local · {tag}",
                        "level": 8,
                        "tier_name": "Local",
                        "enabled_in_menu": True,
                        "supports_thinking": model_supports_thinking({"model_name": tag}),
                        "disable_thinking": False,
                        "num_ctx": 4096,
                    })
                await self._broadcast("pull_progress", {"model": tag, "status": "complete", "done": True})
                await self._broadcast("config_updated", self.config.public_snapshot())
                await self._broadcast("status", self.get_status_snapshot())
                return {"ok": True}
            except Exception as exc:
                await self._broadcast("pull_progress", {"model": tag, "status": f"error: {exc}", "done": True})
                return {"ok": False, "error": str(exc)}

        if cmd == "PROBE_OPENAI_MODELS":
            base_url = str(req.get("base_url", "")).strip()
            api_key = str(req.get("api_key", "")).strip()
            try:
                models = await self.llm.probe_openai_models(base_url, api_key=api_key)
                return {"ok": True, "models": models}
            except Exception as exc:
                return {"ok": False, "error": str(exc), "models": []}

        if cmd == "CALIBRATE_MIC":
            if self._calibrating_mic or self._benchmark_running or self._benchmark_recording_step is not None:
                return {"ok": False, "error": "Another calibration or benchmark task is active."}
            if not self.enable_audio:
                return {"ok": False, "error": "Audio capture is disabled."}
            duration_sec = max(1.0, min(6.0, float(req.get("duration_sec", 3.0))))
            apply_rec = bool(req.get("apply", True))
            started_temp_audio = False
            self._calibrating_mic = True
            await self._broadcast("stt_benchmark_state", self._benchmark_state_payload())
            try:
                if not self.audio.is_running:
                    started_temp_audio = True
                    await self.audio.start()
                done_evt = self.audio.start_raw_capture(max_sec=duration_sec)
                try:
                    await asyncio.wait_for(done_evt.wait(), timeout=duration_sec + 3.0)
                    clip = self.audio.consume_last_raw_clip()
                    if clip is None:
                        clip = np.empty(0, dtype=np.float32)
                except asyncio.TimeoutError:
                    clip = self.audio.stop_raw_capture()
                    self.audio.consume_last_raw_clip()

                if len(clip) == 0:
                    return {"ok": False, "error": "No microphone samples captured."}

                hp_hz = int(self.config.get_value("stt_highpass_hz", 85))
                cal = measure_ambient_noise(clip, highpass_hz=hp_hz)
                self.audio.apply_ambient_calibration(
                    noise_floor=cal["noise_floor"],
                    noise_psd=cal["noise_psd"],
                )
                if apply_rec:
                    self.config.update(cal["recommended_patch"])
                    self._sync_stt_and_audio_config()
                    await self._broadcast("config_updated", self.config.public_snapshot())

                cal_summary = {
                    "duration_sec": cal["duration_sec"],
                    "raw_rms": cal["raw_rms"],
                    "speech_rms": cal["speech_rms"],
                    "p90_speech_rms": cal["p90_speech_rms"],
                    "median_flatness": cal["median_flatness"],
                    "noise_floor": cal["noise_floor"],
                    "recommended_patch": cal["recommended_patch"],
                    "applied": apply_rec,
                }
                self._last_calibration = cal_summary
                status = self.get_status_snapshot()
                await self._broadcast("status", status)
                return {"ok": True, "calibration": cal_summary, "config": self.config.public_snapshot(), "status": status}
            finally:
                self._calibrating_mic = False
                if started_temp_audio and self.call_state == "disconnected" and self._benchmark_recording_step is None:
                    await self.audio.stop()
                    await self._broadcast("mic_level", {"level": 0.0})
                await self._broadcast("stt_benchmark_state", self._benchmark_state_payload())

        if cmd == "BENCHMARK_STATUS":
            return self._benchmark_status_payload()

        if cmd == "BENCHMARK_RECORD_START":
            if self._benchmark_running or self._calibrating_mic:
                return {"ok": False, "error": "Cannot record while benchmark or calibration is running."}
            if not self.enable_audio:
                return {"ok": False, "error": "Audio capture is disabled."}
            step_id = str(req.get("step_id", "")).strip()
            prompt_obj = next((p for p in BENCHMARK_PROMPTS if p["id"] == step_id), None)
            if prompt_obj is None:
                return {"ok": False, "error": f"Unknown benchmark step {step_id!r}"}

            if self._benchmark_recording_step is not None:
                if self.audio.is_raw_capturing:
                    self.audio.stop_raw_capture()
                    self.audio.consume_last_raw_clip()
                self._benchmark_recording_step = None

            if not self.audio.is_running:
                self._benchmark_started_audio = True
                await self.audio.start()

            max_sec = float(req.get("max_sec") or prompt_obj.get("max_sec", 12.0))
            self._benchmark_recording_step = step_id

            async def _on_auto_finish(clip: np.ndarray) -> None:
                await self._finalize_benchmark_recording(step_id, clip)

            self.audio.start_raw_capture(max_sec=max_sec, on_complete=_on_auto_finish)
            await self._broadcast("stt_benchmark_state", self._benchmark_state_payload())
            await self._broadcast("status", self.get_status_snapshot())
            return {"ok": True, "recording_step": step_id, "max_sec": max_sec}

        if cmd == "BENCHMARK_RECORD_STOP":
            step_id = self._benchmark_recording_step or str(req.get("step_id", "")).strip()
            if not step_id:
                return {"ok": False, "error": "No active benchmark recording."}
            if self.audio.is_raw_capturing:
                clip = self.audio.stop_raw_capture()
                self.audio.consume_last_raw_clip()
            else:
                clip = self.audio.consume_last_raw_clip()
                if clip is None:
                    clip = np.empty(0, dtype=np.float32)
            payload = await self._finalize_benchmark_recording(step_id, clip)
            return {"ok": True, **payload}

        if cmd == "BENCHMARK_CLEAR":
            if self.audio.is_raw_capturing:
                self.audio.stop_raw_capture()
                self.audio.consume_last_raw_clip()
            self._benchmark_recording_step = None
            if self._benchmark_started_audio and self.call_state == "disconnected":
                self._benchmark_started_audio = False
                await self.audio.stop()
            removed = clear_session_clips(self.benchmark_dir)
            if self.benchmark_report_path.exists():
                try:
                    self.benchmark_report_path.unlink()
                except OSError:
                    pass
            await self._broadcast("stt_benchmark_state", self._benchmark_state_payload())
            return {"ok": True, "removed": removed, **self._benchmark_status_payload()}

        if cmd == "BENCHMARK_RUN":
            if self._benchmark_running or self._calibrating_mic or self._benchmark_recording_step is not None:
                return {"ok": False, "error": "Benchmark or recording is already active."}
            self._benchmark_running = True
            await self._broadcast("stt_benchmark_state", self._benchmark_state_payload())
            await self._broadcast("status", self.get_status_snapshot())

            loop = asyncio.get_running_loop()

            def _on_prog(idx: int, total: int, result_item: dict[str, Any]) -> None:
                prog_payload = {
                    "index": idx,
                    "total": total,
                    "preset_id": result_item.get("preset_id"),
                    "preset_name": result_item.get("name"),
                    "overall_score": result_item.get("overall_score"),
                }
                loop.call_soon_threadsafe(
                    lambda p=prog_payload: asyncio.create_task(self._broadcast("stt_benchmark_progress", p))
                )

            try:
                async with self._stt_lock:
                    report = await asyncio.to_thread(
                        run_benchmark_suite,
                        self.benchmark_dir,
                        self.config.get(),
                        self.stt,
                        initial_prompt=self._build_stt_prompt(),
                        on_progress=_on_prog,
                        report_path=self.benchmark_report_path,
                    )
                await self._broadcast("stt_benchmark_progress", {"done": True, "report": report})
                return {"ok": True, "report": report}
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            except Exception as exc:
                log.exception("STT benchmark run failed")
                return {"ok": False, "error": str(exc)}
            finally:
                self._benchmark_running = False
                await self._broadcast("stt_benchmark_state", self._benchmark_state_payload())
                await self._broadcast("status", self.get_status_snapshot())

        return {"ok": False, "error": f"Unknown command {cmd!r}"}


async def _run_daemon() -> int:
    daemon = CallieDaemon()
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop_event.set)

    await daemon.start()
    await stop_event.wait()
    await daemon.stop()
    return 0


def main() -> int:
    return asyncio.run(_run_daemon())


if __name__ == "__main__":
    raise SystemExit(main())

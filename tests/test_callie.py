"""Automated test suite for Callie core engine, tri-state daemon, pointers, commands, and IPC."""

from __future__ import annotations

import asyncio
import io
import json
import socket
import tempfile
import threading
import unittest
import wave
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import gi
import numpy as np

gi.require_version("Gdk", "4.0")
from gi.repository import Gdk

from callie.about import asks_about_tools, build_about_report, needs_about_tool, tree_about_topic
from callie.audio import (
    FRAME_SAMPLES,
    SAMPLE_RATE,
    AudioSTTConfig,
    VoiceActivityDetector,
    analyze_audio_clip,
    highpass_filter_audio,
    measure_ambient_noise,
    reduce_stationary_noise,
)
from callie.builtin_commands import CommandContext
from callie.config import ConfigManager
from callie.ollama_binary import resolve_ollama_binary, version_supports_qwen35
from callie.daemon import CallieDaemon
from callie.decision_tree import evaluate_decision_tree, parse_spoken_duration_seconds, resolve_builtin_command
from callie.desk import DeskStore, reply_claims_task_change
from callie.llm_client import LLMClient, _extract_tool_calls, _parse_tool_arguments, _strip_tool_messages, strip_thinking
from callie.memory import MEMORY_TOOL_NAMES, MemoryStore, execute_memory_tool
from callie.registry import RegistryStore
from callie.router import (
    HybridRouter,
    RouteResult,
    _classify_memory_intent,
    _extract_fallback_memory_save,
    _parse_memory_revision,
    _polish_spoken_reply,
    _reply_claims_unexecuted_memory_write,
    _revised_memory_text,
)
from callie.story import is_story_request, is_story_stop_phrase, story_is_aside, story_topic
from callie.stt import DEFAULT_STT_PROMPT, STTConfig, STTResult, compute_adaptive_audio_ctx, filter_whisper_hallucination
from callie.stt_benchmark import (
    BENCHMARK_PROMPTS,
    STT_PRESETS,
    clip_path_for_step,
    compute_cer,
    compute_wer,
    detect_matching_preset,
    load_pcm_wav,
    save_pcm_wav,
)
from callie.tts import CallieTTSEngine, clean_text_for_speech
from callie.ui.commands_dialog import CommandsSettingsWindow
from callie.ui.ipc import CallieIPCClient
from callie.ui.transcript_window import decide_transcript_key_action, decide_transcript_key_release
from callie.voices import list_voices_with_status, resolve_voice_hint
from callie.wake import detect_wake, greeting_without_command, is_wake_token, strip_trailing_vocative_wake


class _MockOpenAIState:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.reply_prefix: str = "OpenAI mock reply"
        self.decision_override: dict[str, Any] | None = None
        self.chat_overrides: list[str] = []
        self.tool_responses: list[dict[str, Any]] = []


def _start_mock_openai_server(state: _MockOpenAIState) -> tuple[HTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path.endswith("/models"):
                body = json.dumps({"data": [{"id": "mock-gpt-voice"}, {"id": "mock-gpt-pro"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            req = json.loads(raw)
            state.calls.append(req)

            is_json = req.get("response_format", {}).get("type") == "json_object"
            msg_payload: dict[str, Any]
            if is_json:
                if state.decision_override is not None:
                    content = json.dumps(state.decision_override)
                else:
                    content = json.dumps({"action": "chat_generate"})
                msg_payload = {"role": "assistant", "content": content}
            elif state.tool_responses:
                item = state.tool_responses.pop(0)
                msg_payload = {"role": "assistant", "content": item.get("content", "")}
                if item.get("tool_calls"):
                    msg_payload["tool_calls"] = item["tool_calls"]
            else:
                if state.chat_overrides:
                    content = state.chat_overrides.pop(0)
                else:
                    user_msg = req["messages"][-1]["content"]
                    content = f"{state.reply_prefix} using {req['model']}: {user_msg}"
                msg_payload = {"role": "assistant", "content": content}

            resp_obj = {
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": msg_payload}],
            }
            body = json.dumps(resp_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}/v1"


def _start_mock_ollama_server(state: _MockOpenAIState) -> tuple[HTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
            return

        def do_POST(self) -> None:  # noqa: N802
            if not self.path.endswith("/api/chat"):
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            req = json.loads(raw)
            state.calls.append(req)

            if state.tool_responses:
                item = state.tool_responses.pop(0)
                msg_payload: dict[str, Any] = {"role": "assistant", "content": item.get("content", "")}
                if item.get("tool_calls"):
                    msg_payload["tool_calls"] = item["tool_calls"]
            elif state.chat_overrides:
                msg_payload = {"role": "assistant", "content": state.chat_overrides.pop(0)}
            else:
                user_msg = req["messages"][-1]["content"]
                msg_payload = {"role": "assistant", "content": f"Ollama reply: {user_msg}"}

            body = json.dumps({"model": req.get("model"), "message": msg_payload, "done": True}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}"


class CallieUnitAndIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        tmp_path = Path(self._tmp.name)
        self.cfg_mgr = ConfigManager(path=tmp_path / "config.json")
        self.reg_store = RegistryStore(path=tmp_path / "registry.json")
        self.sock_path = tmp_path / "callie.sock"
        self.cfg_mgr.update({"earcons_enabled": False, "web_enabled": False})
        self.daemon = CallieDaemon(
            config=self.cfg_mgr,
            registry=self.reg_store,
            socket_path=self.sock_path,
            enable_audio=False,
            enable_tts=False,
            enable_web=False,
        )
        await self.daemon.start()

    async def asyncTearDown(self) -> None:
        await self.daemon.stop()
        self._tmp.cleanup()

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.connect(str(self.sock_path))
            sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
            with sock.makefile("r", encoding="utf-8") as reader:
                return json.loads(reader.readline())

    # 1. Wake detection tests
    def test_wake_word_variants_and_false_positives(self) -> None:
        w1 = detect_wake("Callie")
        self.assertTrue(w1.matched)
        self.assertEqual(w1.remainder, "")

        w2 = detect_wake("Kaly, what's the time?")
        self.assertTrue(w2.matched)
        self.assertEqual(w2.remainder, "what's the time?")

        w3 = detect_wake("Hey Kallie what is my status")
        self.assertTrue(w3.matched)
        self.assertEqual(w3.remainder, "what is my status")

        # Must reject ordinary non-wake words
        for non_wake in ("call me tomorrow", "really good idea", "daily summary", "what's the time"):
            self.assertFalse(detect_wake(non_wake).matched, f"Unexpected wake on {non_wake!r}")

        self.assertEqual(greeting_without_command("Hello, Callie."), "Hello")
        self.assertEqual(greeting_without_command("Hey there, Kaly"), "Hey there")
        self.assertEqual(greeting_without_command("Callie"), "")
        self.assertEqual(greeting_without_command("Hey Callie, what's the time?"), "")

    def test_ollama_binary_choice_prefers_a_qwen35_capable_binary(self) -> None:
        binaries = [
            {"path": "/usr/bin/ollama", "version": "0.24.0", "qwen35": False},
            {"path": "/usr/local/bin/ollama", "version": "0.40.22", "qwen35": True},
        ]
        self.assertFalse(version_supports_qwen35("0.24.0"))
        self.assertTrue(version_supports_qwen35("0.30.0"))
        self.assertEqual(resolve_ollama_binary("", binaries), "/usr/local/bin/ollama")
        self.assertEqual(resolve_ollama_binary("/usr/bin/ollama", binaries), "/usr/bin/ollama")
        fake = Path(self._tmp.name) / "ollama"
        fake.write_text("#!/bin/sh\n", encoding="utf-8")
        fake.chmod(0o755)
        self.cfg_mgr.update({"ollama_binary": str(fake)})
        self.assertEqual(self.cfg_mgr.get_value("ollama_binary"), str(fake))
        self.cfg_mgr.update({"ollama_binary": "/no/such/ollama"})
        self.assertEqual(self.cfg_mgr.get_value("ollama_binary"), str(fake))
        self.cfg_mgr.update({"ollama_binary": "auto"})
        self.assertEqual(self.cfg_mgr.get_value("ollama_binary"), "")

    async def test_speech_holds_off_auto_sleep(self) -> None:
        await self.daemon.set_call_state("connected")
        self.cfg_mgr._data["sleep_timeout_sec"] = 0.25
        self.daemon.audio.vad._in_speech = True
        self.daemon._reset_activity_timer()
        await asyncio.sleep(0.45)
        self.assertEqual(self.daemon.call_state, "connected")
        self.daemon.audio.vad._in_speech = False
        self.daemon._reset_activity_timer()
        await asyncio.sleep(0.45)
        self.assertEqual(self.daemon.call_state, "sleep")

    async def test_greeting_addressed_to_callie_is_answered(self) -> None:
        seen: list[str] = []
        states: list[str] = []

        async def fake_route(text: str, allow_pointer_lookup: bool = True) -> RouteResult:
            del allow_pointer_lookup
            seen.append(text)
            states.append(self.daemon.processing_state)
            return RouteResult("Hi there.", "Hi there.", "decision+llm", "LLM", 1.0)

        self.daemon.router.route = fake_route  # type: ignore[method-assign]
        await self.daemon.set_call_state("connected")
        res = await self.daemon.process_utterance("Hello, Callie.", source="mic", speak=False)
        self.assertEqual(seen, ["Hello"])
        self.assertEqual(states, ["thinking"])
        self.assertEqual(res.get("spoken_text"), "Hi there.")
        self.assertIsNone(res.get("woke"))
        self.assertEqual(self.daemon.processing_state, "idle")

        bare = await self.daemon.process_utterance("Callie", source="mic", speak=False)
        self.assertTrue(bare.get("woke"))
        self.assertEqual(seen, ["Hello"])

    async def test_about_callie_is_live_and_not_a_model_guess(self) -> None:
        self.assertEqual(tree_about_topic("how does your speech recognition work"), "speech")
        self.assertEqual(tree_about_topic("What can you tell me about yourself?"), "overview")
        self.assertEqual(tree_about_topic("Do you have an about Callie tool?"), "overview")
        self.assertIsNone(tree_about_topic("what model am I using"))
        self.assertIsNone(tree_about_topic("what are you doing"))
        self.assertTrue(needs_about_tool("explain how whisper fits into you"))
        self.assertFalse(needs_about_tool("enable thinking"))

        await self.daemon.set_call_state("connected")
        res = await self.daemon.process_utterance(
            "how does your speech recognition work",
            bypass_wake=True,
            speak=False,
        )
        self.assertEqual(res["tier"], "tree")
        self.assertIn("Whisper", res["spoken_text"])
        self.assertIn("pywhispercpp", res["display_text"])

        report = build_about_report(self.daemon.cmd_ctx, "runtime")
        runtime = report["runtime"]
        self.assertEqual(runtime["active_model_id"], self.cfg_mgr.get_value("active_model_id"))
        self.assertIn("100 millisecond", runtime["hardware"]["cpu_sample"])
        self.assertIsInstance(runtime["hardware"]["cpu_percent_system"], float)
        self.assertIn("whole machine", report["spoken"])

    async def test_tool_questions_name_every_tool_and_local_actions_run(self) -> None:
        self.assertFalse(asks_about_tools("Do you have an about Callie tool?"))
        self.assertEqual(tree_about_topic("Do you have an about Callie tool?"), "overview")
        for phrase in (
            "what tools do you have",
            "what can you do",
            "do you have a way to run external tools",
            "tell me about all the tools you have access to",
            "can you run external tools",
        ):
            hit = resolve_builtin_command(phrase)
            self.assertIsNotNone(hit, phrase)
            self.assertEqual(hit[0], "callie.list_tools", phrase)

        timed = resolve_builtin_command("can you use your tools to tell me the time")
        assert timed is not None
        self.assertEqual(timed[0], "system.get_time")
        phone = resolve_builtin_command("use your tools to see if my phone is connected")
        assert phone is not None
        self.assertEqual(phone[0], "phone.status")

        await self.daemon.set_call_state("connected")
        listed = await self.daemon.process_utterance(
            "what tools do you have",
            bypass_wake=True,
            speak=False,
        )
        self.assertEqual(listed["tier"], "tree")
        spoken = listed["spoken_text"]
        for name in (
            "Get Current Time",
            "Phone Status",
            "Set Countdown Timer",
            "Add Task",
            "list memories",
            "save memory",
            "start story",
            "stop story",
        ):
            self.assertIn(name, spoken)
        self.assertNotIn("don't have", spoken.lower())
        self.assertIn("I do have these tools", spoken)

        acted = await self.daemon.process_utterance(
            "can you use your tools to tell me the time",
            bypass_wake=True,
            speak=False,
        )
        self.assertEqual(acted["tier"], "tree")
        self.assertIn("Tree → system.get_time", acted["route_label"])
        self.assertNotIn("tool", acted["spoken_text"].lower())

    async def test_compact_model_calls_run_command_instead_of_refusing_tools(self) -> None:
        self.assertIsNone(resolve_builtin_command("use a tool to check the kitchen"))
        mock_state = _MockOpenAIState()
        mock_state.tool_responses = [
            {
                "content": "",
                "tool_calls": [
                    {"function": {"name": "run_command", "arguments": {"command_id": "system.get_time"}}}
                ],
            },
            {"content": "The clock says it is the middle of the day."},
        ]
        srv, base_url = _start_mock_ollama_server(mock_state)
        try:
            self.cfg_mgr.upsert_provider({
                "id": "ollama",
                "name": "Mock Ollama",
                "kind": "ollama",
                "base_url": base_url,
                "api_key": "",
            })
            self.cfg_mgr.set_active_model("ollama:qwen3.5:4b")
            await self.daemon.set_call_state("connected")
            result = await self.daemon.process_utterance(
                "use a tool to check the kitchen",
                bypass_wake=True,
                speak=False,
            )
            self.assertIn("run_command", result["route_label"])
            self.assertEqual(result["tool_calls"][0]["command_id"], "system.get_time")
            self.assertIn("middle of the day", result["spoken_text"])
            offered = [call for call in mock_state.calls if call.get("tools")]
            self.assertTrue(offered)
            self.assertIn(
                "run_command",
                [tool["function"]["name"] for tool in offered[0]["tools"]],
            )

            mock_state.calls.clear()
            mock_state.tool_responses = [
                {"content": "I don't have a way to run external tools."},
                {"content": "I don't have a way to run external tools."},
            ]
            refused = await self.daemon.process_utterance(
                "use a tool to check the kitchen",
                bypass_wake=True,
                speak=False,
            )
            self.assertNotIn("don't have a way", refused["spoken_text"].lower())
            self.assertIn("Get Current Time", refused["spoken_text"])
            self.assertIn("I do have these tools", refused["spoken_text"])
        finally:
            srv.shutdown()
            srv.server_close()

    # 2. Tri-state machine + auto-sleep + direct_pointers_in_sleep setting
    async def test_tristate_and_auto_sleep_and_sleep_pointer_setting(self) -> None:
        self.assertEqual(self.daemon.call_state, "disconnected")

        # Shorten sleep timeout via voice/config for fast verification
        await self.daemon.set_call_state("connected")
        self.assertEqual(self.daemon.call_state, "connected")

        # Bind pointer while connected
        r_bind = await self.daemon.process_utterance("Tell me the time when I say buckaboo", bypass_wake=True, speak=False)
        self.assertTrue(r_bind["ok"])

        # Configure a 0.25s inactivity sleep timeout (bypass clamp via direct dict for sub-second test)
        self.cfg_mgr._data["sleep_timeout_sec"] = 0.25
        self.daemon._reset_activity_timer()
        await asyncio.sleep(0.45)
        self.assertEqual(self.daemon.call_state, "sleep")

        # A sentence just after automatic sleep is still part of the conversation.
        res_follow = await self.daemon.process_utterance("What's the time", source="mic", bypass_wake=False, speak=False)
        self.assertFalse(res_follow.get("ignored", False))
        self.assertEqual(self.daemon.call_state, "connected")
        self.assertIn(":", res_follow["spoken_text"])

        # Explicit sleep still ignores non-wake speech, including pointers.
        await self.daemon.set_call_state("sleep", reason="manual")
        res_ignored = await self.daemon.process_utterance("buckaboo", source="mic", bypass_wake=False, speak=False)
        self.assertTrue(res_ignored.get("ignored"))
        self.assertEqual(self.daemon.call_state, "sleep")
        self.assertEqual(self.daemon._transcript_history[-1]["meta"], "Asleep — say Callie")

        # Saying "Callie" reactivates into Connected
        res_wake = await self.daemon.process_utterance("Callie", source="mic", bypass_wake=False, speak=False)
        self.assertTrue(res_wake.get("woke"))
        self.assertEqual(self.daemon.call_state, "connected")

        # Voice-enable direct pointers in sleep mode
        res_set = await self.daemon.process_utterance("enable direct pointers in sleep mode", bypass_wake=True, speak=False)
        self.assertTrue(res_set["ok"])
        self.assertTrue(self.cfg_mgr.get_value("direct_pointers_in_sleep"))

        # Drop back to sleep manually and verify buckaboo now fires directly
        await self.daemon.set_call_state("sleep")
        res_direct = await self.daemon.process_utterance("buckaboo", source="mic", bypass_wake=False, speak=False)
        self.assertFalse(res_direct.get("ignored", False))
        self.assertIn(":", res_direct["spoken_text"])

        # Manual disconnect
        await self.daemon.set_call_state("disconnected")
        self.assertEqual(self.daemon.call_state, "disconnected")

    # 3. Exact "buckaboo" pointer lifecycle
    async def test_buckaboo_pointer_lifecycle(self) -> None:
        await self.daemon.set_call_state("connected")

        r1 = await self.daemon.process_utterance("What's the time", bypass_wake=True, speak=False)
        self.assertIn(":", r1["spoken_text"])
        self.assertEqual(r1["tier"], "tree")

        r2 = await self.daemon.process_utterance(
            "Tell me the time when I say buckaboo", bypass_wake=True, speak=False
        )
        self.assertIn("buckaboo", r2["spoken_text"].lower())
        ptrs = self.reg_store.list_pointers()
        self.assertEqual(len(ptrs), 1)
        self.assertEqual(ptrs[0]["command_id"], "system.get_time")

        # Trigger via slight STT variation ("Buck a boo.")
        r3 = await self.daemon.process_utterance("Buck a boo.", bypass_wake=True, speak=False)
        self.assertEqual(r3["tier"], "pointer")
        self.assertIn(":", r3["spoken_text"])

        # Unset anaphorically ("unset that pointer")
        r4 = await self.daemon.process_utterance("Please unset that pointer", bypass_wake=True, speak=False)
        self.assertIn("buckaboo", r4["spoken_text"].lower())
        self.assertEqual(self.reg_store.list_pointers(), [])

    # 4. Voice settings switching
    async def test_voice_settings_switching(self) -> None:
        await self.daemon.set_call_state("connected")

        r_model = await self.daemon.process_utterance("switch to level 1", bypass_wake=True, speak=False)
        self.assertTrue(r_model["ok"])
        self.assertEqual(self.cfg_mgr.get_value("active_model_id"), "ollama:qwen3:0.6b")

        r_timeout = await self.daemon.process_utterance("set sleep timeout to 45 seconds", bypass_wake=True, speak=False)
        self.assertTrue(r_timeout["ok"])
        self.assertEqual(self.cfg_mgr.get_value("sleep_timeout_sec"), 45)

        r_rate = await self.daemon.process_utterance("speak faster", bypass_wake=True, speak=False)
        self.assertTrue(r_rate["ok"])
        self.assertAlmostEqual(self.cfg_mgr.get_value("tts_speed"), 1.15, places=2)
        self.assertEqual(self.cfg_mgr.get_value("tts_rate"), 15)

        r_spd = await self.daemon.process_utterance("set voice speed to 1.25", bypass_wake=True, speak=False)
        self.assertTrue(r_spd["ok"])
        self.assertAlmostEqual(self.cfg_mgr.get_value("tts_speed"), 1.25, places=2)

        r_vol = await self.daemon.process_utterance("set voice volume to 85 percent", bypass_wake=True, speak=False)
        self.assertTrue(r_vol["ok"])
        self.assertEqual(self.cfg_mgr.get_value("tts_volume"), 85)

        r_expr = await self.daemon.process_utterance("speak more expressively", bypass_wake=True, speak=False)
        self.assertTrue(r_expr["ok"])
        self.assertAlmostEqual(self.cfg_mgr.get_value("tts_noise_scale"), 0.85, places=2)

        r_voice = await self.daemon.process_utterance("switch voice to system", bypass_wake=True, speak=False)
        self.assertTrue(r_voice["ok"])
        self.assertEqual(self.cfg_mgr.get_value("tts_voice_id"), "system:speech-dispatcher")

        r_earcon = await self.daemon.process_utterance("enable audio feedback", bypass_wake=True, speak=False)
        self.assertTrue(r_earcon["ok"])
        self.assertTrue(self.cfg_mgr.get_value("earcons_enabled"))

        r_think = await self.daemon.process_utterance("enable thinking", bypass_wake=True, speak=False)
        self.assertTrue(r_think["ok"])
        self.assertIn("enabled", r_think["spoken_text"].lower())
        self.assertTrue(self.cfg_mgr.get_value("thinking_enabled"))

        r_think_off = await self.daemon.process_utterance("disable thinking", bypass_wake=True, speak=False)
        self.assertTrue(r_think_off["ok"])
        self.assertFalse(self.cfg_mgr.get_value("thinking_enabled"))

        self.assertIsNone(evaluate_decision_tree("be helpful with the dishes", self.reg_store))
        r_helpful = await self.daemon.process_utterance("switch to helpful mode", bypass_wake=True, speak=False)
        self.assertTrue(r_helpful["ok"])
        self.assertEqual(r_helpful["tier"], "tree")
        self.assertEqual(self.cfg_mgr.get_value("companion_mode"), "helpful")
        self.assertIn("Helpful mode", r_helpful["spoken_text"])
        helpful_prompt = self.daemon.router._build_voice_system_prompt("hello")
        self.assertIn("do not agree with a false claim", helpful_prompt)
        self.assertIn("say so once and stop", helpful_prompt)
        r_settings = await self.daemon.process_utterance("what mode are you in", bypass_wake=True, speak=False)
        self.assertIn("helpful", r_settings["spoken_text"].lower())
        r_companion = await self.daemon.process_utterance("switch to companion mode", bypass_wake=True, speak=False)
        self.assertEqual(self.cfg_mgr.get_value("companion_mode"), "companion")
        self.assertIn("Companion mode", r_companion["spoken_text"])

        models = self.cfg_mgr.get()["models"]
        for model in models:
            if model.get("model_name") == "smollm:1.7b" or model.get("id") == "ollama:qwen3:0.6b":
                model["supports_thinking"] = False
                model["id"] = "ollama:smollm:1.7b"
                model["model_name"] = "smollm:1.7b"
                model["label"] = "Custom · smollm:1.7b"
                break
        self.cfg_mgr.update({"models": models})
        self.cfg_mgr.set_active_model("ollama:smollm:1.7b")
        r_blocked = await self.daemon.process_utterance("enable thinking", bypass_wake=True, speak=False)
        self.assertIn("does not support thinking", r_blocked["spoken_text"])
        self.assertFalse(self.cfg_mgr.get_value("thinking_enabled"))

    # 4b. Neural voice catalog, voice switching, and real Piper ONNX WAV synthesis
    async def test_piper_voice_catalog_and_wav_synthesis(self) -> None:
        voices = list_voices_with_status()
        installed = [v for v in voices if v.get("installed")]
        self.assertGreaterEqual(len(installed), 1)
        self.assertIsNotNone(resolve_voice_hint("system", installed_only=True))

        # Check catalog resolution regardless of download status
        self.assertEqual(resolve_voice_hint("ryan", installed_only=False)["id"], "piper:en_US-ryan-high")
        self.assertEqual(resolve_voice_hint("british", installed_only=False)["id"], "piper:en_GB-cori-high")
        self.assertEqual(resolve_voice_hint("lessac", installed_only=False)["id"], "piper:en_US-lessac-high")
        self.assertEqual(resolve_voice_hint("callie", installed_only=False)["id"], "piper:en_US-hfc_female-medium")

        # Verify LIST_VOICES & SET_VOICE IPC
        lv = await asyncio.to_thread(self._rpc, {"cmd": "LIST_VOICES"})
        self.assertTrue(lv["ok"])
        self.assertGreaterEqual(len(lv["voices"]), 6)

        piper_installed = [v for v in installed if v["engine"] == "piper"]
        if piper_installed:
            vid = piper_installed[0]["id"]
            sv = await asyncio.to_thread(self._rpc, {"cmd": "SET_VOICE", "voice_id": vid})
            self.assertTrue(sv["ok"])
            self.assertEqual(sv["status"]["active_voice_id"], vid)

            engine = CallieTTSEngine()
            wav_slow = engine.synthesize_wav_bytes("Hello from Callie.", voice_id=vid, speed=0.75)
            wav_fast = engine.synthesize_wav_bytes("Hello from Callie.", voice_id=vid, speed=1.50)
            self.assertIsNotNone(wav_slow)
            self.assertIsNotNone(wav_fast)
            assert wav_slow is not None and wav_fast is not None
            self.assertTrue(wav_slow.startswith(b"RIFF"))
            with wave.open(io.BytesIO(wav_slow), "rb") as ws, wave.open(io.BytesIO(wav_fast), "rb") as wf:
                self.assertGreater(ws.getnframes(), wf.getnframes())
            engine.close()

    # 5. Dynamic user command creation + OpenAI-compatible URL + mid-session hot model switch
    async def test_dynamic_command_and_openai_hot_swap(self) -> None:
        mock_state = _MockOpenAIState()
        srv, base_url = _start_mock_openai_server(mock_state)
        try:
            # Verify PROBE_OPENAI_MODELS RPC
            probe = await asyncio.to_thread(
                self._rpc,
                {"cmd": "PROBE_OPENAI_MODELS", "base_url": base_url, "api_key": "test-key"},
            )
            self.assertTrue(probe["ok"])
            self.assertIn("mock-gpt-voice", probe["models"])

            # Register two OpenAI-compatible models
            self.cfg_mgr.upsert_provider({
                "id": "openai_mock",
                "name": "Mock OpenAI",
                "kind": "openai_compat",
                "base_url": base_url,
                "api_key": "test-key",
            })
            self.cfg_mgr.upsert_model({
                "id": "openai_mock:mock-gpt-voice",
                "provider_id": "openai_mock",
                "model_name": "mock-gpt-voice",
                "label": "Remote · mock-gpt-voice",
                "level": 10,
                "enabled_in_menu": True,
            })
            self.cfg_mgr.upsert_model({
                "id": "openai_mock:mock-gpt-pro",
                "provider_id": "openai_mock",
                "model_name": "mock-gpt-pro",
                "label": "Remote · mock-gpt-pro",
                "level": 11,
                "enabled_in_menu": True,
            })

            await self.daemon.set_call_state("connected")
            # Switch to first OpenAI-compatible model mid-session via Unix socket IPC
            sw1 = await asyncio.to_thread(
                self._rpc, {"cmd": "SET_MODEL", "model_id": "openai_mock:mock-gpt-voice"}
            )
            self.assertTrue(sw1["ok"])
            self.assertEqual(sw1["status"]["active_model_id"], "openai_mock:mock-gpt-voice")

            # Use Tier 1 Decision Model to create a dynamic composite command in registry
            mock_state.decision_override = {
                "action": "create_command",
                "command_name": "morning check",
                "command_description": "Report current time and date",
                "command_kind": "composite",
                "steps": [
                    {"command_id": "system.get_time", "args": {}},
                    {"command_id": "system.get_date", "args": {}},
                ],
            }
            c_res = await asyncio.to_thread(
                self._rpc,
                {"cmd": "SEND_TEXT", "text": "Create a command called morning check that gives time and date", "speak": False},
            )
            self.assertTrue(c_res["ok"])
            self.assertIn("morning check", c_res["spoken_text"].lower())

            # Execute newly created command directly
            run_res = await asyncio.to_thread(
                self._rpc,
                {"cmd": "SEND_TEXT", "text": "morning check", "speak": False},
            )
            self.assertTrue(run_res["ok"])
            self.assertIn("Today is", run_res["spoken_text"])

            # Hot-switch active model mid-call to mock-gpt-pro without ending call!
            sw2 = await asyncio.to_thread(
                self._rpc, {"cmd": "SET_MODEL", "model_id": "openai_mock:mock-gpt-pro"}
            )
            self.assertTrue(sw2["ok"])
            self.assertEqual(self.daemon.call_state, "connected")

            # Next turn hits Tier 1 + Tier 2 with mock-gpt-pro
            mock_state.decision_override = {"action": "chat_generate"}
            chat_res = await asyncio.to_thread(
                self._rpc,
                {"cmd": "SEND_TEXT", "text": "Explain quantum tunneling briefly.", "speak": False},
            )
            self.assertTrue(chat_res["ok"])
            self.assertEqual(chat_res["model_used"], "openai_mock:mock-gpt-pro")
            self.assertIn("using mock-gpt-pro", chat_res["spoken_text"])
        finally:
            srv.shutdown()
            srv.server_close()

    # 6. Transcript regression + Tier 0.5 conversational bypass + no history poisoning
    async def test_transcript_regression_and_bypass(self) -> None:
        mock_state = _MockOpenAIState()
        # Even if Tier 1 were asked and tried to bind a pointer, Tier 0.5 bypasses it completely.
        mock_state.decision_override = {
            "action": "create_pointer",
            "trigger_phrase": "bad",
            "instruction": "Today is Thursday",
        }
        srv, base_url = _start_mock_openai_server(mock_state)
        try:
            self.cfg_mgr.upsert_provider({
                "id": "openai_mock",
                "name": "Mock OpenAI",
                "kind": "openai_compat",
                "base_url": base_url,
                "api_key": "test-key",
            })
            self.cfg_mgr.upsert_model({
                "id": "openai_mock:mock-gpt",
                "provider_id": "openai_mock",
                "model_name": "mock-gpt",
                "label": "Remote · mock-gpt",
                "level": 10,
                "enabled_in_menu": True,
            })
            self.cfg_mgr.set_active_model("openai_mock:mock-gpt")
            await self.daemon.set_call_state("connected")

            turns = [
                "Hello.",
                "How's it going?",
                "What's your name?",
                "What's up in the neighborhood?",
                "what planet are we on",
            ]
            for prompt in turns:
                res = await self.daemon.process_utterance(prompt, bypass_wake=True, speak=False)
                self.assertTrue(res["ok"])
                self.assertEqual(res["tier"], "decision+llm", f"Unexpected tier on {prompt!r}: {res}")

            self.assertEqual(self.reg_store.list_pointers(), [])
            json_calls = [c for c in mock_state.calls if c.get("response_format", {}).get("type") == "json_object"]
            self.assertEqual(len(json_calls), 0)
        finally:
            srv.shutdown()
            srv.server_close()

    # 7. Adversarial near-misses never trigger Tier 0 commands or pointers
    async def test_adversarial_near_misses(self) -> None:
        mock_state = _MockOpenAIState()
        srv, base_url = _start_mock_openai_server(mock_state)
        try:
            self.cfg_mgr.upsert_provider({
                "id": "openai_mock",
                "name": "Mock OpenAI",
                "kind": "openai_compat",
                "base_url": base_url,
                "api_key": "test-key",
            })
            self.cfg_mgr.upsert_model({
                "id": "openai_mock:mock-gpt",
                "provider_id": "openai_mock",
                "model_name": "mock-gpt",
                "label": "Remote · mock-gpt",
                "level": 10,
                "enabled_in_menu": True,
            })
            self.cfg_mgr.set_active_model("openai_mock:mock-gpt")
            await self.daemon.set_call_state("connected")

            near_misses = [
                "What time is it in Tokyo?",
                "What date did Apollo 11 land?",
                "What's the volume of a sphere?",
                "Give me a tip for better sleep",
                "What happens when I say Callie?",
            ]
            for prompt in near_misses:
                self.assertIsNone(evaluate_decision_tree(prompt, self.reg_store), f"Tier 0 false positive: {prompt!r}")
                res = await self.daemon.process_utterance(prompt, bypass_wake=True, speak=False)
                self.assertEqual(res["tier"], "decision+llm", f"Expected chat fallback on {prompt!r}: {res}")

            self.assertEqual(self.reg_store.list_pointers(), [])
            json_calls = [c for c in mock_state.calls if c.get("response_format", {}).get("type") == "json_object"]
            self.assertEqual(len(json_calls), 0)
        finally:
            srv.shutdown()
            srv.server_close()

    # 8. Expanded Tier 0 durations, natural commands, and dry_run safety
    async def test_expanded_tier0_durations_and_dry_run_commands(self) -> None:
        self.assertEqual(parse_spoken_duration_seconds("two and a half minutes"), 150)
        self.assertEqual(parse_spoken_duration_seconds("1 minute and 30 seconds"), 90)
        self.assertEqual(parse_spoken_duration_seconds("half a minute"), 30)
        self.assertEqual(parse_spoken_duration_seconds("quarter of an hour"), 900)
        self.assertIsNone(parse_spoken_duration_seconds("hello minutes"))

        self.daemon.cmd_ctx.dry_run = True
        await self.daemon.set_call_state("connected")

        r1 = await self.daemon.process_utterance("Set a timer for two and a half minutes", bypass_wake=True, speak=False)
        self.assertEqual(r1["tier"], "tree")
        self.assertIn("2 minutes and 30 seconds", r1["spoken_text"])

        r2 = await self.daemon.process_utterance("Set a timer for 1 minute and 30 seconds", bypass_wake=True, speak=False)
        self.assertEqual(r2["tier"], "tree")
        self.assertIn("1 minute and 30 seconds", r2["spoken_text"])

        r3 = await self.daemon.process_utterance("Start a 45 second tea timer", bypass_wake=True, speak=False)
        self.assertEqual(r3["tier"], "tree")
        self.assertIn("45 seconds", r3["spoken_text"])

        r4 = await self.daemon.process_utterance("Turn the volume up a bit", bypass_wake=True, speak=False)
        self.assertEqual(r4["tier"], "tree")
        self.assertEqual(r4["spoken_text"], "Turned volume up by 10 percent.")

        r5 = await self.daemon.process_utterance("Turn down the volume by 15", bypass_wake=True, speak=False)
        self.assertEqual(r5["tier"], "tree")
        self.assertEqual(r5["spoken_text"], "Turned volume down by 15 percent.")

        r6 = await self.daemon.process_utterance("Do you have the time?", bypass_wake=True, speak=False)
        self.assertEqual(r6["tier"], "tree")
        self.assertIn(":", r6["spoken_text"])

        r7 = await self.daemon.process_utterance("What's today's date?", bypass_wake=True, speak=False)
        self.assertEqual(r7["tier"], "tree")
        self.assertIn("Today is", r7["spoken_text"])

        r8 = await self.daemon.process_utterance("Switch to L2", bypass_wake=True, speak=False)
        self.assertEqual(r8["tier"], "tree")
        self.assertEqual(self.cfg_mgr.get_value("active_model_id"), "ollama:qwen3:1.7b")

        r9 = await self.daemon.process_utterance("Open web browser", bypass_wake=True, speak=False)
        self.assertEqual(r9["tier"], "tree")
        self.assertEqual(r9["spoken_text"], "Opening web browser.")

        r10 = await self.daemon.process_utterance("Lock my screen", bypass_wake=True, speak=False)
        self.assertEqual(r10["tier"], "tree")
        self.assertEqual(r10["spoken_text"], "Locking your screen.")

        r11 = await self.daemon.process_utterance("Open the calculator please", bypass_wake=True, speak=False)
        self.assertEqual(r11["tier"], "tree")
        self.assertEqual(r11["spoken_text"], "Opening calculator.")

        r12 = await self.daemon.process_utterance("Could you start a countdown for ninety seconds for coffee?", bypass_wake=True, speak=False)
        self.assertEqual(r12["tier"], "tree")
        self.assertIn("1 minute and 30 seconds", r12["spoken_text"])

        r13 = await self.daemon.process_utterance("Could you drop the system sound down by 15 percent?", bypass_wake=True, speak=False)
        self.assertEqual(r13["tier"], "tree")
        self.assertEqual(r13["spoken_text"], "Turned volume down by 15 percent.")

        self.daemon.timer_manager.cancel_all()

    # 9. Post-decision semantic validator rejects hallucinated Tier 1 decisions
    async def test_validator_rejects_hallucinated_model_decisions(self) -> None:
        mock_state = _MockOpenAIState()
        srv, base_url = _start_mock_openai_server(mock_state)
        try:
            self.cfg_mgr.upsert_provider({
                "id": "openai_mock",
                "name": "Mock OpenAI",
                "kind": "openai_compat",
                "base_url": base_url,
                "api_key": "test-key",
            })
            self.cfg_mgr.upsert_model({
                "id": "openai_mock:mock-gpt",
                "provider_id": "openai_mock",
                "model_name": "mock-gpt",
                "label": "Remote · mock-gpt",
                "level": 10,
                "enabled_in_menu": True,
            })
            self.cfg_mgr.set_active_model("openai_mock:mock-gpt")
            router = HybridRouter(
                config=self.cfg_mgr,
                registry=self.reg_store,
                llm=LLMClient(self.cfg_mgr),
                cmd_ctx=CommandContext(self.cfg_mgr, self.reg_store, dry_run=True),
            )

            cases = [
                ("Explain what system status means", {"action": "create_pointer", "trigger_phrase": "my name", "instruction": "Say hi"}),
                ("What's the weather today?", {"action": "execute_command", "command_id": "system.get_date"}),
                ("What day of the week does Christmas fall on this year?", {"action": "execute_command", "command_id": "system.get_date"}),
                ("Why do people sleep so much?", {"action": "execute_command", "command_id": "callie.sleep"}),
                ("Yeah, good call. I also haven't been getting great sleep this week — what's one habit that actually helps?", {"action": "execute_command", "command_id": "callie.sleep"}),
                ("How does a lock on a door work?", {"action": "execute_command", "command_id": "desktop.lock_screen"}),
                ("Why do computers have RAM?", {"action": "execute_command", "command_id": "system.status"}),
                ("Tell me what model planet this is", {"action": "update_setting", "setting_key": "planet", "setting_value": "Earth"}),
            ]
            for prompt, bad_decision in cases:
                mock_state.decision_override = bad_decision
                res = await router.route(prompt)
                self.assertEqual(res.tier, "decision+llm", f"Hallucinated decision was not rejected for {prompt!r}: {res}")

            self.assertEqual(self.reg_store.list_pointers(), [])
        finally:
            srv.shutdown()
            srv.server_close()

    # 10. Truncated <think> stripping & empty-thinking Tier 2 fallback retry
    async def test_truncated_think_stripping_and_retry(self) -> None:
        self.assertEqual(strip_thinking("<think>unfinished reasoning"), "")
        self.assertEqual(strip_thinking("<think>done</think>We live on Earth."), "We live on Earth.")
        self.assertEqual(clean_text_for_speech("<think>unfinished reasoning"), "")
        self.assertEqual(clean_text_for_speech("<think>ok</think>**Hello** world!"), "Hello world!")

        mock_state = _MockOpenAIState()
        mock_state.chat_overrides = ["<think>truncated before finishing", "We live on Earth."]
        srv, base_url = _start_mock_openai_server(mock_state)
        try:
            self.cfg_mgr.upsert_provider({
                "id": "openai_mock",
                "name": "Mock OpenAI",
                "kind": "openai_compat",
                "base_url": base_url,
                "api_key": "test-key",
            })
            self.cfg_mgr.upsert_model({
                "id": "openai_mock:mock-gpt",
                "provider_id": "openai_mock",
                "model_name": "mock-gpt",
                "label": "Remote · mock-gpt",
                "level": 10,
                "enabled_in_menu": True,
            })
            self.cfg_mgr.set_active_model("openai_mock:mock-gpt")
            router = HybridRouter(
                config=self.cfg_mgr,
                registry=self.reg_store,
                llm=LLMClient(self.cfg_mgr),
                cmd_ctx=CommandContext(self.cfg_mgr, self.reg_store, dry_run=True),
            )
            res = await router.route("What planet are we on?")
            self.assertEqual(res.tier, "decision+llm")
            self.assertEqual(res.spoken_text, "We live on Earth.")
        finally:
            srv.shutdown()
            srv.server_close()

    # 11. Speech polish (LaTeX, decimals, sign-offs) + resilient composite create_command
    async def test_speech_polish_and_resilient_composite_create_command(self) -> None:
        polished_math = _polish_spoken_reply(
            "The volume is $\\frac{4}{3}\\pi r^3$ or about 113.097335529 cubic units. What would you like me to do?",
            utterance="What's the volume of a sphere?",
        )
        self.assertNotIn("$", polished_math)
        self.assertNotIn("\\", polished_math)
        self.assertIn("4 over 3 pi", polished_math)
        self.assertIn("113.1", polished_math)
        self.assertNotIn("What would you like me to do?", polished_math)

        # Bare greeting keeps friendly sign-off intact
        greeting_reply = _polish_spoken_reply("Hello! How can I help you today?", utterance="Hello.")
        self.assertEqual(greeting_reply, "Hello! How can I help you today?")

        no_emoji = _polish_spoken_reply(
            "Apollo 11 landed on July 20, 1969. 😊 Let me double-check that for you.",
            utterance="What date did Apollo 11 land on the moon?",
        )
        self.assertEqual(no_emoji, "Apollo 11 landed on July 20, 1969.")

        self.assertIn("4 over 3 pi", clean_text_for_speech("$\\frac{4}{3}\\pi$ is about 4.18879"))

        mock_state = _MockOpenAIState()
        srv, base_url = _start_mock_openai_server(mock_state)
        try:
            self.cfg_mgr.upsert_provider({
                "id": "openai_mock",
                "name": "Mock OpenAI",
                "kind": "openai_compat",
                "base_url": base_url,
                "api_key": "test-key",
            })
            self.cfg_mgr.upsert_model({
                "id": "openai_mock:mock-gpt",
                "provider_id": "openai_mock",
                "model_name": "mock-gpt",
                "label": "Remote · mock-gpt",
                "level": 10,
                "enabled_in_menu": True,
            })
            self.cfg_mgr.set_active_model("openai_mock:mock-gpt")
            router = HybridRouter(
                config=self.cfg_mgr,
                registry=self.reg_store,
                llm=LLMClient(self.cfg_mgr),
                cmd_ctx=CommandContext(self.cfg_mgr, self.reg_store, dry_run=True),
            )
            mock_state.decision_override = {
                "action": "create_command",
                "command_name": "daily brief",
                "command_kind": "composite",
                "command_description": "Report the time and system status",
                "steps": [],
            }
            created = await router.route("Create a command called daily brief that reports the time and system status")
            self.assertEqual(created.tier, "decision+cmd")
            self.assertIn("Created command daily brief.", created.spoken_text)

            ran = await router.route("Run daily brief")
            self.assertEqual(ran.tier, "tree")
            self.assertIn("CPU is at", ran.spoken_text)
        finally:
            srv.shutdown()
            srv.server_close()

    # 12. Space-to-Send voice draft staging, auto-sleep pause, flush, discard, and voice commands
    async def test_space_to_send_staging_commit_discard_and_sleep_pause(self) -> None:
        # Enable via voice command while connected
        await self.daemon.set_call_state("connected")
        r_on = await self.daemon.process_utterance("enable press space to send", bypass_wake=True, speak=False)
        self.assertTrue(r_on["ok"])
        self.assertTrue(self.cfg_mgr.get_value("space_to_send"))

        r_get = await self.daemon.process_utterance("what are my settings", source="text", bypass_wake=True, speak=False)
        self.assertIn("press space to send is enabled", r_get["spoken_text"].lower())

        # Wake-with-remainder in Sleep mode wakes to Connected and stages remainder without auto-sending
        await self.daemon.set_call_state("sleep")
        r_wake = await self.daemon.process_utterance("Callie what's", source="mic", bypass_wake=False, speak=False)
        self.assertTrue(r_wake.get("woke"))
        self.assertTrue(r_wake.get("staged"))
        self.assertEqual(self.daemon.call_state, "connected")
        self.assertEqual(self.daemon.get_pending_voice_draft(), "what's")

        # Subsequent mic pause chunk appends to draft
        r_chunk2 = await self.daemon.process_utterance("the", source="mic", bypass_wake=False, speak=False)
        self.assertTrue(r_chunk2.get("staged"))
        self.assertEqual(self.daemon.get_pending_voice_draft(), "what's the")

        # Auto-sleep timer pauses while a draft is pending
        self.cfg_mgr._data["sleep_timeout_sec"] = 0.2
        self.daemon._reset_activity_timer()
        await asyncio.sleep(0.35)
        self.assertEqual(self.daemon.call_state, "connected")
        self.assertEqual(self.daemon.get_pending_voice_draft(), "what's the")

        # SEND_TEXT still executes immediately even while Space-to-Send is enabled
        r_text = await asyncio.to_thread(self._rpc, {"cmd": "SEND_TEXT", "text": "what's the date", "speak": False})
        self.assertTrue(r_text["ok"])
        self.assertIn("Today is", r_text["spoken_text"])
        self.assertEqual(self.daemon.get_pending_voice_draft(), "what's the")

        # Simulate in-flight active mic audio buffer and commit via COMMIT_VOICE_DRAFT RPC
        self.daemon.audio._in_speech = True
        self.daemon.audio._speech_frames = [np.ones(8000, dtype=np.float32) * 0.1]
        self.daemon.audio._silence_count = 0
        orig_transcribe = self.daemon.stt.transcribe
        self.daemon.stt.transcribe = lambda _audio, _prompt=None: "time"
        try:
            r_commit = await asyncio.to_thread(self._rpc, {"cmd": "COMMIT_VOICE_DRAFT", "speak": False})
        finally:
            self.daemon.stt.transcribe = orig_transcribe

        self.assertTrue(r_commit["ok"])
        self.assertIn(":", r_commit["spoken_text"])
        self.assertFalse(self.daemon.audio._in_speech)
        self.assertEqual(self.daemon.get_pending_voice_draft(), "")
        self.assertFalse(r_commit["status"]["has_pending_voice_draft"])

        # Multi-chunk staging + DISCARD_VOICE_DRAFT
        await self.daemon.process_utterance("open", source="mic", bypass_wake=False, speak=False)
        await self.daemon.process_utterance("terminal", source="mic", bypass_wake=False, speak=False)
        self.assertEqual(self.daemon.get_pending_voice_draft(), "open terminal")
        r_disc = await asyncio.to_thread(self._rpc, {"cmd": "DISCARD_VOICE_DRAFT"})
        self.assertTrue(r_disc["ok"])
        self.assertTrue(r_disc["discarded"])
        self.assertEqual(self.daemon.get_pending_voice_draft(), "")
        self.assertFalse(r_disc["status"]["has_pending_voice_draft"])

        # Disconnecting clears any pending voice draft
        await self.daemon.process_utterance("hello there", source="mic", bypass_wake=False, speak=False)
        self.assertEqual(self.daemon.get_pending_voice_draft(), "hello there")
        await self.daemon.set_call_state("disconnected")
        self.assertEqual(self.daemon.get_pending_voice_draft(), "")

        # Turning off space_to_send clears any pending draft
        await self.daemon.set_call_state("connected")
        await self.daemon.process_utterance("pending chunk", source="mic", bypass_wake=False, speak=False)
        self.assertEqual(self.daemon.get_pending_voice_draft(), "pending chunk")
        r_off = await asyncio.to_thread(self._rpc, {"cmd": "UPDATE_CONFIG", "patch": {"space_to_send": False}})
        self.assertTrue(r_off["ok"])
        self.assertFalse(r_off["status"]["space_to_send"])
        self.assertEqual(self.daemon.get_pending_voice_draft(), "")

        # Re-enable then disable via "enable auto send mode" voice command (staged, then committed)
        r_on2 = await self.daemon.process_utterance("require pressing space to send", source="mic", bypass_wake=True, speak=False)
        self.assertTrue(r_on2["ok"])
        self.assertTrue(self.cfg_mgr.get_value("space_to_send"))
        r_stage_off = await self.daemon.process_utterance("enable auto send mode", source="mic", bypass_wake=False, speak=False)
        self.assertTrue(r_stage_off.get("staged"))
        r_off2 = await asyncio.to_thread(self._rpc, {"cmd": "COMMIT_VOICE_DRAFT", "speak": False})
        self.assertTrue(r_off2["ok"])
        self.assertFalse(self.cfg_mgr.get_value("space_to_send"))

        # "Tell me about outer space" must NOT hit Tier 0 or Tier 1 JSON router
        mock_state = _MockOpenAIState()
        srv, base_url = _start_mock_openai_server(mock_state)
        try:
            self.cfg_mgr.upsert_provider({
                "id": "openai_mock",
                "name": "Mock OpenAI",
                "kind": "openai_compat",
                "base_url": base_url,
                "api_key": "test-key",
            })
            self.cfg_mgr.upsert_model({
                "id": "openai_mock:mock-gpt",
                "provider_id": "openai_mock",
                "model_name": "mock-gpt",
                "label": "Remote · mock-gpt",
                "level": 10,
                "enabled_in_menu": True,
            })
            self.cfg_mgr.set_active_model("openai_mock:mock-gpt")
            self.assertIsNone(evaluate_decision_tree("Tell me about outer space", self.reg_store))
            r_space = await self.daemon.process_utterance("Tell me about outer space", bypass_wake=True, speak=False)
            self.assertEqual(r_space["tier"], "decision+llm")
            json_calls = [c for c in mock_state.calls if c.get("response_format", {}).get("type") == "json_object"]
            self.assertEqual(len(json_calls), 0)
        finally:
            srv.shutdown()
            srv.server_close()

    async def test_push_to_talk_records_only_the_held_clip(self) -> None:
        from callie.stt import STTResult

        await self.daemon.set_call_state("connected")
        switched = await self.daemon.process_utterance("switch to push to talk", bypass_wake=True, speak=False)
        self.assertIn("push to talk", switched["spoken_text"].lower())
        self.assertEqual(self.cfg_mgr.get_value("listen_mode"), "push_to_talk")
        self.assertFalse(self.cfg_mgr.get_value("space_to_send"))
        self.assertFalse(self.daemon.audio.vad_enabled)

        calls: list[int] = []

        def _blocked(*_args, **_kwargs):
            calls.append(1)
            return STTResult(text="hello from the room", raw_text="hello from the room", confidence=0.9)

        self.daemon.stt.transcribe_result = _blocked
        await self.daemon._on_utterance_audio(np.ones(16000, dtype=np.float32))
        self.assertEqual(calls, [])

        started = await self.daemon.begin_push_to_talk()
        self.assertTrue(started["ok"])
        self.assertTrue(started["status"]["ptt_holding"])
        self.daemon.audio._raw_frames = [np.ones(800, dtype=np.float32) * 0.1]
        short = await self.daemon.end_push_to_talk(speak=False)
        self.assertTrue(short.get("ignored"))
        self.assertEqual(short.get("reason"), "too_short")
        self.assertEqual(calls, [])

        started = await self.daemon.begin_push_to_talk()
        self.assertTrue(started["ok"])
        self.daemon.audio._raw_frames = [np.ones(8000, dtype=np.float32) * 0.2]

        def _held(audio, _prompt=None):
            calls.append(int(audio.size))
            return STTResult(text="what time is it", raw_text="what time is it", confidence=0.95)

        self.daemon.stt.transcribe_result = _held
        sent = await self.daemon.end_push_to_talk(speak=False)
        self.assertTrue(sent["ok"])
        self.assertIn(":", sent["spoken_text"])
        self.assertEqual(calls, [8000])
        self.assertFalse(self.daemon.audio.is_raw_capturing)
        self.assertFalse(self.daemon.get_status_snapshot()["ptt_holding"])

        live = await self.daemon.process_utterance("switch to live mode", bypass_wake=True, speak=False)
        self.assertIn("live", live["spoken_text"].lower())
        self.assertEqual(self.cfg_mgr.get_value("listen_mode"), "live")
        self.assertTrue(self.daemon.audio.vad_enabled)

    async def test_output_card_appears_before_generation_and_open_heals_user_message(self) -> None:
        from callie.llm_client import LLMResponse

        await self.daemon.set_call_state("connected")
        seen: list[list[dict[str, Any]]] = []

        async def _chat(*_args, **_kwargs):
            seen.append([dict(item) for item in self.daemon._transcript_history])
            return LLMResponse(
                text="Hello from Callie.",
                model_id="test",
                model_label="Test model",
                provider_kind="ollama",
                latency_ms=1.0,
            )

        self.daemon.llm.chat = _chat  # type: ignore[method-assign]
        replied = await self.daemon.process_utterance("hello", bypass_wake=True, speak=False)
        self.assertEqual(replied["spoken_text"], "Hello from Callie.")
        self.assertTrue(seen)
        self.assertTrue(any(item.get("pending") and item.get("role") == "output" for item in seen[0]))
        outputs = [
            item for item in self.daemon._transcript_history
            if item.get("role") == "output" and item.get("meta") != "Opening"
        ]
        self.assertEqual(len(outputs), 1)
        self.assertFalse(outputs[0].get("pending"))
        self.assertEqual(outputs[0]["text"], "Hello from Callie.")

        timed = await self.daemon.process_utterance("what time is it", bypass_wake=True, speak=False)
        self.assertIn(":", timed["spoken_text"])
        self.assertFalse(any(item.get("pending") for item in self.daemon._transcript_history))

        calls = {"n": 0}

        async def _flaky(*_args, **_kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise TimeoutError("slow")
            return LLMResponse(
                text="Recovered reply.",
                model_id="test",
                model_label="Test model",
                provider_kind="ollama",
                latency_ms=1.0,
            )

        self.daemon.llm.chat = _flaky  # type: ignore[method-assign]
        recovered = await self.daemon.process_utterance("hello", bypass_wake=True, speak=False)
        self.assertEqual(recovered["spoken_text"], "Recovered reply.")
        self.assertEqual(calls["n"], 2)

        self.daemon._transcript_history.clear()
        self.daemon._healed_ids.clear()
        self.daemon._transcript_history.append({
            "id": "t80",
            "role": "input",
            "text": "what time is it",
            "reply_text": "what time is it",
            "expects_reply": True,
            "meta": "Text Input",
            "timestamp": "12:00:00",
        })
        sub_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sub_sock.connect(str(self.sock_path))
        sub_sock.sendall((json.dumps({"cmd": "SUBSCRIBE"}) + "\n").encode("utf-8"))
        try:
            for _ in range(40):
                last = self.daemon._transcript_history[-1]
                if last.get("role") == "output" and ":" in str(last.get("text")):
                    break
                await asyncio.sleep(0.05)
            last = self.daemon._transcript_history[-1]
            self.assertEqual(last.get("role"), "output")
            self.assertIn(":", str(last.get("text")))
            inputs = [item for item in self.daemon._transcript_history if item.get("role") == "input"]
            self.assertEqual(len(inputs), 1)
        finally:
            sub_sock.close()

        self.daemon._transcript_history.append({
            "id": "t81",
            "role": "input",
            "text": "Callie",
            "meta": "Wake refresh",
            "expects_reply": False,
            "timestamp": "12:00:01",
        })
        sub_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sub_sock.connect(str(self.sock_path))
        sub_sock.sendall((json.dumps({"cmd": "SUBSCRIBE"}) + "\n").encode("utf-8"))
        try:
            await asyncio.sleep(0.2)
            self.assertEqual(self.daemon._transcript_history[-1]["id"], "t81")
        finally:
            sub_sock.close()

    # 13. Transcript window keybinding decision logic (window-scoped Space / Escape)
    def test_transcript_key_action_decisions(self) -> None:
        # Space commits when mode on, connected, idle, not in text entry, no modifiers
        self.assertEqual(
            decide_transcript_key_action(
                Gdk.KEY_space, 0,
                in_editable=False, space_to_send=True,
                call_state="connected", processing_state="idle",
                has_draft_or_partial=True, commit_in_flight=False,
            ),
            "commit",
        )
        # Autorepeat / in-flight commit consumes Space cleanly
        self.assertEqual(
            decide_transcript_key_action(
                Gdk.KEY_space, 0,
                in_editable=False, space_to_send=True,
                call_state="connected", processing_state="idle",
                has_draft_or_partial=True, commit_in_flight=True,
            ),
            "consume",
        )
        # Escape discards when draft or partial exists
        self.assertEqual(
            decide_transcript_key_action(
                Gdk.KEY_Escape, 0,
                in_editable=False, space_to_send=True,
                call_state="connected", processing_state="idle",
                has_draft_or_partial=True,
            ),
            "discard",
        )
        self.assertIsNone(
            decide_transcript_key_action(
                Gdk.KEY_Escape, 0,
                in_editable=False, space_to_send=True,
                call_state="connected", processing_state="idle",
                has_draft_or_partial=False,
            ),
        )
        # Typing Space inside text entry passes through; Escape unfocuses entry
        self.assertIsNone(
            decide_transcript_key_action(
                Gdk.KEY_space, 0,
                in_editable=True, space_to_send=True,
                call_state="connected", processing_state="idle",
                has_draft_or_partial=True,
            ),
        )
        self.assertEqual(
            decide_transcript_key_action(
                Gdk.KEY_Escape, 0,
                in_editable=True, space_to_send=True,
                call_state="connected", processing_state="idle",
                has_draft_or_partial=True,
            ),
            "unfocus_entry",
        )
        # Ctrl/Alt/Super modifiers bypass custom key handling
        for mod in (Gdk.ModifierType.CONTROL_MASK, Gdk.ModifierType.ALT_MASK, Gdk.ModifierType.SUPER_MASK):
            self.assertIsNone(
                decide_transcript_key_action(
                    Gdk.KEY_space, mod,
                    in_editable=False, space_to_send=True,
                    call_state="connected", processing_state="idle",
                    has_draft_or_partial=True,
                ),
            )
        # Mode off, non-connected, or non-idle speaking/thinking are no-ops
        self.assertIsNone(
            decide_transcript_key_action(
                Gdk.KEY_space, 0,
                in_editable=False, space_to_send=False,
                call_state="connected", processing_state="idle",
                has_draft_or_partial=True,
            ),
        )
        self.assertIsNone(
            decide_transcript_key_action(
                Gdk.KEY_space, 0,
                in_editable=False, space_to_send=True,
                call_state="sleep", processing_state="idle",
                has_draft_or_partial=True,
            ),
        )
        self.assertIsNone(
            decide_transcript_key_action(
                Gdk.KEY_space, 0,
                in_editable=False, space_to_send=True,
                call_state="connected", processing_state="speaking",
                has_draft_or_partial=True,
            ),
        )
        # Push to talk starts on Space down and stops on release. Repeats are consumed.
        self.assertEqual(
            decide_transcript_key_action(
                Gdk.KEY_space, 0,
                in_editable=False, space_to_send=False, listen_mode="push_to_talk",
                call_state="connected", processing_state="idle",
                has_draft_or_partial=False, ptt_holding=False,
            ),
            "ptt_start",
        )
        self.assertEqual(
            decide_transcript_key_action(
                Gdk.KEY_space, 0,
                in_editable=False, space_to_send=False, listen_mode="push_to_talk",
                call_state="connected", processing_state="idle",
                has_draft_or_partial=False, ptt_holding=True,
            ),
            "consume",
        )
        self.assertEqual(
            decide_transcript_key_release(
                Gdk.KEY_space, 0,
                in_editable=False, space_to_send=False, listen_mode="push_to_talk",
                ptt_holding=True,
            ),
            "ptt_stop",
        )
        self.assertEqual(
            decide_transcript_key_action(
                Gdk.KEY_Escape, 0,
                in_editable=False, space_to_send=False, listen_mode="push_to_talk",
                call_state="connected", processing_state="idle",
                has_draft_or_partial=False, ptt_holding=True,
            ),
            "ptt_cancel",
        )
        self.assertIsNone(
            decide_transcript_key_action(
                Gdk.KEY_space, 0,
                in_editable=False, space_to_send=False, listen_mode="live",
                call_state="connected", processing_state="idle",
                has_draft_or_partial=False,
            ),
        )

    # 14. MemoryStore CRUD, deduplication, ID normalization, fuzzy search, and persistence
    def test_memory_store_crud_dedup_and_fuzzy_search(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mpath = Path(tmpdir) / "memories.json"
            store = MemoryStore(path=mpath)
            self.assertEqual(store.count(), 0)

            m1, d1 = store.save_memory(
                "User prefers espresso with oat milk",
                category="preference",
                tags="coffee, Morning",
                pinned=False,
            )
            self.assertFalse(d1)
            self.assertEqual(m1["id"], "mem_1")
            self.assertEqual(m1["tags"], ["coffee", "morning"])

            m2, d2 = store.save_memory(
                "User's dog is a golden retriever named Milo",
                category="personal",
                tags=["pets", "dog"],
                pinned=True,
            )
            self.assertFalse(d2)
            self.assertEqual(m2["id"], "mem_2")

            # Deduplication merges tags, upgrades category/pinned, keeps mem_1
            m1_dup, d1_dup = store.save_memory(
                "User prefers espresso with oat milk!",
                category="routine",
                tags=["cafe", "coffee"],
                pinned=True,
            )
            self.assertTrue(d1_dup)
            self.assertEqual(m1_dup["id"], "mem_1")
            self.assertEqual(m1_dup["category"], "routine")
            self.assertEqual(m1_dup["tags"], ["coffee", "morning", "cafe"])
            self.assertTrue(m1_dup["pinned"])
            self.assertEqual(store.count(), 2)

            # ID normalization variants
            for hint in ("1", "#1", "memory 1", "MEM_1"):
                got = store.get_memory(hint)
                self.assertIsNotNone(got, f"Failed lookup for {hint!r}")
                assert got is not None
                self.assertEqual(got["id"], "mem_1")

            # Fuzzy search + access tracking
            hits = store.search_memories("espreso", record_access=True)
            self.assertGreaterEqual(len(hits), 1)
            self.assertEqual(hits[0]["id"], "mem_1")
            self.assertEqual(hits[0]["access_count"], 1)
            self.assertIsNotNone(hits[0]["last_accessed_at"])

            # List sorting (pinned first, updated_at descending) & category/tag filters
            m3, _ = store.save_memory("Working on Callie voice assistant", category="project", tags=["ai"])
            listed = store.list_memories(pinned_only=True)
            self.assertEqual({m["id"] for m in listed}, {"mem_1", "mem_2"})
            proj = store.list_memories(category="project", tag="ai")
            self.assertEqual([m["id"] for m in proj], ["mem_3"])

            # Update + empty content rejection
            upd = store.update_memory("mem_3", content="Building Callie voice assistant on Fedora", pinned=True)
            self.assertIsNotNone(upd)
            assert upd is not None
            self.assertIn("Fedora", upd["content"])
            self.assertTrue(upd["pinned"])
            with self.assertRaises(ValueError):
                store.update_memory("mem_3", content="   ")

            # Delete by ID and delete by query fallback
            rem_id = store.delete_memory(memory_id="mem_3")
            self.assertIsNotNone(rem_id)
            rem_q = store.delete_memory(query="golden retriever Milo")
            self.assertIsNotNone(rem_q)
            assert rem_q is not None
            self.assertEqual(rem_q["id"], "mem_2")
            self.assertEqual(store.count(), 1)

            # Reload from disk preserves state & monotonic next_id
            reloaded = MemoryStore(path=mpath)
            self.assertEqual(reloaded.count(), 1)
            m4, _ = reloaded.save_memory("User likes dark mode", category="preference")
            self.assertEqual(m4["id"], "mem_4")

            # Clear by category vs full clear
            self.assertEqual(reloaded.clear_memories(category="preference"), 1)
            self.assertEqual(reloaded.count(), 1)
            self.assertEqual(reloaded.clear_memories(), 1)
            self.assertEqual(reloaded.count(), 0)

    # 15. End-to-end LLM memory tools (OpenAI tool_calls, <tool_call> fallback, safety guard, broadcasts)
    async def test_llm_memory_tools_end_to_end_and_ipc_broadcasts(self) -> None:
        mock_state = _MockOpenAIState()
        srv, base_url = _start_mock_openai_server(mock_state)
        sub_sock: socket.socket | None = None
        events: list[dict[str, Any]] = []
        stop_sub = threading.Event()

        def _read_sub(sock: socket.socket) -> None:
            try:
                sock.settimeout(0.25)
                with sock.makefile("r", encoding="utf-8") as reader:
                    while not stop_sub.is_set():
                        try:
                            line = reader.readline()
                        except TimeoutError:
                            continue
                        if not line:
                            break
                        events.append(json.loads(line))
            except Exception:
                pass

        try:
            self.cfg_mgr.upsert_provider({
                "id": "openai_mock",
                "name": "Mock OpenAI",
                "kind": "openai_compat",
                "base_url": base_url,
                "api_key": "test-key",
            })
            self.cfg_mgr.upsert_model({
                "id": "openai_mock:mock-gpt",
                "provider_id": "openai_mock",
                "model_name": "mock-gpt",
                "label": "Remote · mock-gpt",
                "level": 10,
                "enabled_in_menu": True,
            })
            self.cfg_mgr.set_active_model("openai_mock:mock-gpt")
            await self.daemon.set_call_state("connected")

            sub_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sub_sock.connect(str(self.sock_path))
            sub_sock.sendall((json.dumps({"cmd": "SUBSCRIBE"}) + "\n").encode("utf-8"))
            sub_thread = threading.Thread(target=_read_sub, args=(sub_sock,), daemon=True)
            sub_thread.start()

            # Turn 1: save_memory via OpenAI tool_calls
            mock_state.tool_responses = [
                {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_save_1",
                            "type": "function",
                            "function": {
                                "name": "save_memory",
                                "arguments": json.dumps({
                                    "content": "User prefers oat milk lattes",
                                    "category": "preference",
                                    "tags": ["coffee", "latte"],
                                    "pinned": False,
                                }),
                            },
                        }
                    ],
                },
                {"content": "I'll remember that you prefer oat milk lattes."},
            ]
            r1 = await asyncio.to_thread(
                self._rpc,
                {"cmd": "SEND_TEXT", "text": "Remember that I prefer oat milk lattes", "speak": False},
            )
            self.assertTrue(r1["ok"])
            self.assertEqual(r1["tier"], "tool+llm")
            self.assertIn("save_memory", r1["route_label"])
            self.assertTrue(r1["memories_changed"])
            self.assertEqual(r1["status"]["memory_count"], 1)
            self.assertEqual(self.daemon.memories.count(), 1)
            disk_data = json.loads(self.daemon.memories.path.read_text(encoding="utf-8"))
            self.assertEqual(disk_data["memories"][0]["content"], "User prefers oat milk lattes")

            # Turn 2: list_memories
            mock_state.tool_responses = [
                {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_list_1",
                            "type": "function",
                            "function": {"name": "list_memories", "arguments": "{}"},
                        }
                    ],
                },
                {"content": "I remember that you prefer oat milk lattes."},
            ]
            r2 = await asyncio.to_thread(
                self._rpc,
                {"cmd": "SEND_TEXT", "text": "List my memories", "speak": False},
            )
            self.assertEqual(r2["tier"], "tool+llm")
            self.assertIn("list_memories", r2["route_label"])
            self.assertFalse(r2["memories_changed"])
            self.assertEqual(self.daemon.memories.get_memory("mem_1")["access_count"], 1)

            # Turn 3: Chained search_memories -> update_memory
            mock_state.tool_responses = [
                {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_search_1",
                            "type": "function",
                            "function": {
                                "name": "search_memories",
                                "arguments": json.dumps({"query": "oat milk"}),
                            },
                        }
                    ],
                },
                {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_upd_1",
                            "type": "function",
                            "function": {
                                "name": "update_memory",
                                "arguments": json.dumps({
                                    "memory_id": "mem_1",
                                    "content": "User prefers almond milk lattes",
                                    "pinned": True,
                                }),
                            },
                        }
                    ],
                },
                {"content": "Updated your coffee preference to almond milk lattes and pinned it."},
            ]
            r3 = await asyncio.to_thread(
                self._rpc,
                {"cmd": "SEND_TEXT", "text": "Actually update my milk preference to almond milk and pin it", "speak": False},
            )
            self.assertEqual(r3["tier"], "tool+llm")
            self.assertTrue(r3["memories_changed"])
            m1 = self.daemon.memories.get_memory("mem_1")
            self.assertIsNotNone(m1)
            assert m1 is not None
            self.assertEqual(m1["content"], "User prefers almond milk lattes")
            self.assertTrue(m1["pinned"])
            self.assertIn("[mem_1]", self.daemon.router._build_voice_system_prompt())

            # Turn 4: <tool_call> XML tag fallback
            mock_state.tool_responses = [
                {
                    "content": (
                        '<tool_call>{"name": "save_memory", "arguments": '
                        '{"content": "User has a dog named Milo", "category": "personal"}}</tool_call>'
                    )
                },
                {"content": "Got it, I'll remember your dog Milo."},
            ]
            r4 = await asyncio.to_thread(
                self._rpc,
                {"cmd": "SEND_TEXT", "text": "Remember my dog is named Milo", "speak": False},
            )
            self.assertEqual(r4["tier"], "tool+llm")
            self.assertNotIn("<tool_call>", r4["spoken_text"])
            self.assertEqual(self.daemon.memories.count(), 2)

            # Turn 5: clear_memories safety guard blocks non-bulk utterance, then delete_memory succeeds
            mock_state.tool_responses = [
                {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_clear_bad",
                            "type": "function",
                            "function": {"name": "clear_memories", "arguments": json.dumps({"confirm": True})},
                        }
                    ],
                },
                {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_del_1",
                            "type": "function",
                            "function": {"name": "delete_memory", "arguments": json.dumps({"query": "almond milk"})},
                        }
                    ],
                },
                {"content": "I've forgotten your almond milk latte preference."},
            ]
            r5 = await asyncio.to_thread(
                self._rpc,
                {"cmd": "SEND_TEXT", "text": "Forget that I like almond milk", "speak": False},
            )
            self.assertEqual(r5["tier"], "tool+llm")
            self.assertEqual(self.daemon.memories.count(), 1)
            self.assertIsNone(self.daemon.memories.get_memory("mem_1"))
            self.assertIsNotNone(self.daemon.memories.get_memory("mem_2"))

            # Turn 6: explicit bulk clear succeeds
            mock_state.tool_responses = [
                {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_clear_ok",
                            "type": "function",
                            "function": {"name": "clear_memories", "arguments": json.dumps({"confirm": True})},
                        }
                    ],
                },
                {"content": "I've cleared all saved memories."},
            ]
            r6 = await asyncio.to_thread(
                self._rpc,
                {"cmd": "SEND_TEXT", "text": "Clear all my memories", "speak": False},
            )
            self.assertEqual(r6["tier"], "tool+llm")
            self.assertEqual(self.daemon.memories.count(), 0)

            # Allow subscriber socket thread to drain recent events
            await asyncio.sleep(0.15)
            ev_names = {e.get("event") for e in events}
            self.assertIn("transcript_tool", ev_names)
            self.assertIn("memories_updated", ev_names)
            self.assertIn("status", ev_names)
        finally:
            stop_sub.set()
            if sub_sock is not None:
                try:
                    sub_sock.close()
                except Exception:
                    pass
            srv.shutdown()
            srv.server_close()

    # 16. Memories IPC RPCs + routing collision safety (RAM vs memories, pointers vs forget, open_ui)
    async def test_memories_ipc_rpc_and_routing_collision_safety(self) -> None:
        # Test direct IPC CRUD endpoints
        s1 = await asyncio.to_thread(
            self._rpc,
            {
                "cmd": "SAVE_MEMORY",
                "content": "User lives in Portland",
                "category": "personal",
                "tags": ["location", "home"],
                "pinned": True,
            },
        )
        self.assertTrue(s1["ok"])
        self.assertEqual(s1["memory"]["id"], "mem_1")
        self.assertEqual(s1["total_count"], 1)

        s2 = await asyncio.to_thread(
            self._rpc,
            {
                "cmd": "SAVE_MEMORY",
                "content": "User likes jasmine green tea",
                "category": "preference",
                "tags": ["tea"],
            },
        )
        self.assertTrue(s2["ok"])
        self.assertEqual(s2["total_count"], 2)

        l_pinned = await asyncio.to_thread(self._rpc, {"cmd": "LIST_MEMORIES", "pinned_only": True})
        self.assertTrue(l_pinned["ok"])
        self.assertEqual([m["id"] for m in l_pinned["memories"]], ["mem_1"])

        l_q = await asyncio.to_thread(self._rpc, {"cmd": "LIST_MEMORIES", "query": "jasmine"})
        self.assertTrue(l_q["ok"])
        self.assertEqual([m["id"] for m in l_q["memories"]], ["mem_2"])

        u_res = await asyncio.to_thread(
            self._rpc,
            {"cmd": "UPDATE_MEMORY", "memory_id": "mem_2", "content": "User loves iced jasmine tea", "pinned": True},
        )
        self.assertTrue(u_res["ok"])
        self.assertEqual(u_res["memory"]["content"], "User loves iced jasmine tea")
        self.assertTrue(u_res["memory"]["pinned"])

        st = await asyncio.to_thread(self._rpc, {"cmd": "STATUS"})
        self.assertTrue(st["ok"])
        self.assertEqual(st["status"]["memory_count"], 2)
        self.assertEqual(len(st["memories"]), 2)

        d_res = await asyncio.to_thread(self._rpc, {"cmd": "DELETE_MEMORY", "memory_id": "mem_1"})
        self.assertTrue(d_res["ok"])
        self.assertEqual(d_res["total_count"], 1)

        c_res = await asyncio.to_thread(self._rpc, {"cmd": "CLEAR_MEMORIES"})
        self.assertTrue(c_res["ok"])
        self.assertEqual(c_res["deleted_count"], 1)
        self.assertEqual(c_res["total_count"], 0)

        # Verify open_ui "memories" triggers callback
        opened_views: list[str] = []
        self.daemon.cmd_ctx.open_ui_callback = lambda v: opened_views.append(v)
        await self.daemon.set_call_state("connected")
        r_ui = await self.daemon.process_utterance("Open memories tab", bypass_wake=True, speak=False)
        self.assertEqual(r_ui["tier"], "tree")
        self.assertEqual(opened_views, ["memories"])

        # Verify memory phrasing bypasses Tier 1 JSON router while RAM memory usage still hits system.status
        mock_state = _MockOpenAIState()
        srv, base_url = _start_mock_openai_server(mock_state)
        try:
            self.cfg_mgr.upsert_provider({
                "id": "openai_mock",
                "name": "Mock OpenAI",
                "kind": "openai_compat",
                "base_url": base_url,
                "api_key": "test-key",
            })
            self.cfg_mgr.upsert_model({
                "id": "openai_mock:mock-gpt",
                "provider_id": "openai_mock",
                "model_name": "mock-gpt",
                "label": "Remote · mock-gpt",
                "level": 10,
                "enabled_in_menu": True,
            })
            self.cfg_mgr.set_active_model("openai_mock:mock-gpt")

            for mem_prompt in (
                "Remember that I love dark mode",
                "Save a memory that my favorite tea is matcha",
                "List my memories",
                "Forget that I like anchovies",
            ):
                self.assertIsNone(evaluate_decision_tree(mem_prompt, self.reg_store), f"Tier 0 caught {mem_prompt!r}")
                res = await self.daemon.process_utterance(mem_prompt, bypass_wake=True, speak=False)
                self.assertEqual(res["tier"], "decision+llm", f"Unexpected tier on {mem_prompt!r}: {res}")

            json_calls = [c for c in mock_state.calls if c.get("response_format", {}).get("type") == "json_object"]
            self.assertEqual(len(json_calls), 0)
            self.assertGreater(len(mock_state.calls), 0)
            self.assertIn("tools", mock_state.calls[0])

            # Validator rejects hallucinated Tier 1 decisions on memory utterances
            router = self.daemon.router
            self.assertFalse(router._validate_model_decision(
                {"action": "unset_pointer", "trigger_phrase": "anchovies"},
                "Forget that I like anchovies",
            ))
            self.assertFalse(router._validate_model_decision(
                {"action": "execute_command", "command_id": "system.status"},
                "Save a memory that I work from home",
            ))

            # Hardware RAM memory query still routes to system.status
            ram_res = await self.daemon.process_utterance("How much memory am I using?", bypass_wake=True, speak=False)
            self.assertEqual(ram_res["tier"], "tree")
            self.assertIn("Memory usage is", ram_res["spoken_text"])

            # Pointer lifecycle still works cleanly
            await self.daemon.process_utterance("Tell me the time when I say kiwi", bypass_wake=True, speak=False)
            unset_res = await self.daemon.process_utterance("Please unset that pointer", bypass_wake=True, speak=False)
            self.assertIn("kiwi", unset_res["spoken_text"].lower())
            self.assertEqual(self.reg_store.list_pointers(), [])
        finally:
            srv.shutdown()
            srv.server_close()

    # 17. Ollama /api/chat tool-calling wire protocol (dict arguments + tool_name)
    async def test_ollama_tool_calling_wire_protocol(self) -> None:
        mock_state = _MockOpenAIState()
        mock_state.tool_responses = [
            {
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "save_memory",
                            "arguments": {"content": "User runs Fedora 43", "category": "work"},
                        }
                    }
                ],
            },
            {"content": "I'll remember that you run Fedora 43."},
        ]
        srv, base_url = _start_mock_ollama_server(mock_state)
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                cfg = ConfigManager(path=tmp / "config.json")
                cfg.upsert_provider({
                    "id": "ollama",
                    "name": "Mock Ollama",
                    "kind": "ollama",
                    "base_url": base_url,
                    "api_key": "",
                })
                cfg.set_active_model("ollama:qwen3:4b-instruct")
                reg = RegistryStore(path=tmp / "registry.json")
                mem = MemoryStore(path=tmp / "memories.json")
                router = HybridRouter(
                    config=cfg,
                    registry=reg,
                    llm=LLMClient(cfg),
                    cmd_ctx=CommandContext(cfg, reg, memories=mem, dry_run=True),
                    memories=mem,
                )

                res = await router.route("Remember that I run Fedora 43")
                self.assertEqual(res.tier, "tool+llm")
                self.assertEqual(res.spoken_text, "I'll remember that you run Fedora 43.")
                self.assertEqual(mem.count(), 1)
                self.assertEqual(mem.get_memory("mem_1")["content"], "User runs Fedora 43")

                self.assertEqual(len(mock_state.calls), 2)
                req1, req2 = mock_state.calls
                self.assertIn("tools", req1)
                self.assertIs(req1.get("think"), False)
                cfg.update({"thinking_enabled": True})
                await router.route("Tell me a joke about penguins")
                self.assertIs(mock_state.calls[-1].get("think"), True)

                cfg.set_active_model("ollama:qwen3.5:4b")
                cfg.update({"thinking_enabled": False})
                mock_state.calls.clear()
                joke = await router.route("Tell me a joke about penguins")
                self.assertIn("Ollama reply", joke.spoken_text)
                qwen_req = mock_state.calls[-1]
                self.assertNotIn("tools", qwen_req)
                self.assertIs(qwen_req.get("think"), False)
                self.assertLessEqual(qwen_req["options"]["num_predict"], 96)
                self.assertLess(len(qwen_req["messages"][0]["content"]), 1200)
                cfg.set_active_model("ollama:qwen3:4b-instruct")
                self.assertGreater(
                    len(router._build_voice_system_prompt("hello")),
                    len(qwen_req["messages"][0]["content"]),
                )
                assist_msg = req2["messages"][-2]
                tool_msg = req2["messages"][-1]
                self.assertEqual(assist_msg["role"], "assistant")
                self.assertIsInstance(assist_msg["tool_calls"][0]["function"]["arguments"], dict)
                self.assertEqual(tool_msg["role"], "tool")
                self.assertEqual(tool_msg["tool_name"], "save_memory")
                self.assertTrue(json.loads(tool_msg["content"])["ok"])
        finally:
            srv.shutdown()
            srv.server_close()

    async def test_voice_submit_delay_is_configurable_and_joins_follow_on_speech(self) -> None:
        hit = resolve_builtin_command("set voice delay to 500 milliseconds")
        assert hit is not None
        self.assertEqual(hit[1]["value"], 500)
        hit = resolve_builtin_command("set the submit delay to 1.5 seconds")
        assert hit is not None
        self.assertEqual(hit[1]["value"], 1500)
        hit = resolve_builtin_command("turn off voice delay")
        assert hit is not None
        self.assertEqual(hit[1]["value"], 0)

        await self.daemon.set_call_state("connected")
        spoken = await self.daemon.process_utterance(
            "set voice delay to 1 second",
            bypass_wake=True,
            speak=False,
        )
        self.assertIn("1 second", spoken["spoken_text"])
        self.assertEqual(self.cfg_mgr.get_value("voice_submit_delay_ms"), 1000)

        sent: list[str] = []

        async def capture(text: str, source: str = "mic", bypass_wake: bool = False, speak: bool = True, force_send: bool = False) -> dict[str, Any]:
            del source, bypass_wake, speak, force_send
            sent.append(text)
            return {"ok": True, "spoken_text": "ok"}

        self.daemon.process_utterance = capture  # type: ignore[method-assign]
        self.cfg_mgr.update({"voice_submit_delay_ms": 80})
        await self.daemon._hold_mic_utterance("hello")
        await asyncio.sleep(0.03)
        self.assertEqual(sent, [])
        await self.daemon._hold_mic_utterance("there")
        await asyncio.sleep(0.15)
        self.assertEqual(sent, ["hello there"])

        self.daemon.audio.vad._in_speech = True
        await self.daemon._hold_mic_utterance("still")
        await asyncio.sleep(0.12)
        self.assertEqual(sent, ["hello there"])
        self.daemon.audio.vad._in_speech = False
        await asyncio.sleep(0.12)
        self.assertEqual(sent, ["hello there", "still"])

    async def test_story_loop_starts_and_stops(self) -> None:
        self.assertFalse(is_story_request("Tell me a joke about penguins"))
        self.assertTrue(is_story_request("Tell me a short story about a bear"))
        self.assertTrue(is_story_request("Tony a short story about a bear"))
        self.assertEqual(story_topic("Tell me a short story about a bear"), "a bear")
        self.assertTrue(is_story_stop_phrase("stop the story"))
        self.assertTrue(story_is_aside("I stopped it because I didn't want to use up your time."))
        self.assertFalse(story_is_aside("The keeper lit the lamp and watched the tide."))

        mock_state = _MockOpenAIState()
        mock_state.tool_responses = [
            {"content": "Once there was a bear who loved bread."},
            {"content": "He met a squirrel under a mushroom."},
            {
                "content": "They shared the loaf. The end.",
                "tool_calls": [{"function": {"name": "stop_story", "arguments": {"reason": "ending"}}}],
            },
            {"content": "This part should never be requested."},
        ]
        srv, base_url = _start_mock_ollama_server(mock_state)
        try:
            self.cfg_mgr.upsert_provider({
                "id": "ollama",
                "name": "Mock Ollama",
                "kind": "ollama",
                "base_url": base_url,
                "api_key": "",
            })
            self.cfg_mgr.set_active_model("ollama:qwen3.5:4b")
            await self.daemon.set_call_state("connected")
            result = await self.daemon.process_utterance(
                "Tell me a short story about a bear",
                bypass_wake=True,
                speak=False,
            )
            self.assertIn("start_story", result["route_label"])
            self.assertIn("stop_story", result["route_label"])
            self.assertIn("Once there was a bear who loved bread.", result["spoken_text"])
            self.assertIn("He met a squirrel under a mushroom.", result["spoken_text"])
            self.assertIn("They shared the loaf.", result["spoken_text"])
            self.assertNotIn("should never be requested", result["spoken_text"])
            self.assertEqual(len(mock_state.calls), 3)
            self.assertEqual(
                [t["function"]["name"] for t in mock_state.calls[0]["tools"]],
                ["start_story"],
            )
            self.assertNotIn("tools", mock_state.calls[1])
            self.assertNotIn("stop_story", mock_state.calls[1]["messages"][0]["content"])
            self.assertEqual(
                [t["function"]["name"] for t in mock_state.calls[2]["tools"]],
                ["stop_story"],
            )
            self.assertIn("stop_story", mock_state.calls[2]["messages"][0]["content"])
            self.assertEqual(
                sum(1 for item in self.daemon._transcript_history if "loved bread" in item.get("text", "")),
                1,
            )
            self.assertGreater(mock_state.calls[0]["options"]["num_predict"], 96)
            transcript = [item["text"] for item in self.daemon._transcript_history]
            self.assertTrue(any(text.startswith("Started a story") for text in transcript))
            self.assertIn("Once there was a bear who loved bread.", transcript)
            names = [tc["name"] for tc in result["tool_calls"]]
            self.assertEqual(names[0], "start_story")
            self.assertEqual(names[-1], "stop_story")

            mock_state.calls.clear()
            mock_state.tool_responses = [
                {"content": "The bear and the squirrel walked home."},
                {
                    "content": "They slept. The end.",
                    "tool_calls": [{"function": {"name": "stop_story", "arguments": {}}}],
                },
            ]
            more = await self.daemon.process_utterance(
                "And then what happened?",
                bypass_wake=True,
                speak=False,
            )
            self.assertIn("walked home", more["spoken_text"])
            self.assertNotIn("loved bread", more["spoken_text"])
            self.assertEqual(len(mock_state.calls), 2)
            self.assertEqual(mock_state.calls[0]["tools"][0]["function"]["name"], "stop_story")

            mock_state.calls.clear()
            mock_state.tool_responses = [{"content": "And the bear walked on."} for _ in range(25)]
            capped = await self.daemon.router.route("Tell me a story about a fox")
            self.assertEqual(len(mock_state.calls), 20)
            self.assertEqual(capped.spoken_text.count("And the bear walked on."), 20)
            self.assertIn("as far as this story goes", capped.spoken_text)
            self.assertEqual(capped.tool_calls[-1]["name"], "stop_story")
            self.assertEqual(capped.tool_calls[-1]["arguments"]["reason"], "max_rounds")
        finally:
            srv.shutdown()
            srv.server_close()

    async def test_story_keeps_going_when_the_model_stops_immediately(self) -> None:
        mock_state = _MockOpenAIState()
        mock_state.tool_responses = [
            {
                "content": "",
                "tool_calls": [
                    {"function": {"name": "start_story", "arguments": {"topic": "a lost dog"}}},
                    {"function": {"name": "stop_story", "arguments": {"reason": "ending"}}},
                ],
            },
            {"content": "I stopped it because I didn't want to use up your time."},
            {"content": "A small dog slipped into the dark woods."},
            {"content": "She followed the creek home. The end."},
            {"content": "", "tool_calls": [{"function": {"name": "stop_story", "arguments": {}}}]},
            {"content": "", "tool_calls": [{"function": {"name": "stop_story", "arguments": {}}}]},
        ]
        srv, base_url = _start_mock_ollama_server(mock_state)
        try:
            self.cfg_mgr.upsert_provider({
                "id": "ollama",
                "name": "Mock Ollama",
                "kind": "ollama",
                "base_url": base_url,
                "api_key": "",
            })
            self.cfg_mgr.set_active_model("ollama:qwen3.5:4b")
            await self.daemon.set_call_state("connected")
            result = await self.daemon.process_utterance(
                "Tell me a story about a lost dog",
                bypass_wake=True,
                speak=False,
            )
            self.assertIn("slipped into the dark woods", result["spoken_text"])
            self.assertIn("followed the creek home", result["spoken_text"])
            self.assertNotIn("use up your time", result["spoken_text"])
            self.assertNotIn("That's the end", result["spoken_text"])
            self.assertEqual(
                [t["function"]["name"] for t in mock_state.calls[0]["tools"]],
                ["start_story"],
            )
            self.assertNotIn("tools", mock_state.calls[1])
            names = [tc["name"] for tc in result["tool_calls"]]
            self.assertEqual(names[0], "start_story")
            self.assertEqual(names[-1], "stop_story")
            self.assertEqual(result["tool_calls"][0]["arguments"]["topic"], "a lost dog")
            pending = [item for item in self.daemon._transcript_history if item.get("pending")]
            self.assertEqual(pending, [])
            outputs = [item["text"] for item in self.daemon._transcript_history if item.get("role") == "output"]
            self.assertTrue(any("dark woods" in text for text in outputs))
            self.assertNotIn("…", outputs)

            mock_state.calls.clear()
            mock_state.tool_responses = [
                {"content": "", "tool_calls": [{"function": {"name": "start_story", "arguments": {"topic": "a rock"}}}]},
                {"content": ""},
                {"content": ""},
            ]
            blank = await self.daemon.process_utterance(
                "Tell me a story about a rock",
                bypass_wake=True,
                speak=False,
            )
            self.assertIn("couldn't start the story", blank["spoken_text"])
            self.assertFalse(any(item.get("pending") for item in self.daemon._transcript_history))
            self.assertTrue(
                any("couldn't start the story" in item.get("text", "") for item in self.daemon._transcript_history)
            )
        finally:
            srv.shutdown()
            srv.server_close()

    async def test_explicit_memory_edit_updates_the_store(self) -> None:
        self.daemon.memories.save_memory("Nate is working on the English", source="tool")
        await self.daemon.set_call_state("connected")
        revised = await self.daemon.process_utterance(
            "Can you fix the English memory to say English Navy?",
            bypass_wake=True,
            speak=False,
        )
        self.assertIn("update_memory", revised["route_label"])
        self.assertIn("English Navy", revised["spoken_text"])
        self.assertNotIn("haven't saved", revised["spoken_text"])
        self.assertEqual(
            self.daemon.memories.list_memories(limit=5)[0]["content"],
            "Nate is working on the English Navy",
        )
        checked = await self.daemon.process_utterance(
            "Did you update the memory?",
            bypass_wake=True,
            speak=False,
        )
        self.assertIn("search_memories", checked["route_label"])
        self.assertIn("English Navy", checked["spoken_text"])
        self.assertNotIn("just saved", checked["spoken_text"].lower())

        self.daemon.memories.update_memory("mem_1", content="Nate is working on the English")
        self.daemon.router.history.append({
            "role": "assistant",
            "content": (
                "I haven't saved that to your memories yet. "
                "Please tell me what you'd like me to remember and I'll store it."
            ),
        })
        followed = await self.daemon.process_utterance(
            "Nate is working on the English Navy.",
            bypass_wake=True,
            speak=False,
        )
        self.assertIn("update_memory", followed["route_label"])
        self.assertEqual(
            self.daemon.memories.get_memory("mem_1")["content"],
            "Nate is working on the English Navy",
        )

    # 18. Memory write verification: RAM collision, hallucinated save nudge, Turn 8 deferred promise, fallback & negations
    async def test_memory_write_verification_and_screenshot_regressions(self) -> None:
        # Negation & offer question must NOT look like an unexecuted memory write claim
        self.assertFalse(
            _reply_claims_unexecuted_memory_write(
                "I don't have your home address saved. Would you like me to remember it for you?"
            )
        )
        self.assertFalse(
            _reply_claims_unexecuted_memory_write("I didn't find any saved memories matching that.")
        )
        self.assertTrue(
            _reply_claims_unexecuted_memory_write(
                "Got it—your home address is saved: 742 Evergreen Terrace. I'll keep that tucked away for you."
            )
        )
        self.assertTrue(
            _reply_claims_unexecuted_memory_write(
                "Hmm, looks like I didn't save it after all. My bad—I'll fix that right away. Let me store your address properly now."
            )
        )
        self.assertTrue(
            _reply_claims_unexecuted_memory_write(
                "I've just saved that Nate is working on the English Navy to your memories. Thanks for checking!"
            )
        )
        self.assertTrue(
            _reply_claims_unexecuted_memory_write(
                "Got it, Nate is working on the English Navy now. Is there anything else you'd like me to remember or talk about?"
            )
        )
        self.assertEqual(
            _parse_memory_revision("Can you fix the English memory to say English Navy?"),
            ("English", "English Navy"),
        )
        self.assertEqual(
            _revised_memory_text("Nate is working on the English", "English", "English Navy"),
            "Nate is working on the English Navy",
        )
        self.assertEqual(
            _classify_memory_intent("Can you fix the English memory to say English Navy?"),
            "mutate",
        )
        self.assertEqual(_classify_memory_intent("Did you update the memory?"), "read")

        # Intent classification
        self.assertEqual(
            _classify_memory_intent(
                "Yes, remember that my home address is 742 Evergreen Terrace, Springfield, Illinois, 62704. Hey,"
            ),
            "mutate",
        )
        self.assertEqual(_classify_memory_intent("What's in your memory?"), "read")
        self.assertEqual(_classify_memory_intent("Do you have anything in memory?"), "read")
        self.assertEqual(_classify_memory_intent("How much memory am I using?"), "none")
        self.assertEqual(_classify_memory_intent("I remember going to Chicago last year."), "none")

        mock_state = _MockOpenAIState()
        srv, base_url = _start_mock_openai_server(mock_state)
        try:
            self.cfg_mgr.upsert_provider({
                "id": "openai_mock",
                "name": "Mock OpenAI",
                "kind": "openai_compat",
                "base_url": base_url,
                "api_key": "test-key",
            })
            self.cfg_mgr.upsert_model({
                "id": "openai_mock:mock-gpt",
                "provider_id": "openai_mock",
                "model_name": "mock-gpt",
                "label": "Remote · mock-gpt",
                "level": 10,
                "enabled_in_menu": True,
            })
            self.cfg_mgr.set_active_model("openai_mock:mock-gpt")
            await self.daemon.set_call_state("connected")

            # A. "What's in your memory?" / "Do you have anything in memory?" must bypass Tier 1 system.status
            for mem_q in ("What's in your memory?", "Do you have anything in memory?"):
                mock_state.decision_override = {"action": "execute_command", "command_id": "system.status"}
                res_q = await self.daemon.process_utterance(mem_q, bypass_wake=True, speak=False)
                self.assertEqual(res_q["tier"], "decision+llm", f"Misrouted {mem_q!r}: {res_q}")
                self.assertNotIn("CPU is at", res_q["spoken_text"])

            # Hardware RAM query still triggers system.status (via Tier 0 or Tier 1)
            ram_res = await self.daemon.process_utterance("Check my computer's memory and CPU", bypass_wake=True, speak=False)
            self.assertIn(ram_res["tier"], ("tree", "decision+cmd"))
            self.assertIn("CPU is at", ram_res["spoken_text"])
            ram_tree_res = await self.daemon.process_utterance("How much memory am I using?", bypass_wake=True, speak=False)
            self.assertEqual(ram_tree_res["tier"], "tree")
            self.assertIn("Memory usage is", ram_tree_res["spoken_text"])

            # Direct validator rejects system.status on conversational memory phrasing even if Tier 1 runs
            self.assertFalse(
                self.daemon.router._validate_model_decision(
                    {"action": "execute_command", "command_id": "system.status"},
                    "What's in your memory?",
                )
            )

            # B. Turn 3 negation does NOT trigger retry nudge
            mock_state.tool_responses = [
                {"content": "I don't have your home address saved. Would you like me to remember it for you?"},
            ]
            calls_before = len(mock_state.calls)
            res_t3 = await self.daemon.process_utterance("What is my home address?", bypass_wake=True, speak=False)
            self.assertEqual(res_t3["tier"], "decision+llm")
            self.assertEqual(len(mock_state.calls) - calls_before, 1)

            # C. Turn 5 simulation: hallucinated save prose triggers nudge -> model emits save_memory
            mock_state.tool_responses = [
                {
                    "content": (
                        "Got it—your home address is saved: 742 Evergreen Terrace, "
                        "Springfield, Illinois, 62704. I'll keep that tucked away for you."
                    ),
                },
                {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_addr_1",
                            "type": "function",
                            "function": {
                                "name": "save_memory",
                                "arguments": json.dumps({
                                    "content": "Home address is 742 Evergreen Terrace, Springfield, Illinois, 62704",
                                    "category": "personal",
                                }),
                            },
                        }
                    ],
                },
                {"content": "Got it, your home address is saved to your memories."},
            ]
            res_t5 = await self.daemon.process_utterance(
                "Yes, remember that my home address is 742 Evergreen Terrace, Springfield, Illinois, 62704. Hey,",
                bypass_wake=True,
                speak=False,
            )
            self.assertEqual(res_t5["tier"], "tool+llm")
            self.assertTrue(res_t5["memories_changed"])
            self.assertEqual(self.daemon.memories.count(), 1)
            self.assertIn("742 Evergreen Terrace", self.daemon.memories.get_memory("mem_1")["content"])

            # Clear store for Turn 8 simulation
            self.daemon.memories.clear_memories()
            self.daemon.router.history.clear()

            # D. Turn 8 simulation: list_memories returns 0 -> Round 2 deferred promise -> Round 3 nudge -> save_memory
            mock_state.tool_responses = [
                {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_list_empty",
                            "type": "function",
                            "function": {"name": "list_memories", "arguments": "{}"},
                        }
                    ],
                },
                {
                    "content": (
                        "Hmm, looks like I didn't save it after all. My bad—I'll fix that right away. "
                        "Let me store your address properly now."
                    ),
                },
                {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_addr_fix",
                            "type": "function",
                            "function": {
                                "name": "save_memory",
                                "arguments": json.dumps({
                                    "content": "Home address is 742 Evergreen Terrace, Springfield, Illinois, 62704",
                                    "category": "personal",
                                }),
                            },
                        }
                    ],
                },
                {"content": "Done—I've saved your home address now."},
            ]
            res_t8 = await self.daemon.process_utterance(
                "You I don't see it in my memories. Are you sure it's there?",
                bypass_wake=True,
                speak=False,
            )
            self.assertEqual(res_t8["tier"], "tool+llm")
            self.assertTrue(res_t8["memories_changed"])
            self.assertEqual(self.daemon.memories.count(), 1)

            # E. Weak/non-tool model fallback: emits prose save claims twice with 0 tool calls -> deterministic fallback save
            self.daemon.memories.clear_memories()
            self.daemon.router.history.clear()
            mock_state.tool_responses = [
                {"content": "Got it—your home address is saved!"},
                {"content": "Got it—your home address is saved!"},
            ]
            res_fb = await self.daemon.process_utterance(
                "Yes, remember that my home address is 742 Evergreen Terrace, Springfield, Illinois, 62704. Hey,",
                bypass_wake=True,
                speak=False,
            )
            self.assertEqual(res_fb["tier"], "tool+llm")
            self.assertTrue(res_fb["memories_changed"])
            self.assertEqual(self.daemon.memories.count(), 1)
            saved_mem = self.daemon.memories.list_memories(limit=1, record_access=False)[0]
            self.assertEqual(saved_mem["category"], "personal")
            self.assertEqual(
                saved_mem["content"],
                "My home address is 742 Evergreen Terrace, Springfield, Illinois, 62704",
            )
        finally:
            srv.shutdown()
            srv.server_close()

    # 19. Proactive Auto-RAG memory context & morphological/synonym search
    def test_proactive_memory_context_and_synonym_search(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = ConfigManager(path=tmp / "config.json")
            reg = RegistryStore(path=tmp / "registry.json")
            mem = MemoryStore(path=tmp / "memories.json")
            router = HybridRouter(
                config=cfg,
                registry=reg,
                llm=LLMClient(cfg),
                cmd_ctx=CommandContext(cfg, reg, memories=mem, dry_run=True),
                memories=mem,
            )

            # Empty state explicit message
            self.assertIn("0 saved memories", router._build_voice_system_prompt("Hi"))

            # Unpinned home address is visible immediately without incrementing access_count
            addr_rec, _ = mem.save_memory(
                "Home address is 742 Evergreen Terrace, Springfield, Illinois, 62704",
                category="personal",
                pinned=False,
            )
            prompt = router._build_voice_system_prompt("Where do I live?")
            self.assertIn("742 Evergreen Terrace", prompt)
            self.assertIn(addr_rec["id"], prompt)
            self.assertEqual(mem.get_memory(addr_rec["id"])["access_count"], 0)

            # Synonym & morphological stemming recall
            mem.save_memory("User is allergic to peanuts", category="personal", pinned=False)
            mem.save_memory("User has a golden retriever named Milo", category="personal", pinned=False)

            live_hits = mem.search_memories("Where do I live?", record_access=False)
            self.assertGreaterEqual(len(live_hits), 1)
            self.assertIn("742 Evergreen Terrace", live_hits[0]["content"])

            allergy_hits = mem.search_memories("allergies", record_access=False)
            self.assertGreaterEqual(len(allergy_hits), 1)
            self.assertIn("peanuts", allergy_hits[0]["content"])

            pet_hits = mem.search_memories("pets", record_access=False)
            self.assertGreaterEqual(len(pet_hits), 1)
            self.assertIn("Milo", pet_hits[0]["content"])

            # Budgeted query-relevant recall when total memories > budget (10 on 0.6b)
            for idx in range(20):
                mem.save_memory(f"Filler routine note number {idx}", category="routine", pinned=False)
            cfg.set_active_model("ollama:qwen3:0.6b")
            small_prompt = router._build_voice_system_prompt("Where do I live?")
            self.assertIn("742 Evergreen Terrace", small_prompt)
            self.assertIn("of 23 saved memories", small_prompt)

            cfg.update({"companion_mode": "helpful"})
            cfg.set_active_model("ollama:qwen3:4b-instruct")
            full_helpful = router._build_voice_system_prompt("Kaylee, what's up?")
            self.assertIn("Collie", full_helpful)
            self.assertIn("do not agree with a false claim", full_helpful)
            self.assertIn("say so once and stop", full_helpful)
            self.assertNotIn("NEVER correct, question, comment on, or debate", full_helpful)
            self.assertNotIn("thoughtful desk companion", full_helpful)
            cfg.set_active_model("ollama:qwen3.5:4b")
            compact_helpful = router._build_voice_system_prompt("Tell me a joke")
            self.assertLess(len(compact_helpful), 1200)
            self.assertIn("helpful mode", compact_helpful)
            self.assertIn("do not agree with a false claim", compact_helpful)
            self.assertNotIn("warm local voice companion", compact_helpful)
            cfg.update({"companion_mode": "companion"})
            companion_again = router._build_voice_system_prompt("Kaylee, what's up?")
            self.assertIn("warm local voice companion", companion_again)

    # 20. Resilient tool extraction, argument aliases, and non-tool 400 history sanitization
    def test_resilient_tool_extraction_aliases_and_strip_tool_messages(self) -> None:
        # Fenced JSON block
        calls1, txt1 = _extract_tool_calls(
            None,
            'Sure!\n```json\n{"name": "save_memory", "arguments": {"content": "User likes tea"}}\n```',
            allowed_tool_names=MEMORY_TOOL_NAMES,
        )
        self.assertEqual(len(calls1), 1)
        self.assertEqual(calls1[0].name, "save_memory")
        self.assertEqual(calls1[0].arguments["content"], "User likes tea")
        self.assertEqual(txt1, "Sure!")

        # Unclosed <tool_call>
        calls2, txt2 = _extract_tool_calls(
            None,
            '<think>planning</think><tool_call>{"name": "list_memories", "arguments": {}}',
            allowed_tool_names=MEMORY_TOOL_NAMES,
        )
        self.assertEqual(len(calls2), 1)
        self.assertEqual(calls2[0].name, "list_memories")
        self.assertEqual(txt2, "")

        # <function=...> tag
        calls3, txt3 = _extract_tool_calls(
            None,
            '<function=save_memory>{"content": "User works remotely"}</function>',
            allowed_tool_names=MEMORY_TOOL_NAMES,
        )
        self.assertEqual(len(calls3), 1)
        self.assertEqual(calls3[0].name, "save_memory")
        self.assertEqual(calls3[0].arguments["content"], "User works remotely")
        self.assertEqual(txt3, "")

        # Bare JSON object & single-quoted Python dict args
        calls4, txt4 = _extract_tool_calls(
            None,
            '{"name": "search_memories", "parameters": {"query": "coffee"}}',
            allowed_tool_names=MEMORY_TOOL_NAMES,
        )
        self.assertEqual(len(calls4), 1)
        self.assertEqual(calls4[0].name, "search_memories")
        self.assertEqual(calls4[0].arguments["query"], "coffee")
        self.assertEqual(txt4, "")

        parsed_py = _parse_tool_arguments("{'content': 'User likes jazz', 'pinned': True,}")
        self.assertEqual(parsed_py, {"content": "User likes jazz", "pinned": True})

        # Argument aliases and update_memory query fallback
        with tempfile.TemporaryDirectory() as tmpdir:
            store = MemoryStore(path=Path(tmpdir) / "memories.json")
            r_save = execute_memory_tool("save_memory", {"fact": "User drinks matcha daily"}, store)
            self.assertTrue(r_save.ok)
            self.assertEqual(store.count(), 1)

            r_search = execute_memory_tool("search_memories", {"q": "matcha"}, store)
            self.assertTrue(r_search.ok)
            self.assertEqual(r_search.payload["count"], 1)

            r_upd = execute_memory_tool(
                "update_memory",
                {"query": "matcha", "fact": "User drinks iced matcha daily", "pinned": True},
                store,
            )
            self.assertTrue(r_upd.ok)
            self.assertEqual(store.get_memory("mem_1")["content"], "User drinks iced matcha daily")
            self.assertTrue(store.get_memory("mem_1")["pinned"])

        # _strip_tool_messages for non-tool model 400 retry
        stripped = _strip_tool_messages([
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Remember I like tea"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "save_memory"}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "save_memory", "content": '{"ok": true}'},
            {"role": "assistant", "content": "Saved that."},
        ])
        self.assertEqual([m["role"] for m in stripped], ["system", "user", "assistant"])

    # 21. Pointer suffix guard against memory statements & atomic multi-turn tool history slicing
    def test_pointer_memory_guard_and_atomic_history_slicing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = ConfigManager(path=tmp / "config.json")
            reg = RegistryStore(path=tmp / "registry.json")
            mem = MemoryStore(path=tmp / "memories.json")

            # Memory phrasing containing "when I say" must NOT bind a voice pointer
            self.assertIsNone(evaluate_decision_tree("Remember that my dog barks whenever I say walk", reg))
            self.assertIsNone(evaluate_decision_tree("Save a memory that my kid laughs when I say peekaboo", reg))
            # Normal pointer binding still works
            ptr_dec = evaluate_decision_tree("Tell me the time when I say buckaboo", reg)
            self.assertIsNotNone(ptr_dec)
            assert ptr_dec is not None
            self.assertEqual(ptr_dec.action, "create_pointer")

            # Fallback extractor strips greeting fragments cleanly
            self.assertEqual(
                _extract_fallback_memory_save(
                    "Yes, remember that my home address is 742 Evergreen Terrace, Springfield, Illinois, 62704. Hey,"
                ),
                (
                    "My home address is 742 Evergreen Terrace, Springfield, Illinois, 62704",
                    "personal",
                    False,
                ),
            )

            # Atomic multi-turn history preserves tool sequences and drops orphaned leading fragments
            router = HybridRouter(
                config=cfg,
                registry=reg,
                llm=LLMClient(cfg),
                cmd_ctx=CommandContext(cfg, reg, memories=mem, dry_run=True),
                memories=mem,
            )
            # Simulate an orphan tool message at deque head after wraparound
            router.history.append({"role": "tool", "tool_call_id": "c0", "name": "list_memories", "content": "{}"})
            router._append_history(
                "Remember I like espresso",
                "Got it, saved your espresso preference.",
                tool_calls=[
                    {
                        "id": "c1",
                        "name": "save_memory",
                        "arguments": {"content": "User likes espresso", "category": "preference"},
                        "ok": True,
                        "payload": {"ok": True, "memory": {"id": "mem_1", "content": "User likes espresso"}},
                    }
                ],
            )
            router._append_history("How's it going?", "Doing great!")

            selected = router._select_chat_history("Tell me more")
            self.assertEqual(selected[0]["role"], "user")
            self.assertEqual([m["role"] for m in selected], ["user", "assistant", "tool", "assistant", "user", "assistant"])
            self.assertIn("tool_calls", selected[1])

    # 22. Spectral VAD rejects microphone static & 60 Hz hum without deadlocking while capturing voiced speech smoothly
    def test_spectral_vad_rejects_static_and_hum_without_deadlock(self) -> None:
        rng = np.random.default_rng(123)
        t_noise = np.arange(SAMPLE_RATE * 4, dtype=np.float32) / SAMPLE_RATE
        white_static = rng.normal(0.0, 0.025, len(t_noise)).astype(np.float32)
        hum_noise = (0.035 * np.sin(2 * np.pi * 60.0 * t_noise) + rng.normal(0.0, 0.008, len(t_noise))).astype(np.float32)

        # Legacy VAD false-triggers or locks up on white static (RMS 0.025 > 0.015)
        legacy_vad = VoiceActivityDetector(AudioSTTConfig.from_config_dict({}, legacy_mode=True))
        for idx in range(len(white_static) // FRAME_SAMPLES):
            legacy_vad.process_frame(white_static[idx * FRAME_SAMPLES : (idx + 1) * FRAME_SAMPLES])
        self.assertTrue(legacy_vad._in_speech)

        # New Spectral VAD stays idle across white static and 60 Hz hum (0 triggers, no deadlock)
        for clip in (white_static, hum_noise):
            vad = VoiceActivityDetector(AudioSTTConfig.from_config_dict({}))
            triggers = 0
            for idx in range(len(clip) // FRAME_SAMPLES):
                res = vad.process_frame(clip[idx * FRAME_SAMPLES : (idx + 1) * FRAME_SAMPLES])
                if res.utterance_audio is not None:
                    triggers += 1
            self.assertEqual(triggers, 0)
            self.assertFalse(vad._in_speech)

        # Synthetic voiced speech (with brief mid-sentence 350ms pause) surrounded by static emits 1 smooth chunk
        t_sp = np.arange(int(SAMPLE_RATE * 4.5), dtype=np.float32) / SAMPLE_RATE
        voice = np.zeros_like(t_sp)
        for h in range(1, 20):
            f0 = 130.0 * h
            amp = 0.05 * (np.exp(-((f0 - 550) / 200) ** 2) + 0.7 * np.exp(-((f0 - 1600) / 300) ** 2))
            voice += (amp * np.sin(2 * np.pi * f0 * t_sp)).astype(np.float32)
        # Active segments: 0.6..1.5s, 350ms natural pause, 1.85..2.9s, then trailing quiet
        env = (((t_sp >= 0.60) & (t_sp <= 1.50)) | ((t_sp >= 1.85) & (t_sp <= 2.90))).astype(np.float32)
        mixed = voice * env + rng.normal(0.0, 0.010, len(t_sp)).astype(np.float32)

        vad_speech = VoiceActivityDetector(AudioSTTConfig.from_config_dict({}))
        chunks: list[np.ndarray] = []
        for idx in range(len(mixed) // FRAME_SAMPLES):
            res = vad_speech.process_frame(mixed[idx * FRAME_SAMPLES : (idx + 1) * FRAME_SAMPLES])
            if res.utterance_audio is not None:
                chunks.append(res.utterance_audio)
        self.assertEqual(len(chunks), 1, f"Expected 1 smooth utterance across 350ms pause, got {len(chunks)}")
        self.assertGreater(len(chunks[0]), int(SAMPLE_RATE * 1.8))

    # 23. Audio DSP high-pass filter, stationary noise reduction, and ambient calibration
    def test_audio_dsp_highpass_noise_reduction_and_calibration(self) -> None:
        rng = np.random.default_rng(99)
        t = np.arange(SAMPLE_RATE * 2, dtype=np.float32) / SAMPLE_RATE
        hum = (0.08 * np.sin(2 * np.pi * 60.0 * t)).astype(np.float32)
        tone_1k = (0.05 * np.sin(2 * np.pi * 1000.0 * t)).astype(np.float32)

        hp_out = highpass_filter_audio(hum + tone_1k, cutoff_hz=90)
        hum_only_out = highpass_filter_audio(hum, cutoff_hz=90)
        self.assertLess(float(np.sqrt(np.mean(hum_only_out * hum_only_out))), 0.005)
        self.assertGreater(float(np.sqrt(np.mean(hp_out * hp_out))), 0.030)

        # Stationary noise reduction lowers static floor while keeping voiced formants intact
        static = rng.normal(0.0, 0.025, len(t)).astype(np.float32)
        cal = measure_ambient_noise(static, highpass_hz=85)
        self.assertGreater(cal["median_flatness"], 0.45)
        self.assertGreaterEqual(cal["recommended_patch"]["stt_vad_threshold"], 0.020)

        reduced_static = reduce_stationary_noise(static, noise_psd=cal["noise_psd"], strength=0.75)
        rms_before = float(np.sqrt(np.mean(static * static)))
        rms_after = float(np.sqrt(np.mean(reduced_static * reduced_static)))
        self.assertLess(rms_after, rms_before * 0.55)

    # 24. Anti-hallucination filtering rejects static 'Hey,' while keeping genuine speech
    def test_stt_anti_hallucination_and_confidence_gating(self) -> None:
        cfg = STTConfig.from_config_dict({})
        static_stats = {"median_flatness": 0.56, "speech_rms": 0.011, "estimated_snr_db": 2.5}
        clean_speech_stats = {"median_flatness": 0.14, "speech_rms": 0.048, "estimated_snr_db": 18.0}

        for phantom in ("Hey,", "Hey.", "Hey, hey, hey", "Thanks for watching.", "you you you", "Silence"):
            kept, reason = filter_whisper_hallucination(phantom, 0.55, static_stats, cfg)
            self.assertEqual(kept, "", f"Expected phantom {phantom!r} rejected, got {kept!r}")
            self.assertNotEqual(reason, "")

        # Low-confidence output is rejected even on clean-ish audio
        kept_low, reason_low = filter_whisper_hallucination("Set a timer", 0.25, clean_speech_stats, cfg)
        self.assertEqual(kept_low, "")
        self.assertEqual(reason_low, "low_confidence")

        # Clear, high-confidence short greeting and normal sentences pass cleanly
        kept_hey, _ = filter_whisper_hallucination("Hey!", 0.85, clean_speech_stats, cfg)
        self.assertEqual(kept_hey, "Hey!")
        kept_cmd, _ = filter_whisper_hallucination("Callie, what time is it?", 0.82, clean_speech_stats, cfg)
        self.assertEqual(kept_cmd, "Callie, what time is it?")

    # 25. Shared benchmark engine + daemon calibration/benchmark RPCs & config clamping
    async def test_stt_benchmark_engine_and_daemon_rpcs(self) -> None:
        self.assertAlmostEqual(compute_wer("Callie what time is it", "Callie, what time is it?"), 0.0)
        self.assertGreater(compute_wer("set a timer for five minutes", "set a timer"), 0.3)
        self.assertAlmostEqual(compute_cer("hello", "hello"), 0.0)

        # Config clamping & preset detection
        r_upd = await asyncio.to_thread(
            self._rpc,
            {
                "cmd": "UPDATE_CONFIG",
                "patch": {
                    "stt_vad_threshold": 0.99,
                    "stt_onset_ms": 10,
                    "stt_silence_end_ms": 5000,
                    "stt_beam_size": 9,
                },
            },
        )
        self.assertTrue(r_upd["ok"])
        self.assertAlmostEqual(r_upd["config"]["stt_vad_threshold"], 0.150, places=3)
        self.assertEqual(r_upd["config"]["stt_onset_ms"], 40)
        self.assertEqual(r_upd["config"]["stt_silence_end_ms"], 2000)
        self.assertEqual(r_upd["config"]["stt_beam_size"], 5)

        # Apply Balanced preset cleanly
        bal = next(p for p in STT_PRESETS if p["id"] == "balanced")
        await asyncio.to_thread(self._rpc, {"cmd": "UPDATE_CONFIG", "patch": bal["config"]})
        self.assertEqual(detect_matching_preset(self.cfg_mgr.get()), "balanced")

        # Write synthetic WAV takes into daemon benchmark_dir and verify WAV round-trip + BENCHMARK_RUN RPC
        rng = np.random.default_rng(55)
        t_sil = np.arange(SAMPLE_RATE * 3, dtype=np.float32) / SAMPLE_RATE
        sil_wav = rng.normal(0.0, 0.022, len(t_sil)).astype(np.float32)
        save_pcm_wav(clip_path_for_step("silence_baseline", self.daemon.benchmark_dir), sil_wav)
        loaded_sil, sr_sil = load_pcm_wav(clip_path_for_step("silence_baseline", self.daemon.benchmark_dir))
        self.assertEqual(sr_sil, SAMPLE_RATE)
        self.assertEqual(len(loaded_sil), len(sil_wav))

        t_sp = np.arange(int(SAMPLE_RATE * 2.5), dtype=np.float32) / SAMPLE_RATE
        voice = np.zeros_like(t_sp)
        for h in range(1, 18):
            f0 = 140.0 * h
            amp = 0.05 * (np.exp(-((f0 - 550) / 200) ** 2) + 0.7 * np.exp(-((f0 - 1600) / 300) ** 2))
            voice += (amp * np.sin(2 * np.pi * f0 * t_sp)).astype(np.float32)
        env = ((t_sp >= 0.35) & (t_sp <= 1.85)).astype(np.float32)
        sp_wav = voice * env + rng.normal(0.0, 0.008, len(t_sp)).astype(np.float32)
        save_pcm_wav(clip_path_for_step("wake_time", self.daemon.benchmark_dir), sp_wav)

        class _MockBenchSTT:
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
                stats = analyze_audio_clip(audio_f32, noise_floor=noise_floor)
                if stats["median_flatness"] > 0.40:
                    raw = "Hey,"
                    conf = 0.25
                else:
                    raw = "Callie, what time is it right now?"
                    conf = 0.90 if cfg.beam_size >= 2 else 0.86
                if cfg.legacy_mode:
                    return STTResult(text=raw, raw_text=raw, confidence=conf, latency_ms=110.0, audio_stats=stats)
                kept, reason = filter_whisper_hallucination(raw, conf, stats, cfg)
                return STTResult(text=kept, raw_text=raw, confidence=conf, latency_ms=90.0, rejected_reason=reason, audio_stats=stats)

        self.daemon.stt = _MockBenchSTT()  # type: ignore[assignment]

        st_res = await asyncio.to_thread(self._rpc, {"cmd": "BENCHMARK_STATUS"})
        self.assertTrue(st_res["ok"])
        self.assertTrue(st_res["session"]["silence_baseline"]["recorded"])
        self.assertTrue(st_res["session"]["wake_time"]["recorded"])

        run_res = await asyncio.to_thread(self._rpc, {"cmd": "BENCHMARK_RUN"})
        self.assertTrue(run_res["ok"], run_res)
        report = run_res["report"]
        self.assertTrue(self.daemon.benchmark_report_path.exists())
        by_id = {r["preset_id"]: r for r in report["results"]}
        self.assertEqual(by_id["legacy"]["silence_hallucinations"], ["Hey,"])
        self.assertEqual(by_id["balanced"]["silence_false_triggers"], 0)
        self.assertEqual(by_id["balanced"]["silence_hallucinations"], [])
        self.assertGreater(by_id["balanced"]["overall_score"], by_id["legacy"]["overall_score"])

        # Clear takes deletes WAVs and saved report
        clr_res = await asyncio.to_thread(self._rpc, {"cmd": "BENCHMARK_CLEAR"})
        self.assertTrue(clr_res["ok"])
        self.assertEqual(clr_res["removed"], 2)
        self.assertFalse(clr_res["session"]["silence_baseline"]["recorded"])

    # 26. Voice routing to Voice Recognition settings tab & Settings window construction
    async def test_open_stt_settings_routing_and_ui_init(self) -> None:
        opened: list[str] = []
        self.daemon.cmd_ctx.open_ui_callback = lambda v: opened.append(v)
        await self.daemon.set_call_state("connected")
        res = await self.daemon.process_utterance("Open voice recognition settings", bypass_wake=True, speak=False)
        self.assertEqual(res["tier"], "tree")
        self.assertEqual(opened, ["stt"])

        self.assertTrue(
            self.daemon.router._validate_setting_update("open_ui", "stt", "open voice recognition settings")
        )
        # Verify BENCHMARK_PROMPTS invariant & headless CommandsSettingsWindow import/build if display available
        self.assertEqual(BENCHMARK_PROMPTS[0]["kind"], "silence")
        self.assertEqual(sum(1 for p in BENCHMARK_PROMPTS if p["kind"] == "sentence"), 5)
        if Gdk.Display.get_default() is not None:
            win = CommandsSettingsWindow(CallieIPCClient(), initial_tab="stt")
            win._apply_config(self.cfg_mgr.get())
            self.assertEqual(win._stack.get_visible_child_name(), "stt")
            win.destroy()

    # 27. Wake word misspelling variants, trailing vocative Tier 0 routing, Space-to-Send, anti-debate prompt & STT fixes
    async def test_wake_misspellings_vocative_space_to_send_and_stt_optimization(self) -> None:
        # 1) Leading wake variants & multi-word filler prefixes
        for variant in (
            "Kaylee", "Kailey", "Kayley", "Kaylie",
            "Collie", "Colly", "Colley", "Kollie", "Cowley",
            "Cally", "Kaly", "Cali", "Kali", "Kelly",
            "Kaylee's", "Collie's",
        ):
            m_bare = detect_wake(variant)
            self.assertTrue(m_bare.matched, f"Expected wake on {variant!r}")
            self.assertEqual(m_bare.remainder, "")

            m_cmd = detect_wake(f"{variant}, what's the time?")
            self.assertTrue(m_cmd.matched, f"Expected wake+cmd on {variant!r}")
            self.assertEqual(m_cmd.remainder, "what's the time?")

        m_two1 = detect_wake("Hey there, Kaylee, what's the time?")
        self.assertTrue(m_two1.matched)
        self.assertEqual(m_two1.wake_token, "kaylee")
        self.assertEqual(m_two1.remainder, "what's the time?")

        m_two2 = detect_wake("Um, Collie, set a timer for 5 minutes")
        self.assertTrue(m_two2.matched)
        self.assertEqual(m_two2.wake_token, "collie")
        self.assertEqual(m_two2.remainder, "set a timer for 5 minutes")

        for non_wake in (
            "call me tomorrow",
            "really good idea",
            "daily summary",
            "what's the time",
            "border collie",
            "callin back",
            "sally said hi",
        ):
            self.assertFalse(detect_wake(non_wake).matched, f"Unexpected wake on {non_wake!r}")

        # 2) Trailing vocative Tier 0 routing & safety against false positives
        await self.daemon.set_call_state("connected")
        r_time = await self.daemon.process_utterance("What's the time, Kaylee?", bypass_wake=True, speak=False)
        self.assertEqual(r_time["tier"], "tree")
        self.assertIn(":", r_time["spoken_text"])

        r_sleep = await self.daemon.process_utterance("Go to sleep, Collie.", bypass_wake=True, speak=False)
        self.assertEqual(r_sleep["tier"], "tree")
        self.assertEqual(self.daemon.call_state, "sleep")

        for safe_phrase in (
            "Remember my friend, Kelly.",
            "I have a border collie.",
            "What happens when I say Kaylee?",
            "Tell me about Kali Linux",
        ):
            self.assertEqual(strip_trailing_vocative_wake(safe_phrase), safe_phrase)
            self.assertIsNone(evaluate_decision_tree(safe_phrase, self.reg_store))

        # 3) Space-to-Send multi-chunk wake stripping & bare wake commit
        await self.daemon.set_call_state("connected")
        self.cfg_mgr.update({"space_to_send": True})
        await self.daemon.process_utterance("Hey", source="mic", bypass_wake=False, speak=False)
        await self.daemon.process_utterance("Kaylee, what's the time?", source="mic", bypass_wake=False, speak=False)
        self.assertEqual(self.daemon.get_pending_voice_draft(), "Hey Kaylee, what's the time?")
        r_commit = await asyncio.to_thread(self._rpc, {"cmd": "COMMIT_VOICE_DRAFT", "speak": False})
        self.assertTrue(r_commit["ok"])
        self.assertEqual(r_commit["tier"], "tree")
        self.assertIn(":", r_commit["spoken_text"])

        # Bare wake phrase staged across chunks (or directly) refreshes wake without invoking LLM
        await self.daemon.process_utterance("Hey", source="mic", bypass_wake=False, speak=False)
        await self.daemon.process_utterance("Collie", source="mic", bypass_wake=False, speak=False)
        r_wake_commit = await asyncio.to_thread(self._rpc, {"cmd": "COMMIT_VOICE_DRAFT", "speak": False})
        self.assertTrue(r_wake_commit["ok"])
        self.assertTrue(r_wake_commit.get("woke"))
        self.assertNotIn("tier", r_wake_commit)

        self.daemon._pending_voice_chunks = ["Collie"]
        r_bare_commit = await asyncio.to_thread(self._rpc, {"cmd": "COMMIT_VOICE_DRAFT", "speak": False})
        self.assertTrue(r_bare_commit["ok"])
        self.assertTrue(r_bare_commit.get("woke"))
        self.assertNotIn("tier", r_bare_commit)
        self.cfg_mgr.update({"space_to_send": False})

        # 4) Anti-debate system prompt & pointer blocklist
        sys_prompt = self.daemon.router._build_voice_system_prompt("Kaylee, what's up?")
        self.assertIn("Kaylee", sys_prompt)
        self.assertIn("Collie", sys_prompt)
        self.assertIn("NEVER correct, question, comment on, or debate", sys_prompt)

        for blocked_wake in ("kaylee", "collie"):
            self.assertTrue(is_wake_token(blocked_wake))
            with self.assertRaises(ValueError):
                self.reg_store.set_pointer(blocked_wake, "Say hi")
            self.assertIsNone(
                evaluate_decision_tree(f"Tell me the time when I say {blocked_wake.title()}", self.reg_store)
            )
            self.assertFalse(
                self.daemon.router._validate_model_decision(
                    {"action": "create_pointer", "trigger_phrase": blocked_wake, "instruction": "Say hi"},
                    f"When I say {blocked_wake}, say hi",
                )
            )

        # 5) STT adaptive audio_ctx, DEFAULT_STT_PROMPT & benchmark WER normalization
        self.assertEqual(compute_adaptive_audio_ctx(SAMPLE_RATE * 2), 384)
        self.assertEqual(compute_adaptive_audio_ctx(SAMPLE_RATE * 5), 384)
        self.assertGreater(compute_adaptive_audio_ctx(SAMPLE_RATE * 10), 384)
        self.assertLess(compute_adaptive_audio_ctx(SAMPLE_RATE * 10), 1408)
        self.assertEqual(compute_adaptive_audio_ctx(SAMPLE_RATE * 18), 0)

        self.assertIn("Callie", DEFAULT_STT_PROMPT)
        self.assertNotIn("Kaly", DEFAULT_STT_PROMPT)
        self.assertIn("Callie", self.daemon._build_stt_prompt())
        self.assertNotIn("Kaly", self.daemon._build_stt_prompt())

        self.assertAlmostEqual(
            compute_wer(
                "Switch the volume down by fifteen percent and pause the music.",
                "Switch the volume down by 15% and pause the music.",
            ),
            0.0,
        )
        self.assertAlmostEqual(
            compute_wer(
                "Set a timer for two and a half minutes for coffee.",
                "Set a timer for 2.5 minutes for coffee.",
            ),
            0.0,
        )
        self.assertGreater(
            compute_wer(
                "Callie, what time is it right now?",
                "Kelly, what time is it right now?",
            ),
            0.1,
        )

    async def test_profile_name_and_task_list(self) -> None:
        await self.daemon.set_call_state("connected")
        opening = [item for item in self.daemon._transcript_history if item.get("meta") == "Opening"]
        self.assertEqual(len(opening), 1)
        self.assertIn("What should I call you?", opening[0]["text"])
        self.assertNotIn("Nothing is on the list", opening[0]["text"])

        async def fake_route(text: str, allow_pointer_lookup: bool = True) -> RouteResult:
            del text, allow_pointer_lookup
            return RouteResult("Hello from the model.", "Hello from the model.", "decision+llm", "LLM", 1.0)

        real_route = self.daemon.router.route
        self.daemon.router.route = fake_route  # type: ignore[method-assign]
        hello = await self.daemon.process_utterance("hello", bypass_wake=True, speak=False)
        self.assertEqual(hello["spoken_text"], "Hello from the model.")
        self.assertEqual(self.daemon.desk.user_name(), "")
        self.daemon.router.route = real_route  # type: ignore[method-assign]

        named = await self.daemon.process_utterance("Nate", bypass_wake=True, speak=False)
        self.assertEqual(named["tier"], "profile")
        self.assertEqual(self.daemon.desk.user_name(), "Nate")
        self.assertEqual(named["spoken_text"], "I'll call you Nate.")
        self.assertNotIn("Nothing is on the list", named["spoken_text"])

        added = await self.daemon.process_utterance("remind me to buy milk", bypass_wake=True, speak=False)
        self.assertIn("Added for you: Buy milk.", added["spoken_text"])
        self.assertEqual(self.daemon.desk.list_tasks()[0]["assignee"], "user")

        agent = await self.daemon.process_utterance("you need to check the mail", bypass_wake=True, speak=False)
        self.assertIn("Added for me, Callie: Check the mail.", agent["spoken_text"])
        self.assertEqual(self.daemon.desk.list_tasks(assignee="agent")[0]["assignee"], "agent")

        other = await self.daemon.process_utterance("remind Sam to call the school", bypass_wake=True, speak=False)
        self.assertIn("Added for Sam: Call the school.", other["spoken_text"])
        self.assertEqual(self.daemon.desk.list_tasks(assignee="Sam")[0]["assignee"], "Sam")

        listed = await self.daemon.process_utterance("what's on the list", bypass_wake=True, speak=False)
        self.assertIn("You: Buy milk.", listed["spoken_text"])
        self.assertIn("Me, Callie: Check the mail.", listed["spoken_text"])
        self.assertIn("Sam: Call the school.", listed["spoken_text"])

        done = await self.daemon.process_utterance("mark buy milk done", bypass_wake=True, speak=False)
        self.assertIn("Done. You: Buy milk.", done["spoken_text"])
        self.assertTrue(any(task["title"] == "Buy milk" and task["done"] for task in self.daemon.desk.list_tasks()))

        removed = await self.daemon.process_utterance(
            "delete the task check the mail", bypass_wake=True, speak=False
        )
        self.assertIn("Removed Me, Callie: Check the mail.", removed["spoken_text"])
        self.assertEqual(self.daemon.desk.list_tasks(assignee="agent"), [])

        self.daemon.router.route = fake_route  # type: ignore[method-assign]
        fine = await self.daemon.process_utterance("I'm fine", bypass_wake=True, speak=False)
        self.assertEqual(fine["spoken_text"], "Hello from the model.")
        self.assertEqual(self.daemon.desk.user_name(), "Nate")

        openings_before = sum(1 for item in self.daemon._transcript_history if item.get("meta") == "Opening")
        await self.daemon.set_call_state("sleep", reason="manual")
        await self.daemon.set_call_state("connected", reason="wake")
        self.assertEqual(
            sum(1 for item in self.daemon._transcript_history if item.get("meta") == "Opening"),
            openings_before,
        )
        await self.daemon.set_call_state("disconnected")
        await self.daemon.set_call_state("connected", reason="manual")
        openings = [item for item in self.daemon._transcript_history if item.get("meta") == "Opening"]
        self.assertEqual(len(openings), openings_before + 1)
        self.assertEqual(openings[-1]["text"], "Hi Nate.")
        self.assertNotIn("Sam: Call the school.", openings[-1]["text"])
        self.assertNotIn("open task", openings[-1]["text"].lower())

        prompt = self.daemon.router._build_compact_voice_system_prompt("hello there")
        self.assertIn("The user's name is Nate.", prompt)
        self.assertIn("Sam: Call the school.", prompt)

    def test_task_phrases_reject_a_claim_that_nothing_was_written(self) -> None:
        added = resolve_builtin_command("Add to my tasks to look for land and text.")
        assert added is not None
        self.assertEqual(added[0], "tasks.add")
        self.assertEqual(added[1], {"title": "Look for land and text", "assignee": "user"})

        research = resolve_builtin_command(
            "Add to my tasks to research powerful computers for artificial intelligence."
        )
        assert research is not None
        self.assertEqual(
            research[1]["title"],
            "Research powerful computers for artificial intelligence",
        )
        onto = resolve_builtin_command("add buy milk to my tasks")
        assert onto is not None
        self.assertEqual(onto[1]["title"], "Buy milk")
        put = resolve_builtin_command("put call the school on my to-do list")
        assert put is not None
        self.assertEqual(put[1]["title"], "Call the school")
        bare = resolve_builtin_command("can you add a task to check the mail")
        assert bare is not None
        self.assertEqual(bare[1]["title"], "Check the mail")
        self.assertIsNone(resolve_builtin_command("add that to my tasks"))

        self.assertTrue(reply_claims_task_change(
            "Okay, I have added looking for land and text to your list of things to do, Nate."
        ))
        self.assertTrue(reply_claims_task_change("I'll add that to your tasks."))
        self.assertFalse(reply_claims_task_change(
            "I cannot add tasks because no one has asked me for help yet, Nate."
        ))
        self.assertFalse(reply_claims_task_change("I didn't change the list."))

    def test_starting_a_task_marks_only_that_one_in_progress(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "desk.json"
            desk = DeskStore(path=path)
            first = desk.add_task("Check the mail", "agent")
            second = desk.add_task("Buy milk", "user")
            started = desk.start_task(first["id"])
            assert started is not None
            self.assertTrue(started["in_progress"])
            self.assertFalse(started["done"])
            self.assertEqual(desk.work_utterance(started), "Work on this task: Check the mail.")
            self.assertIn("in progress", desk.spoken_task(started))
            self.assertFalse(desk.list_tasks()[1]["in_progress"])

            reloaded = DeskStore(path=path)
            stored = {task["id"]: task for task in reloaded.list_tasks()}
            self.assertTrue(stored[first["id"]]["in_progress"])
            self.assertFalse(stored[second["id"]]["in_progress"])
            self.assertIn("Me, Callie: Check the mail, in progress.", reloaded.prompt_line())

            switched = reloaded.start_task(second["id"])
            assert switched is not None
            stored = {task["id"]: task for task in reloaded.list_tasks()}
            self.assertFalse(stored[first["id"]]["in_progress"])
            self.assertTrue(stored[second["id"]]["in_progress"])

            finished = reloaded.complete_task("Buy milk")
            assert finished is not None
            self.assertTrue(finished["done"])
            self.assertFalse(finished["in_progress"])
            self.assertIsNone(reloaded.start_task("task_999"))

            legacy = path.with_name("legacy.json")
            legacy.write_text(
                json.dumps({
                    "version": 1,
                    "user_name": "",
                    "next_id": 2,
                    "tasks": [{
                        "id": "task_1",
                        "title": "Buy milk",
                        "assignee": "user",
                        "done": True,
                        "in_progress": True,
                        "created_at": 1,
                    }],
                }),
                encoding="utf-8",
            )
            old = DeskStore(path=legacy)
            loaded = old.list_tasks()[0]
            self.assertTrue(loaded["done"])
            self.assertFalse(loaded["in_progress"])

    async def test_start_task_sends_it_to_callie(self) -> None:
        task = self.daemon.desk.add_task("Check the mail", "agent")
        other = self.daemon.desk.add_task("Buy milk", "user")
        sent: list[str] = []

        async def fake_process(
            text: str,
            source: str = "mic",
            bypass_wake: bool = False,
            speak: bool = True,
            force_send: bool = False,
        ) -> dict[str, Any]:
            del source, bypass_wake, speak, force_send
            sent.append(text)
            return {"ok": True, "spoken_text": "On it."}

        self.daemon.process_utterance = fake_process  # type: ignore[method-assign]
        missing = await self.daemon._dispatch_rpc("START_TASK", {})
        self.assertFalse(missing["ok"])
        res = await self.daemon._dispatch_rpc("START_TASK", {"id": task["id"]})
        self.assertTrue(res["ok"])
        self.assertTrue(res["task"]["in_progress"])
        self.assertEqual(sent, ["Work on this task: Check the mail."])
        stored = {item["id"]: item for item in self.daemon.desk.list_tasks()}
        self.assertTrue(stored[task["id"]]["in_progress"])
        self.assertFalse(stored[other["id"]]["in_progress"])
        unknown = await self.daemon._dispatch_rpc("START_TASK", {"id": "task_999"})
        self.assertFalse(unknown["ok"])

    def test_get_recent_counts_backward_and_history_stops_at_the_context_budget(self) -> None:
        one = resolve_builtin_command("get_recent 1")
        assert one is not None
        self.assertEqual(one[0], "callie.recent")
        self.assertEqual(one[1]["index"], 1)
        two = resolve_builtin_command("show recent two")
        assert two is not None
        self.assertEqual(two[1]["index"], 2)
        self.assertIsNone(resolve_builtin_command("get recent results from the lab"))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = ConfigManager(path=tmp / "config.json")
            reg = RegistryStore(path=tmp / "registry.json")
            mem = MemoryStore(path=tmp / "memories.json")
            desk = DeskStore(path=tmp / "desk.json")
            router = HybridRouter(
                config=cfg,
                registry=reg,
                llm=LLMClient(cfg),
                cmd_ctx=CommandContext(cfg, reg, memories=mem, desk=desk, dry_run=True),
                memories=mem,
            )
            router._append_history("remind me to buy milk", "Added for you: Buy milk.")
            router._append_history("what time is it", "It's 3:40 PM.")
            self.assertIn("It's 3:40 PM.", router.recent_message(1))
            self.assertIn("what time is it", router.recent_message(2).lower())
            self.assertIn("remind me to buy milk", router.recent_message(4).lower())
            self.assertIn("only have 4", router.recent_message(5))

            models = cfg.get()["models"]
            for model in models:
                if model.get("id") == cfg.get_value("active_model_id"):
                    model["num_ctx"] = 1600
            cfg.update({"models": models})
            router._append_history("A" * 900, "B" * 900)
            router._append_history("newest user", "newest reply")
            selected = router._select_chat_history("hello there")
            blob = " ".join(str(msg.get("content") or "") for msg in selected)
            self.assertIn("newest user", blob)
            self.assertNotIn("A" * 40, blob)

    async def test_spoken_task_add_and_get_recent_do_not_invent_a_write(self) -> None:
        await self.daemon.set_call_state("connected")
        added = await self.daemon.process_utterance(
            "Add to my tasks to look for land and text.",
            bypass_wake=True,
            speak=False,
        )
        self.assertIn("Added for you: Look for land and text.", added["spoken_text"])
        self.assertEqual(
            [task["title"] for task in self.daemon.desk.list_tasks()],
            ["Look for land and text"],
        )
        earlier = await self.daemon.process_utterance("get recent 2", bypass_wake=True, speak=False)
        self.assertEqual(earlier["tier"], "tree")
        self.assertIn("look for land and text", earlier["spoken_text"].lower())

        mock_state = _MockOpenAIState()
        mock_state.chat_overrides = [
            "Okay, I have added looking for land and text to your list of things to do, Nate.",
        ]
        srv, base_url = _start_mock_ollama_server(mock_state)
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                cfg = ConfigManager(path=tmp / "config.json")
                cfg.upsert_provider({
                    "id": "ollama",
                    "name": "Mock Ollama",
                    "kind": "ollama",
                    "base_url": base_url,
                    "api_key": "",
                })
                cfg.set_active_model("ollama:qwen3.5:4b")
                reg = RegistryStore(path=tmp / "registry.json")
                mem = MemoryStore(path=tmp / "memories.json")
                desk = DeskStore(path=tmp / "desk.json")
                router = HybridRouter(
                    config=cfg,
                    registry=reg,
                    llm=LLMClient(cfg),
                    cmd_ctx=CommandContext(cfg, reg, memories=mem, desk=desk, dry_run=True),
                    memories=mem,
                )
                lied = await router.route("How was the garden this morning")
                self.assertEqual(lied.spoken_text, "I didn't change the list.")
                self.assertEqual(desk.list_tasks(), [])
                self.assertTrue(lied.desk_changed is False)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()

"""LAN web chat: HTTP and HTTPS on one port, phone audio in, spoken audio out."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import shutil
import ssl
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from callie.audio import AudioSTTConfig
from callie.config import ConfigManager
from callie.daemon import CallieDaemon
from callie.earcons import EarconPlayer
from callie.registry import RegistryStore
from callie.stt import STTResult
from callie.tts import CallieTTSEngine
from callie.web import (
    PhoneSegmenter,
    WebCompanion,
    ensure_tls_certificate,
    lan_ipv4_addresses,
    render_page,
    wav_duration_seconds,
)

_LEGACY_VAD = AudioSTTConfig(
    legacy_mode=True,
    vad_threshold=0.015,
    vad_multiplier=2.6,
    onset_ms=60,
    silence_end_ms=480,
    highpass_hz=0,
    noise_reduction=False,
    noise_reduction_strength=0.0,
    spectral_vad=False,
)


class FakeDaemon:
    def __init__(self) -> None:
        self.events: list[tuple] = []
        self.call_state = "sleep"
        self.processing_state = "idle"
        self.enable_tts = True
        self.tts = type("Tts", (), {"is_speaking": False})()
        self._transcript_history = [
            {"id": "t1", "role": "output", "text": "Hi.", "meta": "Opening", "timestamp": "12:00:00"},
        ]

    def get_status_snapshot(self) -> dict:
        return {
            "call_state": self.call_state,
            "processing_state": self.processing_state,
            "listen_mode": "live",
            "active_voice_label": "Callie",
            "active_model_label": "Balanced",
            "user_name": "Nate",
            "sleep_remaining_sec": None,
            "secret": "nope",
        }

    async def process_utterance(
        self,
        text: str,
        source: str = "mic",
        bypass_wake: bool = False,
        speak: bool = True,
        force_send: bool = False,
    ) -> dict:
        self.events.append(("utt", text, source, bypass_wake, force_send, speak))
        return {"ok": True}

    async def set_call_state(self, state: str, reason: str = "manual") -> dict:
        self.call_state = state
        self.events.append(("state", state, reason))
        return self.get_status_snapshot()

    async def ingest_remote_utterance(self, audio: np.ndarray) -> None:
        self.events.append(("mic", int(audio.size)))


def _client_frame(opcode: int, payload: bytes) -> bytes:
    mask = os.urandom(4)
    size = len(payload)
    head = bytearray([0x80 | opcode])
    if size < 126:
        head.append(0x80 | size)
    elif size < 65536:
        head.append(0x80 | 126)
        head.extend(size.to_bytes(2, "big"))
    else:
        head.append(0x80 | 127)
        head.extend(size.to_bytes(8, "big"))
    masked = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
    return bytes(head) + mask + masked


class _Frames:
    def __init__(self, reader: asyncio.StreamReader, initial: bytes = b"") -> None:
        self.reader = reader
        self.buf = bytearray(initial)

    async def _exact(self, size: int) -> bytes:
        while len(self.buf) < size:
            chunk = await asyncio.wait_for(self.reader.read(max(4096, size - len(self.buf))), 3)
            if not chunk:
                raise EOFError(f"socket closed with {len(self.buf)} of {size} bytes")
            self.buf.extend(chunk)
        out = bytes(self.buf[:size])
        del self.buf[:size]
        return out

    async def read_frame(self) -> tuple[int, bytes]:
        header = await self._exact(2)
        opcode = header[0] & 0x0F
        length = header[1] & 0x7F
        if length == 126:
            length = int.from_bytes(await self._exact(2), "big")
        elif length == 127:
            length = int.from_bytes(await self._exact(8), "big")
        payload = await self._exact(length) if length else b""
        return opcode, payload


def _pcm_phrase() -> bytes:
    rate = 16000
    ticks = np.arange(int(rate * 0.5))
    tone = (12000 * np.sin(2 * np.pi * 440 * ticks / rate)).astype("<i2")
    silence = np.zeros(int(rate * 0.6), dtype="<i2")
    return np.concatenate((tone, silence)).tobytes()


def _tiny_wav() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x01\x00" * 1600)
    return buf.getvalue()


async def _open_http(port: int, path: str, *, tls: bool = False) -> bytes:
    ssl_ctx = None
    if tls:
        ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ssl_ctx.check_hostname = False
        ssl_ctx.verify_mode = ssl.CERT_NONE
    reader, writer = await asyncio.open_connection("127.0.0.1", port, ssl=ssl_ctx)
    writer.write(
        f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n".encode()
    )
    await writer.drain()
    try:
        data = await asyncio.wait_for(reader.read(), 3)
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass
    return data


async def _open_ws(port: int) -> tuple[asyncio.StreamReader, asyncio.StreamWriter, _Frames]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    writer.write(
        (
            f"GET /ws HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            "\r\n"
        ).encode()
    )
    await writer.drain()
    buf = bytearray()
    while b"\r\n\r\n" not in buf:
        chunk = await asyncio.wait_for(reader.read(4096), 3)
        if not chunk:
            break
        buf.extend(chunk)
    _head, _, rest = bytes(buf).partition(b"\r\n\r\n")
    return reader, writer, _Frames(reader, rest)


class WebPageTests(unittest.TestCase):
    def test_page_is_a_phone_chat(self) -> None:
        page = render_page(tls=True)
        self.assertIn("Callie", page)
        self.assertIn("Message Callie", page)
        self.assertIn("const tlsReady = true", page)
        self.assertNotIn("api_key", page)
        plain = render_page(tls=False)
        self.assertIn("const tlsReady = false", plain)

    def test_wav_duration(self) -> None:
        self.assertAlmostEqual(wav_duration_seconds(_tiny_wav()), 0.1, places=3)
        self.assertEqual(wav_duration_seconds(b"not a wav"), 0.0)

    def test_lan_addresses_skip_loopback(self) -> None:
        for ip in lan_ipv4_addresses():
            self.assertFalse(ip.startswith("127."))

    def test_segmenter_emits_one_phrase_and_drops_echo(self) -> None:
        segmenter = PhoneSegmenter(_LEGACY_VAD)
        self.assertEqual(segmenter.push(_pcm_phrase(), gated=True), [])
        heard = segmenter.push(_pcm_phrase(), gated=False)
        self.assertEqual(len(heard), 1)
        self.assertGreater(heard[0].size, 16000 * 0.25)

    def test_tts_and_earcon_hand_the_waveform_to_the_phone(self) -> None:
        engine = CallieTTSEngine()
        heard: list[bytes] = []
        engine.on_wav = heard.append
        engine.synthesize_wav_bytes = lambda *_args, **_kwargs: b"RIFF-phone"  # type: ignore[method-assign]
        engine._play_wav_blocking = lambda _wav: None  # type: ignore[method-assign]
        engine.speak_blocking("Hello there")
        self.assertEqual(heard, [b"RIFF-phone"])

        with tempfile.TemporaryDirectory() as tmp:
            player = EarconPlayer(cache_dir=Path(tmp))
            chimes: list[bytes] = []
            player.on_wav = chimes.append
            player.play("wake")
        self.assertTrue(chimes and chimes[0].startswith(b"RIFF"))

    def test_certificate_includes_the_lan_address(self) -> None:
        if not shutil.which("openssl"):
            self.skipTest("openssl is not installed")
        with tempfile.TemporaryDirectory() as tmp:
            created = ensure_tls_certificate(Path(tmp), ["192.0.2.10", "not-an-ip"])
            self.assertIsNotNone(created)
            assert created is not None
            cert, key = created
            again = ensure_tls_certificate(Path(tmp), ["192.0.2.10"])
            self.assertEqual(again, (cert, key))
            text = Path(tmp, "lan.sans").read_text(encoding="utf-8")
            self.assertIn("IP:192.0.2.10", text)
            self.assertNotIn("not-an-ip", text)
            self.assertEqual(key.stat().st_mode & 0o077, 0)


class WebServerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.daemon = FakeDaemon()
        self.hub = WebCompanion(
            self.daemon,
            host="127.0.0.1",
            port=0,
            cert_dir=None,
            vad_config=_LEGACY_VAD,
        )
        await self.hub.start()
        self.port = self.hub.bound_port

    async def asyncTearDown(self) -> None:
        await self.hub.stop()

    async def test_http_chat_and_health(self) -> None:
        page = await _open_http(self.port, "/")
        self.assertIn(b"HTTP/1.1 200", page)
        self.assertIn(b"Message Callie", page)
        self.assertNotIn(b"api_key", page)
        worklet = await _open_http(self.port, "/mic-worklet.js")
        self.assertIn(b"callie-mic", worklet)
        health = await _open_http(self.port, "/health")
        self.assertTrue(health.endswith(b"ok\n"))
        missing = await _open_http(self.port, "/memories")
        self.assertIn(b"404", missing)

    async def test_socket_chat_audio_and_call_controls(self) -> None:
        _reader, writer, frames = await _open_ws(self.port)
        opcode, payload = await frames.read_frame()
        hello = json.loads(payload)
        self.assertEqual(opcode, 1)
        self.assertEqual(hello["event"], "hello")
        self.assertEqual(hello["data"]["transcript"][0]["text"], "Hi.")
        self.assertNotIn("secret", hello["data"]["status"])

        writer.write(_client_frame(1, json.dumps({"cmd": "send", "text": "hello"}).encode()))
        writer.write(_client_frame(1, json.dumps({"cmd": "state", "state": "connected"}).encode()))
        await writer.drain()
        for _ in range(50):
            if len(self.daemon.events) >= 2:
                break
            await asyncio.sleep(0.02)
        self.assertIn(("utt", "hello", "text", True, False, True), self.daemon.events)
        self.assertIn(("state", "connected", "manual"), self.daemon.events)

        await self.hub.publish("status", {"secret": "nope"})
        opcode, payload = await frames.read_frame()
        status = json.loads(payload)
        self.assertEqual(status["event"], "status")
        self.assertEqual(status["data"]["call_state"], "connected")
        self.assertNotIn("secret", status["data"])

        wav = _tiny_wav()
        await self.hub.broadcast_wav(wav)
        opcode, payload = await frames.read_frame()
        self.assertEqual(opcode, 2)
        self.assertEqual(payload, wav)
        self.assertGreater(self.hub._gate_until, 0.0)

        self.daemon.tts.is_speaking = True
        writer.write(_client_frame(2, _pcm_phrase()))
        await writer.drain()
        await asyncio.sleep(0.05)
        self.assertFalse(any(event[0] == "mic" for event in self.daemon.events))

        self.daemon.tts.is_speaking = False
        self.hub._gate_until = 0.0
        writer.write(_client_frame(2, _pcm_phrase()))
        await writer.drain()
        for _ in range(50):
            if any(event[0] == "mic" for event in self.daemon.events):
                break
            await asyncio.sleep(0.02)
        mic = [event for event in self.daemon.events if event[0] == "mic"]
        self.assertEqual(len(mic), 1)
        self.assertGreater(mic[0][1], 4000)
        writer.close()
        await writer.wait_closed()


class WebTlsTests(unittest.IsolatedAsyncioTestCase):
    async def test_same_port_speaks_http_and_https(self) -> None:
        if not shutil.which("openssl"):
            self.skipTest("openssl is not installed")
        daemon = FakeDaemon()
        with tempfile.TemporaryDirectory() as tmp:
            hub = WebCompanion(
                daemon,
                host="127.0.0.1",
                port=0,
                cert_dir=Path(tmp),
                vad_config=_LEGACY_VAD,
            )
            await hub.start()
            try:
                self.assertTrue(hub.tls_ready)
                plain = await _open_http(hub.bound_port, "/health")
                self.assertIn(b"ok\n", plain)
                secure = await _open_http(hub.bound_port, "/", tls=True)
                self.assertIn(b"HTTP/1.1 200", secure)
                self.assertIn(b"const tlsReady = true", secure)
            finally:
                await hub.stop()


class PhoneUtteranceTests(unittest.IsolatedAsyncioTestCase):
    async def test_phone_phrase_is_sent_without_pressing_space(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = ConfigManager(path=root / "config.json")
            cfg.update({
                "earcons_enabled": False,
                "listen_mode": "space_to_send",
                "web_enabled": False,
            })
            daemon = CallieDaemon(
                config=cfg,
                registry=RegistryStore(path=root / "registry.json"),
                socket_path=root / "callie.sock",
                enable_audio=False,
                enable_tts=False,
                enable_web=False,
            )
            await daemon.start()
            try:
                daemon.call_state = "connected"

                def _fake(audio: np.ndarray, initial_prompt: str | None = None, **_kwargs: object) -> STTResult:
                    del audio, initial_prompt
                    return STTResult(text="What's the time")

                daemon.stt.transcribe_detailed = _fake  # type: ignore[method-assign]
                await daemon.ingest_remote_utterance(np.ones(16000, dtype=np.float32) * 0.05)
                self.assertFalse(daemon._pending_voice_chunks)
                metas = [str(item.get("meta") or "") for item in daemon._transcript_history]
                texts = [str(item.get("text") or "") for item in daemon._transcript_history]
                self.assertIn("Phone", metas)
                self.assertTrue(any("time" in text.lower() for text in texts))
            finally:
                await daemon.stop()


if __name__ == "__main__":
    unittest.main()

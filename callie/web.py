"""LAN web chat and phone call for Callie.

One TCP port serves both protocols. A browser that opens ``http://<lan-ip>:<port>``
gets the transcript. The same port accepts HTTPS so Android Chrome will allow
the microphone. Spoken audio from the phone is segmented and transcribed here.
Every waveform Callie plays — her voice, a switched voice, and the earcon
chimes — is sent back down the socket for the phone speaker.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import shutil
import socket
import ssl
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from .audio import FRAME_SAMPLES, AudioSTTConfig, VoiceActivityDetector

log = logging.getLogger("callie.web")

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_MAX_HTTP_HEADER = 16384
_MAX_FRAME = 8_000_000
_MAX_CLIENTS = 4
_FORWARD = frozenset({
    "status",
    "transcript_input",
    "transcript_output",
    "transcript_tool",
    "transcript_partial",
    "voice_draft",
})

_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="color-scheme" content="dark">
<meta name="theme-color" content="#14140f">
<title>Callie</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; }
  body {
    min-height: 100dvh;
    display: flex;
    flex-direction: column;
    background: #14140f;
    color: #f4f0e6;
    font: 17px/1.45 system-ui, sans-serif;
  }
  header { padding: calc(12px + env(safe-area-inset-top)) 16px 4px; }
  h1 { margin: 0; font-size: 22px; font-weight: 650; letter-spacing: -0.02em; }
  #sub { margin: 2px 0 0; color: #b7b29f; font-size: 14px; }
  #linkstat { min-height: 1.2em; margin: 4px 16px 0; color: #e2a23a; font-size: 13px; }
  #banner {
    margin: 10px 16px 0;
    padding: 12px 14px;
    background: #2a2618;
    border-radius: 14px;
    color: #f4f0e6;
    font-size: 15px;
  }
  #banner[hidden] { display: none; }
  #banner p { margin: 0 0 8px; }
  #banner a { color: #e2a23a; }
  #err { margin: 8px 16px 0; color: #f0a8a0; font-size: 14px; }
  #err:empty { display: none; }
  #log { flex: 1; overflow: auto; padding: 12px 16px 8px; }
  .row { display: flex; margin: 0 0 10px; }
  .row.you { justify-content: flex-end; }
  .row.tool { justify-content: center; }
  .bubble { max-width: 86%; padding: 10px 12px; border-radius: 16px; white-space: pre-wrap; overflow-wrap: anywhere; }
  .row.callie .bubble { background: #23241c; }
  .row.you .bubble { background: #3a311c; }
  .row.tool .bubble { background: transparent; color: #b7b29f; font-size: 14px; padding: 2px 0; }
  .who { display: block; margin-bottom: 2px; color: #b7b29f; font-size: 12px; letter-spacing: .04em; text-transform: uppercase; }
  .partial { opacity: .72; font-style: italic; }
  #compose, #bar {
    display: flex;
    gap: 8px;
    padding: 8px 12px;
  }
  #bar { padding-bottom: calc(12px + env(safe-area-inset-bottom)); }
  #text {
    flex: 1;
    min-width: 0;
    border: 0;
    border-radius: 999px;
    padding: 12px 14px;
    background: #23241c;
    color: inherit;
    font: inherit;
    font-size: 16px;
  }
  button {
    font: inherit;
    font-size: 16px;
    border: 0;
    border-radius: 999px;
    padding: 12px 16px;
    touch-action: manipulation;
  }
  #send, #call { background: #e2a23a; color: #1a1408; font-weight: 650; }
  #sleep, #end { background: #23241c; color: #f4f0e6; }
  button[hidden] { display: none; }
  #empty { color: #b7b29f; margin: 24px 0; }
</style>
</head>
<body>
<header>
  <h1>Callie</h1>
  <p id="sub">Not on a call</p>
</header>
<p id="linkstat"></p>
<div id="banner" hidden></div>
<p id="err"></p>
<div id="log"></div>
<div id="compose">
  <input id="text" type="text" enterkeyhint="send" autocomplete="off" autocapitalize="sentences" placeholder="Message Callie">
  <button id="send" type="button">Send</button>
</div>
<div id="bar">
  <button id="call" type="button">Call</button>
  <button id="sleep" type="button" hidden>Sleep</button>
  <button id="end" type="button" hidden>End</button>
</div>
<script>
const tlsReady = __TLS__;
const secure = location.protocol === "https:";
let ws = null;
let wsGen = 0;
let micOn = false;
let stream = null;
let audioCtx = null;
let playCtx = null;
let nextAt = 0;
let status = { call_state: "disconnected", processing_state: "idle", active_voice_label: "" };
let items = [];
let partial = "";
const pendingWavs = [];

function secureUrl() {
  return "https://" + location.host + "/";
}
function $(id) { return document.getElementById(id); }
function outputActive() {
  return !!(playCtx && playCtx.currentTime + 0.08 < nextAt);
}
function ensurePlay() {
  if (!playCtx) playCtx = new AudioContext();
  if (playCtx.state === "running") return Promise.resolve();
  return playCtx.resume();
}
function playWav(buffer) {
  if (!playCtx) return;
  playCtx.decodeAudioData(buffer.slice(0)).then((audio) => {
    const src = playCtx.createBufferSource();
    src.buffer = audio;
    src.connect(playCtx.destination);
    const start = Math.max(playCtx.currentTime + 0.03, nextAt);
    src.start(start);
    nextAt = start + audio.duration;
    src.onended = () => render();
    render();
  }).catch(() => {});
}
function queueWav(buffer) {
  if (playCtx && playCtx.state === "running") {
    playWav(buffer);
    return;
  }
  pendingWavs.push(buffer);
  if (pendingWavs.length > 12) pendingWavs.shift();
}
function flushPending() {
  if (!playCtx || playCtx.state !== "running") return;
  const queued = pendingWavs.splice(0, pendingWavs.length);
  for (const buf of queued) playWav(buf);
}
function sendMic(buffer) {
  if (!micOn || outputActive() || !ws || ws.readyState !== 1) return;
  ws.send(buffer);
}
function stopMic() {
  micOn = false;
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    stream = null;
  }
  if (audioCtx) {
    audioCtx.close();
    audioCtx = null;
  }
}
async function attachMic(live) {
  stream = live;
  audioCtx = new AudioContext();
  const src = audioCtx.createMediaStreamSource(live);
  const mute = audioCtx.createGain();
  mute.gain.value = 0;
  try {
    await audioCtx.audioWorklet.addModule("/mic-worklet.js");
    const node = new AudioWorkletNode(audioCtx, "callie-mic");
    node.port.onmessage = (ev) => sendMic(ev.data);
    src.connect(node);
    node.connect(mute);
  } catch (err) {
    const proc = audioCtx.createScriptProcessor(4096, 1, 1);
    let acc = 0;
    let sum = 0;
    let count = 0;
    const step = audioCtx.sampleRate / 16000;
    let batch = new Int16Array(1600);
    let n = 0;
    proc.onaudioprocess = (e) => {
      const ch = e.inputBuffer.getChannelData(0);
      for (let i = 0; i < ch.length; i++) {
        acc += 1;
        sum += ch[i];
        count += 1;
        if (acc < step) continue;
        acc -= step;
        let s = sum / count;
        sum = 0;
        count = 0;
        if (s > 1) s = 1;
        if (s < -1) s = -1;
        batch[n++] = s < 0 ? s * 0x8000 : s * 0x7fff;
        if (n >= batch.length) {
          sendMic(batch.buffer);
          batch = new Int16Array(1600);
          n = 0;
        }
      }
    };
    src.connect(proc);
    proc.connect(mute);
  }
  mute.connect(audioCtx.destination);
  micOn = true;
}
function setupBanner() {
  const banner = $("banner");
  if (secure) {
    banner.hidden = true;
    return;
  }
  banner.hidden = false;
  if (!tlsReady) {
    banner.textContent = "Typing works on this page. The microphone needs HTTPS, and this computer did not create a certificate.";
    return;
  }
  const p = document.createElement("p");
  p.textContent = "Chrome only shares the microphone on the secure page. It will warn that the certificate is new. Tap Advanced, then continue, then allow the microphone.";
  const link = document.createElement("a");
  link.href = secureUrl();
  link.textContent = secureUrl();
  banner.replaceChildren(p, link);
}
function phaseLabel() {
  if (outputActive() || status.processing_state === "speaking") return "Speaking";
  if (status.processing_state === "thinking") return "Thinking";
  if (status.call_state === "disconnected") return "Not on a call";
  if (status.call_state === "sleep") return micOn ? "Asleep — say Callie" : "Asleep";
  if (micOn) return "Listening";
  return "On the call";
}
function render() {
  const voice = status.active_voice_label ? "Voice · " + status.active_voice_label : "";
  $("sub").textContent = phaseLabel() + (voice ? "  ·  " + voice : "");
  const connected = status.call_state === "connected" || status.call_state === "sleep";
  $("sleep").hidden = status.call_state !== "connected";
  $("end").hidden = !connected;
  const call = $("call");
  if (!secure) {
    call.textContent = tlsReady ? "Enable microphone" : "Call";
    call.disabled = !tlsReady;
  } else if (micOn) {
    call.textContent = "Mute";
    call.disabled = false;
  } else if (status.call_state === "sleep") {
    call.textContent = "Listen";
    call.disabled = false;
  } else {
    call.textContent = "Call";
    call.disabled = false;
  }
  const logEl = $("log");
  const stick = logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight < 90;
  logEl.replaceChildren();
  if (!items.length && !partial) {
    const empty = document.createElement("p");
    empty.id = "empty";
    empty.textContent = "What you say and what Callie answers will show up here.";
    logEl.append(empty);
  }
  for (const item of items) {
    const row = document.createElement("div");
    const role = item.role === "input" ? "you" : (item.role === "tool" ? "tool" : "callie");
    row.className = "row " + role;
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    if (role !== "tool") {
      const who = document.createElement("span");
      who.className = "who";
      who.textContent = role === "you" ? "You" : "Callie";
      bubble.append(who);
    }
    bubble.append(document.createTextNode(item.text || ""));
    row.append(bubble);
    logEl.append(row);
  }
  if (partial) {
    const row = document.createElement("div");
    row.className = "row you";
    const bubble = document.createElement("div");
    bubble.className = "bubble partial";
    bubble.textContent = partial;
    row.append(bubble);
    logEl.append(row);
  }
  if (stick) logEl.scrollTop = logEl.scrollHeight;
}
function upsert(item) {
  const id = item && item.id;
  if (item && item.replaces) {
    const idx = items.findIndex((row) => row.id === item.replaces || row.id === id);
    if (idx >= 0) items[idx] = item;
    else items.push(item);
    return;
  }
  if (id) {
    const idx = items.findIndex((row) => row.id === id);
    if (idx >= 0) {
      items[idx] = item;
      return;
    }
  }
  items.push(item);
}
function onEvent(msg) {
  if (!msg || typeof msg !== "object") return;
  if (msg.event === "hello") {
    const data = msg.data || {};
    items = Array.isArray(data.transcript) ? data.transcript.slice() : [];
    status = data.status || status;
    partial = "";
    render();
    return;
  }
  if (msg.event === "status") {
    status = msg.data || status;
    if (status.call_state === "disconnected" && micOn) stopMic();
    render();
    return;
  }
  if (msg.event === "transcript_partial" || msg.event === "voice_draft") {
    partial = (msg.data && msg.data.text) || "";
    render();
    return;
  }
  if (msg.event === "transcript_input" || msg.event === "transcript_output" || msg.event === "transcript_tool") {
    upsert(msg.data || {});
    if (msg.event !== "transcript_input") partial = "";
    render();
  }
}
function connectWs() {
  const gen = ++wsGen;
  const proto = secure ? "wss" : "ws";
  const sock = new WebSocket(proto + "://" + location.host + "/ws");
  sock.binaryType = "arraybuffer";
  ws = sock;
  sock.onopen = () => {
    if (gen === wsGen) $("linkstat").textContent = "";
  };
  sock.onmessage = (ev) => {
    if (gen !== wsGen) return;
    if (typeof ev.data !== "string") {
      queueWav(ev.data);
      return;
    }
    try { onEvent(JSON.parse(ev.data)); } catch (err) {}
  };
  sock.onclose = () => {
    if (gen !== wsGen) return;
    $("linkstat").textContent = "Reconnecting…";
    setTimeout(connectWs, 1200);
  };
}
function sendCmd(obj) {
  if (!ws || ws.readyState !== 1) return;
  ws.send(JSON.stringify(obj));
}
function sendText() {
  const input = $("text");
  const text = input.value.trim();
  if (!text) return;
  ensurePlay().then(flushPending);
  sendCmd({ cmd: "send", text: text });
  input.value = "";
}
$("send").addEventListener("click", sendText);
$("text").addEventListener("keydown", (ev) => {
  if (ev.key === "Enter") {
    ev.preventDefault();
    sendText();
  }
});
$("call").addEventListener("click", () => {
  if (!secure) {
    if (tlsReady) location.assign(secureUrl());
    return;
  }
  if (micOn) {
    stopMic();
    render();
    return;
  }
  $("err").textContent = "";
  const micPromise = navigator.mediaDevices && navigator.mediaDevices.getUserMedia
    ? navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      })
    : Promise.reject(new Error("This browser will not share the microphone."));
  ensurePlay().then(flushPending);
  if (status.call_state === "disconnected") sendCmd({ cmd: "state", state: "connected" });
  micPromise.then((live) => attachMic(live)).then(() => render()).catch((err) => {
    stopMic();
    $("err").textContent = (err && err.name === "NotAllowedError")
      ? "The microphone is blocked. Allow it for this site in Chrome, then tap Call again."
      : "The microphone did not start. Open the secure page and allow the microphone.";
    render();
  });
});
$("sleep").addEventListener("click", () => {
  stopMic();
  sendCmd({ cmd: "state", state: "sleep" });
  render();
});
$("end").addEventListener("click", () => {
  stopMic();
  sendCmd({ cmd: "state", state: "disconnected" });
  render();
});
document.addEventListener("pointerdown", () => {
  ensurePlay().then(flushPending);
}, { passive: true });
setupBanner();
render();
connectWs();
</script>
</body>
</html>
"""

_WORKLET_JS = """
class CallieMic extends AudioWorkletProcessor {
  constructor() {
    super();
    this.step = sampleRate / 16000;
    this.acc = 0;
    this.sum = 0;
    this.count = 0;
    this.batch = new Int16Array(1600);
    this.n = 0;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      this.acc += 1;
      this.sum += ch[i];
      this.count += 1;
      if (this.acc < this.step) continue;
      this.acc -= this.step;
      let s = this.sum / this.count;
      this.sum = 0;
      this.count = 0;
      if (s > 1) s = 1;
      if (s < -1) s = -1;
      this.batch[this.n++] = s < 0 ? s * 0x8000 : s * 0x7fff;
      if (this.n >= this.batch.length) {
        const out = this.batch;
        this.batch = new Int16Array(1600);
        this.n = 0;
        this.port.postMessage(out.buffer, [out.buffer]);
      }
    }
    return true;
  }
}
registerProcessor("callie-mic", CallieMic);
"""


def render_page(*, tls: bool) -> str:
    return _PAGE.replace("__TLS__", "true" if tls else "false")


def lan_ipv4_addresses() -> list[str]:
    """Non-loopback IPv4 addresses on this machine, in a stable order."""
    found: list[str] = []
    seen: set[str] = set()
    try:
        import psutil
    except ImportError:
        psutil = None  # type: ignore[assignment]
    if psutil is not None:
        for addrs in psutil.net_if_addrs().values():
            for addr in addrs:
                if addr.family != socket.AF_INET:
                    continue
                ip = str(addr.address or "")
                if not ip or ip.startswith("127.") or ip in seen:
                    continue
                seen.add(ip)
                found.append(ip)
    if found:
        return found
    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            probe.connect(("192.0.2.1", 9))
            ip = probe.getsockname()[0]
        finally:
            probe.close()
    except OSError:
        return []
    if ip and not str(ip).startswith("127."):
        return [str(ip)]
    return []


def _san_names(ips: list[str]) -> list[str]:
    names = ["DNS:localhost", "IP:127.0.0.1"]
    seen = {"127.0.0.1"}
    for raw in ips:
        ip = str(raw or "").strip()
        try:
            socket.inet_aton(ip)
        except OSError:
            continue
        if ip in seen or ip.startswith("127."):
            continue
        seen.add(ip)
        names.append(f"IP:{ip}")
    return names


def ensure_tls_certificate(directory: Path, ips: list[str]) -> tuple[Path, Path] | None:
    """Create or reuse a self-signed certificate whose names include this machine's LAN addresses."""
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(directory, 0o700)
    except OSError:
        pass
    cert = directory / "lan.crt"
    key = directory / "lan.key"
    marker = directory / "lan.sans"
    wanted = "\n".join(_san_names(ips)) + "\n"
    if cert.is_file() and key.is_file() and marker.is_file() and marker.read_text(encoding="utf-8") == wanted:
        return cert, key
    openssl = shutil.which("openssl")
    if not openssl:
        if cert.is_file() and key.is_file():
            log.warning("openssl is missing; keeping the existing web certificate")
            return cert, key
        log.warning("openssl is missing, so the phone microphone page cannot use HTTPS")
        return None
    tmp_cert = directory / "lan.crt.tmp"
    tmp_key = directory / "lan.key.tmp"
    for path in (tmp_cert, tmp_key):
        try:
            path.unlink()
        except OSError:
            pass
    cmd = [
        openssl, "req", "-x509", "-newkey", "rsa:2048", "-sha256",
        "-days", "825", "-nodes",
        "-keyout", str(tmp_key),
        "-out", str(tmp_cert),
        "-subj", "/CN=Callie",
        "-addext", "subjectAltName=" + ",".join(_san_names(ips)),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        log.warning("Could not create the web certificate: %s", exc)
        if cert.is_file() and key.is_file():
            return cert, key
        return None
    if proc.returncode != 0 or not tmp_cert.is_file() or not tmp_key.is_file():
        detail = (proc.stderr or proc.stdout or "").strip()
        log.warning("Could not create the web certificate: %s", detail[:400])
        if cert.is_file() and key.is_file():
            return cert, key
        return None
    tmp_cert.replace(cert)
    tmp_key.replace(key)
    try:
        os.chmod(key, 0o600)
        os.chmod(cert, 0o644)
    except OSError:
        pass
    marker.write_text(wanted, encoding="utf-8")
    return cert, key


def wav_duration_seconds(data: bytes) -> float:
    """Duration of a PCM WAV, or 0 when the header is not one."""
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return 0.0
    rate = 0
    channels = 1
    width = 2
    data_len = 0
    pos = 12
    limit = min(len(data), 4096)
    while pos + 8 <= limit:
        chunk = data[pos:pos + 4]
        size = int.from_bytes(data[pos + 4:pos + 8], "little")
        body = pos + 8
        if chunk == b"fmt " and size >= 16 and body + 16 <= len(data):
            channels = int.from_bytes(data[body + 2:body + 4], "little") or 1
            rate = int.from_bytes(data[body + 4:body + 8], "little") or 0
            bits = int.from_bytes(data[body + 14:body + 16], "little")
            width = max(1, bits // 8)
        elif chunk == b"data":
            data_len = size
            break
        pos = body + size + (size & 1)
    if rate <= 0 or data_len <= 0:
        return 0.0
    return data_len / float(rate * channels * width)


def public_status(daemon: Any) -> dict[str, Any]:
    snap = daemon.get_status_snapshot() if hasattr(daemon, "get_status_snapshot") else {}
    keys = (
        "call_state",
        "processing_state",
        "listen_mode",
        "active_voice_label",
        "active_model_label",
        "user_name",
        "sleep_remaining_sec",
    )
    return {key: snap.get(key) for key in keys}


def public_transcript(daemon: Any) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for item in list(getattr(daemon, "_transcript_history", ())):
        if not isinstance(item, dict):
            continue
        items.append({
            "id": str(item.get("id") or ""),
            "role": str(item.get("role") or ""),
            "text": str(item.get("text") or ""),
            "meta": str(item.get("meta") or ""),
            "pending": bool(item.get("pending")),
            "timestamp": str(item.get("timestamp") or ""),
        })
    return items


class PhoneSegmenter:
    """Turn phone PCM into the same 20 ms frames the desk microphone uses."""

    def __init__(self, config: AudioSTTConfig | None = None) -> None:
        self.vad = VoiceActivityDetector(config or AudioSTTConfig())
        self._pending = np.empty(0, dtype=np.float32)
        self._open = True

    def push(self, pcm_s16le: bytes, *, gated: bool) -> list[np.ndarray]:
        if gated:
            if self._open:
                self._pending = np.empty(0, dtype=np.float32)
                self.vad.reset_stream(preserve_noise=True)
                self._open = False
            return []
        self._open = True
        if not pcm_s16le:
            return []
        if len(pcm_s16le) % 2:
            pcm_s16le = pcm_s16le[:-1]
        samples = np.frombuffer(pcm_s16le, dtype="<i2").astype(np.float32) * (1.0 / 32768.0)
        if self._pending.size:
            samples = np.concatenate((self._pending, samples))
        found: list[np.ndarray] = []
        offset = 0
        total = int(samples.size)
        while total - offset >= FRAME_SAMPLES:
            frame = samples[offset:offset + FRAME_SAMPLES]
            offset += FRAME_SAMPLES
            result = self.vad.process_frame(frame)
            audio = result.utterance_audio
            if audio is not None and int(audio.size):
                found.append(audio)
        if offset < total:
            self._pending = np.ascontiguousarray(samples[offset:], dtype=np.float32)
        else:
            self._pending = np.empty(0, dtype=np.float32)
        return found


class WebCompanion:
    """HTTP and HTTPS on one port, plus the phone call sockets."""

    def __init__(
        self,
        daemon: Any,
        *,
        host: str = "0.0.0.0",
        port: int = 8787,
        cert_dir: Path | None = None,
        vad_config: AudioSTTConfig | None = None,
    ) -> None:
        self.daemon = daemon
        self.host = host or "0.0.0.0"
        self.port = int(port)
        self.cert_dir = cert_dir
        self.vad_config = vad_config or _vad_config_for(daemon)
        self.clients: set[WebPeer] = set()
        self.ssl_context: ssl.SSLContext | None = None
        self.tls_ready = False
        self.bound_port = int(port)
        self._server: asyncio.AbstractServer | None = None
        self._ping_task: asyncio.Task[None] | None = None
        self._gate_until = 0.0

    def remote_mic_gated(self) -> bool:
        """Ignore the phone mic while Callie is speaking into it."""
        tts = getattr(self.daemon, "tts", None)
        if tts is not None and bool(getattr(tts, "is_speaking", False)):
            return True
        return time.monotonic() < self._gate_until

    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        self.ssl_context = None
        self.tls_ready = False
        if self.cert_dir is not None:
            material = ensure_tls_certificate(self.cert_dir, lan_ipv4_addresses())
            if material is not None:
                cert, key = material
                ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                ctx.minimum_version = ssl.TLSVersion.TLSv1_2
                ctx.load_cert_chain(certfile=str(cert), keyfile=str(key))
                self.ssl_context = ctx
                self.tls_ready = True
        self._server = await loop.create_server(
            lambda: AcceptProtocol(self),
            self.host,
            self.port,
            reuse_address=True,
            start_serving=True,
        )
        sockets = list(self._server.sockets or [])
        if sockets:
            self.bound_port = int(sockets[0].getsockname()[1])
        self._ping_task = asyncio.create_task(self._ping_loop(), name="callie-web-ping")
        self._log_ready()

    async def stop(self) -> None:
        if self._ping_task is not None:
            self._ping_task.cancel()
            try:
                await self._ping_task
            except asyncio.CancelledError:
                pass
            self._ping_task = None
        peers = list(self.clients)
        tasks = [peer._utt_task for peer in peers if peer._utt_task is not None]
        for peer in peers:
            peer.close()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def publish(self, event: str, data: Any) -> None:
        if event not in _FORWARD or not self.clients:
            return
        if event == "status":
            data = public_status(self.daemon)
        message = {"event": event, "data": data}
        for client in list(self.clients):
            client.send_json(message)

    async def broadcast_wav(self, wav: bytes) -> None:
        if not wav or not self.clients:
            return
        duration = wav_duration_seconds(wav)
        self._gate_until = max(self._gate_until, time.monotonic() + max(0.2, duration) + 0.45)
        for client in list(self.clients):
            client.send_audio(wav)

    def http_response(self, path: str) -> tuple[bytes | None, str, str]:
        if path in ("/", "/index.html"):
            page = render_page(tls=self.tls_ready).encode("utf-8")
            return page, "200 OK", "text/html; charset=utf-8"
        if path == "/mic-worklet.js":
            return _WORKLET_JS.encode("utf-8"), "200 OK", "application/javascript; charset=utf-8"
        if path == "/health":
            return b"ok\n", "200 OK", "text/plain; charset=utf-8"
        return None, "404 Not Found", "text/plain; charset=utf-8"

    async def _ping_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(20)
                for client in list(self.clients):
                    client.send_frame(0x9, b"")
        except asyncio.CancelledError:
            return

    def _log_ready(self) -> None:
        port = self.bound_port
        if self.host in ("0.0.0.0", "::", ""):
            ips = lan_ipv4_addresses() or ["127.0.0.1"]
        else:
            ips = [self.host]
        log.info("Callie web listening on %s:%s", self.host, port)
        for ip in ips:
            log.info("Phone chat: http://%s:%s", ip, port)
            if self.tls_ready:
                log.info("Phone call (microphone): https://%s:%s", ip, port)
        if self.tls_ready:
            log.info(
                "On the phone, open the https address. Chrome will warn about the new certificate. "
                "Tap Advanced, then continue, then allow the microphone."
            )
        else:
            log.warning("The phone can read and type, but the microphone needs the HTTPS certificate.")
        log.warning(
            "Anyone who can open TCP %s can talk to Callie and run voice commands on this computer. "
            "Keep the port on the LAN firewall only: "
            "sudo firewall-cmd --permanent --add-port=%s/tcp && sudo firewall-cmd --reload",
            port,
            port,
        )


def _vad_config_for(daemon: Any) -> AudioSTTConfig:
    config = getattr(daemon, "config", None)
    if config is None or not hasattr(config, "get"):
        return AudioSTTConfig()
    try:
        return AudioSTTConfig.from_config_dict(config.get())
    except Exception:
        return AudioSTTConfig()


class AcceptProtocol(asyncio.Protocol):
    def __init__(self, app: WebCompanion) -> None:
        self.app = app
        self.transport: asyncio.Transport | None = None
        self.peer: WebPeer | None = None
        self._buf = bytearray()
        self._decided = False

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self.transport = transport  # type: ignore[assignment]
        sock = transport.get_extra_info("socket")
        if sock is not None:
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass

    def data_received(self, data: bytes) -> None:
        try:
            self._on_data(data)
        except Exception:
            log.exception("Web connection failed")
            if self.peer is not None:
                self.peer.close()
            elif self.transport is not None:
                self.transport.close()

    def _on_data(self, data: bytes) -> None:
        if not self._decided:
            self._buf.extend(data)
            if not self._buf or self.transport is None:
                return
            self._decided = True
            secure = self._buf[0] == 0x16
            if secure and self.app.ssl_context is None:
                self.transport.close()
                return
            self.peer = WebPeer(self.app, self.transport, secure=secure)
            initial = bytes(self._buf)
            self._buf.clear()
            self.peer.feed(initial)
            return
        if self.peer is not None:
            self.peer.feed(data)

    def connection_lost(self, exc: Exception | None) -> None:
        if self.peer is not None:
            self.peer.lost()


class WebPeer:
    def __init__(self, app: WebCompanion, transport: asyncio.Transport, *, secure: bool) -> None:
        self.app = app
        self.transport = transport
        self.secure = secure
        self.alive = True
        self.joined = False
        self.phase = "http"
        self.buf = bytearray()
        self._frag = bytearray()
        self._frag_op = 0
        self.segmenter: PhoneSegmenter | None = None
        self._utt_q: asyncio.Queue[np.ndarray | None] | None = None
        self._utt_task: asyncio.Task[None] | None = None
        peer = transport.get_extra_info("peername")
        self.peername = str(peer[0]) if isinstance(peer, tuple) and peer else "?"
        self.sslobj: ssl.SSLObject | None = None
        self.incoming: ssl.MemoryBIO | None = None
        self.outgoing: ssl.MemoryBIO | None = None
        self._handshook = not secure
        if secure and app.ssl_context is not None:
            self.incoming = ssl.MemoryBIO()
            self.outgoing = ssl.MemoryBIO()
            self.sslobj = app.ssl_context.wrap_bio(self.incoming, self.outgoing, server_side=True)

    def feed(self, data: bytes) -> None:
        if not self.alive or not data:
            return
        if self.sslobj is not None and self.incoming is not None:
            self.incoming.write(data)
            self._unwrap_tls()
            return
        self.buf.extend(data)
        self._drain()

    def _unwrap_tls(self) -> None:
        if self.sslobj is None:
            return
        if not self._handshook:
            try:
                self.sslobj.do_handshake()
            except ssl.SSLWantReadError:
                self._flush_tls()
                return
            except ssl.SSLError as exc:
                log.info("TLS handshake failed from %s: %s", self.peername, exc)
                self.close()
                return
            self._handshook = True
        while self.alive:
            try:
                plain = self.sslobj.read(16384)
            except ssl.SSLWantReadError:
                break
            except (ssl.SSLZeroReturnError, ssl.SSLError):
                self.close()
                return
            if not plain:
                break
            self.buf.extend(plain)
        self._flush_tls()
        if self.alive:
            self._drain()

    def _flush_tls(self) -> None:
        if self.outgoing is None or not self.alive:
            return
        try:
            data = self.outgoing.read()
        except Exception:
            return
        if data:
            try:
                self.transport.write(data)
            except Exception:
                self.close()

    def send_bytes(self, data: bytes) -> None:
        if not self.alive or not data:
            return
        try:
            if self.sslobj is None:
                self.transport.write(data)
                return
            view = memoryview(data)
            while view:
                try:
                    wrote = self.sslobj.write(bytes(view[:16384]))
                except ssl.SSLWantReadError:
                    self._flush_tls()
                    self.close()
                    return
                if not wrote:
                    break
                view = view[wrote:]
                self._flush_tls()
        except Exception:
            log.debug("Web write failed", exc_info=True)
            self.close()

    def close(self) -> None:
        self._drop(close_transport=True)

    def lost(self) -> None:
        self._drop(close_transport=False)

    def _drop(self, *, close_transport: bool) -> None:
        if not self.alive:
            return
        self.alive = False
        was_joined = self.joined
        self.joined = False
        self.app.clients.discard(self)
        queue = self._utt_q
        if queue is not None:
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                queue.put_nowait(None)
            except asyncio.QueueFull:
                pass
        if close_transport:
            try:
                self.transport.close()
            except Exception:
                pass
        if was_joined:
            log.info("Phone disconnected from %s", self.peername)

    def _drain(self) -> None:
        if not self.alive:
            return
        if self.phase == "http":
            self._drain_http()
        elif self.phase == "ws":
            self._drain_ws()

    def _drain_http(self) -> None:
        sep = self.buf.find(b"\r\n\r\n")
        if sep < 0:
            if len(self.buf) > _MAX_HTTP_HEADER:
                self.close()
            return
        head = bytes(self.buf[:sep]).decode("latin1", "replace")
        del self.buf[:sep + 4]
        lines = head.split("\r\n")
        request = lines[0].split(" ")
        if len(request) < 2:
            self.close()
            return
        method, target = request[0].upper(), request[1]
        headers: dict[str, str] = {}
        for line in lines[1:]:
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            headers[key.strip().lower()] = value.strip()
        path = target.split("?", 1)[0] or "/"
        if method != "GET":
            self.send_bytes(b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            self.close()
            return
        if headers.get("upgrade", "").lower() == "websocket" and path == "/ws":
            if len(self.app.clients) >= _MAX_CLIENTS:
                self.send_bytes(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                self.close()
                return
            self._upgrade(headers)
            return
        body, status, content_type = self.app.http_response(path)
        if body is None:
            raw = b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        else:
            raw = (
                f"HTTP/1.1 {status}\r\n"
                f"Content-Type: {content_type}\r\n"
                f"Content-Length: {len(body)}\r\n"
                "Cache-Control: no-store\r\n"
                "X-Content-Type-Options: nosniff\r\n"
                "Connection: close\r\n"
                "\r\n"
            ).encode("ascii") + body
        self.send_bytes(raw)
        self.close()

    def _upgrade(self, headers: dict[str, str]) -> None:
        key = headers.get("sec-websocket-key", "")
        accept = base64.b64encode(hashlib.sha1((key + _WS_GUID).encode("ascii")).digest()).decode("ascii")
        raw = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n"
            "\r\n"
        ).encode("ascii")
        self.phase = "ws"
        self.send_bytes(raw)
        self.joined = True
        self.app.clients.add(self)
        self.segmenter = PhoneSegmenter(self.app.vad_config)
        self._utt_q = asyncio.Queue(maxsize=4)
        self._utt_task = asyncio.get_running_loop().create_task(
            self._utterance_loop(),
            name="callie-phone-utterance",
        )
        self.send_json({
            "event": "hello",
            "data": {
                "status": public_status(self.app.daemon),
                "transcript": public_transcript(self.app.daemon),
                "tls": self.app.tls_ready,
            },
        })
        log.info("Phone connected from %s", self.peername)
        self._drain_ws()

    async def _utterance_loop(self) -> None:
        queue = self._utt_q
        if queue is None:
            return
        while True:
            audio = await queue.get()
            if audio is None:
                return
            try:
                await self.app.daemon.ingest_remote_utterance(audio)
            except Exception:
                log.exception("Phone utterance failed")

    def _drain_ws(self) -> None:
        while self.alive:
            if len(self.buf) < 2:
                return
            b0 = self.buf[0]
            b1 = self.buf[1]
            masked = bool(b1 & 0x80)
            length = b1 & 0x7F
            offset = 2
            if length == 126:
                if len(self.buf) < 4:
                    return
                length = int.from_bytes(self.buf[2:4], "big")
                offset = 4
            elif length == 127:
                if len(self.buf) < 10:
                    return
                length = int.from_bytes(self.buf[2:10], "big")
                offset = 10
            if length < 0 or length > _MAX_FRAME:
                self.close()
                return
            mask_len = 4 if masked else 0
            total = offset + mask_len + length
            if len(self.buf) < total:
                return
            mask = bytes(self.buf[offset:offset + mask_len]) if masked else b""
            start = offset + mask_len
            payload = bytes(self.buf[start:start + length])
            del self.buf[:total]
            if mask:
                payload = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
            self._on_frame(b0 & 0x0F, bool(b0 & 0x80), payload)

    def _on_frame(self, opcode: int, fin: bool, payload: bytes) -> None:
        if opcode == 0x0:
            if not self._frag_op:
                self.close()
                return
            if len(self._frag) + len(payload) > _MAX_FRAME:
                self.close()
                return
            self._frag.extend(payload)
            if fin:
                op = self._frag_op
                data = bytes(self._frag)
                self._frag_op = 0
                self._frag.clear()
                self._dispatch(op, data)
            return
        if opcode in (0x1, 0x2) and not fin:
            self._frag_op = opcode
            self._frag = bytearray(payload)
            return
        if opcode in (0x1, 0x2) and self._frag_op:
            self.close()
            return
        self._dispatch(opcode, payload)

    def _dispatch(self, opcode: int, payload: bytes) -> None:
        if opcode == 0x1:
            if len(payload) > 65536:
                return
            asyncio.get_running_loop().create_task(
                self._handle_text(payload.decode("utf-8", "replace")),
                name="callie-web-cmd",
            )
            return
        if opcode == 0x2:
            self._take_audio(payload)
            return
        if opcode == 0x8:
            self.close()
            return
        if opcode == 0x9:
            self.send_frame(0xA, payload[:125])

    async def _handle_text(self, raw: str) -> None:
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            return
        if not isinstance(msg, dict):
            return
        cmd = str(msg.get("cmd") or "")
        daemon = self.app.daemon
        try:
            if cmd == "send":
                text = str(msg.get("text") or "").strip()
                if not text:
                    return
                await daemon.process_utterance(
                    text,
                    source="text",
                    bypass_wake=True,
                    speak=bool(getattr(daemon, "enable_tts", True)),
                )
            elif cmd == "state":
                state = str(msg.get("state") or "").lower()
                if state in ("connected", "sleep", "disconnected"):
                    await daemon.set_call_state(state, reason="manual")
        except Exception:
            log.exception("Web command failed")

    def _take_audio(self, pcm: bytes) -> None:
        if self.segmenter is None or self._utt_q is None:
            return
        gated = self.app.remote_mic_gated()
        for audio in self.segmenter.push(pcm, gated=gated):
            queue = self._utt_q
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                queue.put_nowait(audio)
            except asyncio.QueueFull:
                pass

    def send_frame(self, opcode: int, payload: bytes) -> None:
        size = len(payload)
        head = bytearray([0x80 | (opcode & 0x0F)])
        if size < 126:
            head.append(size)
        elif size < 65536:
            head.append(126)
            head.extend(size.to_bytes(2, "big"))
        else:
            head.append(127)
            head.extend(size.to_bytes(8, "big"))
        self.send_bytes(bytes(head) + payload)

    def send_json(self, obj: Any) -> None:
        try:
            payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        except TypeError:
            log.debug("Skipped a web event that was not JSON")
            return
        buffered = 0
        try:
            buffered = self.transport.get_write_buffer_size()
        except Exception:
            buffered = 0
        if buffered > 4_000_000:
            return
        self.send_frame(0x1, payload)

    def send_audio(self, wav: bytes) -> None:
        try:
            if self.transport.get_write_buffer_size() > 1_500_000:
                return
        except Exception:
            return
        self.send_frame(0x2, wav)

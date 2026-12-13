"""Facts Callie can look up about her own design, and the live stats behind them."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Any

import psutil

from . import __version__
from .config import detect_host_os_name, model_supports_thinking, normalize_companion_mode
from .memory import ToolExecutionResult

ABOUT_TOPICS = (
    "overview",
    "pipeline",
    "models",
    "speech",
    "router",
    "memory",
    "interface",
    "runtime",
    "tools",
)

ABOUT_CALLIE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "about_callie",
        "description": (
            "Look up how Callie is built and her live runtime stats. "
            "Call this before answering questions about Callie's architecture, speech pipeline, "
            "models, voice, router, memory, tools, interface, current model, or system stats. Do not guess."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "topic": {
                    "type": "string",
                    "description": (
                        "One of overview, pipeline, models, speech, router, memory, tools, interface, "
                        "runtime, or all. Pick the closest topic. tools lists every local tool. "
                        "runtime includes the live model and CPU."
                    ),
                }
            },
        },
    },
}

_SETTINGS_CHANGE_RE = re.compile(
    r"\b(?:switch|change|set|enable|disable|turn on|turn off|use the|use level|use l\d)\b"
)

_TREE_TOPIC_RES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(
        r"\b(?:about yourself|about you|about callie|about kaly|about kali(?!\s+linux)|"
        r"tell me about yourself|tell me about you|tell me about callie|"
        r"what can you tell me about yourself|"
        r"who are you|what are you(?!\s+(?:doing|thinking|working)))\b"
    ), "overview"),
    (re.compile(r"\b(?:how do you work|how you work|how are you built|how were you built|your architecture|about your architecture|your design|how you(?:'| a)?re designed)\b"), "overview"),
    (re.compile(r"\b(?:your technology|your tech stack|what are you built with|what technology)\b"), "overview"),
    (re.compile(r"\b(?:speech pipeline|voice pipeline|audio pipeline|how (?:does |do )?(?:your |the )?(?:microphone|mic|listening|hearing) work)\b"), "pipeline"),
    (re.compile(r"\b(?:how (?:does |do )?(?:your |the )?(?:speech recognition|speech to text|stt|whisper|voice activity|vad) work)\b"), "speech"),
    (re.compile(r"\b(?:how (?:does |do )?(?:your |the )?(?:voice|speech|tts|piper) (?:work|sound))\b"), "speech"),
    (re.compile(r"\b(?:how (?:does |do )?(?:your |the )?(?:model|models|ollama|thinking) work|model spectrum|which models)\b"), "models"),
    (re.compile(r"\b(?:how (?:does |do )?(?:your |the )?(?:router|routing|decision tree) work)\b"), "router"),
    (re.compile(r"\b(?:how (?:does |do )?(?:your |the )?memories work|how do you remember things)\b"), "memory"),
    (re.compile(r"\b(?:how (?:does |do )?(?:your |the )?(?:interface|transcript|gnome|menu) work)\b"), "interface"),
    (re.compile(r"\b(?:current stats|your stats|runtime stats|what model are you running|which model are you running)\b"), "runtime"),
)

_TOOL_HINT_RE = re.compile(
    r"\b(?:whisper|piper|ollama|pywhisper|pipewire|pw-record|vad|wake word|decision tree|"
    r"gnome extension|qwen|architecture|pipeline|num_ctx|compact prompt|about[_ ]callie|"
    r"about yourself|about you|tell me about yourself|"
    r"how are you built|how do you work|your stack|your design)\b"
)


def tree_about_topic(text: str) -> str | None:
    """Return a topic when the phrase is clearly a question about Callie herself."""
    from .registry import normalize_phrase

    norm = normalize_phrase(text)
    if not norm or _SETTINGS_CHANGE_RE.search(norm):
        return None
    for pattern, topic in _TREE_TOPIC_RES:
        if pattern.search(norm):
            return topic
    return None


_TOOL_QUESTION_EXACT = frozenset({
    "what can you do",
    "what can you do for me",
    "what are you able to do",
    "what are your capabilities",
    "what are your abilities",
    "what do you do",
    "how can you help",
    "how can you help me",
})

_TOOL_QUESTION_RE = re.compile(
    r"(?:"
    r"\b(?:what|which|list|show|name|tell me)(?: about)?(?: all)?(?: of)?(?: the| your| my)? (?:external |local )?tools?\b"
    r"|\b(?:your|my|external|local) tools?\b"
    r"|\btools (?:do you|can you|have you|you have|you can|are available)\b"
    r"|\b(?:do you have|have you got|can you (?:run|use|call)|are you able to (?:run|use|call)) (?:any |some |a |the )?(?:way to (?:run|use|call) )?(?:external |local )?tools?\b"
    r"|\bway to (?:run|use|call) (?:an? |the |your )?(?:external |local )?tools?\b"
    r"|\ball (?:of )?(?:the |your |my )?tools\b"
    r")"
)


def asks_about_tools(text: str) -> bool:
    """True when the user wants the list of tools Callie can run."""
    from .registry import normalize_phrase

    norm = normalize_phrase(text)
    if not norm:
        return False
    if re.match(
        r"^(?:use|run|call|invoke) (?:a |an |the |your |one of your )?(?:external |local )?tools? (?:to |and )\b",
        norm,
    ):
        return False
    if norm in _TOOL_QUESTION_EXACT:
        return True
    return bool(_TOOL_QUESTION_RE.search(norm))


def needs_about_tool(text: str) -> bool:
    """True when a conversational turn should be allowed to call about_callie."""
    from .registry import normalize_phrase

    norm = normalize_phrase(text)
    if not norm or _SETTINGS_CHANGE_RE.search(norm):
        return False
    if asks_about_tools(text):
        return True
    if tree_about_topic(text):
        return True
    return bool(_TOOL_HINT_RE.search(norm))


def _normalize_topic(topic: str | None, utterance: str = "") -> str:
    cleaned = (topic or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "all": "all",
        "everything": "all",
        "overview": "overview",
        "design": "overview",
        "architecture": "overview",
        "pipeline": "pipeline",
        "audio": "pipeline",
        "models": "models",
        "model": "models",
        "llm": "models",
        "speech": "speech",
        "stt": "speech",
        "tts": "speech",
        "voice": "speech",
        "router": "router",
        "routing": "router",
        "memory": "memory",
        "memories": "memory",
        "tools": "tools",
        "tool": "tools",
        "capabilities": "tools",
        "interface": "interface",
        "ui": "interface",
        "runtime": "runtime",
        "stats": "runtime",
        "status": "runtime",
        "cpu": "runtime",
    }
    if cleaned in aliases:
        return aliases[cleaned]
    inferred = tree_about_topic(utterance)
    return inferred or "overview"


def _hardware_snapshot() -> dict[str, Any]:
    cpu = psutil.cpu_percent(interval=0.1)
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage(os.path.expanduser("~"))
    load = os.getloadavg()
    proc = psutil.Process()
    rss_mb = proc.memory_info().rss / (1024 ** 2)
    batt = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    return {
        "cpu_percent_system": round(float(cpu), 1),
        "cpu_sample": "psutil.cpu_percent over 100 milliseconds, whole machine, not Callie's process and not a one-minute average",
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "loadavg_1m_5m_15m": [round(float(x), 2) for x in load],
        "ram_used_gb": round(mem.used / (1024 ** 3), 2),
        "ram_total_gb": round(mem.total / (1024 ** 3), 2),
        "ram_available_gb": round(mem.available / (1024 ** 3), 2),
        "home_disk_free_gb": round(disk.free / (1024 ** 3), 1),
        "callie_process_rss_mb": round(rss_mb, 1),
        "battery_percent": None if batt is None else int(round(batt.percent)),
        "battery_plugged": None if batt is None else bool(batt.power_plugged),
    }


def _ollama_server_version() -> str | None:
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/version", timeout=0.4) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return None
    version = str(payload.get("version") or "").strip()
    return version or None


def _runtime_block(ctx: Any) -> dict[str, Any]:
    cfg = ctx.config.get()
    active = ctx.config.get_active_model()
    facts = {}
    getter = getattr(ctx, "runtime_facts", None)
    if callable(getter):
        try:
            facts = dict(getter() or {})
        except Exception:
            facts = {}
    voice_id = str(cfg.get("tts_voice_id", ""))
    hardware = _hardware_snapshot()
    return {
        "version": __version__,
        "host_os": detect_host_os_name(),
        "ollama_version": _ollama_server_version(),
        "call_state": facts.get("call_state"),
        "processing_state": facts.get("processing_state"),
        "active_model_id": active.get("id"),
        "active_model_name": active.get("model_name"),
        "active_model_label": active.get("label"),
        "active_model_level": active.get("level"),
        "active_model_tier": active.get("tier_name"),
        "active_model_size_gb": active.get("size_gb"),
        "active_model_num_ctx": active.get("num_ctx"),
        "active_model_supports_thinking": model_supports_thinking(active),
        "active_model_compact_prompt": bool(active.get("compact_prompt")) or "qwen3.5" in str(active.get("model_name", "")).lower(),
        "thinking_enabled": bool(cfg.get("thinking_enabled", False)) and model_supports_thinking(active),
        "companion_mode": normalize_companion_mode(cfg.get("companion_mode")),
        "voice_id": voice_id,
        "tts_speed": cfg.get("tts_speed"),
        "tts_volume": cfg.get("tts_volume"),
        "sleep_timeout_sec": cfg.get("sleep_timeout_sec"),
        "listen_mode": str(cfg.get("listen_mode") or ("space_to_send" if cfg.get("space_to_send") else "live")),
        "space_to_send": bool(cfg.get("space_to_send", False)),
        "memory_count": ctx.memories.count() if getattr(ctx, "memories", None) is not None else None,
        "pointer_count": len(ctx.registry.list_pointers()) if getattr(ctx, "registry", None) is not None else None,
        "hardware": hardware,
    }


def _sections() -> dict[str, str]:
    from .builtin_commands import describe_tools_spoken

    sections = {
        "overview": (
            "Callie is a local-first Linux voice assistant. Version 0.1.0. She runs entirely on this machine: "
            "no cloud is required for speech recognition, language, or speech. The product name in the interface "
            "is Callie. Wake words are Callie and Kaly, plus phonetic variants Whisper often writes "
            "(Kaylee, Kailey, Cali, Kali, Kelly, Collie, Cowley). "
            "Three processes cooperate. callied is the Python asyncio daemon (python -m callie.daemon) and owns "
            "the microphone, Whisper, the router, Ollama, Piper, and a Unix socket at $XDG_RUNTIME_DIR/callie.sock "
            "mode 0600. callie-ui is a GTK4 and Libadwaita window (live transcript, memories, models, commands, voices). "
            "A GNOME Shell extension, callie@local, mirrors the menu: connect, sleep, model, thinking, and status. "
            "The extension is a copy installed under the user's gnome-shell extensions directory. "
            "Config is ~/.config/callie/config.json mode 0600. Memories and the command registry live beside it. "
            "Ollama is a separate user service on 127.0.0.1:11434. Manage Models chooses which ollama binary "
            "that service starts. An empty choice uses the newest installed binary that can load qwen3.5. "
            "The unit runs scripts/ollama-serve, which reads ollama_binary from config and execs that binary. "
            "Current qwen3.5 library builds require Ollama 0.30.0 or newer. Fedora 45 ships 0.24.0, which refuses "
            "those pulls, so the dependency installer upgrades the Ollama packages from Fedora Rawhide when the "
            "installed copy is older than 0.30.0. The running server version is reported with the live stats."
        ),
        "pipeline": (
            "A turn moves through seven stages. "
            "One: PipeWire. pw-record captures 16 kHz mono signed-16 PCM in 20 millisecond frames. "
            "Two: the voice-activity detector. Unless legacy mode is on, each frame is high-pass filtered "
            "(default 85 Hz) and judged by speech-band energy, spectral flatness, and speech ratio. "
            "Onset needs about 100 ms of voiced frames. A utterance ends after about 700 ms of silence, "
            "or at a 15 second cap. After it ends, a voice submit delay holds the words before they are sent. "
            "The default is 0 and the maximum is 5 seconds. A follow-on phrase during that wait is included. "
            "Listening has three modes. Live sends each phrase when speech ends. "
            "Push to talk records only while Space is held in the live transcript and sends that audio alone. "
            "Space to send keeps listening and waits for Space before the draft is sent. "
            "When a reply will come from the language model, the live transcript shows Callie's output card immediately "
            "and fills that same card when the words arrive. The transcript is saved. If Callie is opened and the last "
            "message is still the user's, she answers it. A failed model call is tried once more before the error is shown. "
            "300 ms of audio is kept before onset so consonants are not clipped. "
            "While a utterance is open, a partial clip is offered about every 560 ms for the live Listening line. "
            "Those partials never go to the model. Once a finished utterance is queued, new partials wait, "
            "so Whisper is free for the final clip. Frames are dropped while Piper or an earcon is playing, "
            "plus a short tail, so she does not hear herself. "
            "Three: Whisper. pywhispercpp runs ggml-base.en on CPU, English, beam size 1, temperatures at 0, "
            "with an encoder context sized to the clip. Noise reduction and a hallucination filter "
            "(phantom phrases, repetition, confidence below 0.45) can discard a clip. If the final text is empty "
            "but the live partial had words, the partial is sent. "
            "Four: the call state. Disconnected audio is ignored. Sleep requires a wake word, except for "
            "three minutes after an automatic inactivity sleep, when the next sentence still counts. "
            "Saying only Callie wakes her. Hello Callie is answered. Connected speech is routed. "
            "Five: the hybrid router. Six: Ollama or an OpenAI-compatible endpoint. Seven: Piper speaks the reply, "
            "then the state returns to idle and the 30 second sleep timer starts. The timer does not run while "
            "she is hearing speech, transcribing, thinking, or speaking."
        ),
        "models": (
            "Language models are listed in config and sorted by level. The built-in spectrum is "
            "L1 Reflex qwen3:0.6b, L2 Nimble qwen3:1.7b, L3 Balanced qwen3:4b-instruct, "
            "L4 Adept qwen3.5:4b, L5 Capable qwen3:8b, L6 Max Ceiling qwen3:30b-instruct. "
            "Custom models sit at level 8. Remote models sit at level 10. "
            "This machine is a Ryzen 5 7530U with a 1 GB Vega carveout and no discrete GPU, so inference is CPU. "
            "qwen3.5:4b is a Q4_K_M 4.2B model, about 3.3 GB, context 4096, runner llamacpp. "
            "Its hybrid cache cannot reuse a previous prompt, so the whole prompt is re-read at roughly "
            "24 tokens per second before any reply tokens. Generation is roughly 7 tokens per second. "
            "Because of that, qwen3.5 uses a short voice prompt, at most four memories, and only the recent turns that fit in the context window. "
            "get recent 1 reads the latest earlier message, and a higher number reads further back. "
            "On that short prompt, memory tools and run_command are attached when the turn needs them, "
            "and replies stay within a 96 token cap. She still has the tools and uses them. "
            "She does not say she has no way to run external tools. "
            "Thinking is a separate preference, thinking_enabled, default off. It is sent as Ollama's think field. "
            "The router JSON decision call always forces think off. Models whose names look like qwen3, gemma, "
            "nemotron, deepseek-r1, or phi4 can think; smollm, llama3, and phi3 cannot. "
            "The preference is stored even when the current model cannot think, and the switch is insensitive then. "
            "A normal Ollama chat is non-streaming POST /api/chat with num_ctx from the model record and a "
            "150 second client timeout. The reply uses message.content only, not the thinking trace."
        ),
        "speech": (
            "Speech recognition is whisper.cpp through pywhispercpp, model ggml-base.en, eight threads by default, "
            "language English, no previous-text context. The initial prompt says this is a conversation with Callie "
            "and can include up to twelve voice-pointer phrases. "
            "Anti-hallucination drops known phantom lines (thanks for watching, applause, silence), "
            "repetition loops, and text whose average segment probability is under stt_min_confidence 0.45. "
            "Short fillers such as hey or thank you need higher confidence and real speech energy. "
            "Speech output is Piper ONNX, CPU, loaded once and kept. The configured voice, speed, volume, "
            "noise scales, and the gap between sentences are SynthesisConfig fields. "
            "If Piper fails, Speech Dispatcher speaks instead. Playback is a WAV written then played; "
            "the microphone is gated for the duration. Earcons are short synthesized tones for wake, "
            "processing, sleep, errors, and timers. The voice is preloaded when the daemon starts so the "
            "first answer does not also wait for the ONNX file."
        ),
        "router": (
            "The router has four layers and stops at the first one that handles the utterance. "
            "Tier 0 is a deterministic decision tree in callie/decision_tree.py. It handles time, date, "
            "system status, volume, media, timers, app launch, sleep, disconnect, model and voice changes, "
            "thinking on or off, companion mode, pointers, and custom commands. It does not call a model. "
            "Tier 0.5 is a keyword gate. Greetings, jokes, and ordinary chat skip the decision model. "
            "Tier 1 is one JSON chat, think forced off, schema-constrained, used when the words look like "
            "a command the tree missed. Implausible JSON is rejected and the turn falls through. "
            "Tier 2 is the conversational call. Companion mode is companion or helpful. "
            "Helpful mode treats messy wording as transcription noise, answers what is clear, "
            "and does not agree with a false claim. "
            "The system prompt says she is Callie, forbids markdown, "
            "injects the local time, and includes a short memory briefing. Memory tools are offered when "
            "the utterance is about remembering, listing, or forgetting. about_callie is offered when the "
            "utterance is about how she is built. run_command is offered when she is asked to do a local "
            "action, and questions about her tools are answered from the full tool list. "
            "Ordinary chat on a compact model omits the tool schema because qwen3.5 re-reads every token. "
            "She still has the tools and uses them. She does not say she has no way to run external tools. "
            "Web search is the thing she lacks. "
            "Up to five tool rounds are allowed. A memory write claimed in prose but not executed is not trusted. "
            "A task-list change claimed in prose is not trusted either. The task command has to run. "
            "If it did not, she says the list was not changed. "
            "A request for a story calls start_story, then keeps prompting for the next spoken part. "
            "stop_story is withheld until two parts have been spoken, so an empty stop on the first call "
            "does not end the tale. Saying stop during the story ends it as well. It also stops after 20 parts. "
            "History keeps as many recent turns as fit in the context window, including tool calls, "
            "except the 0.6B model which only keeps a follow-up. "
            "get recent N reads one earlier message, counting backward from the latest. "
            "My Profile stores the user's name. The task list stores open work for you, for Callie, or for someone else by name. "
            "On connect she says hello by name and does not read the task list aloud. "
            "The open tasks are already in the voice prompt, so asking what is on the list is answered by the decision tree."
        ),
        "memory": (
            "Long-term memory is a JSON store of facts with id, content, category, tags, pinned, and timestamps. "
            "Categories include general, personal, preference, work, project, relationship, routine, and note. "
            "Tools are list_memories, search_memories, save_memory, update_memory, delete_memory, and clear_memories. "
            "The voice prompt is shown a small briefing (pinned, relevant, and recent). On qwen3.5 that briefing "
            "is at most four short lines. Saying she saved something does not write the file. The tool has to run. "
            "If she promises a save and no tool ran, the router either extracts a fallback fact or tells the user "
            "it was not stored. Search is local fuzzy match, not an embedding index. "
            "Voice pointers are separate: a spoken trigger mapped to a command or an instruction, stored in the registry. "
            "Pointers can be allowed to fire in sleep. Custom commands are also registry entries and can run a "
            "shell line only after a safety check, or send a prompt through the same voice model."
        ),
        "tools": "",
        "interface": (
            "The daemon speaks JSON lines over the Unix socket. Commands include STATUS, SUBSCRIBE, SEND_TEXT, "
            "SET_MODEL, UPDATE_CONFIG, the memory RPCs, and the voice and benchmark RPCs. "
            "SUBSCRIBE is a second connection that receives events: status, transcript_input, transcript_output, "
            "transcript_partial, mic_level, and config_updated. The GTK client keeps that subscription off the "
            "RPC socket so a long reply does not freeze status. "
            "The live transcript subtitle shows Thinking… while a reply is in flight and Speaking while Piper runs. "
            "The sleep countdown is only shown when she is connected and idle. "
            "The thinking control writes thinking_enabled. It does nothing visible on a model that cannot think. "
            "Space-to-send, when on, stages microphone text until Space is pressed in the transcript window. "
            "The GNOME menu shows the same call state, model, and thinking switch. "
            "Status snapshots include the active model, whether thinking is supported, the voice, and sleep time left."
        ),
        "runtime": (
            "Runtime numbers are measured when about_callie or the about command runs. They are not remembered. "
            "CPU percent is psutil.cpu_percent with a 100 millisecond sample of the whole machine. "
            "The same call answers a spoken 'cpu usage' question via system.status, which never goes to the model. "
            "It is real, and it is not Callie's own process, not a per-core breakdown, and not the load average. "
            "A short sample moves around. Load average over 1, 5, and 15 minutes is reported separately and is also real. "
            "RAM is psutil.virtual_memory. Disk free is the home filesystem. "
            "Callie's process RSS is the daemon's resident memory at that moment, including Whisper after the first listen "
            "and Piper after preload. The active model, thinking flag, voice, call state, and memory count come from "
            "the running daemon's config and stores."
        ),
    }
    sections["tools"] = describe_tools_spoken()
    return sections


def _spoken_summary(topic: str, runtime: dict[str, Any]) -> str:
    model = runtime.get("active_model_label") or runtime.get("active_model_name") or "unknown"
    hw = runtime.get("hardware") or {}
    cpu = hw.get("cpu_percent_system")
    ram_used = hw.get("ram_used_gb")
    ram_total = hw.get("ram_total_gb")
    thinking = "on" if runtime.get("thinking_enabled") else "off"
    lead = f"I'm running {model}, with thinking {thinking}."
    if topic == "runtime":
        return (
            f"{lead} CPU is {cpu:.0f} percent across the whole machine over a tenth of a second, "
            f"and memory is {ram_used:.1f} of {ram_total:.0f} gigabytes. "
            "That CPU number is a live sample, not my process alone."
        )
    if topic == "models":
        compact = " I use a short prompt on this model because it re-reads every token on CPU." if runtime.get("active_model_compact_prompt") else ""
        return f"{lead}{compact} The spectrum runs from Reflex at 0.6 billion parameters up to the 30 billion ceiling. Inference here is CPU through Ollama."
    if topic == "speech":
        return (
            f"{lead} I listen with Whisper base English and speak with Piper. "
            "The microphone is PipeWire at 16 kilohertz, and I ignore my own voice while I'm talking."
        )
    if topic == "pipeline":
        return (
            f"{lead} Speech is detected with a spectral voice-activity check, transcribed by Whisper, "
            "routed by a decision tree or the language model, then spoken by Piper."
        )
    if topic == "tools":
        from .builtin_commands import describe_tools_spoken

        return describe_tools_spoken()
    if topic == "router":
        return (
            f"{lead} Exact commands such as time, volume, and system status never call the model. "
            f"Companion mode is {runtime.get('companion_mode') or 'companion'}. "
            "I use local tools for the clock, this computer, your phone, tasks, and memories. "
            "Ordinary conversation goes to the model. Questions about how I work can call the about_callie tool."
        )
    if topic == "memory":
        count = runtime.get("memory_count")
        noun = "memories" if count != 1 else "memory"
        return (
            f"{lead} I have {count} saved {noun} in a local JSON store. "
            "I only change them by calling a memory tool, not by saying I saved something."
        )
    if topic == "interface":
        return (
            f"{lead} The daemon, the GTK transcript, and the GNOME menu share one Unix socket. "
            "The transcript says Thinking while a reply is in flight."
        )
    return (
        f"{lead} I'm a local voice assistant: PipeWire, Whisper, a decision tree plus Ollama, and Piper. "
        "I run local tools for the clock, this computer, your phone, tasks, and memories. "
        f"CPU is about {cpu:.0f} percent right now, measured across the whole machine."
    )


def build_about_report(ctx: Any, topic: str | None = None, utterance: str = "") -> dict[str, Any]:
    chosen = _normalize_topic(topic, utterance)
    runtime = _runtime_block(ctx)
    sections = _sections()
    if chosen == "all":
        body = "\n\n".join(f"{name}\n{text}" for name, text in sections.items())
        spoken_topic = "overview"
    else:
        body = sections.get(chosen) or sections["overview"]
        spoken_topic = chosen
    spoken = _spoken_summary(spoken_topic, runtime)
    if chosen == "runtime":
        spoken = _spoken_summary("runtime", runtime)
    return {
        "ok": True,
        "topic": chosen,
        "spoken": spoken,
        "detail": body,
        "runtime": runtime,
    }


def execute_about_callie(
    arguments: dict[str, Any] | None,
    ctx: Any,
    utterance: str = "",
) -> ToolExecutionResult:
    args = arguments if isinstance(arguments, dict) else {}
    topic = args.get("topic") or args.get("section") or args.get("subject")
    report = build_about_report(ctx, str(topic) if topic else None, utterance)
    payload = {
        "ok": True,
        "topic": report["topic"],
        "detail": report["detail"],
        "runtime": report["runtime"],
        "instruction": "Answer the user from detail and runtime. Do not invent components that are not listed. Keep the spoken answer to a few sentences.",
    }
    return ToolExecutionResult(
        ok=True,
        name="about_callie",
        payload=payload,
        display_summary=f"About Callie · {report['topic']}",
        spoken_fallback=report["spoken"],
    )

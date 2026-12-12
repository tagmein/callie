"""Hybrid 3-Tier Router: Decision Tree (Tier 0) + JSON Decision Model (Tier 1) + LLM Generator (Tier 2)."""

from __future__ import annotations

import copy
import datetime as dt
import json
import logging
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from rapidfuzz import fuzz

from .builtin_commands import (
    BUILTIN_COMMANDS,
    CommandContext,
    CommandResult,
    execute_builtin_command,
    execute_user_command,
)
from .config import ConfigManager, detect_host_os_name
from .decision_tree import evaluate_decision_tree, resolve_builtin_command
from .llm_client import LLMClient, strip_thinking
from .memory import MEMORY_TOOLS, MemoryStore, execute_memory_tool
from .registry import RegistryStore, normalize_phrase
from .tts import _EMOJI_RE, clean_math_for_speech
from .wake import WAKE_WORD_VARIANTS, is_wake_token

log = logging.getLogger(__name__)

DECISION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "action": {
            "type": "string",
            "enum": [
                "chat_generate",
                "execute_command",
                "create_pointer",
                "unset_pointer",
                "create_command",
                "delete_command",
                "update_setting",
            ],
        },
        "command_id": {"type": "string"},
        "args": {"type": "object"},
        "trigger_phrase": {"type": "string"},
        "instruction": {"type": "string"},
        "command_name": {"type": "string"},
        "command_description": {"type": "string"},
        "command_kind": {"type": "string", "enum": ["composite", "prompt_skill", "shell_safe"]},
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "command_id": {"type": "string"},
                    "args": {"type": "object"},
                },
                "required": ["command_id"],
            },
        },
        "prompt_template": {"type": "string"},
        "shell_template": {"type": "string"},
        "setting_key": {"type": "string"},
        "setting_value": {"type": ["string", "number", "boolean"]},
    },
    "required": ["action"],
}

VOICE_SYSTEM_PROMPT = (
    f"You are Callie, a warm, sharp, and personable local desktop voice companion running on {detect_host_os_name()}. "
    "Respond naturally in 1 to 3 concise spoken sentences suitable for text-to-speech (up to 4 for complex explanations). "
    "Never use markdown formatting, bullet points, numbered lists, asterisks, code blocks, backticks, LaTeX math, or emojis."
)

_CHAT_FAST_BYPASS_PHRASES = frozenset({
    "hello", "hi", "hey", "hey there", "hi there", "hello there",
    "good morning", "good afternoon", "good evening", "good night",
    "how are you", "how are you doing", "how is it going", "how s it going", "hows it going",
    "hey how s it going", "hey hows it going", "hey how are you", "hi how are you", "hi how s it going",
    "how s everything", "hows everything", "what s up", "whats up",
    "what s up in the neighborhood", "whats up in the neighborhood",
    "what is your name", "what s your name", "whats your name",
    "who are you", "what are you", "what can you do", "help",
    "thank you", "thanks", "thanks a lot", "appreciate it",
    "testing", "test", "can you hear me", "are you there",
    "have a nice day", "have a good day",
})

_NON_LOCAL_TIME_RE = re.compile(r"\b(?:what\s+time\s+is\s+it|current\s+time)\s+in\b")
_HISTORICAL_DATE_RE = re.compile(
    r"\b(?:what\s+(?:date|day|year)\s+(?:did|was|does|will|is\s+(?:christmas|halloween|easter|new\s+year|thanksgiving))|"
    r"(?:christmas|halloween|easter|thanksgiving|new\s+year)\b.*\b(?:day|date|week|fall\s+on|until)|"
    r"until\s+(?:christmas|halloween|easter|thanksgiving|new\s+year))\b"
)
_MATH_VOLUME_RE = re.compile(
    r"\bvolume\s+of\s+(?:a|an|the)\s+(?:sphere|cube|cylinder|cone|pyramid|box|prism)\b"
)
_SLEEP_ADVICE_RE = re.compile(
    r"(?:\b(?:tip|tips|advice|help|helps|how\s+much|why\s+do|what\s+is|explain|better|habit|habits|quality|hygiene|schedule|trouble|insomnia|great)\b.*\bsleep\b|"
    r"\bsleep\b.*\b(?:tip|tips|advice|help|helps|habit|habits|quality|hygiene|schedule|better)\b)"
)

_DOMAIN_SIGNAL_RE = re.compile(
    r"\b(?:"
    r"time|clock|date|day|system|status|cpu|ram|swap|vram|disk|storage|battery|uptime|"
    r"memory\s+usage|system\s+memory|free\s+memory|available\s+memory|computer\s+s?\s+memory|how\s+much\s+memory|"
    r"volume|mute|unmute|louder|quieter|softer|audio|sound|"
    r"media|music|song|track|play|pause|resume|skip|next|previous|"
    r"timer|timers|countdown|alarm|"
    r"open|launch|start|app|terminal|browser|firefox|files|calculator|editor|lock|screen|"
    r"sleep|nap|disconnect|mic|microphone|listen|"
    r"pointer|pointers|trigger|triggers|shortcut|shortcuts|bind|map|link|unset|forget|unmap|"
    r"command|commands|macro|skill|custom|create|delete|remove|run|execute|"
    r"setting|settings|config|model|models|level|tier|reflex|nimble|balanced|capable|ceiling|"
    r"voice|voices|speak|speech|talk|faster|slower|speed|rate|expressive|expressively|calmer|"
    r"cadence|pause|pauses|timeout|inactivity|earcon|earcons|chime|chimes|feedback|"
    r"space(?:\s*bar)?\s+to\s+send|press(?:ing)?\s+space(?:\s*bar)?|manual\s+send|auto\s+send|"
    r"transcript|window|list|show|switch|change|set"
    r")\b"
)

_SYSTEM_RAM_RE = re.compile(
    r"\b(?:ram|swap|vram|memory\s+usage|how\s+much\s+memory|free\s+memory|system\s+memory|"
    r"available\s+memory|computer\s+s?\s+memory|cpu|disk|battery)\b"
)
_ASSISTANT_MEMORY_RE = re.compile(
    r"\b(?:"
    r"memories|memorize|remember|remembers|remembered|"
    r"(?:save|store|add|create|record|update|edit|modify|delete|remove|forget|pin|unpin|search|find|list|show|clear|check|read)"
    r"(?:\s+\w+){0,5}\s+\bmemor(?:y|ies)|"
    r"(?:in|into|from|to|your|my|callie\s+s|assistant|long\s+term|core|pinned|saved|stored)\s+memor(?:y|ies)|"
    r"memor(?:y|ies)\s+(?:about|of|for|that|store|list|tab)|"
    r"mem_\d+|"
    r"forget\s+(?:that|about|my|the\s+fact)|"
    r"(?:make|take)\s+(?:a\s+)?(?:mental\s+)?note|"
    r"note\s+that|"
    r"keep\s+in\s+mind|"
    r"(?:don\s*t|do\s+not)\s+forget\s+that"
    r")\b"
)

_MUTATING_MEMORY_TOOLS = frozenset({"save_memory", "update_memory", "delete_memory", "clear_memories"})

_READ_MEMORY_INTENT_RE = re.compile(
    r"\b(?:"
    r"(?:do|did)\s+you\s+remember|"
    r"(?:what|who|where|when|how)\s+(?:all\s+)?do\s+you\s+remember|"
    r"(?:can|could)\s+you\s+remember\s+(?:what|who|where|when|why|how|if|whether)|"
    r"(?:list|show|read|check|search|find|recall|tell\s+me)\b(?:\s+\w+){0,5}\s+\bmemor(?:y|ies)|"
    r"what\s+(?:are|is)\s+(?:in\s+)?(?:my|your)\s+memor(?:y|ies)|"
    r"what\s+s\s+in\s+(?:my|your)\s+memor(?:y|ies)|"
    r"(?:do\s+you\s+have|is\s+there)\s+anything\s+in\s+(?:my|your)?\s*memor(?:y|ies)|"
    r"i\s+don\s*t\s+see\s+(?:it|that)\s+in\s+(?:my|your)\s+memor(?:y|ies)|"
    r"are\s+you\s+sure\s+it\s*s\s+(?:there|saved|in)"
    r")\b"
)

_MUTATE_MEMORY_INTENT_RE = re.compile(
    r"^(?:(?:yes|yeah|yep|sure|okay|ok|hey|hi|you|please|well|actually|so|and|um|uh)\s+)*"
    r"(?:(?:can|could|would|will)\s+you\s+(?:also\s+|please\s+)?|i\s+want\s+you\s+to\s+|need\s+you\s+to\s+)?"
    r"(?:"
    r"remember(?:\s+that)?\b|"
    r"memorize\b|"
    r"(?:save|store|add|create|record|keep|write)\b(?:\s+\w+){0,5}\s+\bmemor(?:y|ies)\b|"
    r"(?:make|take)\s+(?:a\s+)?(?:mental\s+)?note\b|"
    r"note\s+that\b|"
    r"keep\s+in\s+mind\b|"
    r"(?:don\s*t|do\s+not)\s+forget(?:\s+that)?\b|"
    r"(?:update|edit|modify|change|correct|pin|unpin)\b(?:\s+\w+){0,5}\s+\b(?:memor(?:y|ies)|preference|fact|note)\b|"
    r"(?:pin|unpin)\s+(?:it|that|this|mem_\d+)\b|"
    r"(?:delete|remove|erase|wipe|clear|forget)\b(?:\s+\w+){0,5}\s+\b(?:memor(?:y|ies)|that|about|my|the\s+fact)\b|"
    r"forget\s+(?:that|about|my|the\s+fact)\b"
    r")"
)

_MEMORY_WRITE_NEGATION_RE = re.compile(
    r"\b(?:don['’]?t|do\s+not|didn['’]?t|did\s+not|haven['’]?t|have\s+not|hasn['’]?t|has\s+not|"
    r"isn['’]?t|is\s+not|aren['’]?t|are\s+not|wasn['’]?t|was\s+not|not|never|nothing)\b",
    re.IGNORECASE,
)

_DEFERRED_MEMORY_PROMISE_RE = re.compile(
    r"(?:"
    r"\blet\s+me\s+(?:store|save|add|record|log|note|update|pin|unpin|delete|remove|clear|fix)\b|"
    r"\b(?:i['’]?ll|i\s+will|i['’]?m\s+going\s+to)\s+(?:store|save|add|record|log|update|pin|unpin|delete|remove|clear|fix)\s+(?:that|it|this|your|the)\b|"
    r"\b(?:saving|storing|updating|recording|adding)\s+(?:that|it|this|your\s+\w+)\s+(?:now|properly|right\s+away)\b|"
    r"\b(?:i['’]?ll|i\s+will)\s+fix\s+that\s+right\s+away\b"
    r")",
    re.IGNORECASE,
)

_COMPLETION_MEMORY_CLAIM_RE = re.compile(
    r"(?:"
    r"\byour\s+(?:[\w\s]{1,35})\s+(?:is|are|has\s+been|have\s+been)\s+(?:now\s+)?(?:saved|stored|added|recorded|updated|pinned|unpinned|deleted|removed|forgotten)\b|"
    r"\b(?:it['’]?s|it\s+is|that['’]?s|that\s+is)\s+(?:now\s+)?(?:saved|stored|recorded|updated|pinned|unpinned|deleted|removed|tucked\s+away)\b|"
    r"\b(?:i['’]?ve|i\s+have|i)\s+(?:now\s+)?(?:saved|stored|added|recorded|noted|updated|pinned|unpinned|deleted|removed|cleared|forgotten)\s+(?:that|it|this|your|the|all|a\s+memory|memories)\b|"
    r"\b(?:i['’]?ll|i\s+will)\s+(?:remember|keep\s+in\s+mind)\s+(?:that|your|you|it)\b|"
    r"\b(?:keep|tuck)\s+that\s+tucked\s+away\b|"
    r"\bsaved\s+to\s+(?:your\s+|my\s+)?memor(?:y|ies)\b|"
    r"\bnoted\s+in\s+(?:your\s+|my\s+)?memor(?:y|ies)\b"
    r")",
    re.IGNORECASE,
)


def _classify_memory_intent(utterance: str) -> str:
    """Classify an utterance as 'mutate', 'read', or 'none' for memory-tool enforcement."""
    norm = normalize_phrase(utterance)
    if not norm:
        return "none"
    if _SYSTEM_RAM_RE.search(norm):
        return "none"
    if re.search(r"\bremind\s+me\s+(?:what|who|where|when|why|how)\s+your\b", norm):
        return "none"
    if re.match(r"^(?:i|we|they)\s+(?:don\s*t\s+|do\s+not\s+)?remember\b", norm) or re.search(r"\bif\s+i\s+remember\b", norm):
        return "none"
    if re.search(r"\b(?:pointer|pointers|trigger|triggers|shortcut|shortcuts|command|commands)\b", norm):
        return "none"
    if _READ_MEMORY_INTENT_RE.search(norm) or re.match(
        r"^(?:(?:yes|yeah|hey|please)\s+)*remember\s+(?:what|who|where|when|why|how|if|whether)\b",
        norm,
    ):
        return "read"
    if _MUTATE_MEMORY_INTENT_RE.search(norm):
        return "mutate"
    return "none"


def _reply_is_deferred_memory_promise(reply: str) -> bool:
    for clause in re.split(r"(?<=[.!?])\s+|\n+|;\s+|—", reply or ""):
        c = clause.strip()
        if not c or c.endswith("?"):
            continue
        if _MEMORY_WRITE_NEGATION_RE.search(c):
            continue
        if _DEFERRED_MEMORY_PROMISE_RE.search(c):
            return True
    return False


def _reply_claims_unexecuted_memory_write(reply: str) -> bool:
    for clause in re.split(r"(?<=[.!?])\s+|\n+|;\s+|—", reply or ""):
        c = clause.strip()
        if not c or c.endswith("?"):
            continue
        if _MEMORY_WRITE_NEGATION_RE.search(c):
            continue
        if _DEFERRED_MEMORY_PROMISE_RE.search(c) or _COMPLETION_MEMORY_CLAIM_RE.search(c):
            return True
    return False


def _infer_memory_category(text: str, raw_utterance: str = "") -> str:
    low = f"{text} {raw_utterance}".lower()
    if re.search(r"\b(?:prefer|prefers|favorite|favourite|love|loves|like|likes|hate|hates|dislike|dislikes|enjoy|enjoys)\b", low):
        return "preference"
    if re.search(r"\b(?:wife|husband|spouse|partner|girlfriend|boyfriend|mom|mother|dad|father|sister|brother|son|daughter|friend|family)\b", low):
        return "relationship"
    if re.search(r"\b(?:address|home|live|lives|born|birthday|age|name|allerg|dog|cat|pet|phone|email|city|state|street|road|avenue|terrace|drive|lane)\b", low):
        return "personal"
    if re.search(r"\b(?:project|building|developing|coding|app|repo)\b", low):
        return "project"
    if re.search(r"\b(?:work|works|job|career|company|employer|office|boss|colleague|fedora|linux)\b", low):
        return "work"
    if re.search(r"\b(?:every\s+day|every\s+morning|every\s+night|routine|schedule|always|usually)\b", low):
        return "routine"
    if re.search(r"\b(?:note|remind|don['’]?t\s+forget|do\s+not\s+forget)\b", low):
        return "note"
    return "general"


_FALLBACK_WAKE_ALT = "|".join(
    re.escape(w) for w in sorted(WAKE_WORD_VARIANTS - {"kale", "coli"}, key=len, reverse=True)
)


def _extract_fallback_memory_save(
    utterance: str,
    recent_user_turns: list[str] | None = None,
) -> tuple[str, str, bool] | None:
    """Extract an explicit user fact to save when the LLM claimed/promised to save without calling save_memory."""
    candidates = [utterance, *reversed(recent_user_turns or ())]
    patterns = (
        r"^remember\s+(?:that\s+)?(.+)$",
        r"^(?:save|store|add|create|record|keep)\s+(?:a\s+|an\s+|this\s+|that\s+|the\s+)?(?:(?:new|core|pinned|long[\s-]term)\s+)*memor(?:y|ies)\s*(?:that\s+|:\s*|-\s*)?(.+)$",
        r"^(?:make|take)\s+(?:a\s+)?(?:mental\s+)?note\s*(?:that\s+|:\s*)?(.+)$",
        r"^(?:note\s+that|keep\s+in\s+mind(?:\s+that)?|(?:don['’]?t|do\s+not)\s+forget(?:\s+that)?)\s+(.+)$",
        r"^memorize\s+(?:that\s+)?(.+)$",
    )
    for raw in candidates:
        cand = (raw or "").strip()
        if not cand:
            continue
        s = re.sub(
            rf"(?<=[.!?])\s+(?:hey|hi|hello|thanks|thank\s+you|okay|ok|{_FALLBACK_WAKE_ALT})[,.!?]*\s*$",
            "",
            cand,
            flags=re.IGNORECASE,
        ).strip()
        s = re.sub(
            rf"^(?:(?:yes|yeah|yep|sure|okay|ok|hey|hi|hello|{_FALLBACK_WAKE_ALT}|please|you|well|actually|so|and|um|uh)(?:,\s*|\s+))+",
            "",
            s,
            flags=re.IGNORECASE,
        ).strip()
        s = re.sub(
            r"^(?:(?:can|could|would|will)\s+you\s+(?:please\s+|also\s+)?|i\s+want\s+you\s+to\s+|please\s+)",
            "",
            s,
            flags=re.IGNORECASE,
        ).strip()
        extracted = ""
        for pat in patterns:
            m = re.match(pat, s, flags=re.IGNORECASE)
            if m:
                extracted = m.group(1).strip()
                break
        if not extracted:
            continue
        fact = extracted.strip(" \t\r\n\"'?")
        if not fact.endswith(".."):
            fact = fact.rstrip(".")
        fact = fact.strip()
        norm_fact = normalize_phrase(fact)
        is_explicit_that = bool(
            re.match(
                r"^(?:remember\s+that|(?:save|store|add|create|record|keep)\b.*\bmemor(?:y|ies)\s+that|note\s+that|keep\s+in\s+mind\s+that)\b",
                s,
                flags=re.IGNORECASE,
            )
        )
        if (
            not fact
            or len(fact) < 5
            or (cand.endswith("?") and not is_explicit_that)
            or norm_fact in {"it", "that", "this", "them", "they", "something", "anything", "nothing"}
            or re.match(r"^(?:what|who|where|when|why|how|if|whether)\b", norm_fact)
        ):
            continue
        fact = fact[0].upper() + fact[1:]
        pinned = bool(re.search(r"\b(?:core|pin|pinned)\b", cand, flags=re.IGNORECASE))
        category = _infer_memory_category(fact, cand)
        return fact, category, pinned
    return None

_ALLOWED_SETTING_KEYS = frozenset({
    "active_model_id", "model", "model_hint",
    "tts_voice_id", "voice", "voice_id",
    "tts_speed", "tts_rate", "tts_volume",
    "tts_noise_scale", "tts_noise_w", "tts_sentence_silence",
    "sleep_timeout_sec", "direct_pointers_in_sleep", "space_to_send", "earcons_enabled",
    "open_ui",
})

_GREETING_CHECKIN_PHRASES = frozenset({
    "hello", "hi", "hey", "hey there", "hi there", "hello there",
    "good morning", "good afternoon", "good evening",
    "how are you", "how are you doing", "how is it going", "how s it going", "hows it going",
    "hey how s it going", "hey hows it going", "hey how are you", "hi how are you", "hi how s it going",
    "what s up", "whats up",
})

_TRAILING_BOILERPLATE_RE = re.compile(
    r"\s+(?:"
    r"What would you like me to do\?|"
    r"How can I (?:assist|help) you(?:\s+(?:today|right now))?\?|"
    r"What can I help you with(?:\s+today)?\?|"
    r"Anything else (?:I can help with|you'd like to know)\?|"
    r"Let me know (?:how I can assist you|if you need anything else)[.!]*|"
    r"Let me (?:confirm|double-check|check|verify|make sure)(?:\s+that(?:'s\s+accurate)?)?(?:\s+for\s+you)?[.!]*|"
    r"Ready for what you need\?|"
    r"Just ask!"
    r")\s*$",
    re.IGNORECASE,
)


def _polish_spoken_reply(text: str, utterance: str = "") -> str:
    """Clean markdown, LaTeX math, emojis, long decimals, and boilerplate sign-offs for natural TTS."""
    cleaned = strip_thinking(text or "")
    cleaned = re.sub(r"```.*?```", " ", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"(?m)^\s{0,3}#{1,6}\s+", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*[-*•]\s+", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*\d+[.)]\s+", "", cleaned)
    cleaned = _EMOJI_RE.sub(" ", cleaned)
    cleaned = clean_math_for_speech(cleaned)
    cleaned = cleaned.replace("**", "").replace("__", "").replace("`", "")
    cleaned = re.sub(r"(?<!\w)[*_~]+|[ *_~]+(?!\w)", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if utterance and normalize_phrase(utterance) not in _GREETING_CHECKIN_PHRASES:
        m = _TRAILING_BOILERPLATE_RE.search(cleaned)
        if m and m.start() > 0:
            cleaned = cleaned[:m.start()].strip()
    return cleaned


@dataclass(slots=True)
class RouteResult:
    spoken_text: str
    display_text: str
    tier: str          # "tree" | "pointer" | "decision+cmd" | "decision+llm" | "tool+llm" | "error"
    route_label: str
    latency_ms: float
    model_used: str = ""
    earcon: str | None = None
    state_transition: str | None = None
    config_changed: bool = False
    registry_changed: bool = False
    memories_changed: bool = False
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    text = (raw or "").strip()
    if not text:
        return None
    # Strip markdown code blocks if present
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            parsed = json.loads(m.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


class HybridRouter:
    """Routes user utterances across Tier 0 Tree, Tier 1 Decision Model, and Tier 2 LLM."""

    def __init__(
        self,
        config: ConfigManager,
        registry: RegistryStore,
        llm: LLMClient,
        cmd_ctx: CommandContext,
        memories: MemoryStore | None = None,
    ) -> None:
        self.config = config
        self.registry = registry
        self.llm = llm
        self.cmd_ctx = cmd_ctx
        self.memories = memories or getattr(cmd_ctx, "memories", None) or MemoryStore(
            path=self.registry.path.parent / "memories.json"
        )
        if self.cmd_ctx.memories is None:
            self.cmd_ctx.memories = self.memories
        self.history: deque[dict[str, Any]] = deque(maxlen=32)
        # Wire prompt_skill runner back to Tier 2 LLM
        self.cmd_ctx.llm_runner = self._run_prompt_skill

    def _recent_user_utterances(self, limit: int = 3) -> list[str]:
        users = [
            str(m.get("content") or "").strip()
            for m in self.history
            if m.get("role") == "user" and str(m.get("content") or "").strip()
        ]
        return users[-limit:]

    @staticmethod
    def _format_memory_line(mem: dict[str, Any]) -> str:
        meta = [str(mem.get("category") or "general")]
        if mem.get("pinned"):
            meta.append("pinned")
        tags = mem.get("tags") or []
        if tags:
            meta.append("tags: " + ", ".join(tags))
        return f"[{mem['id']}] ({', '.join(meta)}) {mem['content']}"

    def _build_memory_context(self, utterance: str = "") -> str:
        total_memories = self.memories.count()
        if total_memories == 0:
            return "MEMORY STORE STATUS: 0 saved memories (store is currently empty)."

        active = self.config.get_active_model()
        mname = str(active.get("model_name", "")).lower()
        budget = 10 if ("0.6b" in mname or active.get("level") == 1) else 20

        selected: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        def _add_items(items: list[dict[str, Any]]) -> None:
            for item in items:
                if len(selected) >= budget:
                    break
                mid = str(item.get("id") or "")
                if mid and mid not in seen_ids:
                    seen_ids.add(mid)
                    selected.append(item)

        _add_items(self.memories.list_memories(pinned_only=True, limit=budget, record_access=False))

        search_q = (utterance or "").strip()
        if search_q and len(selected) < budget:
            norm_q = normalize_phrase(search_q)
            if len(search_q.split()) <= 10 or re.search(
                r"\b(?:it|its|that|this|there|they|them|their|those|these)\b",
                norm_q,
            ):
                recent_users = self._recent_user_utterances(limit=1)
                if recent_users:
                    search_q = f"{recent_users[-1]} {search_q}".strip()
            _add_items(
                self.memories.search_memories(
                    search_q,
                    limit=min(10, budget),
                    record_access=False,
                )
            )

        if len(selected) < budget:
            _add_items(self.memories.list_memories(limit=budget, record_access=False))

        entries = "; ".join(self._format_memory_line(m) for m in selected)
        if len(selected) == total_memories:
            noun = "memory" if total_memories == 1 else "memories"
            return f"MEMORY STORE STATUS: Showing ALL {total_memories} saved {noun}: {entries}."
        return (
            f"MEMORY STORE STATUS: Showing {len(selected)} of {total_memories} saved memories "
            f"(pinned, relevant, and recent): {entries}. "
            "Call search_memories or list_memories if a personal question is not covered above."
        )

    def _build_voice_system_prompt(self, utterance: str = "") -> str:
        now = dt.datetime.now().astimezone()
        utc_now = now.astimezone(dt.timezone.utc)
        tz_name = now.strftime("%Z") or "local"
        offset = now.strftime("%z")
        if len(offset) == 5:
            offset = f"UTC{offset[:3]}:{offset[3:]}"
        now_str = now.strftime(f"%A, %B %d, %Y at %I:%M %p {tz_name} ({offset})").replace(" 0", " ")
        utc_str = utc_now.strftime("%A, %B %d, %Y at %I:%M %p UTC").replace(" 0", " ")

        memory_context = self._build_memory_context(utterance)

        return (
            f"{VOICE_SYSTEM_PROMPT} "
            "User messages come from local speech-to-text, which sometimes transcribes your name 'Callie' as phonetic variants like 'Kaylee', 'Kailey', 'Kaly', 'Cali', 'Kali', 'Kelly', 'Collie', or 'Cowley'. "
            "NEVER correct, question, comment on, or debate how your name was transcribed or spelled — treat any of those variants naturally as addressing you and answer what the user said. "
            "If the user mentions a transcription misspelling, accept it lightly and move on without arguing. "
            f"Current local date and time: {now_str} (UTC: {utc_str}) — "
            "for reference only; do NOT announce the date or time in greetings unless asked about time, dates, or timezones. "
            "For calendar or world-timezone questions, compute carefully from today's date and UTC time instead of claiming you lack time-zone access. "
            "You can check local time, date, and system status, adjust audio volume and media playback, "
            "set countdown timers, open desktop apps, lock the screen, manage voice trigger pointers and custom commands, "
            "and switch your active model or voice. You do NOT have internet access for live weather, local news, or web searches, so never pretend to check live feeds or say 'let me double-check that'. "
            "You have persistent long-term memory tools: list_memories, search_memories, save_memory, update_memory, delete_memory, and clear_memories. "
            "Answer personal recall questions directly from MEMORY STORE STATUS when the answer is visible there, or call search_memories / list_memories when checking unlisted memories or when the user asks to list or verify memories. "
            "CRITICAL: Saying 'saved', 'I'll remember that', or 'let me store that now' in plain text does NOT save or modify anything. "
            "Whenever the user asks you to remember, save, note, update, pin, unpin, forget, or clear a memory — or points out that an earlier fact is missing from memories — you MUST invoke save_memory, update_memory, delete_memory, or clear_memories in a tool call BEFORE confirming to the user. "
            "Use save_memory when the user asks you to remember something or shares a durable personal fact, preference, project, relationship, or routine. "
            "Use update_memory (passing memory_id or query) when a stored fact changes or the user wants to pin/unpin/edit it. "
            "Use delete_memory when asked to forget a specific fact, and clear_memories only if the user explicitly asks to delete all memories. "
            "Do NOT save transient small talk, general-knowledge trivia, or temporary cooking ingredients unless explicitly asked to remember them. "
            f"{memory_context} "
            "Be a genuinely engaging, warm, sharp conversational partner: on casual banter, idioms, small talk, or venting, "
            "respond naturally with warmth, light wit, or empathy like a thoughtful desk companion — never recite stiff corporate disclaimers like 'I do not have access to real-time updates', and never invent fake facts (like claiming Earth has two moons) even when joking. "
            "Never end answers with generic help-desk sign-offs like 'How can I help you?' or 'What would you like me to do?'. "
            "Express numbers and math in plain spoken words without LaTeX or long decimals (for example, 'about 113.1' and '36 pi')."
        )

    def _select_chat_history(self, utterance: str) -> list[dict[str, Any]]:
        """Keep atomic multi-turn context (preserving tool calls) and gate 0.6B history to follow-ups."""
        turns: list[list[dict[str, Any]]] = []
        current_turn: list[dict[str, Any]] = []
        for msg in self.history:
            if msg.get("role") == "user":
                if current_turn:
                    turns.append(current_turn)
                current_turn = [copy.deepcopy(msg)]
            elif current_turn:
                current_turn.append(copy.deepcopy(msg))
        if current_turn:
            turns.append(current_turn)
        if not turns:
            return []

        active = self.config.get_active_model()
        mname = str(active.get("model_name", "")).lower()
        if "0.6b" in mname or active.get("level") == 1:
            norm = normalize_phrase(utterance)
            if re.search(
                r"\b(it|its|that|this|they|them|their|there|he|she|his|her|more|else|also|too|again|why)\b",
                norm,
            ) or re.match(r"^(?:and|what about|how about)\b", norm):
                return turns[-1]
            return []

        selected = turns[-4:]
        return [msg for turn in selected for msg in turn]

    async def _run_prompt_skill(self, prompt: str) -> str:
        messages = [
            {"role": "system", "content": self._build_voice_system_prompt()},
            {"role": "user", "content": prompt},
        ]
        resp = await self.llm.chat(
            messages=messages,
            temperature=0.4,
            max_tokens=220,
        )
        reply = _polish_spoken_reply(resp.text)
        if not reply:
            resp = await self.llm.chat(
                messages=messages,
                temperature=0.4,
                max_tokens=220,
                force_no_think=True,
            )
            reply = _polish_spoken_reply(resp.text)
        return reply or "Done."

    def _should_consult_decision_model(self, utterance: str) -> bool:
        """Tier 0.5 fast intent gate: bypass Tier 1 JSON router for pure conversation and lookalikes."""
        norm = normalize_phrase(utterance)
        if not norm:
            return False
        if norm in _CHAT_FAST_BYPASS_PHRASES:
            return False
        if (
            _NON_LOCAL_TIME_RE.search(norm)
            or _HISTORICAL_DATE_RE.search(norm)
            or _MATH_VOLUME_RE.search(norm)
            or _SLEEP_ADVICE_RE.search(norm)
        ):
            return False
        if (
            _ASSISTANT_MEMORY_RE.search(norm)
            and not _SYSTEM_RAM_RE.search(norm)
            and not re.search(r"\b(?:pointer|pointers|trigger|triggers|shortcut|shortcuts|command|commands)\b", norm)
        ):
            return False

        # Check overlap with user-defined custom commands
        u_tokens = {tok for tok in norm.split() if len(tok) >= 3}
        for cmd in self.registry.list_user_commands():
            names = [cmd.get("name", ""), *(cmd.get("aliases") or [])]
            for nm in names:
                c_norm = normalize_phrase(nm)
                if not c_norm:
                    continue
                c_tokens = {tok for tok in c_norm.split() if len(tok) >= 3}
                if u_tokens & c_tokens:
                    return True
                if fuzz.partial_ratio(norm, c_norm) >= 80:
                    return True

        return bool(_DOMAIN_SIGNAL_RE.search(norm))

    def _build_decision_system_prompt(self) -> str:
        user_cmds = [
            {"id": c["id"], "name": c["name"], "desc": c["description"]}
            for c in self.registry.list_user_commands()
        ]
        pointers = [
            {"trigger": p["trigger"], "instruction": p["instruction"]}
            for p in self.registry.list_pointers()
        ]
        cfg = self.config.get()
        models_str = ", ".join(
            f"L{m.get('level')} {m.get('tier_name')} ({m.get('model_name')})"
            for m in cfg.get("models", [])
        )
        return (
            "You are Callie's intent router. Return ONLY one valid JSON object. "
            'Default to {"action":"chat_generate"} for conversation, greetings, general knowledge, math, or anything not explicitly requesting a desktop/Callie action. '
            "Omit unused fields.\n"
            "Built-in commands:\n"
            "- system.get_time (): local clock time\n"
            "- system.get_date (): today's local date\n"
            "- system.status (): computer hardware CPU, RAM, disk, battery (never for Callie's remembered user facts/memories)\n"
            "- audio.set_volume (level: 0..100)\n"
            "- audio.adjust_volume (delta: -100..100)\n"
            "- audio.mute (state: mute|unmute|toggle)\n"
            "- media.control (action: play_pause|play|pause|next|previous)\n"
            "- timer.set (seconds: int, label?: str)\n"
            "- timer.cancel (): cancel active timers\n"
            "- desktop.open_app (app: terminal|files|browser|firefox|calculator|settings|editor|system monitor)\n"
            "- desktop.lock_screen (): lock desktop\n"
            "- settings.get (): read current model/voice/settings\n"
            "- callie.list_voices, callie.list_commands, callie.list_pointers, callie.sleep, callie.disconnect\n"
            "Settings keys for update_setting: active_model_id, tts_voice_id, tts_speed, tts_volume, "
            "tts_noise_scale, tts_noise_w, tts_sentence_silence, sleep_timeout_sec, direct_pointers_in_sleep, space_to_send, earcons_enabled, open_ui.\n"
            f"Available models (active={cfg.get('active_model_id')}): {models_str}\n"
            f"User commands: {json.dumps(user_cmds) if user_cmds else 'none'}\n"
            f"Active pointers: {json.dumps(pointers) if pointers else 'none'}\n"
            "Examples:\n"
            '- "What planet are we on?" -> {"action":"chat_generate"}\n'
            '- "What\'s up in the neighborhood?" -> {"action":"chat_generate"}\n'
            '- "Set a 90 second timer for tea" -> {"action":"execute_command","command_id":"timer.set","args":{"seconds":90,"label":"tea"}}\n'
            '- "Make your voice British" -> {"action":"update_setting","setting_key":"tts_voice_id","setting_value":"british"}\n'
            '- "Whenever I say red alert, lock my computer" -> {"action":"create_pointer","trigger_phrase":"red alert","instruction":"lock my computer","command_id":"desktop.lock_screen"}\n'
            '- "Create a command called morning check that reports time and status" -> {"action":"create_command","command_name":"morning check","command_kind":"composite","command_description":"Report time and status","steps":[{"command_id":"system.get_time"},{"command_id":"system.status"}]}'
        )

    def _validate_setting_update(self, key: str, val: Any, norm: str) -> bool:
        if key not in _ALLOWED_SETTING_KEYS or val is None or val == "":
            return False
        if key in ("active_model_id", "model", "model_hint"):
            return bool(re.search(r"\b(model|level|tier|reflex|nimble|balanced|capable|ceiling|qwen|gpt|ollama|l[1-9])\b", norm))
        if key in ("tts_voice_id", "voice", "voice_id"):
            return bool(re.search(r"\b(voice|accent|british|uk|us|female|male|piper|ryan|cori|amy|lessac|kristin|alba|joe|system)\b", norm))
        if key in ("tts_speed", "tts_rate"):
            return bool(re.search(r"\b(fast|faster|slow|slower|speed|rate|pace)\b", norm))
        if key == "tts_volume":
            return bool(re.search(r"\b(voice|speech|tts|louder|quieter|softer|volume)\b", norm))
        if key in ("tts_noise_scale", "tts_noise_w"):
            return bool(re.search(r"\b(expressive|expressively|inflection|calm|calmer|cadence|rhythm)\b", norm))
        if key == "tts_sentence_silence":
            return bool(re.search(r"\b(pause|pauses|silence)\b", norm))
        if key == "sleep_timeout_sec":
            return bool(re.search(r"\b(sleep|timeout|timer|inactivity)\b", norm))
        if key == "direct_pointers_in_sleep":
            return bool(re.search(r"\b(pointer|pointers|sleep)\b", norm))
        if key == "space_to_send":
            return bool(re.search(r"\b(space|spacebar|manual|auto)\b", norm)) and bool(
                re.search(r"\b(send|sending|mode|voice|input|draft|buffer|press|pressing|require)\b", norm)
            )
        if key == "earcons_enabled":
            return bool(re.search(r"\b(earcon|earcons|chime|chimes|feedback|sound)\b", norm))
        if key == "open_ui":
            return bool(re.search(r"\b(open|show|transcript|memory|memories|model|models|voice|voices|command|commands|setting|settings|window|ui|recognition|speech|stt|mic|microphone|benchmark)\b", norm))
        return False

    def _validate_model_decision(self, parsed: dict[str, Any], utterance: str) -> bool:
        """Normalize minor field slips and reject hallucinated non-chat actions from weak models."""
        action = str(parsed.get("action", "")).strip()
        norm = normalize_phrase(utterance)
        if not action or action == "chat_generate":
            return False

        if action == "create_pointer":
            trig = normalize_phrase(str(parsed.get("trigger_phrase", "")))
            instr = str(parsed.get("instruction", "")).strip()
            if not trig or not instr or is_wake_token(trig):
                return False
            return bool(re.search(r"\b(when\s+i\s+say|whenever\s+i\s+say|pointer|trigger|shortcut|bind|map|link|alias)\b", norm))

        if action == "unset_pointer":
            if re.search(r"\bmemor(?:y|ies)\b", norm):
                return False
            return bool(re.search(r"\b(unset|unmap|stop\s+doing\s+that|pointer|pointers|trigger|triggers|shortcut|shortcuts)\b", norm))

        if action == "create_command":
            name = str(parsed.get("command_name", "")).strip()
            if not name:
                return False
            return bool(re.search(r"\b(create|make|define|add|new|build|save|command|macro|skill|shortcut)\b", norm))

        if action == "delete_command":
            name = str(parsed.get("command_name", "") or parsed.get("command_id", "")).strip()
            if not name:
                return False
            return bool(re.search(r"\b(delete|remove|unset|drop|forget)\b", norm)) and (
                "command" in norm or self.registry.get_user_command(name) is not None
            )

        if action == "update_setting":
            if not parsed.get("setting_key") and isinstance(parsed.get("args"), dict):
                args_dict = parsed["args"]
                if "key" in args_dict:
                    parsed["setting_key"] = args_dict.get("key")
                if "value" in args_dict and "setting_value" not in parsed:
                    parsed["setting_value"] = args_dict.get("value")
            key = str(parsed.get("setting_key", "")).strip()
            val = parsed.get("setting_value")
            return self._validate_setting_update(key, val, norm)

        if action == "execute_command":
            cid = str(parsed.get("command_id", "")).strip()
            args = parsed.get("args") if isinstance(parsed.get("args"), dict) else {}
            if not cid:
                return False

            if cid not in BUILTIN_COMMANDS:
                ucmd = self.registry.get_user_command(cid)
                if ucmd is None:
                    return False
                if re.search(r"\b(run|execute|command)\b", norm):
                    return True
                u_tokens = {tok for tok in norm.split() if len(tok) >= 3}
                cname = normalize_phrase(ucmd.get("name", ""))
                c_tokens = {tok for tok in cname.split() if len(tok) >= 3}
                return bool(u_tokens & c_tokens) or fuzz.partial_ratio(norm, cname) >= 75

            if cid == "system.get_time":
                if _ASSISTANT_MEMORY_RE.search(norm) and not _SYSTEM_RAM_RE.search(norm):
                    return False
                return bool(re.search(r"\b(time|clock|hour)\b", norm)) and not _NON_LOCAL_TIME_RE.search(norm)
            if cid == "system.get_date":
                if _ASSISTANT_MEMORY_RE.search(norm) and not _SYSTEM_RAM_RE.search(norm):
                    return False
                if _HISTORICAL_DATE_RE.search(norm) or re.search(
                    r"\b(weather|forecast|temperature|rain|snow|planet|earth|moon|mars|neighborhood|"
                    r"christmas|halloween|easter|thanksgiving|new\s+year|valentine|fall\s+on|lands\s+on|until)\b",
                    norm,
                ):
                    return False
                return bool(re.search(r"(?:\bdate\b|\bday\s+is\s+it\b|\bday\s+of\s+the\s+week\b|\bday\s+is\s+today\b|\btoday\s+s\s+date\b|\btodays\s+date\b|\bwhat\s+day\b.*\btoday\b)", norm))
            if cid == "system.status":
                if re.match(r"^(?:how\s+are\s+you|how\s+is\s+it\s+going|how\s+s\s+it\s+going)\b", norm):
                    return False
                if re.match(r"^(?:why\s+do|explain|what\s+is\s+a|what\s+are)\b", norm):
                    return False
                if _ASSISTANT_MEMORY_RE.search(norm) and not _SYSTEM_RAM_RE.search(norm):
                    return False
                return bool(
                    _SYSTEM_RAM_RE.search(norm)
                    or re.search(r"\b(status|cpu|ram|swap|vram|disk|storage|battery|computer|system|pc|laptop|machine|hardware)\b", norm)
                )
            if cid in ("audio.set_volume", "audio.adjust_volume", "audio.mute"):
                if _MATH_VOLUME_RE.search(norm):
                    return False
                return bool(re.search(r"\b(volume|mute|unmute|louder|quieter|softer|audio|sound)\b", norm))
            if cid == "media.control":
                return bool(re.search(r"\b(media|music|song|track|playback|play|pause|resume|skip|next|previous)\b", norm))
            if cid == "timer.set":
                if re.match(r"^(?:what\s+is|explain|how\s+does)\b", norm):
                    return False
                try:
                    sec = float(args.get("seconds", 0))
                except (TypeError, ValueError):
                    sec = 0.0
                return sec > 0 and bool(re.search(r"\b(timer|countdown|alarm)\b", norm))
            if cid == "timer.cancel":
                return bool(re.search(r"\b(timer|timers|countdown|alarm)\b", norm)) and bool(re.search(r"\b(cancel|stop|clear|delete|remove)\b", norm))
            if cid == "desktop.open_app":
                app_name = str(args.get("app", "")).strip()
                if not app_name or re.match(r"^(?:what|why|how|explain)\b", norm):
                    return False
                return bool(re.search(r"\b(open|launch|start)\b", norm))
            if cid == "desktop.lock_screen":
                return bool(re.search(r"\block\b", norm)) and bool(re.search(r"\b(screen|computer|desktop|pc|laptop|session)\b", norm))
            if cid == "settings.get":
                if _ASSISTANT_MEMORY_RE.search(norm) and not _SYSTEM_RAM_RE.search(norm):
                    return False
                return bool(re.search(r"\b(setting|settings|model|voice|config|configuration)\b", norm))
            if cid == "settings.update":
                return self._validate_setting_update(str(args.get("key", "")).strip(), args.get("value"), norm)
            if cid == "callie.list_voices":
                return bool(re.search(r"\b(voice|voices)\b", norm))
            if cid == "callie.list_commands":
                return bool(re.search(r"\b(command|commands)\b", norm))
            if cid == "callie.list_pointers":
                return bool(re.search(r"\b(pointer|pointers|trigger|triggers|shortcut|shortcuts)\b", norm))
            if cid == "callie.sleep":
                if _SLEEP_ADVICE_RE.search(norm):
                    return False
                if re.search(
                    r"\b(go\s+to\s+sleep|sleep\s+now|enter\s+sleep|time\s+to\s+sleep|"
                    r"go\s+back\s+to\s+sleep|put\s+(?:yourself|callie)\s+to\s+sleep|take\s+a\s+nap)\b",
                    norm,
                ):
                    return True
                return len(norm.split()) <= 4 and bool(re.search(r"\b(sleep|nap)\b", norm))
            if cid == "callie.disconnect":
                return bool(re.search(r"\b(disconnect|stop\s+listening|microphone|mic)\b", norm))

        return False

    async def route(self, text: str, allow_pointer_lookup: bool = True) -> RouteResult:
        t0 = time.perf_counter()
        utterance = (text or "").strip()
        if not utterance:
            return RouteResult("", "", "tree", "empty", 0.0)

        # ------------------------------------------------------------------
        # Tier 0: Deterministic Decision Tree
        # ------------------------------------------------------------------
        tree_hit = evaluate_decision_tree(utterance, self.registry)
        if tree_hit is not None:
            if tree_hit.action == "execute_pointer" and not allow_pointer_lookup:
                tree_hit = None

        if tree_hit is not None:
            result = await self._handle_tree_decision(tree_hit, utterance, t0)
            if result.tier != "error":
                self._append_history(utterance, result.spoken_text)
            return result

        # ------------------------------------------------------------------
        # Tier 0.5 & Tier 1: Intent Gate + Stateless JSON Decision Model
        # ------------------------------------------------------------------
        if self._should_consult_decision_model(utterance):
            decision_messages = [
                {"role": "system", "content": self._build_decision_system_prompt()},
                {"role": "user", "content": utterance},
            ]
            try:
                d_resp = await self.llm.chat(
                    messages=decision_messages,
                    json_schema=DECISION_JSON_SCHEMA,
                    temperature=0.05,
                    max_tokens=220,
                    force_no_think=True,
                )
                parsed = _extract_json_object(d_resp.text)
            except Exception as exc:
                log.warning("Tier 1 decision model error: %s", exc)
                elapsed = (time.perf_counter() - t0) * 1000.0
                msg = f"I couldn't reach the language model ({exc.__class__.__name__})."
                return RouteResult(msg, f"{msg}\n[{exc}]", "error", "llm_unreachable", elapsed, earcon="error")

            if parsed and parsed.get("action") != "chat_generate":
                if self._validate_model_decision(parsed, utterance):
                    res = await self._handle_model_decision(parsed, utterance, d_resp.model_label, t0)
                    if res is not None:
                        if res.tier != "error":
                            self._append_history(utterance, res.spoken_text)
                        return res
                else:
                    log.debug("Rejected implausible Tier 1 decision for %r: %s", utterance, parsed)

        # ------------------------------------------------------------------
        # Tier 2: Ordinary Generative LLM + Memory Tool Calling
        # ------------------------------------------------------------------
        try:
            max_tool_rounds = 5
            g_messages: list[dict[str, Any]] = [
                {"role": "system", "content": self._build_voice_system_prompt(utterance)},
                *self._select_chat_history(utterance),
                {"role": "user", "content": utterance},
            ]
            executed_tools: list[dict[str, Any]] = []
            memories_changed = False
            tool_earcon: str | None = None
            reply = ""
            last_resp = None
            mem_intent = _classify_memory_intent(utterance)
            mutation_nudge_sent = False

            for _round in range(max_tool_rounds):
                g_resp = await self.llm.chat(
                    messages=g_messages,
                    json_schema=None,
                    temperature=0.5,
                    max_tokens=384,
                    tools=MEMORY_TOOLS,
                )
                last_resp = g_resp

                if not g_resp.tool_calls:
                    reply = _polish_spoken_reply(g_resp.text, utterance)
                    if not reply:
                        g_resp = await self.llm.chat(
                            messages=g_messages,
                            json_schema=None,
                            temperature=0.5,
                            max_tokens=384,
                            force_no_think=True,
                            tools=MEMORY_TOOLS,
                        )
                        last_resp = g_resp
                        if not g_resp.tool_calls:
                            reply = _polish_spoken_reply(g_resp.text, utterance)
                    if not g_resp.tool_calls:
                        has_mutated = any(
                            t["name"] in _MUTATING_MEMORY_TOOLS and t["ok"]
                            for t in executed_tools
                        )
                        if (
                            reply
                            and not has_mutated
                            and not mutation_nudge_sent
                            and (mem_intent == "mutate" or _reply_claims_unexecuted_memory_write(reply))
                        ):
                            mutation_nudge_sent = True
                            g_messages.append({"role": "assistant", "content": g_resp.text or reply})
                            g_messages.append({
                                "role": "user",
                                "content": (
                                    "[System tool check: No memory write tool was called yet, so nothing was "
                                    "saved or modified on disk. Emit the required tool call (save_memory, "
                                    "update_memory, delete_memory, or clear_memories) right now with concrete "
                                    "arguments, then give a brief spoken confirmation.]"
                                ),
                            })
                            reply = ""
                            continue
                        break

                if g_resp.tool_calls:
                    assistant_tcs = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": tc.arguments},
                        }
                        for tc in g_resp.tool_calls
                    ]
                    g_messages.append({
                        "role": "assistant",
                        "content": g_resp.text,
                        "tool_calls": assistant_tcs,
                    })
                    round_changed = False
                    for tc in g_resp.tool_calls:
                        t_res = execute_memory_tool(tc.name, tc.arguments, self.memories, utterance=utterance)
                        memories_changed = memories_changed or t_res.memories_changed
                        round_changed = round_changed or t_res.memories_changed
                        if t_res.earcon:
                            tool_earcon = t_res.earcon
                        executed_tools.append({
                            "id": tc.id,
                            "name": tc.name,
                            "arguments": tc.arguments,
                            "ok": t_res.ok,
                            "payload": t_res.payload,
                            "display": t_res.display_summary,
                            "spoken_fallback": t_res.spoken_fallback,
                        })
                        g_messages.append({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "tool_name": tc.name,
                            "content": json.dumps(t_res.payload),
                        })
                    if round_changed:
                        g_messages[0]["content"] = self._build_voice_system_prompt(utterance)

            if not reply and executed_tools:
                final_resp = await self.llm.chat(
                    messages=g_messages,
                    json_schema=None,
                    temperature=0.4,
                    max_tokens=300,
                    force_no_think=True,
                    tools=None,
                )
                last_resp = final_resp
                reply = _polish_spoken_reply(final_resp.text, utterance)
                if not reply:
                    reply = executed_tools[-1]["spoken_fallback"]

            if not reply:
                reply = "I didn't generate a response for that."

            has_mutated = any(t["name"] in _MUTATING_MEMORY_TOOLS and t["ok"] for t in executed_tools)
            if not has_mutated and _reply_claims_unexecuted_memory_write(reply):
                is_delete_or_clear = bool(
                    re.search(r"\b(?:forget|delete|remove|erase|wipe|clear)\b", normalize_phrase(utterance))
                )
                fallback_item = (
                    None
                    if is_delete_or_clear
                    else _extract_fallback_memory_save(utterance, self._recent_user_utterances())
                )
                if fallback_item is not None:
                    fact, cat, pinned = fallback_item
                    t_args = {"content": fact, "category": cat, "pinned": pinned}
                    t_res = execute_memory_tool("save_memory", t_args, self.memories, utterance=utterance)
                    if t_res.ok:
                        memories_changed = memories_changed or t_res.memories_changed
                        if t_res.earcon:
                            tool_earcon = t_res.earcon
                        executed_tools.append({
                            "id": f"call_fallback_{len(executed_tools) + 1}",
                            "name": "save_memory",
                            "arguments": t_args,
                            "ok": t_res.ok,
                            "payload": t_res.payload,
                            "display": t_res.display_summary,
                            "spoken_fallback": t_res.spoken_fallback,
                        })
                        if _reply_is_deferred_memory_promise(reply):
                            reply = f"Got it, I've saved that to your memories: {fact}."
                if not any(t["name"] in _MUTATING_MEMORY_TOOLS and t["ok"] for t in executed_tools):
                    reply = (
                        "I haven't saved that to your memories yet. "
                        "Please tell me what you'd like me to remember and I'll store it."
                    )

            elapsed = (time.perf_counter() - t0) * 1000.0
            self._append_history(utterance, reply, tool_calls=executed_tools)
            assert last_resp is not None
            if executed_tools:
                tool_names = ", ".join(dict.fromkeys(t["name"] for t in executed_tools))
                tier = "tool+llm"
                route_label = f"Tools ({tool_names}) · {last_resp.model_label}"
            else:
                tier = "decision+llm"
                route_label = f"LLM · {last_resp.model_label}"
            return RouteResult(
                spoken_text=reply,
                display_text=reply,
                tier=tier,
                route_label=route_label,
                latency_ms=elapsed,
                model_used=last_resp.model_id,
                earcon=tool_earcon,
                memories_changed=memories_changed,
                tool_calls=executed_tools,
            )
        except Exception as exc:
            log.warning("Tier 2 LLM generation error: %s", exc)
            elapsed = (time.perf_counter() - t0) * 1000.0
            msg = f"Model generation failed ({exc.__class__.__name__})."
            return RouteResult(msg, f"{msg}\n[{exc}]", "error", "llm_error", elapsed, earcon="error")

    async def _handle_tree_decision(self, dec: Any, utterance: str, t0: float) -> RouteResult:
        if dec.action == "execute_builtin" and dec.command_id:
            cmd_res = await execute_builtin_command(dec.command_id, dec.args, self.cmd_ctx)
            elapsed = (time.perf_counter() - t0) * 1000.0
            return RouteResult(
                spoken_text=cmd_res.spoken_text,
                display_text=cmd_res.display_text or cmd_res.spoken_text,
                tier="tree",
                route_label=f"Tree → {dec.command_id}",
                latency_ms=elapsed,
                earcon=cmd_res.earcon,
                state_transition=cmd_res.state_transition,
                config_changed=cmd_res.config_changed,
                registry_changed=cmd_res.registry_changed,
            )

        if dec.action == "execute_user_command" and dec.user_command:
            cmd_res = await execute_user_command(dec.user_command, utterance, self.cmd_ctx)
            elapsed = (time.perf_counter() - t0) * 1000.0
            return RouteResult(
                spoken_text=cmd_res.spoken_text,
                display_text=cmd_res.display_text or cmd_res.spoken_text,
                tier="tree",
                route_label=f"Command → {dec.user_command['name']}",
                latency_ms=elapsed,
                earcon=cmd_res.earcon,
                state_transition=cmd_res.state_transition,
                config_changed=cmd_res.config_changed,
            )

        if dec.action == "execute_pointer" and dec.pointer:
            ptr = dec.pointer
            self.registry.mark_pointer_triggered(ptr["trigger_norm"])
            target_type = ptr.get("target_type", "instruction")
            cmd_id = ptr.get("command_id")

            if target_type == "command" and cmd_id:
                if cmd_id in BUILTIN_COMMANDS:
                    cmd_res = await execute_builtin_command(cmd_id, ptr.get("args"), self.cmd_ctx)
                else:
                    ucmd = self.registry.get_user_command(cmd_id)
                    if ucmd:
                        cmd_res = await execute_user_command(ucmd, ptr.get("instruction", ""), self.cmd_ctx)
                    else:
                        cmd_res = CommandResult(False, f"Target command {cmd_id} no longer exists.")
                elapsed = (time.perf_counter() - t0) * 1000.0
                return RouteResult(
                    spoken_text=cmd_res.spoken_text,
                    display_text=cmd_res.display_text or cmd_res.spoken_text,
                    tier="pointer",
                    route_label=f"Pointer '{ptr['trigger']}' → {cmd_id}",
                    latency_ms=elapsed,
                    earcon=cmd_res.earcon,
                    state_transition=cmd_res.state_transition,
                    config_changed=cmd_res.config_changed,
                    registry_changed=True,
                )

            # Instruction pointer fallback: run stored instruction without re-matching pointer
            nested = await self.route(ptr.get("instruction", ""), allow_pointer_lookup=False)
            elapsed = (time.perf_counter() - t0) * 1000.0
            return RouteResult(
                spoken_text=nested.spoken_text,
                display_text=nested.display_text,
                tier="pointer",
                route_label=f"Pointer '{ptr['trigger']}' → {nested.route_label}",
                latency_ms=elapsed,
                model_used=nested.model_used,
                earcon=nested.earcon,
                state_transition=nested.state_transition,
                config_changed=nested.config_changed,
                registry_changed=True,
                memories_changed=nested.memories_changed,
                tool_calls=nested.tool_calls,
            )

        if dec.action == "create_pointer" and dec.trigger and dec.instruction:
            return await self._bind_pointer(dec.trigger, dec.instruction, t0, "tree")

        if dec.action == "unset_pointer":
            return self._unset_pointer(dec.trigger, t0, "tree")

        return RouteResult("Unsupported decision.", "Unsupported decision.", "error", "tree_err", 0.0)

    async def _bind_pointer(
        self,
        trigger: str,
        instruction: str,
        t0: float,
        source_tier: str,
        explicit_command_id: str | None = None,
        explicit_args: dict[str, Any] | None = None,
    ) -> RouteResult:
        target_type = "instruction"
        cmd_id = explicit_command_id
        args = explicit_args or {}

        if not cmd_id:
            builtin = resolve_builtin_command(instruction)
            if builtin is not None:
                cmd_id, args, _reason = builtin
            else:
                ucmd = self.registry.match_user_command(instruction)
                if ucmd is not None:
                    cmd_id = ucmd["id"]

        if cmd_id:
            target_type = "command"

        try:
            ptr = self.registry.set_pointer(
                trigger=trigger,
                instruction=instruction,
                target_type=target_type,
                command_id=cmd_id,
                args=args,
            )
        except ValueError as exc:
            elapsed = (time.perf_counter() - t0) * 1000.0
            msg = str(exc)
            return RouteResult(msg, msg, "error", "bind_pointer_rejected", elapsed, earcon="error")
        elapsed = (time.perf_counter() - t0) * 1000.0
        target_desc = cmd_id if cmd_id else instruction
        spoken_instr = instruction[0].lower() + instruction[1:] if instruction else instruction
        spoken = f"Got it. When you say {ptr['trigger']}, I'll {spoken_instr}."
        return RouteResult(
            spoken_text=spoken,
            display_text=spoken,
            tier=source_tier,
            route_label=f"Bind Pointer '{ptr['trigger']}' → {target_desc}",
            latency_ms=elapsed,
            earcon="learned",
            registry_changed=True,
        )

    def _unset_pointer(self, trigger_or_last: str | None, t0: float, source_tier: str) -> RouteResult:
        removed = self.registry.unset_pointer(trigger_or_last)
        elapsed = (time.perf_counter() - t0) * 1000.0
        if removed:
            spoken = f"Unset the {removed['trigger']} pointer."
            return RouteResult(
                spoken_text=spoken,
                display_text=spoken,
                tier=source_tier,
                route_label=f"Unset Pointer '{removed['trigger']}'",
                latency_ms=elapsed,
                earcon="sleep",
                registry_changed=True,
            )
        spoken = "I couldn't find a matching pointer to unset."
        return RouteResult(
            spoken_text=spoken,
            display_text=spoken,
            tier=source_tier,
            route_label="Unset Pointer (not found)",
            latency_ms=elapsed,
            earcon="error",
        )

    def _infer_composite_steps(
        self,
        parsed: dict[str, Any],
        utterance: str,
        desc: str,
    ) -> list[dict[str, Any]]:
        """Recover composite steps when a small Tier 1 model omits the steps array."""
        cid = str(parsed.get("command_id", "")).strip()
        if cid in BUILTIN_COMMANDS:
            return [{"command_id": cid, "args": parsed.get("args") or {}}]

        steps: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for src in (utterance, desc):
            if not src:
                continue
            m_body = re.search(r"\b(?:that|which|to)\s+(.+)$", src, flags=re.IGNORECASE)
            body = m_body.group(1) if m_body else src
            for raw_clause in re.split(r"\s*(?:,|\band\b|\bthen\b)\s*", body, flags=re.IGNORECASE):
                clause = raw_clause.strip(" .?!,")
                if not clause:
                    continue
                resolved = resolve_builtin_command(clause)
                if resolved is not None:
                    r_cid, r_args, _ = resolved
                    if r_cid not in seen_ids:
                        steps.append({"command_id": r_cid, "args": r_args})
                        seen_ids.add(r_cid)
                    continue
                cnorm = normalize_phrase(clause)
                inferred: tuple[str, dict[str, Any]] | None = None
                if re.search(r"\b(time|clock)\b", cnorm):
                    inferred = ("system.get_time", {})
                elif re.search(r"\b(date|day)\b", cnorm):
                    inferred = ("system.get_date", {})
                elif re.search(r"\b(status|cpu|memory|ram|battery|disk)\b", cnorm):
                    inferred = ("system.status", {})
                elif re.search(r"\bunmute\b", cnorm):
                    inferred = ("audio.mute", {"state": "unmute"})
                elif re.search(r"\bmute\b", cnorm):
                    inferred = ("audio.mute", {"state": "mute"})
                elif re.search(r"\bvolume\b", cnorm):
                    inferred = ("audio.adjust_volume", {"delta": -10 if "down" in cnorm else 10})
                if inferred and inferred[0] not in seen_ids:
                    steps.append({"command_id": inferred[0], "args": inferred[1]})
                    seen_ids.add(inferred[0])
            if steps:
                return steps
        return steps

    async def _handle_model_decision(
        self,
        parsed: dict[str, Any],
        utterance: str,
        model_label: str,
        t0: float,
    ) -> RouteResult | None:
        action = str(parsed.get("action", ""))

        if action == "execute_command":
            cid = str(parsed.get("command_id", "")).strip()
            args = parsed.get("args") if isinstance(parsed.get("args"), dict) else {}
            if cid in BUILTIN_COMMANDS:
                res = await execute_builtin_command(cid, args, self.cmd_ctx)
                elapsed = (time.perf_counter() - t0) * 1000.0
                return RouteResult(
                    spoken_text=res.spoken_text,
                    display_text=res.display_text or res.spoken_text,
                    tier="decision+cmd",
                    route_label=f"Decision ({model_label}) → {cid}",
                    latency_ms=elapsed,
                    model_used=model_label,
                    earcon=res.earcon,
                    state_transition=res.state_transition,
                    config_changed=res.config_changed,
                )
            ucmd = self.registry.get_user_command(cid)
            if ucmd is not None:
                res = await execute_user_command(ucmd, utterance, self.cmd_ctx)
                elapsed = (time.perf_counter() - t0) * 1000.0
                return RouteResult(
                    spoken_text=res.spoken_text,
                    display_text=res.display_text or res.spoken_text,
                    tier="decision+cmd",
                    route_label=f"Decision ({model_label}) → {ucmd['name']}",
                    latency_ms=elapsed,
                    model_used=model_label,
                    earcon=res.earcon,
                    state_transition=res.state_transition,
                    config_changed=res.config_changed,
                )
            return None

        if action == "create_pointer":
            trig = str(parsed.get("trigger_phrase", "")).strip()
            instr = str(parsed.get("instruction", "")).strip()
            cid = str(parsed.get("command_id", "")).strip() or None
            args = parsed.get("args") if isinstance(parsed.get("args"), dict) else {}
            if trig and instr:
                return await self._bind_pointer(trig, instr, t0, "decision+cmd", cid, args)
            return None

        if action == "unset_pointer":
            trig = str(parsed.get("trigger_phrase", "__LAST__")).strip() or "__LAST__"
            return self._unset_pointer(trig, t0, "decision+cmd")

        if action == "create_command":
            name = str(parsed.get("command_name", "")).strip()
            kind = str(parsed.get("command_kind", "prompt_skill")).strip()
            desc = str(parsed.get("command_description", "")).strip()
            steps = parsed.get("steps") or []
            prompt_tpl = str(parsed.get("prompt_template", "")).strip()

            if kind == "composite" and not steps:
                steps = self._infer_composite_steps(parsed, utterance, desc)
                if not steps:
                    kind = "prompt_skill"
                    prompt_tpl = prompt_tpl or desc or name

            payload = {
                "name": name,
                "description": desc,
                "kind": kind,
                "steps": steps,
                "prompt_template": prompt_tpl,
                "shell_template": str(parsed.get("shell_template", "")),
            }
            ok, msg, saved = self.registry.upsert_user_command(payload)
            elapsed = (time.perf_counter() - t0) * 1000.0
            if ok and saved:
                spoken = f"Created command {saved['name']}."
                return RouteResult(
                    spoken_text=spoken,
                    display_text=spoken,
                    tier="decision+cmd",
                    route_label=f"Decision ({model_label}) → New Command '{saved['name']}'",
                    latency_ms=elapsed,
                    model_used=model_label,
                    earcon="learned",
                    registry_changed=True,
                )
            return RouteResult(msg, msg, "error", f"Create Command Failed: {msg}", elapsed, earcon="error")

        if action == "delete_command":
            name = str(parsed.get("command_name", "") or parsed.get("command_id", "")).strip()
            removed = self.registry.delete_user_command(name)
            elapsed = (time.perf_counter() - t0) * 1000.0
            if removed:
                spoken = f"Deleted command {removed['name']}."
                return RouteResult(
                    spoken_text=spoken,
                    display_text=spoken,
                    tier="decision+cmd",
                    route_label=f"Decision ({model_label}) → Delete '{removed['name']}'",
                    latency_ms=elapsed,
                    model_used=model_label,
                    earcon="sleep",
                    registry_changed=True,
                )
            spoken = f"I couldn't find a custom command named {name}."
            return RouteResult(spoken, spoken, "decision+cmd", "Delete Command (not found)", elapsed)

        if action == "update_setting":
            key = str(parsed.get("setting_key", "")).strip()
            val = parsed.get("setting_value")
            res = await execute_builtin_command("settings.update", {"key": key, "value": val}, self.cmd_ctx)
            elapsed = (time.perf_counter() - t0) * 1000.0
            return RouteResult(
                spoken_text=res.spoken_text,
                display_text=res.display_text or res.spoken_text,
                tier="decision+cmd",
                route_label=f"Decision ({model_label}) → Setting {key}",
                latency_ms=elapsed,
                model_used=model_label,
                earcon=res.earcon,
                config_changed=res.config_changed,
            )

        return None

    @staticmethod
    def _compact_tool_payload(payload: dict[str, Any]) -> str:
        if isinstance(payload.get("memories"), list) and len(payload["memories"]) > 5:
            trimmed = {**payload, "memories": payload["memories"][:5], "truncated_for_history": True}
            return json.dumps(trimmed)
        return json.dumps(payload)

    def _append_history(
        self,
        user_text: str,
        assistant_text: str,
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> None:
        if not user_text:
            if assistant_text:
                self.history.append({"role": "assistant", "content": assistant_text})
            return
        self.history.append({"role": "user", "content": user_text})
        if tool_calls:
            assistant_tcs = [
                {
                    "id": str(tc.get("id") or f"call_{idx + 1}"),
                    "type": "function",
                    "function": {
                        "name": str(tc.get("name") or ""),
                        "arguments": dict(tc.get("arguments") or {})
                        if isinstance(tc.get("arguments"), dict)
                        else {},
                    },
                }
                for idx, tc in enumerate(tool_calls)
                if tc.get("name")
            ]
            if assistant_tcs:
                self.history.append({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": assistant_tcs,
                })
                for idx, tc in enumerate(tool_calls):
                    if not tc.get("name"):
                        continue
                    payload = tc.get("payload")
                    if not isinstance(payload, dict):
                        payload = {"ok": bool(tc.get("ok", True)), "summary": tc.get("display", "")}
                    self.history.append({
                        "role": "tool",
                        "tool_call_id": str(tc.get("id") or f"call_{idx + 1}"),
                        "name": str(tc["name"]),
                        "tool_name": str(tc["name"]),
                        "content": self._compact_tool_payload(payload),
                    })
        if assistant_text:
            self.history.append({"role": "assistant", "content": assistant_text})

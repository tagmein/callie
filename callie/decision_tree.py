"""Tier 0 deterministic decision tree for Callie (<2ms routing, zero LLM tokens)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .about import asks_about_tools, tree_about_topic
from .desk import match_task_command
from .registry import RegistryStore, normalize_phrase
from .wake import is_wake_token, strip_trailing_vocative_wake

_WORD_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

_UNIT_MULTIPLIERS = {
    "second": 1, "seconds": 1, "sec": 1, "secs": 1,
    "minute": 60, "minutes": 60, "min": 60, "mins": 60,
    "hour": 3600, "hours": 3600, "hr": 3600, "hrs": 3600,
}


def parse_spoken_number(token_str: str) -> int | None:
    s = (token_str or "").strip().lower().replace("-", " ")
    m = re.search(r"-?\d+", s)
    if m:
        return int(m.group(0))
    total = 0
    matched = False
    for part in s.split():
        if part in _WORD_NUMBERS:
            total += _WORD_NUMBERS[part]
            matched = True
        elif part == "hundred" and matched:
            total = max(1, total) * 100
        elif part != "and":
            return None
    return total if matched else None


def _parse_quantity_value(qty_str: str) -> float | None:
    q = re.sub(r"\s+", " ", (qty_str or "").strip().lower().replace("-", " "))
    if not q:
        return None
    if re.fullmatch(r"(?:a\s+)?half(?:\s+(?:a|an|of\s+an?))?", q):
        return 0.5
    if re.fullmatch(r"(?:a\s+)?quarter(?:\s+(?:of\s+an?|a|an))?", q):
        return 0.25
    m_half = re.fullmatch(r"(.+?)\s+and\s+a\s+half", q)
    if m_half:
        base = _parse_quantity_value(m_half.group(1))
        return (base + 0.5) if base is not None else None
    if re.fullmatch(r"\d+(?:\.\d+)?", q):
        return float(q)
    if q in ("a", "an"):
        return 1.0
    whole = parse_spoken_number(q)
    return float(whole) if whole is not None else None


def parse_spoken_duration_seconds(text: str) -> int | None:
    """Parse simple, fractional, and compound spoken durations into whole seconds."""
    cleaned = re.sub(r"[,]", " ", (text or "").strip().lower().replace("-", " "))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return None

    seg_re = re.compile(
        r"(?:^|\s+and\s+|\s+)"
        r"([a-z0-9.\s]+?)\s+"
        r"(seconds?|secs?|minutes?|mins?|hours?|hrs?)(?=\s|$)",
        re.IGNORECASE,
    )
    pos = 0
    total_sec = 0.0
    last_mult: int | None = None
    matched = False

    for m in seg_re.finditer(cleaned):
        gap = cleaned[pos:m.start()].strip()
        if gap and gap != "and":
            return None
        qty = _parse_quantity_value(m.group(1))
        if qty is None or qty <= 0:
            return None
        mult = _UNIT_MULTIPLIERS[m.group(2).lower()]
        total_sec += qty * mult
        last_mult = mult
        matched = True
        pos = m.end()

    if not matched:
        return None

    tail = cleaned[pos:].strip()
    if tail:
        if last_mult is not None and re.fullmatch(r"(?:and\s+)?a\s+half", tail):
            total_sec += 0.5 * last_mult
        else:
            return None

    sec = int(round(total_sec))
    return sec if sec >= 1 else None


def _parse_voice_delay_ms(text: str) -> int | None:
    """Parse a submit-delay phrase into milliseconds, from 0 through 5000."""
    raw = re.sub(r"[,]", " ", (text or "").strip().lower().replace("-", " "))
    raw = re.sub(r"[.!?]+$", "", raw).strip()
    raw = re.sub(r"\s+", " ", raw)
    if raw in {"0", "zero", "off", "none", "no delay"}:
        return 0
    if raw in {"half a second", "half second", "a half second"}:
        return 500
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(milliseconds|millisecond|ms|seconds|second|secs|sec)?", raw)
    if not match:
        return None
    qty = float(match.group(1))
    unit = match.group(2) or ""
    if unit.startswith("sec"):
        ms = int(round(qty * 1000))
    elif unit.startswith("milli") or unit == "ms":
        ms = int(round(qty))
    elif qty <= 10:
        ms = int(round(qty * 1000))
    else:
        ms = int(round(qty))
    return max(0, min(5000, ms))


def strip_polite_prefix(text: str) -> str:
    raw = (text or "").strip()
    if not raw:
        return ""
    if re.fullmatch(r"(?:hey|hi|hello|ok|okay)(?:\s+there)?[?!.,]*", raw, flags=re.IGNORECASE):
        return raw.strip(" .?!,")
    s = re.sub(
        r"^(?:please\s+|could you\s+|can you\s+|would you\s+|hey\s+|okay\s+|ok\s+|"
        r"(?:perfect|great|sure|alright|all right)(?:,\s*|\s+))+",
        "",
        raw,
        flags=re.IGNORECASE,
    ).strip(" .?!,")
    s = strip_trailing_vocative_wake(s)
    s = re.sub(r",?\s+(?:please|thanks|thank you)$", "", s, flags=re.IGNORECASE).strip(" .?!,")
    s = strip_trailing_vocative_wake(s).strip(" .?!,")
    return s if s else raw.strip(" .?!,")


@dataclass(slots=True)
class TreeDecision:
    action: str  # execute_builtin | execute_user_command | execute_pointer | create_pointer | unset_pointer
    command_id: str | None = None
    args: dict[str, Any] = field(default_factory=dict)
    trigger: str | None = None
    instruction: str | None = None
    pointer: dict[str, Any] | None = None
    user_command: dict[str, Any] | None = None
    reason: str = ""


_ON_PHONE = r"on\s+(?:my\s+|the\s+)?(?:phone|android)"


def _resolve_phone_command(norm: str) -> tuple[str, dict[str, Any], str] | None:
    """Phrases that name the phone, so desktop commands stay on the desktop."""
    if norm in {
        "phone status",
        "android status",
        "is my phone connected",
        "is the phone connected",
        "is my android connected",
        "check my phone",
        "check the phone",
        "check on my phone",
    } or re.fullmatch(
        r"how(?:\s+s|\s+is|s)\s+(?:my\s+|the\s+)?(?:phone|android)(?:\s+doing|\s+battery)?",
        norm,
    ) or (
        re.search(r"\b(?:phone|android)\b", norm)
        and re.search(r"\b(?:status|connected|battery|plugged|charging|check)\b", norm)
        and not re.search(r"\b(?:open|launch|start|tap|press|touch|click|read|describe)\b", norm)
    ):
        return "phone.status", {}, "phone:status"

    if re.fullmatch(
        r"(?:what(?:\s+s|\s+is|s)\s+on|what\s+do\s+you\s+see\s+on|read|describe)"
        r"\s+(?:my\s+|the\s+)?(?:phone|android)(?:\s+screen)?",
        norm,
    ):
        return "phone.read_screen", {}, "phone:read"

    key = re.fullmatch(
        rf"(?:press\s+|tap\s+|hit\s+|show\s+|go\s+)?(home|back|recents)(?:\s+button)?\s+{_ON_PHONE}",
        norm,
    )
    if key:
        return "phone.key", {"key": key.group(1)}, "phone:key"

    tap = re.fullmatch(
        rf"(?:tap|press|touch|click|hit)\s+(?:the\s+)?(.+?)\s+{_ON_PHONE}",
        norm,
    )
    if tap:
        target = re.sub(r"\s+(?:button|icon)$", "", tap.group(1)).strip()
        if target in {"home", "back", "recents"}:
            return "phone.key", {"key": target}, "phone:key"
        if target:
            return "phone.tap", {"target": target}, "phone:tap"

    opened = re.fullmatch(
        rf"(?:open|launch|start)(?:\s+up)?\s+(?:the\s+|my\s+|a\s+|an\s+)?(.+?)\s+{_ON_PHONE}",
        norm,
    )
    if opened:
        app = re.sub(r"\s+app$", "", opened.group(1)).strip()
        if app and app not in {"phone", "android", "it", "that", "app"}:
            return "phone.open_app", {"app": app}, "phone:open"

    return None


def resolve_builtin_command(text: str) -> tuple[str, dict[str, Any], str] | None:
    """Resolve a cleaned utterance to a built-in command_id + args if deterministic."""
    raw = (text or "").strip()
    cleaned = strip_polite_prefix(raw)
    norm = normalize_phrase(cleaned)
    if not norm:
        return None

    tool_lead = re.match(
        r"^(?:use|run|call|invoke) (?:a |an |the |your |one of your )?(?:external |local )?tools? (?:to |and )?(?:please )?(.+)$",
        norm,
    )
    if tool_lead:
        inner = tool_lead.group(1).strip()
        if inner and inner != norm:
            hit = resolve_builtin_command(inner)
            if hit is not None:
                return hit

    if asks_about_tools(cleaned) or asks_about_tools(norm):
        return "callie.list_tools", {}, "tools:list"

    task_hit = match_task_command(cleaned)
    if task_hit is not None:
        command_id, args = task_hit
        return command_id, args, f"tasks:{command_id.split('.')[-1]}"

    recent = re.fullmatch(
        r"(?:get|read|show) recent(?: messages?)?(?: (?P<count>\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve))?",
        norm,
    )
    if recent:
        raw_count = recent.group("count") or "1"
        count = parse_spoken_number(raw_count)
        if count is not None and count >= 1:
            return "callie.recent", {"index": min(count, 32)}, "recent"

    # --- State transitions ---
    if norm in (
        "go to sleep", "go back to sleep", "you can go to sleep", "time to sleep",
        "sleep now", "sleep", "end call", "end the call", "enter sleep mode",
    ):
        return "callie.sleep", {}, "state:sleep"
    if norm in ("disconnect", "stop listening", "turn off microphone", "disconnect mic", "disconnect microphone"):
        return "callie.disconnect", {}, "state:disconnect"

    # --- Settings inspection ---
    if norm in (
        "what are my settings",
        "show settings",
        "show my settings",
        "current settings",
        "which model am i using",
        "what model am i using",
        "what model is active",
        "current model",
        "which voice are you using",
        "what voice are you using",
        "current voice",
        "what mode are you in",
        "which mode are you in",
        "what mode is this",
        "current mode",
        "what modes do you have",
        "which modes do you have",
    ):
        return "settings.get", {}, "settings:get"

    about_topic = tree_about_topic(raw)
    if about_topic:
        return "callie.about", {"topic": about_topic}, f"about:{about_topic}"

    if norm in ("list voices", "list available voices", "what voices are available", "show voices"):
        return "callie.list_voices", {}, "voices:list"

    # --- Voice settings updates ---
    # 1) Model switching
    m_lvl = re.match(
        r"^(?:switch|change|set)(?:\s+active)?(?:\s+model)?\s+to\s+(?:level\s+|l)([a-z0-9-]+)$",
        norm,
    ) or re.match(
        r"^use\s+(?:the\s+)?(?:level\s+|l)([a-z0-9-]+)(?:\s+model)?$",
        norm,
    )
    if m_lvl:
        num = parse_spoken_number(m_lvl.group(1))
        if num is not None and 1 <= num <= 9:
            return "settings.update", {"key": "active_model_id", "value": f"level {num}"}, "settings:model_level"

    m_tier = re.match(
        r"^(?:switch|change|set)(?:\s+active)?(?:\s+model)?\s+to\s+(?:the\s+)?(reflex|nimble|balanced|adept|capable|max(?:\s+ceiling)?)(?:\s+model)?$",
        norm,
    ) or re.match(
        r"^use\s+(?:the\s+)?(reflex|nimble|balanced|adept|capable|max(?:\s+ceiling)?)(?:\s+model)?$",
        norm,
    )
    if m_tier:
        return "settings.update", {"key": "active_model_id", "value": m_tier.group(1)}, "settings:model_tier"

    m_mod = re.match(
        r"^(?:switch|change|set)(?:\s+the)?(?:\s+active)?\s+model\s+to\s+(.+)$",
        cleaned.lower(),
    ) or re.match(
        r"^use\s+(?:the\s+)?model\s+(.+)$",
        cleaned.lower(),
    )
    if m_mod:
        hint = m_mod.group(1).strip(" .?!\"'")
        return "settings.update", {"key": "active_model_id", "value": hint}, "settings:model_name"

    # 2) Sleep timeout
    m_sleep = re.match(
        r"^(?:set|change)\s+(?:the\s+)?(?:sleep|inactivity)\s+(?:timeout|timer)\s+to\s+([a-z0-9\s-]+?)\s*(seconds?|secs?|minutes?|mins?)?$",
        norm,
    ) or re.match(
        r"^sleep\s+after\s+([a-z0-9\s-]+?)\s*(seconds?|secs?|minutes?|mins?)$",
        norm,
    )
    if m_sleep:
        num = parse_spoken_number(m_sleep.group(1))
        if num is not None:
            unit = (m_sleep.group(2) or "seconds").lower()
            sec = num * 60 if unit.startswith("min") else num
            return "settings.update", {"key": "sleep_timeout_sec", "value": sec}, "settings:sleep_timeout"

    # 2c) Wait after listening before the words are sent on.
    if re.match(r"^(?:disable|turn off)\s+(?:the\s+)?(?:voice|submit|listening)\s+delay$", norm) or norm in (
        "no voice delay",
        "voice delay off",
    ):
        return "settings.update", {"key": "voice_submit_delay_ms", "value": 0}, "settings:voice_delay_off"
    m_delay = re.match(
        r"^(?:set|change)\s+(?:the\s+)?(?:voice|submit|listening)\s+delay\s+to\s+(.+)$",
        re.sub(r"[.!?]+$", "", cleaned).strip().lower(),
    )
    if m_delay:
        delay_ms = _parse_voice_delay_ms(m_delay.group(1))
        if delay_ms is not None:
            return "settings.update", {"key": "voice_submit_delay_ms", "value": delay_ms}, "settings:voice_delay"

    # 2b) Reasoning toggle. Only models that support thinking can turn it on.
    if re.match(
        r"^(?:enable|turn on|activate)\s+thinking(?:\s+mode)?$",
        norm,
    ) or re.match(r"^turn\s+thinking\s+on(?:\s+mode)?$", norm):
        return "settings.update", {"key": "thinking_enabled", "value": True}, "settings:thinking_on"
    if re.match(
        r"^(?:disable|turn off|deactivate|stop)\s+thinking(?:\s+mode)?$",
        norm,
    ) or re.match(r"^turn\s+thinking\s+off(?:\s+mode)?$", norm):
        return "settings.update", {"key": "thinking_enabled", "value": False}, "settings:thinking_off"

    # 2d) Companion mode: companion (usual voice) or helpful (clear-part answers).
    mode_name = re.match(
        r"^(?:switch to|change to|use|enter|enable|turn on|start|set)\s+(?:the\s+)?(companion|helpful)(?:\s+mode)?$",
        norm,
    )
    if mode_name is None:
        mode_name = re.match(
            r"^(?:set|change)\s+(?:the\s+)?mode\s+to\s+(companion|helpful)$",
            norm,
        )
    if mode_name is None and norm in {"helpful mode", "companion mode"}:
        chosen = norm.split()[0]
        return "settings.update", {"key": "companion_mode", "value": chosen}, f"settings:mode_{chosen}"
    if mode_name is not None:
        chosen = mode_name.group(1)
        return "settings.update", {"key": "companion_mode", "value": chosen}, f"settings:mode_{chosen}"

    # 3) Direct pointers in sleep mode
    if re.match(r"^(?:enable|turn on|allow)\s+direct\s+pointers?(?:\s+in\s+sleep(?:\s+mode)?)?$", norm):
        return "settings.update", {"key": "direct_pointers_in_sleep", "value": True}, "settings:direct_pointers_on"
    if re.match(r"^(?:disable|turn off|disallow)\s+direct\s+pointers?(?:\s+in\s+sleep(?:\s+mode)?)?$", norm):
        return "settings.update", {"key": "direct_pointers_in_sleep", "value": False}, "settings:direct_pointers_off"

    # 3b) Listening mode: live, push to talk, or space to send
    if re.match(
        r"^(?:enable|turn on|use|switch to|start)\s+(?:the\s+)?push\s+to\s+talk(?:\s+mode)?$",
        norm,
    ):
        return "settings.update", {"key": "listen_mode", "value": "push_to_talk"}, "settings:push_to_talk"
    if re.match(
        r"^(?:enable|turn on|use|switch to)\s+(?:the\s+)?live(?:\s+listening)?(?:\s+mode)?$",
        norm,
    ):
        return "settings.update", {"key": "listen_mode", "value": "live"}, "settings:live_mode"

    # 3c) Press Space to Send voice mode
    if (
        re.match(
            r"^(?:enable|turn on|activate|use|require|switch\s+to)\s+(?:the\s+)?(?:press(?:ing)?\s+)?(?:the\s+)?space(?:\s*bar)?\s+to\s+send(?:\s+(?:voice|input|mode))?$",
            norm,
        )
        or re.match(
            r"^(?:require|wait for)\s+(?:pressing\s+)?(?:the\s+)?space(?:\s*bar)?\s+(?:key\s+)?to\s+send(?:\s+(?:voice|input))?$",
            norm,
        )
        or re.match(
            r"^(?:enable|turn on|activate|use|switch\s+to)\s+manual\s+(?:send|voice\s+send)(?:\s+mode)?$",
            norm,
        )
        or re.match(
            r"^(?:press\s+)?space(?:\s*bar)?\s+to\s+send(?:\s+mode)?\s+(?:on|enabled)$",
            norm,
        )
    ):
        return "settings.update", {"key": "space_to_send", "value": True}, "settings:space_to_send_on"

    if (
        re.match(
            r"^(?:disable|turn off|deactivate|stop(?:\s+requiring)?)\s+(?:the\s+)?(?:press(?:ing)?\s+)?(?:the\s+)?space(?:\s*bar)?\s+to\s+send(?:\s+(?:voice|input|mode))?$",
            norm,
        )
        or re.match(
            r"^(?:disable|turn off|deactivate)\s+manual\s+(?:send|voice\s+send)(?:\s+mode)?$",
            norm,
        )
        or re.match(
            r"^(?:enable|turn on|activate|use|switch\s+to)\s+auto(?:\s*-|\s+)?send(?:\s+mode)?$",
            norm,
        )
        or re.match(
            r"^auto(?:\s*-|\s+)?send(?:\s+mode)?(?:\s+on)?$",
            norm,
        )
        or re.match(
            r"^(?:press\s+)?space(?:\s*bar)?\s+to\s+send(?:\s+mode)?\s+(?:off|disabled)$",
            norm,
        )
    ):
        return "settings.update", {"key": "space_to_send", "value": False}, "settings:space_to_send_off"

    # 4) Earcons / audio feedback
    if re.match(r"^(?:enable|turn on|unmute)\s+(?:audio\s+feedback|sound\s+effects|earcons|chimes)$", norm):
        return "settings.update", {"key": "earcons_enabled", "value": True}, "settings:earcons_on"
    if re.match(r"^(?:disable|turn off|mute)\s+(?:audio\s+feedback|sound\s+effects|earcons|chimes)$", norm):
        return "settings.update", {"key": "earcons_enabled", "value": False}, "settings:earcons_off"

    # 5) Voice selection & TTS speed / volume / expressiveness / pause
    m_voice = (
        re.match(r"^(?:switch|change|set)(?:\s+your|\s+the)?\s+voice\s+to\s+(?:the\s+)?(.+?)(?:\s+voice)?$", norm)
        or re.match(r"^use\s+(?:the\s+)?(.+?)\s+voice$", norm)
    )
    if m_voice:
        vhint = m_voice.group(1).strip()
        if vhint:
            return "settings.update", {"key": "tts_voice_id", "value": vhint}, "settings:voice"

    if norm in (
        "speak faster", "talk faster", "speed up speech", "speed up your voice",
        "speak a little faster", "talk a little faster", "speak a bit faster", "talk a bit faster",
    ):
        return "settings.update", {"key": "tts_speed", "value": "faster"}, "settings:tts_faster"
    if norm in (
        "speak slower", "talk slower", "slow down speech", "slow down your voice",
        "speak a little slower", "talk a little slower", "speak a bit slower", "talk a bit slower",
    ):
        return "settings.update", {"key": "tts_speed", "value": "slower"}, "settings:tts_slower"
    if norm in ("reset speech rate", "normal speech speed", "reset speech speed", "normal voice speed"):
        return "settings.update", {"key": "tts_speed", "value": "normal"}, "settings:tts_normal"
    m_speed = re.match(r"^(?:set|change)\s+(?:speech|voice|tts)\s+(?:rate|speed)\s+to\s+([0-9]+(?:\.[0-9]+)?)(?:\s*(?:x|times|percent))?$", cleaned.lower())
    if m_speed:
        return "settings.update", {"key": "tts_speed", "value": float(m_speed.group(1))}, "settings:tts_speed"
    m_rate = re.match(r"^(?:set|change)\s+(?:speech|voice|tts)\s+(?:rate|speed)\s+to\s+(-?[a-z0-9\s-]+)$", norm)
    if m_rate:
        num = parse_spoken_number(m_rate.group(1))
        if num is not None:
            return "settings.update", {"key": "tts_speed", "value": num}, "settings:tts_rate"

    if norm in ("speak louder", "talk louder", "increase voice volume"):
        return "settings.update", {"key": "tts_volume", "value": "louder"}, "settings:tts_vol_up"
    if norm in ("speak quieter", "talk quieter", "speak softer", "decrease voice volume"):
        return "settings.update", {"key": "tts_volume", "value": "quieter"}, "settings:tts_vol_down"
    m_vvol = re.match(r"^(?:set|change)\s+(?:your\s+)?(?:voice|speech|tts)\s+volume\s+to\s+([a-z0-9\s-]+?)(?:\s+percent)?$", norm)
    if m_vvol:
        num = parse_spoken_number(m_vvol.group(1))
        if num is not None:
            return "settings.update", {"key": "tts_volume", "value": num}, "settings:tts_volume"

    if norm in ("speak more expressively", "more expressive voice", "be more expressive"):
        return "settings.update", {"key": "tts_noise_scale", "value": "more"}, "settings:tts_expr_more"
    if norm in (
        "speak calmer", "less expressive voice", "be less expressive", "calmer voice",
        "make your voice calmer", "make my voice calmer",
    ):
        return "settings.update", {"key": "tts_noise_scale", "value": "less"}, "settings:tts_expr_less"
    m_expr = re.match(r"^(?:set|change)\s+(?:voice\s+)?expressiveness\s+to\s+([0-9]+(?:\.[0-9]+)?)(?:\s*percent)?$", norm)
    if m_expr:
        return "settings.update", {"key": "tts_noise_scale", "value": float(m_expr.group(1))}, "settings:tts_expr"

    if norm in ("longer pauses between sentences", "more pause between sentences"):
        return "settings.update", {"key": "tts_sentence_silence", "value": 0.45}, "settings:tts_pause_long"
    if norm in ("shorter pauses between sentences", "less pause between sentences"):
        return "settings.update", {"key": "tts_sentence_silence", "value": 0.10}, "settings:tts_pause_short"

    # 6) Open UI views
    if norm in ("open live transcript", "show live transcript", "open transcript", "show transcript", "open transcript window"):
        return "settings.update", {"key": "open_ui", "value": "transcript"}, "ui:transcript"
    if norm in ("open memories", "open memories tab", "show memories tab", "open memories window", "open the memories tab"):
        return "settings.update", {"key": "open_ui", "value": "memories"}, "ui:memories"
    if norm in ("open my profile", "show my profile", "open profile", "show profile"):
        return "settings.update", {"key": "open_ui", "value": "profile"}, "ui:profile"
    if norm in ("open tasks", "open the task list", "show the task list", "open my tasks"):
        return "settings.update", {"key": "open_ui", "value": "tasks"}, "ui:tasks"
    if norm in ("open manage models", "manage models", "manage available models", "open model manager"):
        return "settings.update", {"key": "open_ui", "value": "models"}, "ui:models"
    if norm in ("open voice settings", "manage voices", "show voices window", "open speech settings"):
        return "settings.update", {"key": "open_ui", "value": "voices"}, "ui:voices"
    if norm in (
        "open voice recognition",
        "open voice recognition settings",
        "open speech recognition",
        "open speech recognition settings",
        "open speech recognition benchmark",
        "open stt settings",
        "open mic settings",
        "open microphone settings",
    ):
        return "settings.update", {"key": "open_ui", "value": "stt"}, "ui:stt"
    if norm in ("open commands", "open command registry", "open settings window", "open callie settings"):
        return "settings.update", {"key": "open_ui", "value": "commands"}, "ui:commands"

    # --- Registry queries ---
    if norm in ("list commands", "list my commands", "what commands do i have", "show commands"):
        return "callie.list_commands", {}, "registry:list_commands"
    if norm in ("list pointers", "list my pointers", "what pointers are set", "what triggers are set", "show pointers"):
        return "callie.list_pointers", {}, "registry:list_pointers"

    # --- Time & Date ---
    if norm in (
        "what s the time", "whats the time", "what is the time", "what time is it",
        "what time is it right now", "what time is it now", "do you have the time",
        "got the time", "give me the time", "what s the current time",
        "whats the current time", "what is the current time", "what time do you have",
        "tell me the time", "tell me what time it is", "current time", "the time", "time",
    ):
        return "system.get_time", {}, "builtin:time"

    if norm in (
        "what s the date", "whats the date", "what is the date", "what day is it",
        "what day is it today", "what is today s date", "what s today s date",
        "whats todays date", "what is todays date", "what is the date today",
        "what s the date today", "what day of the week is it", "what day is today",
        "tell me today s date", "tell me todays date", "todays date", "tell me the date",
    ):
        return "system.get_date", {}, "builtin:date"

    # --- System status ---
    if norm in (
        "system status", "status report", "how is my computer doing", "how s my computer",
        "hows my computer", "how is my computer", "how is my system doing",
        "check system status", "computer status", "how much memory am i using",
        "memory usage", "how much ram am i using", "ram usage", "cpu usage", "cpu load",
        "disk space", "free disk space", "how much disk space is left",
        "battery status", "battery level", "what s my battery at",
        "how much battery do i have", "check my computer s battery and cpu",
    ):
        return "system.status", {}, "builtin:status"

    # --- Audio volume & mute ---
    if norm in ("mute", "mute audio", "mute sound", "mute volume", "mute the sound", "mute the audio", "mute system audio"):
        return "audio.mute", {"state": "mute"}, "builtin:mute"
    if norm in ("unmute", "unmute audio", "unmute sound", "unmute volume", "unmute the sound", "unmute the audio"):
        return "audio.mute", {"state": "unmute"}, "builtin:unmute"
    if norm == "toggle mute":
        return "audio.mute", {"state": "toggle"}, "builtin:toggle_mute"

    m_vol_set = (
        re.match(r"^(?:set\s+)?(?:the\s+)?(?:system\s+|audio\s+|master\s+)?volume\s+to\s+([a-z0-9\s-]+?)(?:\s+percent)?$", norm)
        or re.match(r"^(?:set\s+)?(?:the\s+)?(?:system\s+|audio\s+|master\s+)?volume\s+([a-z0-9\s-]+?)\s+percent$", norm)
    )
    if m_vol_set:
        num = parse_spoken_number(m_vol_set.group(1))
        if num is not None:
            return "audio.set_volume", {"level": num}, "builtin:set_volume"

    m_vol_rel = (
        re.match(
            r"^(?:turn|bring|move|adjust|raise|increase|lower|decrease|drop)\s+(?:the\s+)?(?:(?:system|audio|master)\s+)?(?:volume|sound|audio)\s+(?:(up|down)\s+)?(?:by\s+)?([a-z0-9\s-]+?)(?:\s+percent)?$",
            norm,
        )
        or re.match(
            r"^(?:turn|bring|move)\s+(up|down)\s+(?:the\s+)?(?:(?:system|audio|master)\s+)?(?:volume|sound|audio)(?:\s+by)?\s+([a-z0-9\s-]+?)(?:\s+percent)?$",
            norm,
        )
        or re.match(
            r"^volume\s+(up|down)(?:\s+by)?\s+([a-z0-9\s-]+?)(?:\s+percent)?$",
            norm,
        )
    )
    if m_vol_rel:
        dir_tok = (m_vol_rel.group(1) or "").lower()
        num = parse_spoken_number(m_vol_rel.group(2))
        if num is not None:
            is_down = dir_tok == "down" or any(norm.startswith(p) for p in ("lower ", "decrease ", "drop "))
            delta = -abs(num) if is_down else abs(num)
            return "audio.adjust_volume", {"delta": delta}, "builtin:adjust_volume"

    if norm in (
        "volume up", "turn volume up", "turn up the volume", "turn the volume up",
        "turn the volume up a bit", "turn the volume up a little",
        "turn up the sound", "turn up the audio", "raise the volume",
        "increase the volume", "make it louder", "louder",
    ):
        return "audio.adjust_volume", {"delta": 10}, "builtin:vol_up"
    if norm in (
        "volume down", "turn volume down", "turn down the volume", "turn the volume down",
        "turn the volume down a bit", "turn the volume down a little",
        "turn down the sound", "turn down the audio", "lower the volume",
        "decrease the volume", "make it quieter", "quieter",
    ):
        return "audio.adjust_volume", {"delta": -10}, "builtin:vol_down"

    # --- Media ---
    if norm in ("pause", "pause music", "pause media", "pause playback", "pause the music", "stop the music", "stop music"):
        return "media.control", {"action": "pause"}, "builtin:media_pause"
    if norm in ("play music", "resume music", "resume playback", "play pause", "resume the music", "play media", "resume media"):
        return "media.control", {"action": "play_pause"}, "builtin:media_play"
    if norm in ("next track", "next song", "skip track", "skip song", "skip", "skip this song", "skip this track", "next media"):
        return "media.control", {"action": "next"}, "builtin:media_next"
    if norm in ("previous track", "previous song", "last song", "go back a song", "go back a track"):
        return "media.control", {"action": "previous"}, "builtin:media_prev"

    # --- Timers ---
    m_timer = re.match(
        r"^(?:(?:set|start|create)\s+(?:a\s+|an\s+)?)?(?:timer|countdown)\s+for\s+(.+?)(?:\s+(?:called|named)\s+(.+))?$",
        cleaned.lower(),
    )
    if m_timer:
        dur_part = m_timer.group(1).strip(" .?!,")
        label = (m_timer.group(2) or "").strip(" .?!,")
        sec = None
        if not label:
            m_for = re.match(
                r"^(.+?\b(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|half))\s+for\s+(.+)$",
                dur_part,
                flags=re.IGNORECASE,
            )
            if m_for:
                cand_sec = parse_spoken_duration_seconds(m_for.group(1))
                if cand_sec is not None:
                    sec = cand_sec
                    label = m_for.group(2).strip(" .?!,")
        if sec is None:
            sec = parse_spoken_duration_seconds(dur_part)
        if sec is not None:
            return "timer.set", {"seconds": sec, "label": label or "timer"}, "builtin:timer_set"

    m_timer_pre = re.match(
        r"^(?:set|start|create)\s+(?:a\s+|an\s+)?(.+\b(?:seconds?|secs?|minutes?|mins?|hours?|hrs?))(?:\s+(.+?))?\s+(?:timer|countdown)$",
        cleaned.lower().strip(" .?!,"),
    )
    if m_timer_pre:
        sec = parse_spoken_duration_seconds(m_timer_pre.group(1))
        if sec is not None:
            label = (m_timer_pre.group(2) or "timer").strip(" .?!,")
            return "timer.set", {"seconds": sec, "label": label or "timer"}, "builtin:timer_set"

    if norm in (
        "cancel timer", "cancel timers", "cancel all timers", "cancel my timer",
        "cancel the timer", "stop timer", "stop all timers", "stop my timer",
        "clear timers", "delete timer", "delete all timers",
    ):
        return "timer.cancel", {}, "builtin:timer_cancel"

    phone = _resolve_phone_command(norm)
    if phone is not None:
        return phone

    # --- Desktop ---
    if norm in (
        "lock screen", "lock the screen", "lock my screen",
        "lock computer", "lock my computer", "lock the computer",
        "lock desktop", "lock the desktop",
    ):
        return "desktop.lock_screen", {}, "builtin:lock_screen"
    m_app = re.match(
        r"^(?:open|launch|start)(?:\s+up)?\s+(?:a\s+|an\s+|the\s+|my\s+)?(terminal|files|file manager|web browser|browser|firefox|calculator|settings|text editor|editor|system monitor)$",
        norm,
    )
    if m_app:
        return "desktop.open_app", {"app": m_app.group(1)}, "builtin:open_app"

    return None


_QUESTION_PREFIX_RE = re.compile(
    r"^(?:what|why|how|who|where|when|which|do you|does|did|is|are|was|were|will|would|could|can you hear|what happens)\b",
    re.IGNORECASE,
)
_MEMORY_STATEMENT_PREFIX_RE = re.compile(
    r"^(?:(?:yes|yeah|yep|sure|okay|ok|hey|hi|please|well|actually|can\s+you|could\s+you|would\s+you)\s+)*"
    r"(?:"
    r"remember|memorize|"
    r"(?:save|store|add|record|keep)(?:\s+\w+){0,4}\s+memor(?:y|ies)|"
    r"(?:make|take)\s+(?:a\s+)?(?:mental\s+)?note|"
    r"note\s+that|"
    r"keep\s+in\s+mind|"
    r"don\s*t\s+forget|do\s+not\s+forget|"
    r"(?:i|we)\s+remember|"
    r"(?:do|did)\s+you\s+remember"
    r")\b",
    re.IGNORECASE,
)


def evaluate_decision_tree(text: str, registry: RegistryStore) -> TreeDecision | None:
    """Evaluate Tier 0 deterministic rules in strict priority order."""
    raw = (text or "").strip()
    if not raw:
        return None

    cleaned = strip_polite_prefix(raw)
    norm = normalize_phrase(cleaned)

    # 1. Contextual or explicit pointer unsetting
    if re.match(
        r"^(?:unset|remove|delete|clear|forget)\s+(?:that|the\s+last|this)\s+(?:pointer|trigger|shortcut|command|word)$",
        norm,
    ):
        return TreeDecision(action="unset_pointer", trigger="__LAST__", reason="tree:unset_last_pointer")

    m_unset = (
        re.match(
            r"^(?:unset|remove|delete|clear|forget)\s+(?:the\s+)?(?:pointer|trigger|shortcut|word)\s+(?:called\s+|named\s+)?(.+?)(?:\s+pointer)?$",
            cleaned,
            flags=re.IGNORECASE,
        )
        or re.match(
            r"^unset\s+(.+?)(?:\s+pointer)?$",
            cleaned,
            flags=re.IGNORECASE,
        )
        or re.match(
            r"^(?:stop\s+doing\s+that|forget\s+what\s+to\s+do)\s+when\s+i\s+say\s+(.+)$",
            cleaned,
            flags=re.IGNORECASE,
        )
    )
    if m_unset:
        trig = m_unset.group(1).strip(" .?!\"'")
        if trig:
            return TreeDecision(action="unset_pointer", trigger=trig, reason="tree:unset_named_pointer")

    # 2. Pointer binding ("Tell me the time when I say buckaboo" / "When I say buckaboo, tell me the time")
    m_bind_suffix = re.match(
        r"^(.+?)\s+when(?:ever)?\s+i\s+say\s+[\"']?(.+?)[\"']?[?!.]*$",
        cleaned,
        flags=re.IGNORECASE,
    )
    if m_bind_suffix:
        instr = strip_polite_prefix(m_bind_suffix.group(1))
        trig = m_bind_suffix.group(2).strip(" .?!\"'")
        instr_norm = normalize_phrase(instr)
        trig_norm = normalize_phrase(trig)
        is_question = bool(_QUESTION_PREFIX_RE.match(instr_norm)) and resolve_builtin_command(instr) is None
        is_memory_stmt = bool(
            _MEMORY_STATEMENT_PREFIX_RE.match(instr_norm)
            or _MEMORY_STATEMENT_PREFIX_RE.match(normalize_phrase(raw))
        )
        if instr and trig and not is_wake_token(trig_norm) and not is_question and not is_memory_stmt:
            return TreeDecision(
                action="create_pointer",
                trigger=trig,
                instruction=instr,
                reason="tree:bind_when_i_say_suffix",
            )

    m_bind_prefix = re.match(
        r"^when(?:ever)?\s+i\s+say\s+[\"']?([^,]+?)[\"']?(?:,\s*|\s+then\s+)(.+)$",
        cleaned,
        flags=re.IGNORECASE,
    )
    if m_bind_prefix:
        trig = m_bind_prefix.group(1).strip(" .?!\"'")
        trig_norm = normalize_phrase(trig)
        instr = strip_polite_prefix(m_bind_prefix.group(2))
        if instr and trig and not is_wake_token(trig_norm):
            return TreeDecision(
                action="create_pointer",
                trigger=trig,
                instruction=instr,
                reason="tree:bind_when_i_say_prefix",
            )

    m_bind_explicit = re.match(
        r"^(?:set|bind|map|link)\s+(?:the\s+)?(?:pointer|trigger|word|shortcut)\s+[\"']?(.+?)[\"']?\s+to\s+(.+)$",
        cleaned,
        flags=re.IGNORECASE,
    )
    if m_bind_explicit:
        trig = m_bind_explicit.group(1).strip(" .?!\"'")
        trig_norm = normalize_phrase(trig)
        instr = strip_polite_prefix(m_bind_explicit.group(2))
        if instr and trig and not is_wake_token(trig_norm):
            return TreeDecision(
                action="create_pointer",
                trigger=trig,
                instruction=instr,
                reason="tree:bind_explicit",
            )

    # 3. Registered voice pointers ("buckaboo")
    ptr_match = registry.match_pointer(cleaned)
    if ptr_match is not None:
        return TreeDecision(
            action="execute_pointer",
            pointer=ptr_match.pointer,
            reason=f"pointer:{ptr_match.pointer['trigger_norm']}({ptr_match.match_type}:{ptr_match.score:.0f})",
        )

    # 4. Built-in commands & voice settings
    builtin = resolve_builtin_command(raw)
    if builtin is not None:
        cmd_id, args, reason = builtin
        return TreeDecision(
            action="execute_builtin",
            command_id=cmd_id,
            args=args,
            reason=reason,
        )

    # 5. Dynamic user-created commands exact match
    user_cmd = registry.match_user_command(cleaned)
    if user_cmd is not None:
        return TreeDecision(
            action="execute_user_command",
            user_command=user_cmd,
            reason=f"user_cmd:{user_cmd['name']}",
        )

    return None

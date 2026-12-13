"""Wake word detection for 'Callie' and 'Kaly' (and close STT variants)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from rapidfuzz.distance import Levenshtein

_GREETING_PREFIXES = {"hey", "hi", "hello", "ok", "okay", "yo", "please", "um", "uh", "oh"}

_TWO_WORD_GREETING_PREFIXES = frozenset({
    ("hey", "there"),
    ("hi", "there"),
    ("hello", "there"),
    ("oh", "hey"),
    ("um", "hey"),
    ("uh", "hey"),
    ("ok", "hey"),
    ("okay", "hey"),
})

# Curated phonetic equivalents frequently produced by Whisper for "Callie" / "Kaly"
WAKE_WORD_VARIANTS: frozenset[str] = frozenset({
    # Callie / Cali family
    "callie",
    "calley",
    "calli",
    "cali",
    "cally",
    "caley",
    "calie",
    "calee",
    # Kaly / Kallie family
    "kaly",
    "kallie",
    "kalli",
    "kali",
    "kally",
    "kaley",
    "kalie",
    "kalee",
    "khali",
    # Kaylee / Kailey family
    "kaylee",
    "kayley",
    "kaylie",
    "kayli",
    "kailey",
    "kaili",
    "kaily",
    "kaleigh",
    "kayleigh",
    "cailey",
    "caylee",
    "cayley",
    "caily",
    # Collie / Colly / Cowley family
    "collie",
    "colley",
    "colli",
    "coli",
    "colly",
    "kollie",
    "koli",
    "cowley",
    # Existing fallbacks
    "kelly",
    "kelley",
    "kale",
})
_EXACT_VARIANTS = WAKE_WORD_VARIANTS

# Common non-wake English words that happen to be edit-distance 1 from "kali"/"cali"/"kaly"/"callie"
_BLOCKED_FALSE_POSITIVES = frozenset({
    "call",
    "calls",
    "called",
    "calling",
    "callin",
    "really",
    "rally",
    "daily",
    "tally",
    "alley",
    "valley",
    "early",
    "only",
    "holy",
    "silly",
    "lily",
    "italy",
    "calm",
    "calms",
    "calmed",
    "calming",
    "kay",
    "key",
    "say",
    "tell",
    "ally",
    "sally",
    "sallie",
    "molly",
    "mallie",
    "holly",
    "hallie",
    "polly",
    "dolly",
    "wally",
    "wallie",
    "allie",
    "katy",
    "kala",
    "kals",
})

_VOCATIVE_EXCLUDED_VARIANTS = frozenset({"kale", "coli"})
_NON_VOCATIVE_PRECEDING_WORDS = frozenset({
    "a", "an", "the", "my", "your", "his", "her", "our", "their",
    "friend", "sister", "brother", "mom", "dad",
    "dog", "pet", "puppy", "border",
    "named", "called", "say", "said", "spell", "spelled",
    "and", "or", "like", "with", "for", "from", "to", "of", "about",
})


@dataclass(slots=True)
class WakeMatch:
    matched: bool
    wake_token: str = ""
    remainder: str = ""


def _clean_token(tok: str) -> str:
    return re.sub(r"^[^a-zA-Z0-9']+|[^a-zA-Z0-9']+$", "", tok.replace("’", "'")).lower()


def is_wake_token(tok: str, extra_wake_words: list[str] | None = None) -> bool:
    """Return True if a cleaned single token is Callie or a phonetic wake-word variant."""
    tok = (tok or "").replace("’", "'").strip().lower()
    if not tok:
        return False
    base = tok[:-2] if tok.endswith("'s") and len(tok) > 2 else tok
    if tok in _BLOCKED_FALSE_POSITIVES or base in _BLOCKED_FALSE_POSITIVES:
        return False
    if tok in WAKE_WORD_VARIANTS or (base != "kale" and base in WAKE_WORD_VARIANTS):
        return True
    if extra_wake_words:
        for w in extra_wake_words:
            wl = w.replace("’", "'").lower().strip()
            if wl and (tok == wl or base == wl):
                return True
    if len(base) < 4 or len(base) > 7:
        return False
    # Allow edit distance 1 against "callie" or "kaly" (excluding blocked common words)
    return (
        Levenshtein.distance(base, "callie") <= 1
        or Levenshtein.distance(base, "kaly") <= 1
    )


_is_wake_token = is_wake_token


def strip_trailing_vocative_wake(text: str, extra_wake_words: list[str] | None = None) -> str:
    """Strip a safe comma-separated trailing wake vocative (e.g. 'What's the time, Kaylee?')."""
    stripped = (text or "").strip()
    if not stripped or "," not in stripped:
        return text
    m = re.match(r"^(.*?),\s+([A-Za-z][A-Za-z'’]*)\s*([.?!]*)$", stripped)
    if not m:
        return text
    prefix = m.group(1).strip()
    if not prefix:
        return text
    tail_tok = m.group(2).replace("’", "'").lower()
    tail_base = tail_tok[:-2] if tail_tok.endswith("'s") and len(tail_tok) > 2 else tail_tok
    if tail_tok in _VOCATIVE_EXCLUDED_VARIANTS or tail_base in _VOCATIVE_EXCLUDED_VARIANTS:
        return text
    if not is_wake_token(tail_tok, extra_wake_words):
        return text
    prefix_words = re.findall(r"[a-zA-Z0-9']+", prefix.replace("’", "'").lower())
    if prefix_words and prefix_words[-1] in _NON_VOCATIVE_PRECEDING_WORDS:
        return text
    return f"{prefix}{m.group(3)}"


def greeting_without_command(text: str, extra_wake_words: list[str] | None = None) -> str:
    """Return the greeting when the utterance is only a hello plus the wake word.

    "Hello, Callie." is a message to answer. "Callie" alone stays a bare wake.
    """
    match = detect_wake(text, extra_wake_words=extra_wake_words)
    if not match.matched or match.remainder:
        return ""
    matches = list(re.finditer(r"\S+", (text or "").strip()))
    if len(matches) < 2:
        return ""
    tok0 = _clean_token(matches[0].group(0))
    if len(matches) >= 3 and (tok0, _clean_token(matches[1].group(0))) in _TWO_WORD_GREETING_PREFIXES:
        return f"{matches[0].group(0)} {matches[1].group(0)}".strip(" ,.:;!?-")
    if tok0 in _GREETING_PREFIXES:
        return matches[0].group(0).strip(" ,.:;!?-")
    return ""


def detect_wake(text: str, extra_wake_words: list[str] | None = None) -> WakeMatch:
    """Detect leading wake phrase ('Callie', 'Kaly', 'Hey Callie, ...') and strip it.

    Returns WakeMatch(matched=True, remainder=...) when the utterance wakes Callie.
    """
    stripped = (text or "").strip()
    if not stripped:
        return WakeMatch(matched=False)

    # Split preserving token offsets so we keep original remainder punctuation
    matches = list(re.finditer(r"\S+", stripped))
    if not matches:
        return WakeMatch(matched=False)

    idx = 0
    tok0 = _clean_token(matches[0].group(0))
    if len(matches) >= 3 and (tok0, _clean_token(matches[1].group(0))) in _TWO_WORD_GREETING_PREFIXES:
        idx = 2
    elif len(matches) >= 2 and tok0 in _GREETING_PREFIXES:
        idx = 1

    cand_match = matches[idx]
    cand_clean = _clean_token(cand_match.group(0))

    if not is_wake_token(cand_clean, extra_wake_words):
        return WakeMatch(matched=False)

    remainder = stripped[cand_match.end():].lstrip(" ,.:;!?-")
    return WakeMatch(matched=True, wake_token=cand_clean, remainder=remainder)

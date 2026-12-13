"""Spoken stories: start_story begins a loop, stop_story ends it, 20 parts maximum."""

from __future__ import annotations

import re
from typing import Any

from .registry import normalize_phrase

STORY_MAX_ROUNDS = 20
# stop_story is withheld until this many parts have been spoken. Small models
# otherwise call it immediately and the tale never starts.
STORY_MIN_PARTS_BEFORE_STOP = 2

_STORY_ASIDE_RE = re.compile(
    r"\b(?:i stopped|i (?:do not|don't|did not|didn't) want to|"
    r"use up your time|what would you like to (?:talk|chat) about|"
    r"instead of (?:telling|a story)|rather not tell)\b",
    re.IGNORECASE,
)

_STORY_REQUEST_RE = re.compile(
    r"\b(?:tell|spin|write|make|give|read|hear)\b(?:\s+\w+){0,6}\s+\bstory\b|"
    r"\b(?:a|another|short|long|bedtime)\s+story\b|"
    r"\bstory\s+about\b|"
    r"\bonce upon a time\b",
    re.IGNORECASE,
)

_STORY_CONTINUE_RE = re.compile(
    r"^(?:and then what happened|what happened next|what happens next|"
    r"continue the story|keep going|go on with the story)$",
    re.IGNORECASE,
)

_STORY_STOP_RE = re.compile(
    r"^(?:please\s+)?(?:stop(?:\s+the\s+story|\s+talking)?|end\s+the\s+story|"
    r"that(?:s|\s+is)\s+enough|enough|quiet)$",
    re.IGNORECASE,
)

_STORY_ENDING_RE = re.compile(r"\bthe end$", re.IGNORECASE)


def is_story_request(utterance: str) -> bool:
    return bool(_STORY_REQUEST_RE.search(utterance or ""))


def is_story_continuation(utterance: str) -> bool:
    return bool(_STORY_CONTINUE_RE.match(normalize_phrase(utterance)))


def is_story_stop_phrase(utterance: str) -> bool:
    return bool(_STORY_STOP_RE.match(normalize_phrase(utterance)))


def story_reached_ending(text: str) -> bool:
    return bool(_STORY_ENDING_RE.search(normalize_phrase(text)))


def story_is_aside(text: str) -> bool:
    """True when the model talked about stopping instead of telling the story."""
    return bool(_STORY_ASIDE_RE.search(text or ""))


def story_topic(utterance: str) -> str:
    raw = re.sub(r"[.!?]+$", "", (utterance or "").strip()).strip()
    match = re.search(r"\bstory\s+about\s+(.+)$", raw, flags=re.IGNORECASE)
    if match:
        return match.group(1).strip(" .!?\"'")
    match = re.search(r"\babout\s+(.+)$", raw, flags=re.IGNORECASE)
    if match and re.search(r"\bstory\b", raw, flags=re.IGNORECASE):
        return match.group(1).strip(" .!?\"'")
    return raw or "a story"


STORY_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "start_story",
            "description": (
                "Begin a spoken story. Call this when the user asks for a story, "
                "and write the opening sentences in the message. Do not end the story in this call."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "What the story is about, in a few words.",
                    },
                },
                "required": ["topic"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "stop_story",
            "description": (
                "End a story that has already been told, once it has reached its ending. "
                "Put the last sentences in the message. Do not call this to skip the story."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Optional short reason, such as ending.",
                    },
                },
            },
        },
    },
]

START_STORY_TOOL: list[dict[str, Any]] = [STORY_TOOLS[0]]
STOP_STORY_TOOL: list[dict[str, Any]] = [STORY_TOOLS[1]]

"""Persistent Command & Voice Pointer Registry for Callie."""

from __future__ import annotations

import copy
import json
import os
import re
import shlex
import stat
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz

from .config import REGISTRY_PATH
from .wake import is_wake_token

SAFE_SHELL_BINARIES = frozenset({
    "xdg-open",
    "gtk-launch",
    "notify-send",
    "wpctl",
    "playerctl",
    "date",
    "uptime",
    "free",
    "df",
    "uname",
    "echo",
    "gnome-calculator",
    "gnome-text-editor",
    "nautilus",
})

_FORBIDDEN_SHELL_TOKENS = (";", "&&", "||", "|", "`", "$(", ">", "<", "\n", "\r")


def normalize_phrase(text: str) -> str:
    """Lowercase, collapse whitespace, strip punctuation."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def compact_phrase(text: str) -> str:
    """Remove all non-alphanumeric chars for compound word matching ('buck a boo' -> 'buckaboo')."""
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def validate_safe_shell(cmd_template: str) -> tuple[bool, str]:
    """Ensure dynamic shell commands only invoke allowlisted desktop utilities without shell syntax."""
    text = (cmd_template or "").strip()
    if not text:
        return False, "Shell command cannot be empty."
    for bad in _FORBIDDEN_SHELL_TOKENS:
        if bad in text:
            return False, f"Disallowed shell operator {bad!r}."
    try:
        parts = shlex.split(text)
    except ValueError as exc:
        return False, f"Invalid command syntax: {exc}"
    if not parts:
        return False, "Empty command."
    binary = Path(parts[0]).name
    if binary not in SAFE_SHELL_BINARIES:
        return False, f"Executable {binary!r} is not in the safe desktop allowlist."
    return True, ""


@dataclass(slots=True)
class PointerMatch:
    pointer: dict[str, Any]
    score: float
    match_type: str


class RegistryStore:
    """Thread-safe persistent store for dynamic user commands and voice trigger pointers."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or REGISTRY_PATH
        self._lock = threading.RLock()
        self._data: dict[str, Any] = {
            "version": 1,
            "commands": {},   # command_id -> command dict
            "pointers": {},   # trigger_norm -> pointer dict
        }
        # Ephemeral session context for anaphoric resolution ("unset that pointer")
        self.last_pointer_created: str | None = None
        self.last_pointer_triggered: str | None = None
        self.last_pointer_touched: str | None = None
        self.load()

    def load(self) -> None:
        with self._lock:
            if self.path.exists():
                try:
                    raw = json.loads(self.path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        self._data["commands"] = dict(raw.get("commands", {}))
                        self._data["pointers"] = dict(raw.get("pointers", {}))
                        return
                except Exception:
                    pass
            self.save()

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self._data, indent=2) + "\n", encoding="utf-8")
            os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)
            tmp.replace(self.path)

    # ------------------------------------------------------------------
    # Dynamic User Commands
    # ------------------------------------------------------------------

    def list_user_commands(self) -> list[dict[str, Any]]:
        with self._lock:
            cmds = [copy.deepcopy(c) for c in self._data["commands"].values()]
            cmds.sort(key=lambda c: str(c.get("name", "")).lower())
            return cmds

    def get_user_command(self, name_or_id: str) -> dict[str, Any] | None:
        with self._lock:
            if name_or_id in self._data["commands"]:
                return copy.deepcopy(self._data["commands"][name_or_id])
            norm = normalize_phrase(name_or_id)
            for cmd in self._data["commands"].values():
                if normalize_phrase(cmd.get("name", "")) == norm or cmd.get("id") == name_or_id:
                    return copy.deepcopy(cmd)
            return None

    def match_user_command(self, text: str) -> dict[str, Any] | None:
        norm = normalize_phrase(text)
        if not norm:
            return None
        with self._lock:
            # Exact match on name or trigger phrases
            for cmd in self._data["commands"].values():
                c_norm = normalize_phrase(cmd.get("name", ""))
                if c_norm and norm == c_norm:
                    return copy.deepcopy(cmd)
                for alias in cmd.get("aliases", []):
                    if normalize_phrase(alias) == norm:
                        return copy.deepcopy(cmd)
            # Natural phrasing like "run <command>" or "execute <command>"
            stripped = re.sub(r"^(?:run|execute|do|trigger|call)\s+(?:the\s+)?(?:command\s+)?", "", norm).strip()
            if stripped and stripped != norm:
                for cmd in self._data["commands"].values():
                    if normalize_phrase(cmd.get("name", "")) == stripped:
                        return copy.deepcopy(cmd)
        return None

    def upsert_user_command(self, command: dict[str, Any]) -> tuple[bool, str, dict[str, Any] | None]:
        name = (command.get("name") or "").strip()
        if not name:
            return False, "Command name is required.", None
        kind = command.get("kind", "prompt_skill")
        if kind not in ("composite", "prompt_skill", "shell_safe"):
            return False, f"Unsupported command kind: {kind}", None

        if kind == "shell_safe":
            ok, msg = validate_safe_shell(str(command.get("shell_template", "")))
            if not ok:
                return False, msg, None
        elif kind == "composite":
            steps = command.get("steps") or []
            if not isinstance(steps, list) or not steps:
                return False, "Composite command needs at least one step.", None
        elif kind == "prompt_skill":
            if not (command.get("prompt_template") or "").strip():
                return False, "Prompt skill command needs a prompt_template.", None

        norm_id = "user." + re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        cmd_id = command.get("id") or norm_id
        now = time.time()
        with self._lock:
            existing = self._data["commands"].get(cmd_id, {})
            record = {
                "id": cmd_id,
                "name": name,
                "description": (command.get("description") or f"User command: {name}").strip(),
                "kind": kind,
                "aliases": list(command.get("aliases") or []),
                "steps": list(command.get("steps") or []),
                "prompt_template": str(command.get("prompt_template") or ""),
                "shell_template": str(command.get("shell_template") or ""),
                "created_at": existing.get("created_at", now),
                "updated_at": now,
                "use_count": existing.get("use_count", 0),
            }
            self._data["commands"][cmd_id] = record
            self.save()
            return True, f"Saved command '{name}'.", copy.deepcopy(record)

    def delete_user_command(self, name_or_id: str) -> dict[str, Any] | None:
        with self._lock:
            target = self.get_user_command(name_or_id)
            if not target:
                return None
            removed = self._data["commands"].pop(target["id"], None)
            if removed:
                self.save()
                return copy.deepcopy(removed)
            return None

    def record_user_command_use(self, cmd_id: str) -> None:
        with self._lock:
            if cmd_id in self._data["commands"]:
                self._data["commands"][cmd_id]["use_count"] = (
                    int(self._data["commands"][cmd_id].get("use_count", 0)) + 1
                )
                self.save()

    # ------------------------------------------------------------------
    # Voice Trigger Pointers ("Tell me the time when I say buckaboo")
    # ------------------------------------------------------------------

    def list_pointers(self) -> list[dict[str, Any]]:
        with self._lock:
            ptrs = [copy.deepcopy(p) for p in self._data["pointers"].values()]
            ptrs.sort(key=lambda p: float(p.get("created_at", 0.0)), reverse=True)
            return ptrs

    def set_pointer(
        self,
        trigger: str,
        instruction: str,
        target_type: str = "instruction",
        command_id: str | None = None,
        args: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        trigger_clean = trigger.strip()
        trigger_norm = normalize_phrase(trigger_clean)
        if not trigger_norm:
            raise ValueError("Trigger phrase cannot be empty.")
        if is_wake_token(trigger_norm):
            raise ValueError("Cannot bind wake word as a pointer trigger.")

        now = time.time()
        with self._lock:
            existing = self._data["pointers"].get(trigger_norm, {})
            record = {
                "trigger": trigger_clean,
                "trigger_norm": trigger_norm,
                "trigger_compact": compact_phrase(trigger_clean),
                "target_type": target_type,  # "command" | "instruction"
                "command_id": command_id,
                "args": copy.deepcopy(args or {}),
                "instruction": instruction.strip(),
                "created_at": existing.get("created_at", now),
                "updated_at": now,
                "use_count": existing.get("use_count", 0),
                "last_used_at": existing.get("last_used_at"),
            }
            self._data["pointers"][trigger_norm] = record
            self.last_pointer_created = trigger_norm
            self.last_pointer_touched = trigger_norm
            self.save()
            return copy.deepcopy(record)

    def match_pointer(self, text: str) -> PointerMatch | None:
        norm = normalize_phrase(text)
        comp = compact_phrase(text)
        if not norm:
            return None
        with self._lock:
            pointers = self._data["pointers"]
            # 1. Exact normalized match
            if norm in pointers:
                return PointerMatch(copy.deepcopy(pointers[norm]), 100.0, "exact")

            # 2. Compact match (handles "buck a boo" -> "buckaboo")
            for ptr in pointers.values():
                if comp and ptr.get("trigger_compact") == comp:
                    return PointerMatch(copy.deepcopy(ptr), 98.0, "compact")

            # 3. Phonetic / edit-distance match for whole utterance
            best_ptr = None
            best_score = 0.0
            for ptr in pointers.values():
                t_norm = ptr.get("trigger_norm", "")
                t_comp = ptr.get("trigger_compact", "")
                if not t_norm:
                    continue
                score = max(
                    float(fuzz.ratio(norm, t_norm)),
                    float(fuzz.ratio(comp, t_comp)) if (comp and t_comp) else 0.0,
                )
                min_len = min(len(t_comp), len(comp))
                threshold = 85.0 if min_len >= 5 else 92.0
                if score >= threshold and score > best_score:
                    best_score = score
                    best_ptr = ptr

            if best_ptr is not None:
                return PointerMatch(copy.deepcopy(best_ptr), best_score, "fuzzy")
            return None

    def mark_pointer_triggered(self, trigger_norm: str) -> None:
        with self._lock:
            ptr = self._data["pointers"].get(trigger_norm)
            if ptr is not None:
                ptr["use_count"] = int(ptr.get("use_count", 0)) + 1
                ptr["last_used_at"] = time.time()
                self.last_pointer_triggered = trigger_norm
                self.last_pointer_touched = trigger_norm
                self.save()

    def resolve_contextual_pointer_key(self) -> str | None:
        """Resolve anaphoric 'that pointer' to the most recently triggered or created pointer."""
        with self._lock:
            for candidate in (
                self.last_pointer_touched,
                self.last_pointer_triggered,
                self.last_pointer_created,
            ):
                if candidate and candidate in self._data["pointers"]:
                    return candidate
            # Fallback if only one pointer exists in memory
            if len(self._data["pointers"]) == 1:
                return next(iter(self._data["pointers"].keys()))
            return None

    def unset_pointer(self, trigger_or_last: str | None) -> dict[str, Any] | None:
        with self._lock:
            pointers = self._data["pointers"]
            key: str | None = None
            if trigger_or_last is None or trigger_or_last == "__LAST__":
                key = self.resolve_contextual_pointer_key()
            else:
                norm = normalize_phrase(trigger_or_last)
                comp = compact_phrase(trigger_or_last)
                if norm in pointers:
                    key = norm
                else:
                    for k, ptr in pointers.items():
                        if ptr.get("trigger_compact") == comp:
                            key = k
                            break
                    if key is None:
                        m = self.match_pointer(trigger_or_last)
                        if m is not None:
                            key = m.pointer["trigger_norm"]

            if not key or key not in pointers:
                return None

            removed = pointers.pop(key)
            if self.last_pointer_created == key:
                self.last_pointer_created = None
            if self.last_pointer_triggered == key:
                self.last_pointer_triggered = None
            if self.last_pointer_touched == key:
                self.last_pointer_touched = None
            self.save()
            return copy.deepcopy(removed)

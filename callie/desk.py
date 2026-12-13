"""Profile name and the built-in task list.

Assignees are `user` (spoken as "you"), `agent` (spoken as "me, Callie"),
or any other label for someone outside the conversation.
One open task can be in progress: the one just sent to Callie.
"""

from __future__ import annotations

import json
import os
import re
import stat
import threading
import time
from pathlib import Path
from typing import Any

from .config import DATA_DIR
from .registry import normalize_phrase

DESK_PATH = DATA_DIR / "desk.json"

_NAME_WORD = r"[a-z][a-z'’.-]{0,30}"
_NAME_SHAPE = re.compile(rf"^{_NAME_WORD}(?: {_NAME_WORD}){{0,2}}$", re.IGNORECASE)
_INTRO_RE = re.compile(
    r"^(?:my name is|call me)\s+(.+)$",
    re.IGNORECASE,
)
_PENDING_INTRO_RE = re.compile(
    r"^(?:i am|i m|im|this is|it is|it s|its)\s+(.+)$",
    re.IGNORECASE,
)
_NOT_A_NAME = frozenset({
    "hello", "hi", "hey", "thanks", "thank you", "yes", "yeah", "yep", "no", "nope",
    "okay", "ok", "stop", "help", "time", "date", "callie", "kaly", "please",
    "what", "why", "how", "when", "where", "who", "sure", "bye", "goodbye",
    "later", "tomorrow", "again", "back", "there", "here", "done", "ready",
    "nothing", "something", "someone", "anybody", "anyone",
    "fine", "good", "great", "sorry", "tired", "busy", "well", "alright",
    "sleep", "disconnect", "cancel", "pause", "mute", "louder", "quieter",
})

_LIST_NAME = r"(?:task list|todo list|to do list|tasks|todos|list)"
_ADD_FOR_RE = re.compile(
    r"^add (?:a |an )?(?:task|todo|to do) for (?P<who>.+?) to (?P<title>.+)$",
    re.IGNORECASE,
)
_REMIND_RE = re.compile(r"^remind (?P<who>.+?) to (?P<title>.+)$", re.IGNORECASE)
_YOU_NEED_RE = re.compile(r"^(?:you|callie) need to (?P<title>.+)$", re.IGNORECASE)
_ADD_TO_LIST_RE = re.compile(
    rf"^add (?P<title>.+?) (?:to|onto) (?:my|the) {_LIST_NAME}$",
    re.IGNORECASE,
)
# "add to my tasks to look for land" — the title follows the list, not the other way around.
_ADD_ONTO_LIST_RE = re.compile(
    rf"^add (?:it |that |this )?(?:to|onto) (?:my|the) {_LIST_NAME}(?: to)? (?P<title>.+)$",
    re.IGNORECASE,
)
_PUT_ON_LIST_RE = re.compile(
    rf"^(?:put|place) (?P<title>.+?) (?:on|onto) (?:my|the) {_LIST_NAME}$",
    re.IGNORECASE,
)
_ADD_AS_TASK_RE = re.compile(
    r"^add (?P<title>.+?) as (?:a |an )?(?:task|todo|to do)$",
    re.IGNORECASE,
)
_ADD_A_TASK_RE = re.compile(
    r"^add (?:a |an )?(?:new )?(?:task|todo|to do)(?: to)? (?P<title>.+)$",
    re.IGNORECASE,
)
_WEAK_TASK_TITLES = frozenset({
    "it", "that", "this", "them", "those", "something", "anything", "everything",
    "a task", "the task", "my task", "a todo", "the todo", "to do",
    "the list", "my list", "task", "todo", "list", "tasks", "my tasks",
})
_TASK_CLAIM_NEGATION_RE = re.compile(
    r"\b(?:don['’]?t|do\s+not|didn['’]?t|did\s+not|haven['’]?t|have\s+not|"
    r"can['’]?t|cannot|can\s+not|won['’]?t|will\s+not|unable|not|never|nothing|no)\b",
    re.IGNORECASE,
)
_TASK_WRITE_CLAIM_RE = re.compile(
    r"(?:"
    r"\b(?:i['’]?ve|i\s+have|i['’]?ll|i\s+will|i['’]?m\s+going\s+to|i\s+am\s+going\s+to|i)\s+"
    r"(?:just\s+|now\s+|already\s+)?(?:added|add|put|placed|place|noted|checked\s+off|marked|completed|finished|removed|deleted)\b"
    r".{0,120}?\b(?:tasks?|to[\s-]?dos?|lists?)\b"
    r"|"
    r"\b(?:added|put|placed)\b.{0,80}?\b(?:on|onto|to)\s+(?:your|the|my)\s+(?:task\s+|todo\s+|to[\s-]?do\s+)?list\b"
    r"|"
    r"\b(?:it['’]?s|it\s+is|that['’]?s|that\s+is)\s+(?:now\s+)?on\s+(?:your|the)\s+(?:task\s+|todo\s+|to[\s-]?do\s+)?list\b"
    r"|"
    r"\badded\s+for\s+(?:you|me|callie)\b"
    r")",
    re.IGNORECASE,
)
_MARK_DONE_RE = re.compile(
    r"^(?:mark|check off) (?P<title>.+?)(?: (?:done|complete|finished))?$",
    re.IGNORECASE,
)
_DELETE_RE = re.compile(
    r"^(?:delete|remove|cancel) (?:the )?(?:task|todo) (?P<title>.+)$",
    re.IGNORECASE,
)

_LIST_ALL = frozenset({
    "what s on the list",
    "what s on my list",
    "what s on the task list",
    "what s on the todo list",
    "what s on the to do list",
    "what is on the list",
    "what is on my list",
    "read the list",
    "read my list",
    "read the task list",
    "read my tasks",
    "task list",
    "todo list",
    "to do list",
    "my tasks",
    "show my tasks",
    "show the task list",
    "what are my tasks",
    "what do i need to do",
})
_LIST_USER = frozenset({
    "what do i need to do",
    "what are my tasks",
    "my tasks",
    "read my tasks",
})
_LIST_AGENT = frozenset({
    "what do you need to do",
    "your tasks",
    "what are your tasks",
    "what do you have to do",
})


def _pretty_name(raw: str) -> str:
    words = [w for w in re.split(r"\s+", (raw or "").strip()) if w]
    pretty: list[str] = []
    for word in words:
        if word.isupper() or word.islower():
            pretty.append(word[:1].upper() + word[1:].lower())
        else:
            pretty.append(word)
    return " ".join(pretty)


def _name_ok(candidate: str) -> str:
    text = " ".join((candidate or "").split())
    if not text or not _NAME_SHAPE.match(text):
        return ""
    if normalize_phrase(text) in _NOT_A_NAME:
        return ""
    if any(normalize_phrase(part) in _NOT_A_NAME for part in text.split()):
        return ""
    return _pretty_name(text)


def parse_introduced_name(utterance: str) -> str:
    """Return a name from 'my name is Nate' or 'call me Nate'. Empty if it is not one."""
    norm = normalize_phrase(utterance)
    match = _INTRO_RE.match(norm)
    if not match:
        return ""
    return _name_ok(match.group(1))


def parse_pending_name(utterance: str) -> str:
    """A short answer to 'what should I call you?'. Commands and questions are not names."""
    raw = (utterance or "").strip()
    if not raw or "?" in raw:
        return ""
    norm = normalize_phrase(raw)
    intro = _PENDING_INTRO_RE.match(norm)
    if intro:
        candidate = intro.group(1)
        if len(candidate.split()) > 2:
            return ""
        return _name_ok(candidate)
    if len(norm.split()) > 2:
        return ""
    return _name_ok(norm)


def normalize_assignee(raw: str) -> str:
    """Map a spoken person to user, agent, or a stored label."""
    text = normalize_phrase(raw)
    if text in {"user", "me", "myself", "i", "my"}:
        return "user"
    if text in {"agent", "callie", "you", "yourself", "kaly", "cally"}:
        return "agent"
    if not text:
        return "user"
    return _pretty_name(text)


def spoken_assignee(assignee: str) -> str:
    if assignee == "user":
        return "You"
    if assignee == "agent":
        return "Me, Callie"
    return assignee or "Someone"


def _task_add(title: str, assignee: str) -> tuple[str, dict[str, Any]] | None:
    cleaned = _clean_title(title)
    norm = normalize_phrase(cleaned)
    if len(norm) < 2 or norm in _WEAK_TASK_TITLES:
        return None
    return "tasks.add", {"title": cleaned, "assignee": assignee}


def reply_claims_task_change(reply: str) -> bool:
    """True when prose says the task list changed. Saying so does not write the list."""
    for clause in re.split(r"(?<=[.!?])\s+|\n+|;\s+|—", reply or ""):
        text = clause.strip()
        if not text or text.endswith("?"):
            continue
        if _TASK_CLAIM_NEGATION_RE.search(text):
            continue
        if _TASK_WRITE_CLAIM_RE.search(text):
            return True
    return False


def match_task_command(utterance: str) -> tuple[str, dict[str, Any]] | None:
    """Return a built-in task command, or None when the utterance is not about the list."""
    norm = normalize_phrase(utterance)
    if not norm:
        return None
    if norm in _LIST_AGENT:
        return "tasks.list", {"assignee": "agent"}
    if norm in _LIST_USER:
        return "tasks.list", {"assignee": "user"}
    if norm in _LIST_ALL:
        return "tasks.list", {}
    for pattern, assignee in (
        (_YOU_NEED_RE, "agent"),
        (_ADD_ONTO_LIST_RE, "user"),
        (_PUT_ON_LIST_RE, "user"),
        (_ADD_AS_TASK_RE, "user"),
        (_ADD_TO_LIST_RE, "user"),
    ):
        match = pattern.match(norm)
        if match:
            added = _task_add(match.group("title"), assignee)
            if added is not None:
                return added
    for pattern in (_ADD_FOR_RE, _REMIND_RE):
        match = pattern.match(norm)
        if match:
            added = _task_add(match.group("title"), normalize_assignee(match.group("who")))
            if added is not None:
                return added
    bare = _ADD_A_TASK_RE.match(norm)
    if bare:
        added = _task_add(bare.group("title"), "user")
        if added is not None:
            return added
    done = _MARK_DONE_RE.match(norm)
    if done and not done.group("title").strip().lower() in {"the list", "my list", "it"}:
        title = done.group("title").strip(" .")
        title = re.sub(r"\s+(?:done|complete|finished)$", "", title, flags=re.IGNORECASE).strip()
        if title and normalize_phrase(title) not in {"the list", "my list", "it", "that"}:
            return "tasks.done", {"title": title}
    deleted = _DELETE_RE.match(norm)
    if deleted:
        return "tasks.delete", {"title": deleted.group("title").strip(" .")}
    return None


def _clean_title(title: str) -> str:
    text = re.sub(r"\s+", " ", (title or "").strip()).strip(" .")
    if text:
        text = text[:1].upper() + text[1:]
    return text[:180]


class DeskStore:
    """The user's name and their task list, stored beside memories."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or DESK_PATH
        self._lock = threading.RLock()
        self._data: dict[str, Any] = {"version": 1, "user_name": "", "next_id": 1, "tasks": []}
        self.load()

    def load(self) -> None:
        with self._lock:
            if self.path.exists():
                try:
                    raw = json.loads(self.path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        tasks = []
                        max_num = 0
                        for item in raw.get("tasks") or []:
                            if not isinstance(item, dict):
                                continue
                            title = _clean_title(str(item.get("title") or ""))
                            if not title:
                                continue
                            tid = str(item.get("id") or "").strip().lower()
                            match = re.fullmatch(r"task_(\d+)", tid)
                            if not match:
                                continue
                            max_num = max(max_num, int(match.group(1)))
                            assignee = str(item.get("assignee") or "user").strip()
                            if assignee not in {"user", "agent"}:
                                assignee = _pretty_name(assignee) or "user"
                            done = bool(item.get("done", False))
                            tasks.append({
                                "id": tid,
                                "title": title,
                                "assignee": assignee,
                                "done": done,
                                "in_progress": bool(item.get("in_progress", False)) and not done,
                                "created_at": float(item.get("created_at") or time.time()),
                            })
                        self._data = {
                            "version": 1,
                            "user_name": _pretty_name(str(raw.get("user_name") or "")),
                            "next_id": max(int(raw.get("next_id") or 1), max_num + 1),
                            "tasks": tasks,
                        }
                        return
                except Exception:
                    pass
            self._data = {"version": 1, "user_name": "", "next_id": 1, "tasks": []}
            self.save()

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self._data, indent=2) + "\n", encoding="utf-8")
            os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)
            tmp.replace(self.path)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "user_name": self._data.get("user_name") or "",
                "tasks": [dict(task) for task in self._data.get("tasks") or []],
            }

    def user_name(self) -> str:
        with self._lock:
            return str(self._data.get("user_name") or "")

    def set_user_name(self, name: str) -> str:
        pretty = _pretty_name(name)
        if not _name_ok(pretty):
            raise ValueError("That name needs to be one to three words.")
        with self._lock:
            self._data["user_name"] = pretty
            self.save()
            return pretty

    def add_task(self, title: str, assignee: str = "user") -> dict[str, Any]:
        cleaned = _clean_title(title)
        if len(normalize_phrase(cleaned)) < 2:
            raise ValueError("Tell me the task in a few words.")
        who = normalize_assignee(assignee)
        with self._lock:
            number = int(self._data.get("next_id") or 1)
            task = {
                "id": f"task_{number}",
                "title": cleaned,
                "assignee": who,
                "done": False,
                "in_progress": False,
                "created_at": time.time(),
            }
            self._data["next_id"] = number + 1
            self._data.setdefault("tasks", []).append(task)
            self.save()
            return dict(task)

    def list_tasks(self, *, assignee: str | None = None, include_done: bool = True) -> list[dict[str, Any]]:
        who = normalize_assignee(assignee) if assignee else ""
        with self._lock:
            items = []
            for task in self._data.get("tasks") or []:
                if who and task.get("assignee") != who:
                    continue
                if not include_done and task.get("done"):
                    continue
                items.append(dict(task))
            return items

    def _find(self, title: str) -> list[dict[str, Any]]:
        needle = normalize_phrase(title)
        if not needle:
            return []
        hits = []
        for task in self._data.get("tasks") or []:
            hay = normalize_phrase(str(task.get("title") or ""))
            if hay == needle or needle in hay or hay in needle:
                hits.append(task)
        return hits

    def matching_open(self, title: str) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(task) for task in self._find(title) if not task.get("done")]

    def complete_task(self, title: str) -> dict[str, Any] | None:
        with self._lock:
            hits = [task for task in self._find(title) if not task.get("done")]
            if len(hits) != 1:
                return None
            hits[0]["done"] = True
            hits[0]["in_progress"] = False
            self.save()
            return dict(hits[0])

    def delete_task(self, task_id: str = "", title: str = "") -> dict[str, Any] | None:
        with self._lock:
            tasks = self._data.get("tasks") or []
            if task_id:
                for idx, task in enumerate(tasks):
                    if task.get("id") == task_id:
                        removed = tasks.pop(idx)
                        self.save()
                        return dict(removed)
                return None
            hits = self._find(title)
            if len(hits) != 1:
                return None
            tasks.remove(hits[0])
            self.save()
            return dict(hits[0])

    def set_done(self, task_id: str, done: bool) -> dict[str, Any] | None:
        with self._lock:
            for task in self._data.get("tasks") or []:
                if task.get("id") == task_id:
                    task["done"] = bool(done)
                    if done:
                        task["in_progress"] = False
                    self.save()
                    return dict(task)
            return None

    def start_task(self, task_id: str) -> dict[str, Any] | None:
        """Make this the only in-progress task and reopen it if it was done."""
        with self._lock:
            tasks = self._data.get("tasks") or []
            chosen = next((task for task in tasks if task.get("id") == task_id), None)
            if chosen is None:
                return None
            for task in tasks:
                task["in_progress"] = task is chosen
            chosen["done"] = False
            self.save()
            return dict(chosen)

    def spoken_task(self, task: dict[str, Any]) -> str:
        title = str(task.get("title") or "").rstrip(".")
        who = spoken_assignee(str(task.get("assignee") or "user"))
        if task.get("in_progress") and not task.get("done"):
            return f"{who}: {title}, in progress."
        return f"{who}: {title}."

    def work_utterance(self, task: dict[str, Any]) -> str:
        """The line sent to Callie when this task is started."""
        title = str(task.get("title") or "").rstrip(".")
        return f"Work on this task: {title}."

    def spoken_tasks(self, assignee: str | None = None) -> str:
        open_tasks = self.list_tasks(assignee=assignee, include_done=False)
        if not open_tasks:
            if assignee == "user":
                return "You have nothing open."
            if assignee == "agent":
                return "I have nothing open."
            return "Nothing is on the list."
        shown = open_tasks[:4]
        lines = [self.spoken_task(task) for task in shown]
        extra = len(open_tasks) - len(shown)
        if extra:
            lines.append(f"And {extra} more.")
        noun = "task" if len(open_tasks) == 1 else "tasks"
        return f"{len(open_tasks)} open {noun}. " + " ".join(lines)

    def spoken_added(self, task: dict[str, Any]) -> str:
        title = str(task.get("title") or "").rstrip(".")
        assignee = str(task.get("assignee") or "user")
        if assignee == "user":
            return f"Added for you: {title}."
        if assignee == "agent":
            return f"Added for me, Callie: {title}."
        return f"Added for {assignee}: {title}."

    def prompt_line(self) -> str:
        """One short sentence for the voice prompt. Empty when there is nothing to add."""
        name = self.user_name()
        open_tasks = self.list_tasks(include_done=False)
        active = [task for task in open_tasks if task.get("in_progress")]
        resting = [task for task in open_tasks if not task.get("in_progress")]
        open_tasks = (active + resting)[:3]
        if not name and not open_tasks:
            return "The user's name is not stored. Ask what to call them, then answer."
        bits = [f"The user's name is {name}." if name else "The user's name is not stored. Ask what to call them, then answer."]
        if open_tasks:
            parts = [self.spoken_task(task) for task in open_tasks]
            bits = [bits[0], "Open tasks: " + " ".join(parts)]
        elif name:
            bits.append("No open tasks.")
        return " ".join(bits)

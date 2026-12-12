"""Persistent long-term memory storage and LLM tool definitions for Callie."""

from __future__ import annotations

import copy
import datetime as dt
import json
import os
import re
import stat
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz

from .config import MEMORIES_PATH
from .registry import normalize_phrase

MEMORY_CATEGORIES: tuple[str, ...] = (
    "general",
    "personal",
    "preference",
    "work",
    "project",
    "relationship",
    "routine",
    "note",
)

_SEARCH_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with", "about",
    "that", "this", "what", "who", "where", "when", "how", "why", "is", "are",
    "was", "were", "do", "does", "did", "have", "has", "my", "me", "i", "you",
    "your", "user", "remember", "memory", "memories",
})

_QUERY_SYNONYM_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"live", "lives", "living", "lived", "residence", "home", "address", "house", "apartment", "street", "road", "city", "town", "state", "location", "located"}),
    frozenset({"job", "work", "works", "working", "occupation", "career", "employer", "company", "role", "profession", "office"}),
    frozenset({"pet", "pets", "dog", "dogs", "cat", "cats", "puppy", "kitten", "retriever", "animal"}),
    frozenset({"spouse", "partner", "wife", "husband", "married", "family", "kid", "kids", "child", "children", "son", "daughter", "sister", "brother", "mom", "mother", "dad", "father"}),
    frozenset({"allergy", "allergies", "allergic", "diet", "dietary", "intolerant"}),
    frozenset({"name", "named", "called", "nickname"}),
    frozenset({"birthday", "born", "birth", "age"}),
)

_CLEAR_INTENT_RE = re.compile(
    r"\b(?:clear|delete|remove|wipe|erase|forget)\b.*\b(?:all|every|everything)\b|\bclear\s+(?:my\s+)?memories\b"
)


def _stem_token(tok: str) -> str:
    """Lightweight morphological stemmer for personal memory recall."""
    t = str(tok or "").strip().lower()
    if not t:
        return ""
    if t.startswith("allerg"):
        return "allerg"
    if t.startswith("prefer"):
        return "prefer"
    if t.startswith("favorit"):
        return "favorit"
    if t.startswith("memor"):
        return "memor"
    if len(t) > 5 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 5 and t.endswith("ing"):
        stem = t[:-3]
        return stem if len(stem) >= 3 else t
    if len(t) > 4 and t.endswith("ed"):
        stem = t[:-2]
        return stem if len(stem) >= 3 else t
    if len(t) > 4 and t.endswith(("ches", "shes", "xes", "zes", "sses")):
        return t[:-2]
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def _expand_query_tokens(tokens: set[str]) -> set[str]:
    """Expand query tokens with high-signal personal-topic synonyms."""
    expanded: set[str] = set()
    for group in _QUERY_SYNONYM_GROUPS:
        if tokens & group:
            expanded.update(group - tokens)
    return expanded


def normalize_memory_id(raw_id: Any) -> str:
    """Normalize memory ID hints like '1', '#1', 'memory 1', or 'MEM_1' -> 'mem_1'."""
    text = str(raw_id or "").strip().lstrip("#").strip()
    if not text:
        return ""
    m = re.fullmatch(r"(?:mem(?:ory)?[\s_-]*)?(\d+)", text, flags=re.IGNORECASE)
    if m:
        return f"mem_{int(m.group(1))}"
    return text.lower()


def normalize_category(cat: str | None) -> str:
    """Normalize a memory category string into a lowercase slug, defaulting to 'general'."""
    raw = re.sub(r"[^a-z0-9]+", "_", str(cat or "").strip().lower()).strip("_")
    return raw or "general"


def normalize_tags(tags: list[str] | tuple[str, ...] | set[str] | str | None) -> list[str]:
    """Normalize a list or comma-separated string of tags into deduplicated lowercase strings."""
    if not tags:
        return []
    if isinstance(tags, str):
        parts = [p.strip() for p in re.split(r"[,;]+", tags)]
    elif isinstance(tags, (list, tuple, set)):
        parts = [str(p).strip() for p in tags]
    else:
        return []

    seen: set[str] = set()
    result: list[str] = []
    for part in parts:
        cleaned = part.lower().lstrip("#").strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def _id_numeric_suffix(memory_id: str) -> int:
    m = re.fullmatch(r"mem_(\d+)", str(memory_id or "").strip().lower())
    return int(m.group(1)) if m else 0


class MemoryStore:
    """Thread-safe atomic JSON store for Callie's persistent user memories."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or MEMORIES_PATH
        self._lock = threading.RLock()
        self._data: dict[str, Any] = {
            "version": 1,
            "next_id": 1,
            "memories": [],
        }
        self.load()

    def load(self) -> None:
        with self._lock:
            if self.path.exists():
                try:
                    raw = json.loads(self.path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        items = raw.get("memories") or []
                        cleaned_items: list[dict[str, Any]] = []
                        max_num = 0
                        if isinstance(items, list):
                            for item in items:
                                if not isinstance(item, dict):
                                    continue
                                content = str(item.get("content") or "").strip()
                                if not content:
                                    continue
                                mid = normalize_memory_id(item.get("id") or "")
                                if not mid:
                                    continue
                                max_num = max(max_num, _id_numeric_suffix(mid))
                                now = time.time()
                                cleaned_items.append({
                                    "id": mid,
                                    "content": content,
                                    "category": normalize_category(item.get("category")),
                                    "tags": normalize_tags(item.get("tags")),
                                    "pinned": bool(item.get("pinned", False)),
                                    "source": str(item.get("source") or "tool"),
                                    "created_at": float(item.get("created_at") or now),
                                    "updated_at": float(item.get("updated_at") or item.get("created_at") or now),
                                    "access_count": int(item.get("access_count") or 0),
                                    "last_accessed_at": item.get("last_accessed_at"),
                                })
                        next_id = max(int(raw.get("next_id") or 1), max_num + 1)
                        self._data = {
                            "version": int(raw.get("version") or 1),
                            "next_id": next_id,
                            "memories": cleaned_items,
                        }
                        return
                except Exception:
                    pass
            self._data = {"version": 1, "next_id": 1, "memories": []}
            self.save()

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self._data, indent=2) + "\n", encoding="utf-8")
            os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)
            tmp.replace(self.path)

    def count(self) -> int:
        with self._lock:
            return len(self._data["memories"])

    def _find_index_by_id(self, memory_id: str) -> int | None:
        norm_id = normalize_memory_id(memory_id)
        if not norm_id:
            return None
        for idx, mem in enumerate(self._data["memories"]):
            if mem.get("id") == norm_id:
                return idx
        return None

    def _record_access_locked(self, items: list[dict[str, Any]]) -> None:
        if not items:
            return
        now = time.time()
        for mem in items:
            mem["access_count"] = int(mem.get("access_count") or 0) + 1
            mem["last_accessed_at"] = now
        self.save()

    def get_memory(self, memory_id: str, record_access: bool = False) -> dict[str, Any] | None:
        with self._lock:
            idx = self._find_index_by_id(memory_id)
            if idx is None:
                return None
            mem = self._data["memories"][idx]
            if record_access:
                self._record_access_locked([mem])
            return copy.deepcopy(mem)

    def list_memories(
        self,
        category: str | None = None,
        tag: str | None = None,
        pinned_only: bool = False,
        limit: int = 50,
        record_access: bool = False,
    ) -> list[dict[str, Any]]:
        try:
            cap = max(1, min(500, int(limit)))
        except (TypeError, ValueError):
            cap = 50

        cat_filter = normalize_category(category) if (category or "").strip() else None
        tag_filter = str(tag or "").strip().lower().lstrip("#") or None

        with self._lock:
            matched: list[dict[str, Any]] = []
            for mem in self._data["memories"]:
                if cat_filter and mem.get("category") != cat_filter:
                    continue
                if tag_filter and tag_filter not in (mem.get("tags") or []):
                    continue
                if pinned_only and not bool(mem.get("pinned")):
                    continue
                matched.append(mem)

            matched.sort(
                key=lambda m: (
                    not bool(m.get("pinned")),
                    -float(m.get("updated_at") or 0.0),
                )
            )
            chosen = matched[:cap]
            if record_access and chosen:
                self._record_access_locked(chosen)
            return [copy.deepcopy(m) for m in chosen]

    def search_memories(
        self,
        query: str,
        category: str | None = None,
        tag: str | None = None,
        limit: int = 10,
        record_access: bool = False,
    ) -> list[dict[str, Any]]:
        q_raw = str(query or "").strip()
        if not q_raw:
            return self.list_memories(
                category=category,
                tag=tag,
                limit=limit,
                record_access=record_access,
            )

        try:
            cap = max(1, min(500, int(limit)))
        except (TypeError, ValueError):
            cap = 10

        cat_filter = normalize_category(category) if (category or "").strip() else None
        tag_filter = str(tag or "").strip().lower().lstrip("#") or None
        q_norm = normalize_phrase(q_raw)
        q_id = normalize_memory_id(q_raw)

        q_all_tokens = [tok for tok in q_norm.split() if len(tok) >= 2]
        q_meaningful = {tok for tok in q_all_tokens if tok not in _SEARCH_STOPWORDS}
        if not q_meaningful:
            q_meaningful = set(q_all_tokens)
        q_stems = {_stem_token(tok) for tok in q_meaningful if len(tok) >= 3}
        q_synonyms = _expand_query_tokens(q_meaningful)

        with self._lock:
            scored: list[tuple[float, float, dict[str, Any]]] = []
            for mem in self._data["memories"]:
                if cat_filter and mem.get("category") != cat_filter:
                    continue
                if tag_filter and tag_filter not in (mem.get("tags") or []):
                    continue

                if q_id and mem.get("id") == q_id:
                    scored.append((200.0 + (5.0 if mem.get("pinned") else 0.0), float(mem.get("updated_at") or 0.0), mem))
                    continue

                haystack_parts = [
                    str(mem.get("content") or ""),
                    " ".join(mem.get("tags") or []),
                    str(mem.get("category") or ""),
                ]
                haystack = normalize_phrase(" ".join(haystack_parts))
                if not haystack:
                    continue

                substr_match = bool(q_norm and q_norm in haystack)
                h_tokens = set(haystack.split())
                overlap = q_meaningful & h_tokens
                overlap_ratio = len(overlap) / max(1, len(q_meaningful))

                h_stems = {_stem_token(tok) for tok in h_tokens if len(tok) >= 3}
                exact_stems = {_stem_token(tok) for tok in overlap if len(tok) >= 3}
                stem_overlap = (q_stems & h_stems) - exact_stems
                stem_ratio = min(1.0, len(stem_overlap) / max(1, len(q_meaningful)))

                syn_overlap = (q_synonyms & h_tokens) - overlap
                syn_ratio = min(1.0, len(syn_overlap) / max(1, len(q_meaningful)))

                ts_ratio = float(fuzz.token_set_ratio(q_norm, haystack)) if q_norm else 0.0
                p_ratio = float(fuzz.partial_ratio(q_norm, haystack)) if len(q_norm) >= 3 else 0.0

                if not (
                    substr_match
                    or overlap
                    or stem_overlap
                    or syn_overlap
                    or p_ratio >= 72.0
                    or ts_ratio >= 68.0
                ):
                    continue

                score = (
                    (40.0 if substr_match else 0.0)
                    + (overlap_ratio * 35.0)
                    + (stem_ratio * 26.0)
                    + (syn_ratio * 16.0)
                    + (max(ts_ratio, p_ratio) * 0.5)
                    + (5.0 if mem.get("pinned") else 0.0)
                )
                scored.append((score, float(mem.get("updated_at") or 0.0), mem))

            scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
            chosen = [item[2] for item in scored[:cap]]
            if record_access and chosen:
                self._record_access_locked(chosen)
            return [copy.deepcopy(m) for m in chosen]

    def save_memory(
        self,
        content: str,
        category: str = "general",
        tags: list[str] | str | None = None,
        pinned: bool = False,
        source: str = "tool",
    ) -> tuple[dict[str, Any], bool]:
        cleaned = str(content or "").strip()
        if not cleaned:
            raise ValueError("Memory content cannot be empty.")

        cat = normalize_category(category)
        norm_tags = normalize_tags(tags)
        norm_content = normalize_phrase(cleaned)
        now = time.time()

        with self._lock:
            for existing in self._data["memories"]:
                if normalize_phrase(existing.get("content", "")) == norm_content and norm_content:
                    existing["content"] = cleaned
                    existing["updated_at"] = now
                    merged_tags = list(existing.get("tags") or [])
                    seen = set(merged_tags)
                    for tag in norm_tags:
                        if tag not in seen:
                            seen.add(tag)
                            merged_tags.append(tag)
                    existing["tags"] = merged_tags
                    if cat != "general":
                        existing["category"] = cat
                    existing["pinned"] = bool(existing.get("pinned") or pinned)
                    self.save()
                    return copy.deepcopy(existing), True

            mem_id = f"mem_{int(self._data['next_id'])}"
            self._data["next_id"] = int(self._data["next_id"]) + 1
            record = {
                "id": mem_id,
                "content": cleaned,
                "category": cat,
                "tags": norm_tags,
                "pinned": bool(pinned),
                "source": str(source or "tool"),
                "created_at": now,
                "updated_at": now,
                "access_count": 0,
                "last_accessed_at": None,
            }
            self._data["memories"].append(record)
            self.save()
            return copy.deepcopy(record), False

    def update_memory(
        self,
        memory_id: str,
        content: str | None = None,
        category: str | None = None,
        tags: list[str] | str | None = None,
        pinned: bool | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            idx = self._find_index_by_id(memory_id)
            if idx is None:
                return None
            mem = self._data["memories"][idx]
            if content is not None:
                cleaned = str(content).strip()
                if not cleaned:
                    raise ValueError("Memory content cannot be empty.")
                mem["content"] = cleaned
            if category is not None:
                mem["category"] = normalize_category(category)
            if tags is not None:
                mem["tags"] = normalize_tags(tags)
            if pinned is not None:
                mem["pinned"] = bool(pinned)
            mem["updated_at"] = time.time()
            self.save()
            return copy.deepcopy(mem)

    def delete_memory(
        self,
        memory_id: str | None = None,
        query: str | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            if memory_id:
                idx = self._find_index_by_id(memory_id)
                if idx is not None:
                    removed = self._data["memories"].pop(idx)
                    self.save()
                    return copy.deepcopy(removed)

            search_text = str(query or "").strip() or str(memory_id or "").strip()
            if not search_text:
                return None

            hits = self.search_memories(search_text, limit=1, record_access=False)
            if not hits:
                return None
            target_id = hits[0]["id"]
            idx = self._find_index_by_id(target_id)
            if idx is None:
                return None
            removed = self._data["memories"].pop(idx)
            self.save()
            return copy.deepcopy(removed)

    def clear_memories(self, category: str | None = None) -> int:
        cat_filter = normalize_category(category) if (category or "").strip() else None
        with self._lock:
            before = len(self._data["memories"])
            if cat_filter:
                self._data["memories"] = [
                    m for m in self._data["memories"] if m.get("category") != cat_filter
                ]
            else:
                self._data["memories"] = []
            deleted = before - len(self._data["memories"])
            if deleted > 0:
                self.save()
            return deleted


MEMORY_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_memories",
            "description": (
                "List Callie's stored long-term memories about the user, sorted with pinned "
                "memories first and most recently updated next. Use when the user asks what "
                "you remember or wants to review their saved memories."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": (
                            "Optional category filter: general, personal, preference, work, "
                            "project, relationship, routine, or note."
                        ),
                    },
                    "tag": {
                        "type": "string",
                        "description": "Optional tag filter (e.g. 'coffee', 'fedora').",
                    },
                    "pinned_only": {
                        "type": "boolean",
                        "description": "If true, return only pinned core memories.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of memories to return (default 50).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_memories",
            "description": (
                "Search Callie's stored long-term memories by keyword, phrase, topic, or ID. "
                "Use before answering personal questions or before updating/deleting a specific fact."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query, topic, or memory ID (e.g. 'coffee', 'dog', 'mem_1').",
                    },
                    "category": {
                        "type": "string",
                        "description": "Optional category filter.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of matches to return (default 10).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_memory",
            "description": (
                "Save a durable long-term memory about the user (preferences, personal facts, "
                "ongoing projects, relationships, routines, or notes they asked you to remember). "
                "Calling save_memory is mandatory to persist any remembered fact to disk — saying "
                "'saved' or 'I'll remember that' in text without calling this tool stores nothing."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "Concise, standalone fact to remember (e.g. 'User prefers dark roast pour-over coffee').",
                    },
                    "category": {
                        "type": "string",
                        "description": "One of: general, personal, preference, work, project, relationship, routine, note.",
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional short lowercase keywords/tags for retrieval.",
                    },
                    "pinned": {
                        "type": "boolean",
                        "description": "Pin as a core memory that stays in Callie's active context.",
                    },
                },
                "required": ["content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_memory",
            "description": (
                "Update an existing memory's content, category, tags, or pinned state by memory_id "
                "or fallback search query. Call search_memories or list_memories first if uncertain."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "memory_id": {
                        "type": "string",
                        "description": "ID of the memory to update (e.g. 'mem_1').",
                    },
                    "query": {
                        "type": "string",
                        "description": "Fallback search phrase to locate the memory if memory_id is unknown.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Updated memory text.",
                    },
                    "category": {
                        "type": "string",
                        "description": "Updated category.",
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Updated replacement tag list.",
                    },
                    "pinned": {
                        "type": "boolean",
                        "description": "Set true to pin or false to unpin.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_memory",
            "description": (
                "Delete a specific stored memory by memory_id or search query when the user asks "
                "you to forget or remove a remembered fact."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "memory_id": {
                        "type": "string",
                        "description": "Exact ID of the memory to delete (e.g. 'mem_2').",
                    },
                    "query": {
                        "type": "string",
                        "description": "Fallback search phrase if memory_id is unknown.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "clear_memories",
            "description": (
                "Delete all memories (or all memories in one category). Only call when the user "
                "explicitly asks to clear or delete all of their memories."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "confirm": {
                        "type": "boolean",
                        "description": "Must be true to confirm bulk deletion.",
                    },
                    "category": {
                        "type": "string",
                        "description": "Optional category to clear; omit to clear all memories.",
                    },
                },
                "required": ["confirm"],
            },
        },
    },
]

MEMORY_TOOL_NAMES = frozenset(t["function"]["name"] for t in MEMORY_TOOLS)


@dataclass(slots=True)
class ToolExecutionResult:
    ok: bool
    name: str
    payload: dict[str, Any]
    memories_changed: bool = False
    earcon: str | None = None
    display_summary: str = ""
    spoken_fallback: str = ""


def _format_memory_for_llm(mem: dict[str, Any]) -> dict[str, Any]:
    ts = float(mem.get("updated_at") or mem.get("created_at") or 0.0)
    updated_str = (
        dt.datetime.fromtimestamp(ts).astimezone().strftime("%Y-%m-%d %H:%M")
        if ts > 0
        else ""
    )
    return {
        "id": mem["id"],
        "content": mem["content"],
        "category": mem.get("category", "general"),
        "tags": list(mem.get("tags") or []),
        "pinned": bool(mem.get("pinned", False)),
        "updated_at": updated_str,
    }


def _first_non_empty_str(args: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        val = args.get(key)
        if val is None:
            continue
        cleaned = str(val).strip()
        if cleaned:
            return cleaned
    return ""


def execute_memory_tool(
    name: str,
    arguments: dict[str, Any] | None,
    store: MemoryStore,
    utterance: str = "",
) -> ToolExecutionResult:
    """Execute one memory tool call against MemoryStore and return a structured result."""
    args = arguments if isinstance(arguments, dict) else {}

    if name == "list_memories":
        limit = args.get("limit", 50)
        items = store.list_memories(
            category=args.get("category"),
            tag=args.get("tag"),
            pinned_only=bool(args.get("pinned_only", False)),
            limit=limit,
            record_access=True,
        )
        formatted = [_format_memory_for_llm(m) for m in items]
        total = store.count()
        noun = "memory" if len(items) == 1 else "memories"
        summary = f"Listed {len(items)} {noun} (total stored: {total})."
        if items:
            preview = "; ".join(m["content"] for m in items[:5])
            spoken = f"Here is what I remember: {preview}."
        else:
            spoken = "I don't have any saved memories matching that yet."
        return ToolExecutionResult(
            ok=True,
            name=name,
            payload={"ok": True, "count": len(formatted), "total_count": total, "memories": formatted},
            display_summary=summary,
            spoken_fallback=spoken,
        )

    if name == "search_memories":
        query = _first_non_empty_str(args, ("query", "q", "search", "topic", "keyword", "text"))
        limit = args.get("limit", 10)
        items = store.search_memories(
            query=query,
            category=args.get("category"),
            limit=limit,
            record_access=True,
        )
        formatted = [_format_memory_for_llm(m) for m in items]
        noun = "match" if len(items) == 1 else "matches"
        summary = f"Searched memories for {query!r}: {len(items)} {noun}."
        if items:
            preview = "; ".join(m["content"] for m in items[:5])
            spoken = f"I found this in my memories: {preview}."
        else:
            spoken = "I didn't find any saved memories matching that."
        return ToolExecutionResult(
            ok=True,
            name=name,
            payload={"ok": True, "query": query, "count": len(formatted), "memories": formatted},
            display_summary=summary,
            spoken_fallback=spoken,
        )

    if name == "save_memory":
        content = _first_non_empty_str(args, ("content", "fact", "memory", "text", "note", "value"))
        if not content:
            return ToolExecutionResult(
                ok=False,
                name=name,
                payload={"ok": False, "error": "Memory content cannot be empty."},
                display_summary="save_memory rejected empty content.",
                spoken_fallback="I need something specific to remember.",
            )
        rec, dedup = store.save_memory(
            content=content,
            category=str(args.get("category") or "general"),
            tags=args.get("tags"),
            pinned=bool(args.get("pinned", False)),
            source="tool",
        )
        action_word = "Updated existing" if dedup else "Saved"
        summary = f"{action_word} memory {rec['id']} [{rec['category']}]: {rec['content']}"
        spoken = f"Got it, I'll remember that: {rec['content']}"
        return ToolExecutionResult(
            ok=True,
            name=name,
            payload={"ok": True, "deduplicated": dedup, "memory": _format_memory_for_llm(rec)},
            memories_changed=True,
            earcon="learned",
            display_summary=summary,
            spoken_fallback=spoken,
        )

    if name == "update_memory":
        memory_id = str(args.get("memory_id") or args.get("id") or "").strip()
        query = _first_non_empty_str(args, ("query", "search"))
        if not memory_id and not query:
            return ToolExecutionResult(
                ok=False,
                name=name,
                payload={"ok": False, "error": "memory_id or query is required."},
                display_summary="update_memory missing memory_id and query.",
                spoken_fallback="I need to know which memory to update.",
            )
        content_arg: str | None = None
        for key in ("content", "new_content", "fact", "text", "memory"):
            if key in args and args[key] is not None:
                content_arg = str(args[key])
                break
        category_arg = args["category"] if "category" in args and args["category"] is not None else None
        tags_arg = args["tags"] if "tags" in args and args["tags"] is not None else None
        pinned_arg = bool(args["pinned"]) if "pinned" in args and args["pinned"] is not None else None
        try:
            updated = (
                store.update_memory(
                    memory_id=memory_id,
                    content=content_arg,
                    category=category_arg,
                    tags=tags_arg,
                    pinned=pinned_arg,
                )
                if memory_id
                else None
            )
            if updated is None:
                fallback_q = query or (
                    memory_id
                    if memory_id and not re.fullmatch(r"(?:mem(?:ory)?[\s_-]*)?\d+", memory_id, flags=re.IGNORECASE)
                    else ""
                )
                if fallback_q:
                    hits = store.search_memories(fallback_q, limit=1, record_access=False)
                    if hits:
                        updated = store.update_memory(
                            memory_id=hits[0]["id"],
                            content=content_arg,
                            category=category_arg,
                            tags=tags_arg,
                            pinned=pinned_arg,
                        )
        except ValueError as exc:
            return ToolExecutionResult(
                ok=False,
                name=name,
                payload={"ok": False, "error": str(exc)},
                display_summary=f"update_memory failed: {exc}",
                spoken_fallback="I couldn't update that memory with empty text.",
            )
        if updated is None:
            err_msg = (
                f"No memory found with ID {memory_id!r}. Call save_memory if you want to store this as a new memory."
                if memory_id
                else "No matching memory found to update. Call save_memory if you want to store this as a new memory."
            )
            return ToolExecutionResult(
                ok=False,
                name=name,
                payload={"ok": False, "error": err_msg},
                display_summary=f"update_memory: {memory_id or query!r} not found.",
                spoken_fallback="I couldn't find that memory to update.",
            )
        summary = f"Updated memory {updated['id']} [{updated['category']}]: {updated['content']}"
        return ToolExecutionResult(
            ok=True,
            name=name,
            payload={"ok": True, "memory": _format_memory_for_llm(updated)},
            memories_changed=True,
            earcon="learned",
            display_summary=summary,
            spoken_fallback=f"Updated that memory: {updated['content']}",
        )

    if name == "delete_memory":
        memory_id = str(args.get("memory_id") or args.get("id") or "").strip() or None
        query = _first_non_empty_str(args, ("query", "content", "fact", "text")) or None
        if not memory_id and not query:
            return ToolExecutionResult(
                ok=False,
                name=name,
                payload={"ok": False, "error": "Provide memory_id or query to delete a memory."},
                display_summary="delete_memory missing memory_id and query.",
                spoken_fallback="Tell me which memory you'd like me to forget.",
            )
        removed = store.delete_memory(memory_id=memory_id, query=query)
        if removed is None:
            return ToolExecutionResult(
                ok=False,
                name=name,
                payload={"ok": False, "error": "No matching memory found to delete."},
                display_summary=f"delete_memory: no match for id={memory_id!r} query={query!r}.",
                spoken_fallback="I couldn't find a matching memory to delete.",
            )
        summary = f"Deleted memory {removed['id']}: {removed['content']}"
        return ToolExecutionResult(
            ok=True,
            name=name,
            payload={"ok": True, "deleted": _format_memory_for_llm(removed)},
            memories_changed=True,
            earcon="sleep",
            display_summary=summary,
            spoken_fallback=f"I've forgotten that: {removed['content']}",
        )

    if name == "clear_memories":
        confirm = bool(args.get("confirm", False))
        norm_utt = normalize_phrase(utterance)
        explicit_clear = bool(_CLEAR_INTENT_RE.search(norm_utt))
        if not confirm or not explicit_clear:
            return ToolExecutionResult(
                ok=False,
                name=name,
                payload={
                    "ok": False,
                    "error": (
                        "Refused clear_memories: requires confirm=true and an explicit user "
                        "request to clear all memories."
                    ),
                },
                display_summary="Blocked clear_memories without explicit confirmation.",
                spoken_fallback="Please confirm explicitly if you want me to clear all saved memories.",
            )
        category = str(args.get("category") or "").strip() or None
        deleted_count = store.clear_memories(category=category)
        scope = f" in {normalize_category(category)}" if category else ""
        summary = f"Cleared {deleted_count} memor" + ("y" if deleted_count == 1 else "ies") + f"{scope}."
        return ToolExecutionResult(
            ok=True,
            name=name,
            payload={"ok": True, "deleted_count": deleted_count, "category": category},
            memories_changed=deleted_count > 0,
            earcon="sleep" if deleted_count > 0 else None,
            display_summary=summary,
            spoken_fallback=summary if deleted_count > 0 else "There were no memories to clear.",
        )

    return ToolExecutionResult(
        ok=False,
        name=name,
        payload={"ok": False, "error": f"Unknown memory tool: {name!r}"},
        display_summary=f"Unknown tool {name!r}.",
        spoken_fallback="I tried to use an unsupported tool.",
    )

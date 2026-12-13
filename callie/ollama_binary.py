"""Choose which ollama executable Callie's user service starts."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

_VERSION_RE = re.compile(r"client version is (\d+\.\d+\.\d+)")
_KNOWN_PATHS = ("/usr/local/bin/ollama", "/usr/bin/ollama")
_QWEN35_MIN = (0, 30, 0)


def version_tuple(version: str) -> tuple[int, int, int]:
    parts = []
    for piece in str(version or "").split(".")[:3]:
        try:
            parts.append(int(piece))
        except ValueError:
            parts.append(0)
    while len(parts) < 3:
        parts.append(0)
    return parts[0], parts[1], parts[2]


def version_supports_qwen35(version: str) -> bool:
    return bool(version) and version_tuple(version) >= _QWEN35_MIN


def ollama_client_version(path: str) -> str:
    """Client version of an ollama binary, without talking to the running server."""
    env = os.environ.copy()
    env["OLLAMA_HOST"] = "127.0.0.1:1"
    try:
        proc = subprocess.run(
            [path, "--version"],
            capture_output=True,
            text=True,
            timeout=3,
            env=env,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    match = _VERSION_RE.search(f"{proc.stdout}\n{proc.stderr}")
    return match.group(1) if match else ""


def discover_ollama_binaries() -> list[dict[str, str | bool]]:
    """Executable ollama binaries, newest-capable paths included once."""
    candidates: list[str] = []
    for raw in (*_KNOWN_PATHS, shutil.which("ollama") or ""):
        if not raw:
            continue
        path = str(Path(raw).resolve()) if Path(raw).exists() else raw
        if path not in candidates and os.access(path, os.X_OK):
            candidates.append(path)
    found: list[dict[str, str | bool]] = []
    for path in candidates:
        version = ollama_client_version(path)
        found.append({
            "path": path,
            "version": version,
            "qwen35": version_supports_qwen35(version),
        })
    return found


def resolve_ollama_binary(
    configured: str,
    binaries: list[dict[str, str | bool]] | None = None,
) -> str:
    """Return the executable to serve. An empty choice picks the newest binary that can load qwen3.5."""
    options = binaries if binaries is not None else discover_ollama_binaries()
    chosen = str(configured or "").strip()
    if chosen:
        resolved = str(Path(chosen).resolve()) if Path(chosen).exists() else chosen
        for item in options:
            if item.get("path") in (chosen, resolved):
                return str(item["path"])
        if os.access(chosen, os.X_OK):
            return chosen
    capable = [item for item in options if item.get("qwen35")]
    pool = capable or options
    if not pool:
        return "/usr/bin/ollama"
    pool.sort(key=lambda item: version_tuple(str(item.get("version") or "")), reverse=True)
    return str(pool[0]["path"])

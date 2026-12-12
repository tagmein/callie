"""Voice catalog, resolution, and downloader for local Piper neural TTS + system fallback."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import httpx

from .config import DATA_DIR

PIPER_VOICE_DIR = DATA_DIR / "models" / "piper"
PIPER_HF_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main"

VOICE_CATALOG: list[dict[str, Any]] = [
    {
        "id": "piper:en_US-hfc_female-medium",
        "engine": "piper",
        "voice_key": "en_US-hfc_female-medium",
        "hf_rel_path": "en/en_US/hfc_female/medium/en_US-hfc_female-medium",
        "name": "Callie · Warm US Female",
        "accent": "US",
        "gender": "Female",
        "quality": "Medium Neural",
        "size_mb": 63,
        "preinstalled": True,
        "aliases": ["callie", "default", "warm", "hfc", "hfc_female"],
    },
    {
        "id": "piper:en_US-lessac-high",
        "engine": "piper",
        "voice_key": "en_US-lessac-high",
        "hf_rel_path": "en/en_US/lessac/high/en_US-lessac-high",
        "name": "Lessac HD · Studio US Female",
        "accent": "US",
        "gender": "Female",
        "quality": "High HD Neural",
        "size_mb": 115,
        "preinstalled": True,
        "aliases": ["lessac", "studio", "hd"],
    },
    {
        "id": "piper:en_US-amy-medium",
        "engine": "piper",
        "voice_key": "en_US-amy-medium",
        "hf_rel_path": "en/en_US/amy/medium/en_US-amy-medium",
        "name": "Amy · Friendly US Female",
        "accent": "US",
        "gender": "Female",
        "quality": "Medium Neural",
        "size_mb": 63,
        "preinstalled": True,
        "aliases": ["amy", "friendly"],
    },
    {
        "id": "piper:en_US-ryan-high",
        "engine": "piper",
        "voice_key": "en_US-ryan-high",
        "hf_rel_path": "en/en_US/ryan/high/en_US-ryan-high",
        "name": "Ryan HD · Natural US Male",
        "accent": "US",
        "gender": "Male",
        "quality": "High HD Neural",
        "size_mb": 115,
        "preinstalled": True,
        "aliases": ["ryan", "male", "deep", "man"],
    },
    {
        "id": "piper:en_GB-cori-high",
        "engine": "piper",
        "voice_key": "en_GB-cori-high",
        "hf_rel_path": "en/en_GB/cori/high/en_GB-cori-high",
        "name": "Cori HD · Clear UK Female",
        "accent": "UK",
        "gender": "Female",
        "quality": "High HD Neural",
        "size_mb": 115,
        "preinstalled": True,
        "aliases": ["cori", "british", "uk", "english"],
    },
    {
        "id": "piper:en_US-kristin-medium",
        "engine": "piper",
        "voice_key": "en_US-kristin-medium",
        "hf_rel_path": "en/en_US/kristin/medium/en_US-kristin-medium",
        "name": "Kristin · Bright US Female",
        "accent": "US",
        "gender": "Female",
        "quality": "Medium Neural",
        "size_mb": 63,
        "preinstalled": False,
        "aliases": ["kristin", "bright"],
    },
    {
        "id": "piper:en_GB-alba-medium",
        "engine": "piper",
        "voice_key": "en_GB-alba-medium",
        "hf_rel_path": "en/en_GB/alba/medium/en_GB-alba-medium",
        "name": "Alba · Scottish UK Female",
        "accent": "UK",
        "gender": "Female",
        "quality": "Medium Neural",
        "size_mb": 63,
        "preinstalled": False,
        "aliases": ["alba", "scottish", "scotland"],
    },
    {
        "id": "piper:en_US-joe-medium",
        "engine": "piper",
        "voice_key": "en_US-joe-medium",
        "hf_rel_path": "en/en_US/joe/medium/en_US-joe-medium",
        "name": "Joe · Casual US Male",
        "accent": "US",
        "gender": "Male",
        "quality": "Medium Neural",
        "size_mb": 63,
        "preinstalled": False,
        "aliases": ["joe", "casual male", "casual"],
    },
    {
        "id": "system:speech-dispatcher",
        "engine": "speechd",
        "voice_key": "speech-dispatcher",
        "hf_rel_path": "",
        "name": "System Fallback · Speech Dispatcher (espeak-ng)",
        "accent": "System",
        "gender": "Synthetic",
        "quality": "Lightweight Formant",
        "size_mb": 0,
        "preinstalled": True,
        "aliases": ["espeak", "robotic", "system", "fallback", "speech dispatcher"],
    },
]


def piper_model_paths(voice_key: str, voice_dir: Path | None = None) -> tuple[Path, Path]:
    base = (voice_dir or PIPER_VOICE_DIR) / voice_key
    return base.with_suffix(".onnx"), Path(str(base) + ".onnx.json")


def is_voice_installed(entry: dict[str, Any], voice_dir: Path | None = None) -> bool:
    if entry.get("engine") != "piper":
        return True
    onnx_p, json_p = piper_model_paths(entry["voice_key"], voice_dir=voice_dir)
    return onnx_p.is_file() and onnx_p.stat().st_size > 0 and json_p.is_file()


def list_voices_with_status(voice_dir: Path | None = None) -> list[dict[str, Any]]:
    vdir = voice_dir or PIPER_VOICE_DIR
    result: list[dict[str, Any]] = []
    known_keys: set[str] = set()

    for raw in VOICE_CATALOG:
        entry = copy.deepcopy(raw)
        if entry["engine"] == "piper":
            known_keys.add(entry["voice_key"])
            onnx_p, json_p = piper_model_paths(entry["voice_key"], vdir)
            installed = onnx_p.is_file() and onnx_p.stat().st_size > 0 and json_p.is_file()
            entry["installed"] = installed
            entry["onnx_path"] = str(onnx_p) if installed else ""
            entry["config_path"] = str(json_p) if installed else ""
        else:
            entry["installed"] = True
            entry["onnx_path"] = ""
            entry["config_path"] = ""
        result.append(entry)

    # Discover any user-added custom .onnx voices dropped into PIPER_VOICE_DIR
    if vdir.is_dir():
        for onnx_p in sorted(vdir.glob("*.onnx")):
            key = onnx_p.stem
            if key in known_keys:
                continue
            json_p = Path(str(onnx_p) + ".json")
            if not json_p.is_file():
                continue
            result.append({
                "id": f"piper:{key}",
                "engine": "piper",
                "voice_key": key,
                "hf_rel_path": "",
                "name": f"Custom · {key}",
                "accent": "Custom",
                "gender": "Custom",
                "quality": "Neural ONNX",
                "size_mb": round(onnx_p.stat().st_size / (1024 * 1024), 1),
                "preinstalled": False,
                "installed": True,
                "onnx_path": str(onnx_p),
                "config_path": str(json_p),
                "aliases": [key.lower()],
            })

    return result


def get_voice_entry(voice_id: str, voice_dir: Path | None = None) -> dict[str, Any] | None:
    for v in list_voices_with_status(voice_dir=voice_dir):
        if v["id"] == voice_id or v["voice_key"] == voice_id:
            return v
    return None


def resolve_voice_hint(
    hint: str,
    installed_only: bool = True,
    voice_dir: Path | None = None,
) -> dict[str, Any] | None:
    q = (hint or "").strip().lower()
    if not q:
        return None
    voices = list_voices_with_status(voice_dir=voice_dir)
    if installed_only:
        voices = [v for v in voices if v.get("installed")]

    # 1. Exact ID or voice_key
    for v in voices:
        if v["id"].lower() == q or v["voice_key"].lower() == q:
            return v
    # 2. Exact alias
    for v in voices:
        if q in [a.lower() for a in v.get("aliases", [])]:
            return v
    # 3. Substring in display name, accent, or gender
    for v in voices:
        hay = " ".join([
            v["name"],
            v.get("accent", ""),
            v.get("gender", ""),
            *v.get("aliases", []),
        ]).lower()
        if q in hay:
            return v
    return None


async def download_piper_voice(
    voice_id: str,
    on_progress: Any = None,
    voice_dir: Path | None = None,
) -> dict[str, Any]:
    entry = get_voice_entry(voice_id, voice_dir=voice_dir)
    if not entry or entry.get("engine") != "piper" or not entry.get("hf_rel_path"):
        raise ValueError(f"Voice {voice_id!r} is not a downloadable catalog Piper voice.")

    vdir = voice_dir or PIPER_VOICE_DIR
    vdir.mkdir(parents=True, exist_ok=True)
    onnx_p, json_p = piper_model_paths(entry["voice_key"], vdir)
    rel = entry["hf_rel_path"]

    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=15.0), follow_redirects=True) as client:
        # 1. Config JSON
        j_resp = await client.get(f"{PIPER_HF_BASE}/{rel}.onnx.json")
        j_resp.raise_for_status()
        # Validate JSON cleanly
        json.loads(j_resp.text)
        j_tmp = json_p.with_suffix(".json.tmp")
        j_tmp.write_text(j_resp.text, encoding="utf-8")
        j_tmp.replace(json_p)

        # 2. ONNX Weights (streaming progress)
        o_tmp = onnx_p.with_suffix(".onnx.tmp")
        async with client.stream("GET", f"{PIPER_HF_BASE}/{rel}.onnx") as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length") or 0)
            downloaded = 0
            last_pct = -1
            with open(o_tmp, "wb") as f:
                async for chunk in resp.aiter_bytes(chunk_size=131072):
                    f.write(chunk)
                    downloaded += len(chunk)
                    if on_progress and total > 0:
                        pct = int((downloaded * 100) / total)
                        if pct != last_pct and (pct % 5 == 0 or pct == 100):
                            last_pct = pct
                            await on_progress({"voice_id": entry["id"], "downloaded": downloaded, "total": total, "percent": pct, "done": False})
        o_tmp.replace(onnx_p)

    if on_progress:
        await on_progress({"voice_id": entry["id"], "percent": 100, "done": True})
    return get_voice_entry(entry["id"], voice_dir=vdir) or entry

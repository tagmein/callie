#!/usr/bin/env python3
"""Pull, tune, and benchmark Callie's local Ollama model spectrum."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from callie.config import BENCHMARKS_PATH, ConfigManager

OLLAMA_URL = os.environ.get("OLLAMA_HOST_URL", "http://127.0.0.1:11434").rstrip("/")

SPECTRUM_TIERS: list[dict[str, Any]] = [
    {
        "level": 1,
        "tier_name": "Reflex",
        "candidates": ["qwen3:0.6b"],
        "disable_thinking": True,
        "num_ctx": 4096,
    },
    {
        "level": 2,
        "tier_name": "Nimble",
        "candidates": ["qwen3:1.7b"],
        "disable_thinking": True,
        "num_ctx": 4096,
    },
    {
        "level": 3,
        "tier_name": "Balanced",
        "candidates": ["qwen3:4b-instruct"],
        "disable_thinking": False,
        "num_ctx": 4096,
    },
    {
        "level": 4,
        "tier_name": "Adept",
        "candidates": ["qwen3.5:4b"],
        "disable_thinking": True,
        "num_ctx": 4096,
    },
    {
        "level": 5,
        "tier_name": "Capable",
        "candidates": ["qwen3:8b"],
        "disable_thinking": True,
        "num_ctx": 4096,
    },
    {
        "level": 6,
        "tier_name": "Max Ceiling",
        "candidates": ["qwen3:30b-instruct", "gemma3:27b"],
        "disable_thinking": False,
        "num_ctx": 4096,
    },
]

DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {
            "type": "string",
            "enum": [
                "execute_command",
                "create_pointer",
                "unset_pointer",
                "create_command",
                "chat_generate",
            ],
        },
        "command_id": {"type": "string"},
        "trigger_phrase": {"type": "string"},
        "instruction": {"type": "string"},
        "command_name": {"type": "string"},
    },
    "required": ["action"],
}

DECISION_TESTS = [
    ("What's the time?", "execute_command"),
    ("Tell me the time when I say buckaboo", "create_pointer"),
    ("Unset that pointer", "unset_pointer"),
    ("Create a command called morning check that reports time and system status", "create_command"),
]


def get_installed_tags(client: httpx.Client) -> dict[str, dict[str, Any]]:
    resp = client.get(f"{OLLAMA_URL}/api/tags", timeout=10.0)
    resp.raise_for_status()
    return {m["name"]: m for m in resp.json().get("models", [])}


def pull_model(client: httpx.Client, model_name: str) -> None:
    print(f"  -> Pulling {model_name}...")
    last_pct = -1
    with client.stream(
        "POST",
        f"{OLLAMA_URL}/api/pull",
        json={"model": model_name, "stream": True},
        timeout=httpx.Timeout(1200.0, connect=10.0),
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError:
                continue
            if chunk.get("error"):
                raise RuntimeError(chunk["error"])
            total = chunk.get("total") or 0
            completed = chunk.get("completed") or 0
            if total > 0:
                pct = int((completed * 100) / total)
                if pct // 10 != last_pct // 10 or pct == 100:
                    last_pct = pct
                    print(f"     {chunk.get('status', 'downloading')}: {pct}%", flush=True)
    print(f"  -> Pulled {model_name}")


def stream_chat_metrics(
    client: httpx.Client,
    model_name: str,
    messages: list[dict[str, str]],
    num_ctx: int = 4096,
    max_tokens: int = 128,
    json_schema: dict[str, Any] | None = None,
    disable_thinking: bool = True,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "stream": True,
        "keep_alive": "30m",
        "options": {
            "temperature": 0.1 if json_schema else 0.4,
            "num_predict": max_tokens,
            "num_ctx": num_ctx,
        },
    }
    if json_schema is not None:
        payload["format"] = json_schema
    if disable_thinking:
        payload["think"] = False

    t_start = time.perf_counter()
    first_tok_t: float | None = None
    chunks: list[str] = []
    final_meta: dict[str, Any] = {}

    def _run(req_payload: dict[str, Any]) -> None:
        nonlocal first_tok_t, final_meta
        with client.stream(
            "POST",
            f"{OLLAMA_URL}/api/chat",
            json=req_payload,
            timeout=httpx.Timeout(240.0, connect=10.0),
        ) as resp:
            if resp.status_code == 400:
                body = resp.read().decode("utf-8", errors="ignore")
                if "think" in body.lower() and "think" in req_payload:
                    raise KeyError("think_unsupported")
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                obj = json.loads(line)
                content = obj.get("message", {}).get("content", "")
                if content:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunks.append(content)
                if obj.get("done"):
                    final_meta = obj

    try:
        _run(payload)
    except KeyError:
        payload.pop("think", None)
        t_start = time.perf_counter()
        first_tok_t = None
        chunks.clear()
        _run(payload)

    t_end = time.perf_counter()
    eval_count = int(final_meta.get("eval_count") or 0)
    eval_ns = int(final_meta.get("eval_duration") or 0)
    prompt_ns = int(final_meta.get("prompt_eval_duration") or 0)
    load_ns = int(final_meta.get("load_duration") or 0)
    tok_s = (eval_count / (eval_ns / 1e9)) if eval_ns > 0 else 0.0
    ttft_ms = ((first_tok_t - t_start) * 1000.0) if first_tok_t else ((t_end - t_start) * 1000.0)

    return {
        "text": "".join(chunks).strip(),
        "ttft_ms": round(ttft_ms, 1),
        "total_ms": round((t_end - t_start) * 1000.0, 1),
        "load_ms": round(load_ns / 1e6, 1),
        "prompt_eval_ms": round(prompt_ns / 1e6, 1),
        "eval_tokens": eval_count,
        "tok_s": round(tok_s, 2),
    }


def query_ps_residency(client: httpx.Client, model_name: str) -> dict[str, Any]:
    resp = client.get(f"{OLLAMA_URL}/api/ps", timeout=10.0)
    resp.raise_for_status()
    for m in resp.json().get("models", []):
        if m.get("name") == model_name or m.get("model") == model_name:
            size = int(m.get("size") or 0)
            vram = int(m.get("size_vram") or 0)
            pct = round((100.0 * vram / size), 1) if size > 0 else 0.0
            return {
                "size_gb": round(size / (1024 ** 3), 2),
                "vram_gb": round(vram / (1024 ** 3), 2),
                "gpu_offload_pct": pct,
            }
    return {"size_gb": 0.0, "vram_gb": 0.0, "gpu_offload_pct": 0.0}


def benchmark_one_model(
    client: httpx.Client,
    model_name: str,
    level: int,
    tier_name: str,
    disable_thinking: bool,
    num_ctx: int,
    quick_verify: bool = False,
) -> dict[str, Any]:
    print(f"\n[Level {level} · {tier_name}] Benchmarking {model_name}...")

    # Warm load + generation workload
    gen_prompt = "In two short sentences for voice output, explain why PipeWire is great on Linux."
    cold_gen = stream_chat_metrics(
        client,
        model_name,
        [{"role": "user", "content": gen_prompt}],
        num_ctx=num_ctx,
        max_tokens=96,
        disable_thinking=disable_thinking,
    )
    residency = query_ps_residency(client, model_name)

    # Warm generation pass (real steady-state voice turn speed)
    warm_gen = stream_chat_metrics(
        client,
        model_name,
        [{"role": "user", "content": "Give one concise tip for staying productive in Linux terminal."}],
        num_ctx=num_ctx,
        max_tokens=96,
        disable_thinking=disable_thinking,
    )

    # Structured JSON decision accuracy check
    tests = DECISION_TESTS[:2] if quick_verify else DECISION_TESTS
    correct = 0
    decision_latencies: list[float] = []
    sys_msg = (
        "Classify the user's voice request as one JSON action: "
        "execute_command (for built-in queries like time/status), "
        "create_pointer (for 'X when I say Y'), "
        "unset_pointer (for unsetting/forgetting a pointer), "
        "create_command (for defining a new named command), or chat_generate."
    )
    for utterance, expected_action in tests:
        d_res = stream_chat_metrics(
            client,
            model_name,
            [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": utterance},
            ],
            num_ctx=num_ctx,
            max_tokens=96,
            json_schema=DECISION_SCHEMA,
            disable_thinking=disable_thinking,
        )
        decision_latencies.append(d_res["total_ms"])
        try:
            parsed = json.loads(d_res["text"])
            if parsed.get("action") == expected_action:
                correct += 1
        except Exception:
            pass

    accuracy_pct = round(100.0 * correct / len(tests), 1)
    avg_decision_ms = round(sum(decision_latencies) / len(decision_latencies), 1)

    result = {
        "id": f"ollama:{model_name}",
        "level": level,
        "tier_name": tier_name,
        "model_name": model_name,
        "label": f"L{level} · {tier_name} ({model_name})",
        "disable_thinking": disable_thinking,
        "num_ctx": num_ctx,
        "cold_load_ms": cold_gen["load_ms"],
        "warm_ttft_ms": warm_gen["ttft_ms"],
        "tok_s": warm_gen["tok_s"],
        "decision_avg_ms": avg_decision_ms,
        "decision_accuracy_pct": accuracy_pct,
        **residency,
    }
    print(
        f"  -> {result['tok_s']} tok/s | TTFT {result['warm_ttft_ms']} ms | "
        f"Decision {result['decision_accuracy_pct']}% ({result['decision_avg_ms']} ms) | "
        f"VRAM {result['vram_gb']}/{result['size_gb']} GiB ({result['gpu_offload_pct']}% GPU)"
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Callie local Ollama model spectrum.")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify already-installed spectrum models without pulling missing models.",
    )
    args = parser.parse_args()

    cfg_mgr = ConfigManager()
    client = httpx.Client()

    try:
        tags = get_installed_tags(client)
    except Exception as exc:
        print(f"ERROR: Unable to reach Ollama at {OLLAMA_URL}: {exc}", file=sys.stderr)
        return 1

    bench_results: list[dict[str, Any]] = []

    for tier in SPECTRUM_TIERS:
        level = tier["level"]
        tier_name = tier["tier_name"]
        chosen_model: str | None = None
        chosen_metrics: dict[str, Any] | None = None

        for cand in tier["candidates"]:
            if cand not in tags:
                if args.verify:
                    continue
                try:
                    pull_model(client, cand)
                    tags = get_installed_tags(client)
                except Exception as exc:
                    print(f"  ! Failed pulling {cand}: {exc}")
                    continue

            try:
                metrics = benchmark_one_model(
                    client=client,
                    model_name=cand,
                    level=level,
                    tier_name=tier_name,
                    disable_thinking=tier["disable_thinking"],
                    num_ctx=tier["num_ctx"],
                    quick_verify=args.verify,
                )
                # Ensure large Level 5 model actually accelerates cleanly on Vulkan (>= 5 tok/s, >= 70% GPU)
                if level == 6 and (metrics["tok_s"] < 5.0 or metrics["gpu_offload_pct"] < 70.0) and cand != tier["candidates"][-1]:
                    print(
                        f"  ! {cand} did not achieve optimal Vulkan offload "
                        f"({metrics['tok_s']} tok/s, {metrics['gpu_offload_pct']}% GPU); trying next candidate..."
                    )
                    continue
                chosen_model = cand
                chosen_metrics = metrics
                break
            except Exception as exc:
                print(f"  ! Benchmark error on {cand}: {exc}")
                continue

        if chosen_model and chosen_metrics:
            bench_results.append(chosen_metrics)
        else:
            print(f"  ! Warning: no model succeeded for Level {level} ({tier_name})")

    if not bench_results:
        print("ERROR: No models benchmarked successfully.", file=sys.stderr)
        return 1

    # Gather host GPU/CPU summary
    cpu_line = subprocess.run(
        ["bash", "-c", "lscpu | grep 'Model name' | cut -d: -f2-"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    gpu_line = subprocess.run(
        ["bash", "-c", "lspci 2>/dev/null | grep -iE 'vga|3d|display' | cut -d: -f3- | head -n1"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip() or "Local GPU / CPU"
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "ollama_url": OLLAMA_URL,
        "cpu": cpu_line,
        "gpu": gpu_line,
        "results": bench_results,
    }
    BENCHMARKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    BENCHMARKS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved benchmark report to {BENCHMARKS_PATH}")

    # Sync benchmarked spectrum models into config.json while preserving custom OpenAI models & user toggles
    current_cfg = cfg_mgr.get()
    existing_by_id = {m["id"]: m for m in current_cfg.get("models", [])}
    existing_by_level = {
        m.get("level"): m
        for m in current_cfg.get("models", [])
        if m.get("provider_id") == "ollama" and m.get("level") in {1, 2, 3, 4, 5, 6}
    }

    updated_models: list[dict[str, Any]] = []
    bench_levels = {r["level"] for r in bench_results}

    # Keep non-spectrum / custom / OpenAI-compatible models intact (drop deprecated thinking tags)
    stale_ids = {"ollama:qwen3:4b", "ollama:qwen3:30b-a3b"}
    for m in current_cfg.get("models", []):
        if m.get("id") in stale_ids:
            continue
        if m.get("provider_id") != "ollama" or m.get("level") not in bench_levels:
            updated_models.append(m)

    for r in bench_results:
        prev = existing_by_id.get(r["id"]) or existing_by_level.get(r["level"]) or {}
        updated_models.append({
            "id": r["id"],
            "provider_id": "ollama",
            "model_name": r["model_name"],
            "label": r["label"],
            "level": r["level"],
            "tier_name": r["tier_name"],
            "enabled_in_menu": prev.get("enabled_in_menu", True),
            "benchmark_tok_s": r["tok_s"],
            "ttft_ms": r["warm_ttft_ms"],
            "size_gb": r["size_gb"] or r["vram_gb"],
            "gpu_offload_pct": r["gpu_offload_pct"],
            "disable_thinking": r["disable_thinking"],
            "num_ctx": r["num_ctx"],
        })

    updated_models.sort(key=lambda m: (int(m.get("level", 99)), str(m.get("label", ""))))
    patch: dict[str, Any] = {"models": updated_models}
    cur_active = current_cfg.get("active_model_id")
    if cur_active in stale_ids or not any(m["id"] == cur_active for m in updated_models):
        l3 = next((m["id"] for m in updated_models if m.get("level") == 3), updated_models[0]["id"])
        patch["active_model_id"] = l3
    cfg_mgr.update(patch)
    print(f"Updated {cfg_mgr.path} with {len(bench_results)} benchmarked spectrum tiers.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

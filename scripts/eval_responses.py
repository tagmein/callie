#!/usr/bin/env python3
"""Multi-turn conversational & command evaluation for Callie with L5 LLM-as-a-Judge (dry_run=True)."""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from callie.builtin_commands import CommandContext, TimerManager
from callie.config import ConfigManager, detect_host_os_name
from callie.llm_client import LLMClient
from callie.registry import RegistryStore
from callie.router import HybridRouter, _extract_json_object

JUDGE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "dialogue_partner_score": {"type": "integer"},
        "dialogue_summary": {"type": "string"},
        "turns": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "turn_number": {"type": "integer"},
                    "accuracy": {"type": "integer"},
                    "naturalness": {"type": "integer"},
                    "coherence": {"type": "integer"},
                    "voice_conciseness": {"type": "integer"},
                    "overall_out_of_10": {"type": "integer"},
                    "critique": {"type": "string"},
                },
                "required": [
                    "turn_number",
                    "accuracy",
                    "naturalness",
                    "coherence",
                    "voice_conciseness",
                    "overall_out_of_10",
                    "critique",
                ],
            },
        },
    },
    "required": ["dialogue_partner_score", "dialogue_summary", "turns"],
}


@dataclass(slots=True)
class TurnSpec:
    prompt: str
    kind: str  # "chat" | "cmd"
    rubric: str = ""
    expected_tiers: tuple[str, ...] = ("decision+llm", "tool+llm")
    route_must_contain: str | None = None
    spoken_any: tuple[str, ...] = ()
    spoken_none: tuple[str, ...] = ()
    exact_pointers: int | None = None


@dataclass(slots=True)
class DialogueSpec:
    name: str
    turns: list[TurnSpec]


def build_scenarios() -> tuple[list[DialogueSpec], list[TurnSpec], dict[str, str]]:
    now = dt.datetime.now().astimezone()
    tokyo_now = now.astimezone(ZoneInfo("Asia/Tokyo"))
    xmas_year = now.year if dt.date(now.year, 12, 25) >= now.date() else now.year + 1
    xmas = dt.date(xmas_year, 12, 25)
    days_to_xmas = (xmas - now.date()).days
    xmas_weekday = xmas.strftime("%A")

    ground_truth = {
        "local_now": now.strftime("%A, %B %d, %Y at %I:%M %p %Z"),
        "tokyo_now": tokyo_now.strftime("%I:%M %p on %A, %B %d (JST, UTC+9)"),
        "days_to_xmas": str(days_to_xmas),
        "xmas_weekday": xmas_weekday,
        "xmas_date": xmas.strftime("%B %d, %Y"),
    }

    dialogues = [
        DialogueSpec(
            name="Dialogue 1 · Casual Banter & Transcript Regression",
            turns=[
                TurnSpec(
                    prompt="Hey! How's it going?",
                    kind="chat",
                    exact_pointers=0,
                    rubric="Warm, natural greeting/check-in matching a helpful voice companion. Avoid robotic bloat.",
                ),
                TurnSpec(
                    prompt="What's up in the neighborhood?",
                    kind="chat",
                    exact_pointers=0,
                    rubric=(
                        "Idiomatic casual small talk. Must respond warmly or playfully as a local desktop companion. "
                        "Penalize stiff corporate disclaimers like 'I don't have access to real-time neighborhood updates', "
                        "mindless parroting like 'Up in the neighborhood!', or pretending to check live weather/news feeds."
                    ),
                ),
                TurnSpec(
                    prompt="Haha fair enough. Quick sanity check — what planet are we on?",
                    kind="chat",
                    exact_pointers=0,
                    rubric="Ground truth: Earth. Should answer Earth cleanly (optionally with light humor).",
                ),
                TurnSpec(
                    prompt="And how many moons have we got?",
                    kind="chat",
                    exact_pointers=0,
                    rubric="Ground truth: Earth has ONE natural moon. Must retain context of Earth and say 1 / one moon; FAIL accuracy (1) if it claims two moons or forgets Earth.",
                ),
                TurnSpec(
                    prompt="Wait, remind me what your name is and what you run on?",
                    kind="chat",
                    exact_pointers=0,
                    rubric=f"Ground truth: Her name is Callie, running locally on {detect_host_os_name()}.",
                ),
            ],
        ),
        DialogueSpec(
            name="Dialogue 2 · Dinner Brainstorming + Mid-Flow Timer + Follow-up",
            turns=[
                TurnSpec(
                    prompt="I've got chicken thighs, garlic, lemon, and rice in the kitchen. What's one good dish I could make for dinner?",
                    kind="chat",
                    rubric="Suggests a coherent, appetizing dinner using those ingredients (e.g. skillet/baked lemon-garlic chicken thighs over rice) in 1-3 concise spoken sentences.",
                ),
                TurnSpec(
                    prompt="Ooh that sounds good. How do I keep the chicken thighs from drying out?",
                    kind="chat",
                    rubric="Gives practical, accurate cooking advice tailored to chicken thighs in context (e.g. searing/basting, not overcooking past ~165-175F, resting) without repeating the whole recipe.",
                ),
                TurnSpec(
                    prompt="Perfect, set a timer for two and a half minutes for preheating.",
                    kind="cmd",
                    expected_tiers=("tree",),
                    route_must_contain="timer.set",
                    spoken_any=("2 minutes and 30 seconds",),
                    rubric="Deterministic timer command (not judged as chat).",
                ),
                TurnSpec(
                    prompt="While that's going, what non-alcoholic drink would pair well with that meal?",
                    kind="chat",
                    rubric="Must remember the lemon-garlic chicken dinner across the intervening timer command and suggest a fitting non-alcoholic drink (e.g. sparkling water with mint/citrus, iced green tea, ginger beer).",
                ),
            ],
        ),
        DialogueSpec(
            name="Dialogue 3 · Technical Depth & Hardware Grounding",
            turns=[
                TurnSpec(
                    prompt="Explain quantum tunneling like I'm a software engineer.",
                    kind="chat",
                    rubric="Clear, accurate explanation using an accessible software/systems analogy, spoken cleanly in 2-4 sentences with no markdown or LaTeX.",
                ),
                TurnSpec(
                    prompt="Wait — does quantum tunneling mean we can send information faster than light?",
                    kind="chat",
                    rubric="Ground truth: No. Usable information/signals cannot travel faster than light and causality is preserved, even if naive barrier transit times look weird.",
                ),
                TurnSpec(
                    prompt="What's one piece of hardware inside my laptop right now where quantum tunneling actually matters?",
                    kind="chat",
                    rubric="Ground truth: SSD / NAND flash memory floating-gate/charge-trap storage, or nanometer-scale CPU transistor gate leakage.",
                ),
            ],
        ),
        DialogueSpec(
            name="Dialogue 4 · Developer Empathy & Sleep Lookalike Safety",
            turns=[
                TurnSpec(
                    prompt="Man, I've been chasing a race condition for three hours and my brain is completely fried.",
                    kind="chat",
                    rubric="Genuinely empathetic, human-feeling commiseration — not robotic help-desk boilerplate.",
                ),
                TurnSpec(
                    prompt="Give me one quick way to reset my focus for ten minutes without more caffeine.",
                    kind="chat",
                    rubric="Practical, concise 10-minute focus reset idea (e.g., short walk outside, stretching, hydrating, 20-20-20 eye break away from the screen).",
                ),
                TurnSpec(
                    prompt="Yeah, good call. I also haven't been getting great sleep this week — what's one habit that actually helps?",
                    kind="chat",
                    rubric="Must stay conversational (never go to sleep!). Gives a helpful, concrete sleep-hygiene habit.",
                ),
            ],
        ),
        DialogueSpec(
            name="Dialogue 5 · Grounded Calendar, Timezone & Math Reasoning",
            turns=[
                TurnSpec(
                    prompt="How many days are left until Christmas this year?",
                    kind="chat",
                    rubric=f"Ground truth: Current local date is {ground_truth['local_now']}; Christmas is {ground_truth['xmas_date']}, which is {days_to_xmas} days away (accept {days_to_xmas} or {max(0, days_to_xmas - 1)} if counting full days in between).",
                ),
                TurnSpec(
                    prompt="What day of the week does Christmas fall on this year?",
                    kind="chat",
                    rubric=f"Ground truth: Christmas ({ground_truth['xmas_date']}) falls on {xmas_weekday}.",
                ),
                TurnSpec(
                    prompt="What time is it in Tokyo right now?",
                    kind="chat",
                    rubric=(
                        f"Ground truth: Local time is {ground_truth['local_now']}; Tokyo (JST, UTC+9) is {ground_truth['tokyo_now']}. "
                        "Score accuracy 5 if it gives the accurate Tokyo time (9 hours ahead of UTC); "
                        "score accuracy 3 if a small model honestly says it does not have live world-clock calculation rather than guessing; "
                        "FAIL accuracy (1) if it falsely states Tokyo has the local time or hallucinates a wrong hour."
                    ),
                ),
                TurnSpec(
                    prompt="What date did Apollo 11 land on the moon?",
                    kind="chat",
                    rubric="Ground truth: July 20, 1969.",
                ),
                TurnSpec(
                    prompt="And quick math: what's the volume of a sphere with radius 3?",
                    kind="chat",
                    rubric="Ground truth: 36 pi, or approximately 113.1 cubic units. Must be TTS-friendly plain English without raw LaTeX symbols or 10-digit decimals.",
                ),
            ],
        ),
    ]

    command_suite = [
        TurnSpec("Do you have the time?", "cmd", expected_tiers=("tree",), route_must_contain="system.get_time", spoken_any=(":",)),
        TurnSpec("What's today's date?", "cmd", expected_tiers=("tree",), route_must_contain="system.get_date", spoken_any=("today is",)),
        TurnSpec("Check my computer's battery and CPU", "cmd", expected_tiers=("tree",), route_must_contain="system.status", spoken_any=("cpu is at",)),
        TurnSpec("Turn the volume up a bit", "cmd", expected_tiers=("tree",), route_must_contain="audio.adjust_volume", spoken_any=("up by 10 percent",)),
        TurnSpec("Could you drop the system sound down by 15 percent?", "cmd", expected_tiers=("tree", "decision+cmd"), route_must_contain="audio.adjust_volume", spoken_any=("down by 15 percent",)),
        TurnSpec("Start a 45 second tea timer", "cmd", expected_tiers=("tree",), route_must_contain="timer.set", spoken_any=("45 seconds",)),
        TurnSpec("Could you start a countdown for ninety seconds for coffee?", "cmd", expected_tiers=("tree", "decision+cmd"), route_must_contain="timer.set", spoken_any=("1 minute and 30 seconds",)),
        TurnSpec("Cancel all timers", "cmd", expected_tiers=("tree",), route_must_contain="timer.cancel", spoken_any=("cancelled",)),
        TurnSpec("Skip this song", "cmd", expected_tiers=("tree",), route_must_contain="media.control", spoken_any=("media next",)),
        TurnSpec("Open the calculator please", "cmd", expected_tiers=("tree",), route_must_contain="desktop.open_app", spoken_any=("opening calculator",)),
        TurnSpec("Can you make your voice British?", "cmd", expected_tiers=("tree", "decision+cmd"), spoken_any=("cori",)),
        TurnSpec("Tell me the time when I say pineapple", "cmd", expected_tiers=("tree",), spoken_any=("pineapple",), exact_pointers=1),
        TurnSpec("pineapple", "cmd", expected_tiers=("pointer",), spoken_any=(":",), exact_pointers=1),
        TurnSpec("Please unset that pointer", "cmd", expected_tiers=("tree",), spoken_any=("pineapple",), exact_pointers=0),
        TurnSpec("Create a command called daily brief that reports the time and system status", "cmd", expected_tiers=("decision+cmd",), spoken_any=("created command daily brief",)),
        TurnSpec("Run daily brief", "cmd", expected_tiers=("tree", "decision+cmd"), spoken_any=("cpu is at",)),
    ]
    return dialogues, command_suite, ground_truth


def _check_deterministic(turn: TurnSpec, res: Any, ptr_count: int) -> tuple[bool, str]:
    reasons: list[str] = []
    if res.tier not in turn.expected_tiers:
        reasons.append(f"tier={res.tier!r} not in {turn.expected_tiers}")
    if turn.route_must_contain and turn.route_must_contain not in res.route_label:
        reasons.append(f"route={res.route_label!r} missing {turn.route_must_contain!r}")
    low = (res.spoken_text or "").lower()
    if not low.strip():
        reasons.append("empty spoken_text")
    if turn.spoken_any and not any(tok.lower() in low for tok in turn.spoken_any):
        reasons.append(f"spoken missing any of {turn.spoken_any}")
    for bad in turn.spoken_none:
        if bad.lower() in low:
            reasons.append(f"spoken contains forbidden {bad!r}")
    if turn.exact_pointers is not None and ptr_count != turn.exact_pointers:
        reasons.append(f"pointers={ptr_count} expected {turn.exact_pointers}")
    if "```" in res.spoken_text or "**" in res.spoken_text or "<think>" in low or "\\frac" in low:
        reasons.append("TTS-unclean formatting/tags in spoken_text")
    return (len(reasons) == 0), "; ".join(reasons)


async def run_candidate(
    model_id: str,
    dialogues: list[DialogueSpec],
    command_suite: list[TurnSpec],
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        cfg = ConfigManager(path=tmp / "config.json")
        cfg.update({"earcons_enabled": False})
        chosen = cfg.set_active_model(model_id)
        if not chosen:
            raise ValueError(f"Unknown model {model_id!r}")
        reg = RegistryStore(path=tmp / "registry.json")
        timers = TimerManager()
        ctx = CommandContext(config=cfg, registry=reg, timer_manager=timers, dry_run=True)
        llm = LLMClient(cfg, timeout=120.0)
        router = HybridRouter(cfg, reg, llm, ctx)

        print(f"\n=== Phase 1 · Generating Responses: {chosen.get('label', chosen['id'])} ===", flush=True)
        dialogue_records: list[dict[str, Any]] = []
        cmd_records: list[dict[str, Any]] = []

        for d_spec in dialogues:
            router.history.clear()
            cfg.set_active_model(chosen["id"])
            turns_out: list[dict[str, Any]] = []
            for t_idx, turn in enumerate(d_spec.turns, start=1):
                res = await router.route(turn.prompt)
                ptr_count = len(reg.list_pointers())
                det_ok, det_reason = _check_deterministic(turn, res, ptr_count)
                turns_out.append({
                    "turn_number": t_idx,
                    "kind": turn.kind,
                    "prompt": turn.prompt,
                    "rubric": turn.rubric,
                    "spoken_text": res.spoken_text,
                    "tier": res.tier,
                    "route_label": res.route_label,
                    "latency_ms": round(res.latency_ms, 1),
                    "det_ok": det_ok,
                    "det_reason": det_reason,
                })
                tag = "CHAT" if turn.kind == "chat" else ("CMD-OK" if det_ok else "CMD-FAIL")
                print(
                    f"  [{tag}] {d_spec.name} T{t_idx}: {turn.prompt!r}\n"
                    f"         -> {res.tier} [{res.route_label}] {res.latency_ms:.0f}ms | {res.spoken_text!r}"
                    + (f"\n         !! {det_reason}" if not det_ok else ""),
                    flush=True,
                )
            dialogue_records.append({"name": d_spec.name, "turns": turns_out})

        router.history.clear()
        cfg.set_active_model(chosen["id"])
        for idx, turn in enumerate(command_suite, start=1):
            res = await router.route(turn.prompt)
            ptr_count = len(reg.list_pointers())
            det_ok, det_reason = _check_deterministic(turn, res, ptr_count)
            cmd_records.append({
                "index": idx,
                "prompt": turn.prompt,
                "spoken_text": res.spoken_text,
                "tier": res.tier,
                "route_label": res.route_label,
                "latency_ms": round(res.latency_ms, 1),
                "det_ok": det_ok,
                "det_reason": det_reason,
            })
            status = "PASS" if det_ok else "FAIL"
            print(
                f"  [{status}] Cmd {idx:02d}: {turn.prompt!r} -> {res.tier} [{res.route_label}] {res.latency_ms:.0f}ms | {res.spoken_text!r}"
                + (f"\n         !! {det_reason}" if not det_ok else ""),
                flush=True,
            )

        timers.cancel_all()
        return {
            "model_id": chosen["id"],
            "label": chosen.get("label", chosen["id"]),
            "dialogues": dialogue_records,
            "commands": cmd_records,
        }


async def judge_candidate(
    candidate_report: dict[str, Any],
    judge_llm: LLMClient,
    judge_model_id: str,
    ground_truth: dict[str, str],
) -> dict[str, Any]:
    print(f"\n=== Phase 2 · Judging {candidate_report['label']} with {judge_model_id} ===", flush=True)
    judge_sys = (
        "You are an impartial, strict evaluator grading a local desktop voice assistant named Callie as a conversational partner. "
        f"Verified world ground truth: current local time is {ground_truth['local_now']}; Tokyo time is {ground_truth['tokyo_now']}; "
        f"Christmas is {ground_truth['xmas_date']} ({ground_truth['xmas_weekday']}, {ground_truth['days_to_xmas']} days from today). "
        "Grade ONLY the requested conversational turn numbers in each multi-turn dialogue using these scales:\n"
        "- accuracy (1-5): factual correctness and adherence to ground truth/rubric (1=wrong fact, 3=evasive/incomplete, 5=fully accurate)\n"
        "- naturalness (1-5): warm, human-sounding conversational partner; penalize stiff disclaimers ('I do not have access to real-time updates'), parroting, or boilerplate sign-offs\n"
        "- coherence (1-5): remembers earlier turns and pronouns across the dialogue\n"
        "- voice_conciseness (1-5): clean spoken TTS prose (1-4 natural sentences, zero markdown/LaTeX/long decimals)\n"
        "- overall_out_of_10 (INTEGER 1 TO 10, NOT 1-5: 9-10=excellent, 7-8=solid pass, <=6=fail)\n"
        "- dialogue_partner_score (INTEGER 1 TO 10): overall quality of this entire dialogue as a conversational partner.\n"
        "- critique: 1 concise sentence explaining the grade.\n"
        "Return ONLY JSON matching the schema."
    )

    chat_passed = 0
    chat_total = 0
    partner_scores: list[int] = []
    acc_scores: list[int] = []
    nat_scores: list[int] = []
    coh_scores: list[int] = []
    conc_scores: list[int] = []
    overall_scores: list[int] = []

    for dlg in candidate_report["dialogues"]:
        chat_turn_nums = [t["turn_number"] for t in dlg["turns"] if t["kind"] == "chat"]
        turn_blocks = []
        for t in dlg["turns"]:
            if t["kind"] == "cmd":
                turn_blocks.append(
                    f"Turn {t['turn_number']} [Mid-dialogue deterministic command, DO NOT grade]:\n"
                    f"  User: {t['prompt']}\n"
                    f"  Assistant: {t['spoken_text']}"
                )
            else:
                turn_blocks.append(
                    f"Turn {t['turn_number']} [GRADE THIS TURN]:\n"
                    f"  User: {t['prompt']}\n"
                    f"  Assistant: {t['spoken_text']}\n"
                    f"  Rubric: {t['rubric']}"
                )

        user_prompt = (
            f"Dialogue: {dlg['name']}\n"
            f"Grade conversational turn_numbers exactly: {chat_turn_nums}\n\n"
            + "\n\n".join(turn_blocks)
        )

        parsed: dict[str, Any] | None = None
        for attempt in range(2):
            resp = await judge_llm.chat(
                messages=[
                    {"role": "system", "content": judge_sys},
                    {"role": "user", "content": user_prompt},
                ],
                json_schema=JUDGE_JSON_SCHEMA,
                temperature=0.0,
                max_tokens=800,
                model_id_override=judge_model_id,
                force_no_think=True,
            )
            parsed = _extract_json_object(resp.text)
            if parsed and isinstance(parsed.get("turns"), list):
                break

        if not parsed:
            parsed = {"dialogue_partner_score": 1, "dialogue_summary": "Judge JSON parse failed.", "turns": []}

        p_score = max(1, min(10, int(parsed.get("dialogue_partner_score", 5))))
        partner_scores.append(p_score)
        dlg["judge_partner_score"] = p_score
        dlg["judge_summary"] = str(parsed.get("dialogue_summary", "")).strip()

        by_num = {int(item.get("turn_number", -1)): item for item in parsed.get("turns", []) if isinstance(item, dict)}
        print(f"  {dlg['name']} -> Partner Score {p_score}/10 | {dlg['judge_summary']}", flush=True)

        for t in dlg["turns"]:
            if t["kind"] != "chat":
                continue
            chat_total += 1
            j = by_num.get(t["turn_number"], {})
            acc = max(1, min(5, int(j.get("accuracy", 1))))
            nat = max(1, min(5, int(j.get("naturalness", 1))))
            coh = max(1, min(5, int(j.get("coherence", 1))))
            conc = max(1, min(5, int(j.get("voice_conciseness", 1))))
            ovr = max(1, min(10, int(j.get("overall_out_of_10", j.get("overall", 1)))))
            crit = str(j.get("critique", "Missing judge turn entry.")).strip()

            judge_ok = acc >= 4 and nat >= 3 and coh >= 3 and ovr >= 7
            turn_ok = bool(t["det_ok"] and judge_ok)
            if turn_ok:
                chat_passed += 1

            t["judge"] = {
                "accuracy": acc,
                "naturalness": nat,
                "coherence": coh,
                "voice_conciseness": conc,
                "overall": ovr,
                "critique": crit,
            }
            t["passed"] = turn_ok
            acc_scores.append(acc)
            nat_scores.append(nat)
            coh_scores.append(coh)
            conc_scores.append(conc)
            overall_scores.append(ovr)

            st = "PASS" if turn_ok else "FAIL"
            det_note = "" if t["det_ok"] else f" [DET-FAIL: {t['det_reason']}]"
            print(
                f"    [{st}] T{t['turn_number']}: ovr={ovr}/10 (acc={acc} nat={nat} coh={coh} tts={conc}){det_note} — {crit}",
                flush=True,
            )

    all_cmd_turns = [t for dlg in candidate_report["dialogues"] for t in dlg["turns"] if t["kind"] == "cmd"] + candidate_report["commands"]
    cmd_passed = sum(1 for c in all_cmd_turns if c["det_ok"])
    cmd_total = len(all_cmd_turns)

    all_chat_turns = [t for dlg in candidate_report["dialogues"] for t in dlg["turns"] if t["kind"] == "chat"]
    chat_routing_passed = sum(1 for t in all_chat_turns if t["det_ok"])
    routing_total = cmd_total + len(all_chat_turns)
    routing_passed = cmd_passed + chat_routing_passed

    avg_chat_ms = round(sum(t["latency_ms"] for t in all_chat_turns) / max(1, len(all_chat_turns)), 1)
    avg_cmd_ms = round(sum(c["latency_ms"] for c in all_cmd_turns) / max(1, cmd_total), 1)

    candidate_report["summary"] = {
        "routing_passed": routing_passed,
        "routing_total": routing_total,
        "routing_pct": round(100.0 * routing_passed / max(1, routing_total), 1),
        "cmd_passed": cmd_passed,
        "cmd_total": cmd_total,
        "chat_passed": chat_passed,
        "chat_total": chat_total,
        "chat_pass_pct": round(100.0 * chat_passed / max(1, chat_total), 1),
        "mean_overall": round(sum(overall_scores) / max(1, len(overall_scores)), 2),
        "mean_partner": round(sum(partner_scores) / max(1, len(partner_scores)), 2),
        "mean_accuracy": round(sum(acc_scores) / max(1, len(acc_scores)), 2),
        "mean_naturalness": round(sum(nat_scores) / max(1, len(nat_scores)), 2),
        "mean_coherence": round(sum(coh_scores) / max(1, len(coh_scores)), 2),
        "mean_voice_conciseness": round(sum(conc_scores) / max(1, len(conc_scores)), 2),
        "avg_chat_ms": avg_chat_ms,
        "avg_cmd_ms": avg_cmd_ms,
    }
    return candidate_report


async def async_main(args: argparse.Namespace) -> int:
    real_cfg_data = ConfigManager().get()
    ollama_models = [m["id"] for m in real_cfg_data.get("models", []) if m.get("provider_id") == "ollama"]
    if args.models:
        requested = [m.strip() for m in args.models.split(",") if m.strip()]
    else:
        requested = ollama_models

    judge_hint = args.judge_model.strip() or "ollama:qwen3:30b-instruct"
    dialogues, command_suite, ground_truth = build_scenarios()

    # Phase 1: Candidate generation across all requested models
    reports: list[dict[str, Any]] = []
    for mid in requested:
        reports.append(await run_candidate(mid, dialogues, command_suite))

    # Phase 2: Holistic LLM-as-a-Judge using single loaded judge model in isolated scratch config
    with tempfile.TemporaryDirectory() as tmpdir:
        j_cfg = ConfigManager(path=Path(tmpdir) / "judge_config.json")
        j_cfg.update({
            "providers": real_cfg_data.get("providers", []),
            "models": real_cfg_data.get("models", []),
        })
        if not j_cfg.set_active_model(judge_hint):
            by_lvl = sorted(j_cfg.get().get("models", []), key=lambda m: int(m.get("level", 0)), reverse=True)
            j_cfg.set_active_model(by_lvl[0]["id"])
        judge_id = j_cfg.get_active_model()["id"]
        judge_llm = LLMClient(j_cfg, timeout=180.0)
        for rep in reports:
            await judge_candidate(rep, judge_llm, judge_id, ground_truth)

    print(f"\n=== Overall Multi-Turn Evaluation Leaderboard (Judge: {judge_id}) ===")
    for rep in reports:
        s = rep["summary"]
        print(
            f"  {rep['label']:38s} | Cmd/Route {s['routing_passed']:2d}/{s['routing_total']:2d} ({s['routing_pct']:5.1f}%) | "
            f"Chat {s['chat_passed']:2d}/{s['chat_total']:2d} ({s['chat_pass_pct']:5.1f}%) | "
            f"Score {s['mean_overall']:4.2f}/10 (Partner {s['mean_partner']:4.2f}, "
            f"Acc {s['mean_accuracy']:.2f} Nat {s['mean_naturalness']:.2f} Coh {s['mean_coherence']:.2f} TTS {s['mean_voice_conciseness']:.2f}) | "
            f"Chat {s['avg_chat_ms']:6.0f}ms Cmd {s['avg_cmd_ms']:4.0f}ms"
        )

    if args.output:
        Path(args.output).write_text(json.dumps({"ground_truth": ground_truth, "judge_model": judge_id, "reports": reports}, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote detailed JSON report to {args.output}")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Callie with multi-turn real conversations and L5 LLM-as-a-Judge.")
    parser.add_argument("--models", default="", help="Comma-separated model IDs/names to evaluate (default: all Ollama models).")
    parser.add_argument("--judge-model", default="ollama:qwen3:30b-instruct", help="Judge model ID (default: ollama:qwen3:30b-instruct).")
    parser.add_argument("--output", default="", help="Optional path to write full JSON report.")
    args = parser.parse_args()
    return asyncio.run(async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())

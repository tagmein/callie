"""Built-in desktop, home-assistant, and voice-setting commands for Callie."""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import os
import re
import shlex
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

import psutil

from .about import build_about_report, tree_about_topic
from .android import AdbClient, AndroidError, spoken_app_name, spoken_label
from .config import (
    ConfigManager,
    model_supports_thinking,
    normalize_companion_mode,
    normalize_listen_mode,
)
from .registry import RegistryStore, validate_safe_shell
from .voices import get_voice_entry, list_voices_with_status, resolve_voice_hint

_log = logging.getLogger("callie.phone")


@dataclass(slots=True)
class CommandContext:
    config: ConfigManager
    registry: RegistryStore
    memories: Any = None
    call_state_setter: Callable[[str, str], Awaitable[None]] | None = None
    notify_callback: Callable[[str, str], Awaitable[None]] | None = None
    open_ui_callback: Callable[[str], None] | None = None
    timer_manager: "TimerManager | None" = None
    llm_runner: Callable[[str], Awaitable[str]] | None = None
    runtime_facts: Callable[[], dict[str, Any]] | None = None
    desk: Any = None
    recent_lookup: Callable[[int], str] | None = None
    dry_run: bool = False
    android: AdbClient | None = None


@dataclass(slots=True)
class CommandResult:
    ok: bool
    spoken_text: str
    display_text: str | None = None
    earcon: str | None = None
    state_transition: str | None = None
    config_changed: bool = False
    registry_changed: bool = False
    desk_changed: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


class TimerManager:
    """Async countdown timers with chime + spoken completion."""

    def __init__(self) -> None:
        self._tasks: dict[str, tuple[float, asyncio.Task]] = {}

    def start_timer(
        self,
        seconds: int,
        label: str,
        on_fire: Callable[[str], Awaitable[None]],
    ) -> str:
        seconds = max(1, min(86400, int(seconds)))
        name = (label or "timer").strip()
        key = name.lower()
        existing = self._tasks.pop(key, None)
        if existing:
            existing[1].cancel()

        due_ts = time.time() + seconds

        async def _runner() -> None:
            try:
                await asyncio.sleep(seconds)
                self._tasks.pop(key, None)
                await on_fire(name)
            except asyncio.CancelledError:
                return

        task = asyncio.create_task(_runner(), name=f"callie-timer-{key}")
        self._tasks[key] = (due_ts, task)
        return name

    def cancel_all(self) -> int:
        count = len(self._tasks)
        for _due, task in self._tasks.values():
            task.cancel()
        self._tasks.clear()
        return count

    def active_count(self) -> int:
        return len(self._tasks)


BUILTIN_COMMANDS: dict[str, dict[str, Any]] = {
    "system.get_time": {
        "id": "system.get_time",
        "name": "Get Current Time",
        "description": "Tell the current local clock time.",
        "args_schema": {},
        "examples": ["what's the time", "what time is it", "tell me the time"],
    },
    "system.get_date": {
        "id": "system.get_date",
        "name": "Get Current Date",
        "description": "Tell today's day of week and calendar date.",
        "args_schema": {},
        "examples": ["what's the date", "what day is it today"],
    },
    "system.status": {
        "id": "system.status",
        "name": "System Hardware Status",
        "description": "Report CPU usage, RAM usage, free disk space, and battery.",
        "args_schema": {},
        "examples": ["system status", "how much memory am I using"],
    },
    "audio.set_volume": {
        "id": "audio.set_volume",
        "name": "Set System Volume",
        "description": "Set default PipeWire sink volume percentage (0-100).",
        "args_schema": {"level": "integer 0..100"},
        "examples": ["set volume to 40 percent"],
    },
    "audio.adjust_volume": {
        "id": "audio.adjust_volume",
        "name": "Adjust System Volume",
        "description": "Raise or lower volume by a relative percentage delta.",
        "args_schema": {"delta": "integer (-100..100)"},
        "examples": ["turn volume up", "volume down by 15"],
    },
    "audio.mute": {
        "id": "audio.mute",
        "name": "Mute / Unmute Audio",
        "description": "Mute, unmute, or toggle default audio output.",
        "args_schema": {"state": "'mute' | 'unmute' | 'toggle'"},
        "examples": ["mute audio", "unmute volume"],
    },
    "media.control": {
        "id": "media.control",
        "name": "Media Playback Control",
        "description": "Play, pause, skip next, or go previous via MPRIS.",
        "args_schema": {"action": "'play_pause' | 'play' | 'pause' | 'next' | 'previous'"},
        "examples": ["pause music", "next track"],
    },
    "timer.set": {
        "id": "timer.set",
        "name": "Set Countdown Timer",
        "description": "Start a voice countdown timer.",
        "args_schema": {"seconds": "integer", "label": "optional string"},
        "examples": ["set a timer for 5 minutes"],
    },
    "timer.cancel": {
        "id": "timer.cancel",
        "name": "Cancel Timers",
        "description": "Cancel all active countdown timers.",
        "args_schema": {},
        "examples": ["cancel all timers"],
    },
    "desktop.open_app": {
        "id": "desktop.open_app",
        "name": "Open Desktop App",
        "description": "Launch a desktop application (terminal, browser, files, calculator, settings).",
        "args_schema": {"app": "string app name"},
        "examples": ["open terminal", "launch files", "open calculator"],
    },
    "desktop.lock_screen": {
        "id": "desktop.lock_screen",
        "name": "Lock Screen",
        "description": "Lock the GNOME desktop session.",
        "args_schema": {},
        "examples": ["lock the screen"],
    },
    "phone.status": {
        "id": "phone.status",
        "name": "Phone Status",
        "description": "Report the USB-connected Android phone, its battery, and whether the screen is on.",
        "args_schema": {},
        "examples": ["is my phone connected", "phone status"],
    },
    "phone.open_app": {
        "id": "phone.open_app",
        "name": "Open Phone App",
        "description": "Launch an app on the connected Android phone by its spoken name.",
        "args_schema": {"app": "string app name"},
        "examples": ["open Gmail on my phone", "launch maps on my phone"],
    },
    "phone.tap": {
        "id": "phone.tap",
        "name": "Tap Phone Control",
        "description": "Tap a labeled control on the Android phone using the UI hierarchy, not a screenshot.",
        "args_schema": {"target": "visible label, such as Compose"},
        "examples": ["tap Compose on my phone", "press Search on my phone"],
    },
    "phone.read_screen": {
        "id": "phone.read_screen",
        "name": "Read Phone Screen",
        "description": "Speak the labeled controls currently on the Android phone screen.",
        "args_schema": {},
        "examples": ["what's on my phone", "read my phone screen"],
    },
    "phone.key": {
        "id": "phone.key",
        "name": "Phone Navigation Key",
        "description": "Press home, back, or recents on the connected Android phone.",
        "args_schema": {"key": "'home' | 'back' | 'recents'"},
        "examples": ["go home on my phone", "press back on my phone"],
    },
    "settings.get": {
        "id": "settings.get",
        "name": "Read Callie Settings",
        "description": "Report current active model, voice, sleep timeout, direct pointers setting, space-to-send mode, earcons, and speech speed/volume.",
        "args_schema": {},
        "examples": ["what are my settings", "which model am I using", "which voice are you using"],
    },
    "settings.update": {
        "id": "settings.update",
        "name": "Update Callie Settings",
        "description": (
            "Change Callie settings by voice: active_model_id/model_hint, "
            "tts_voice_id (voice name/accent/gender), tts_speed (0.5..2.0 or 'faster'|'slower'|'normal'), "
            "tts_volume (0..150 or 'louder'|'quieter'), tts_noise_scale (0.0..1.0 expressiveness), "
            "tts_noise_w (0.0..1.0 cadence), tts_sentence_silence (0.0..1.5 seconds), "
            "sleep_timeout_sec (5..600), voice_submit_delay_ms (0..5000, wait after listening before sending), "
            "direct_pointers_in_sleep (bool), listen_mode (live|push_to_talk|space_to_send), space_to_send (bool), "
            "earcons_enabled (bool), thinking_enabled (bool, only on models that support thinking), "
            "companion_mode (companion|helpful), "
            "open_ui ('transcript'|'memories'|'models'|'commands'|'voices'|'stt')."
        ),
        "args_schema": {
            "key": (
                "'active_model_id'|'tts_voice_id'|'tts_speed'|'tts_volume'|'tts_noise_scale'|"
                "'tts_noise_w'|'tts_sentence_silence'|'sleep_timeout_sec'|'voice_submit_delay_ms'|'direct_pointers_in_sleep'|"
                "'listen_mode'|'space_to_send'|'earcons_enabled'|'thinking_enabled'|'companion_mode'|'tts_rate'|'open_ui'"
            ),
            "value": "string | number | boolean",
        },
        "examples": [
            "switch to level 1",
            "switch voice to Ryan",
            "use British voice",
            "set voice volume to 85 percent",
            "speak more expressively",
            "set sleep timeout to 45 seconds",
            "set voice delay to 1 second",
            "enable direct pointers in sleep mode",
            "switch to push to talk",
            "switch to helpful mode",
            "enable press space to send",
            "enable thinking",
            "disable thinking",
            "disable space to send",
            "disable audio feedback",
            "speak faster",
            "open live transcript",
            "open voice settings",
        ],
    },
    "callie.about": {
        "id": "callie.about",
        "name": "About Callie",
        "description": "Explain Callie's architecture and report live model and system stats.",
        "args_schema": {"topic": "overview | pipeline | models | speech | router | memory | interface | runtime | all"},
        "examples": ["how do you work", "what model are you running"],
    },
    "callie.list_voices": {
        "id": "callie.list_voices",
        "name": "List Available Voices",
        "description": "List installed neural TTS voices and the currently active voice.",
        "args_schema": {},
        "examples": ["list voices", "what voices are available"],
    },
    "callie.list_commands": {
        "id": "callie.list_commands",
        "name": "List Commands",
        "description": "Summarize built-in and user-created commands in the registry.",
        "args_schema": {},
        "examples": ["list my commands", "what commands do I have"],
    },
    "callie.list_tools": {
        "id": "callie.list_tools",
        "name": "List Tools",
        "description": "Name every local tool Callie can run, including memory and story tools.",
        "args_schema": {},
        "examples": ["what tools do you have", "what can you do", "can you run external tools"],
    },
    "callie.list_pointers": {
        "id": "callie.list_pointers",
        "name": "List Voice Pointers",
        "description": "List all active user trigger pointers.",
        "args_schema": {},
        "examples": ["list my pointers", "what triggers are set"],
    },
    "callie.recent": {
        "id": "callie.recent",
        "name": "Read an Earlier Message",
        "description": "Read one earlier message in this conversation. 1 is the latest, 2 is the one before that.",
        "args_schema": {"index": "int"},
        "examples": ["get recent 1", "get recent 2", "show recent 3"],
    },
    "callie.sleep": {
        "id": "callie.sleep",
        "name": "Go to Sleep",
        "description": "Transition Callie from Connected to Sleep (listening only for wake word).",
        "args_schema": {},
        "examples": ["go to sleep", "sleep now", "end call"],
    },
    "tasks.add": {
        "id": "tasks.add",
        "name": "Add Task",
        "description": "Add a task for the user (you), for Callie (me), or for someone else named in the request.",
        "args_schema": {"title": "str", "assignee": "user|agent|name"},
        "examples": ["remind me to buy milk", "you need to check the mail", "remind Sam to call the school"],
    },
    "tasks.list": {
        "id": "tasks.list",
        "name": "Read Task List",
        "description": "Speak open tasks. You means the user, me means Callie, and any other name is someone else.",
        "args_schema": {"assignee": "optional user|agent"},
        "examples": ["what's on the list", "what do I need to do", "what do you need to do"],
    },
    "tasks.done": {
        "id": "tasks.done",
        "name": "Finish Task",
        "description": "Mark one open task done.",
        "args_schema": {"title": "str"},
        "examples": ["mark buy milk done", "check off buy milk"],
    },
    "tasks.delete": {
        "id": "tasks.delete",
        "name": "Delete Task",
        "description": "Remove one task from the list.",
        "args_schema": {"title": "str"},
        "examples": ["delete the task buy milk"],
    },
    "callie.disconnect": {
        "id": "callie.disconnect",
        "name": "Disconnect Microphone",
        "description": "Transition Callie to Disconnected (stop listening completely).",
        "args_schema": {},
        "examples": ["disconnect", "stop listening"],
    },
}


def describe_tools_spoken(registry: Any = None) -> str:
    """Spoken catalog of every tool Callie can run."""
    from .memory import MEMORY_TOOLS
    from .story import STORY_TOOLS

    groups = (
        ("system", "Clock and computer"),
        ("audio", "Volume"),
        ("media", "Media"),
        ("timer", "Timers"),
        ("desktop", "Desktop"),
        ("phone", "Phone"),
        ("settings", "Settings"),
        ("callie", "Me"),
        ("tasks", "Tasks"),
    )
    seen: set[str] = set()
    parts: list[str] = []
    for prefix, label in groups:
        names = []
        for command_id, spec in BUILTIN_COMMANDS.items():
            if command_id.split(".", 1)[0] == prefix:
                names.append(str(spec.get("name") or command_id))
                seen.add(command_id)
        if names:
            parts.append(f"{label}: {', '.join(names)}.")
    leftover = [
        str(spec.get("name") or command_id)
        for command_id, spec in BUILTIN_COMMANDS.items()
        if command_id not in seen
    ]
    if leftover:
        parts.append("Also: " + ", ".join(leftover) + ".")
    memory_names = [str(t["function"]["name"]).replace("_", " ") for t in MEMORY_TOOLS]
    story_names = [str(t["function"]["name"]).replace("_", " ") for t in STORY_TOOLS]
    parts.append("Memories: " + ", ".join(memory_names) + ".")
    parts.append("Stories: " + ", ".join(story_names) + ".")
    if registry is not None:
        custom = [str(cmd.get("name") or "") for cmd in registry.list_user_commands() if cmd.get("name")]
        if custom:
            parts.append("Custom commands: " + ", ".join(custom) + ".")
    return (
        "I can run these local tools, and I use them when you ask. "
        + " ".join(parts)
        + " I have no web search. I do have these tools."
    )


def _resolve_run_command_id(command_id: str) -> str:
    cleaned = (command_id or "").strip()
    if cleaned in BUILTIN_COMMANDS:
        return cleaned
    norm = cleaned.lower().replace("-", "_").replace(" ", "_")
    if norm in BUILTIN_COMMANDS:
        return norm
    hits = [cid for cid in BUILTIN_COMMANDS if cid == norm or cid.endswith("." + norm)]
    if len(hits) == 1:
        return hits[0]
    wanted = norm.replace("_", " ")
    named = [
        cid for cid, spec in BUILTIN_COMMANDS.items()
        if str(spec.get("name") or "").lower() == wanted
    ]
    if len(named) == 1:
        return named[0]
    return cleaned


RUN_COMMAND_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "run_command",
        "description": (
            "Run one of Callie's local tools. Call this for the clock, computer status, volume, "
            "media, timers, desktop apps, the phone, settings, tasks, or any other listed command. "
            "Do not say you cannot run tools."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command_id": {
                    "type": "string",
                    "enum": list(BUILTIN_COMMANDS.keys()),
                    "description": "Tool id, such as system.get_time, phone.status, or tasks.list.",
                },
                "args": {
                    "type": "object",
                    "description": "Arguments for that tool, such as app, seconds, level, title, target, or key.",
                },
            },
            "required": ["command_id"],
        },
    },
}


def format_duration(seconds: int) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    parts = []
    if h:
        parts.append(f"{h} hour" + ("s" if h != 1 else ""))
    if m:
        parts.append(f"{m} minute" + ("s" if m != 1 else ""))
    if s or not parts:
        parts.append(f"{s} second" + ("s" if s != 1 else ""))
    return " and ".join(parts)


def _format_submit_delay(value: Any) -> str:
    try:
        ms = max(0, int(round(float(value or 0))))
    except (TypeError, ValueError):
        ms = 0
    if ms <= 0:
        return "off"
    if ms % 1000 == 0:
        seconds = ms // 1000
        return f"{seconds} second" + ("s" if seconds != 1 else "")
    return f"{ms} milliseconds"


def _execute_task_command(command_id: str, args: dict[str, Any], ctx: CommandContext) -> CommandResult:
    desk = ctx.desk
    if desk is None:
        return CommandResult(False, "The task list is not available.")
    try:
        if command_id == "tasks.add":
            task = desk.add_task(str(args.get("title") or ""), str(args.get("assignee") or "user"))
            return CommandResult(True, desk.spoken_added(task), desk_changed=True)
        if command_id == "tasks.list":
            assignee = str(args.get("assignee") or "").strip() or None
            return CommandResult(True, desk.spoken_tasks(assignee))
        if command_id == "tasks.done":
            title = str(args.get("title") or "")
            hits = desk.matching_open(title)
            if len(hits) > 1:
                choices = " ".join(desk.spoken_task(task) for task in hits[:4])
                return CommandResult(False, f"Which task? {choices}")
            task = desk.complete_task(title)
            if task is None:
                return CommandResult(False, "I couldn't find one open task by that name.")
            return CommandResult(True, f"Done. {desk.spoken_task(task)}", desk_changed=True)
        title = str(args.get("title") or "")
        removed = desk.delete_task(title=title)
        if removed is None:
            return CommandResult(False, "I couldn't find one task by that name.")
        return CommandResult(True, f"Removed {desk.spoken_task(removed)}", desk_changed=True)
    except ValueError as exc:
        return CommandResult(False, str(exc))


async def execute_builtin_command(
    command_id: str,
    args: dict[str, Any] | None,
    ctx: CommandContext,
) -> CommandResult:
    args = args or {}

    if command_id == "system.get_time":
        now = dt.datetime.now()
        hour = now.strftime("%I").lstrip("0") or "12"
        spoken = f"It's {hour}:{now.strftime('%M %p')}."
        return CommandResult(True, spoken, spoken)

    if command_id == "system.get_date":
        now = dt.datetime.now()
        spoken = f"Today is {now.strftime('%A, %B')} {now.day}, {now.year}."
        return CommandResult(True, spoken, spoken)

    if command_id == "system.status":
        cpu = psutil.cpu_percent(interval=0.1)
        mem = psutil.virtual_memory()
        disk = psutil.disk_usage(os.path.expanduser("~"))
        used_gb = mem.used / (1024 ** 3)
        total_gb = mem.total / (1024 ** 3)
        free_disk_gb = disk.free / (1024 ** 3)
        batt = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
        batt_str = ""
        if batt is not None:
            plug = "plugged in" if batt.power_plugged else "on battery"
            batt_str = f" Battery is at {int(round(batt.percent))} percent and {plug}."
        spoken = (
            f"CPU is at {cpu:.0f} percent. "
            f"Memory usage is {used_gb:.1f} of {total_gb:.0f} gigabytes. "
            f"Home disk has {free_disk_gb:.0f} gigabytes free.{batt_str}"
        )
        return CommandResult(True, spoken, spoken)

    if command_id == "audio.set_volume":
        try:
            level = max(0, min(100, int(round(float(args.get("level", 50))))))
        except (TypeError, ValueError):
            level = 50
        spoken = f"Volume set to {level} percent."
        if ctx.dry_run:
            return CommandResult(True, spoken, spoken)
        if shutil.which("wpctl"):
            await asyncio.to_thread(
                subprocess.run,
                ["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{level / 100.0:.2f}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            return CommandResult(True, spoken, spoken)
        return CommandResult(False, "PipeWire wpctl is not available.")

    if command_id == "audio.adjust_volume":
        try:
            delta = int(round(float(args.get("delta", 10))))
        except (TypeError, ValueError):
            delta = 10
        sign = "+" if delta >= 0 else "-"
        pct = abs(delta)
        direction = "up" if delta >= 0 else "down"
        spoken = f"Turned volume {direction} by {pct} percent."
        if ctx.dry_run:
            return CommandResult(True, spoken, spoken)
        if shutil.which("wpctl"):
            await asyncio.to_thread(
                subprocess.run,
                ["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{pct}%{sign}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            return CommandResult(True, spoken, spoken)
        return CommandResult(False, "PipeWire wpctl is not available.")

    if command_id == "audio.mute":
        state = str(args.get("state", "toggle")).lower()
        val = "1" if state == "mute" else ("0" if state == "unmute" else "toggle")
        msg = "Audio muted." if state == "mute" else ("Audio unmuted." if state == "unmute" else "Toggled audio mute.")
        if ctx.dry_run:
            return CommandResult(True, msg, msg)
        if shutil.which("wpctl"):
            await asyncio.to_thread(
                subprocess.run,
                ["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", val],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            return CommandResult(True, msg, msg)
        return CommandResult(False, "PipeWire wpctl is not available.")

    if command_id == "media.control":
        action = str(args.get("action", "play_pause")).lower()
        spoken = f"Media {action.replace('_', ' ')}."
        if ctx.dry_run:
            return CommandResult(True, spoken, spoken)
        mpris_map = {
            "play_pause": "PlayPause",
            "play": "Play",
            "pause": "Pause",
            "next": "Next",
            "previous": "Previous",
        }
        method = mpris_map.get(action, "PlayPause")
        if shutil.which("playerctl"):
            p_cmd = ["playerctl", action.replace("_", "-")]
            await asyncio.to_thread(
                subprocess.run,
                p_cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        else:
            # Find any active MPRIS player on session bus via gdbus
            bus_out = await asyncio.to_thread(
                subprocess.run,
                [
                    "gdbus", "call", "--session",
                    "--dest", "org.freedesktop.DBus",
                    "--object-path", "/org/freedesktop/DBus",
                    "--method", "org.freedesktop.DBus.ListNames",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            players = re.findall(r"org\.mpris\.MediaPlayer2\.[A-Za-z0-9_.-]+", bus_out.stdout or "")
            if not players:
                return CommandResult(False, "No active media player found.")
            await asyncio.to_thread(
                subprocess.run,
                [
                    "gdbus", "call", "--session",
                    "--dest", players[0],
                    "--object-path", "/org/mpris/MediaPlayer2",
                    "--method", f"org.mpris.MediaPlayer2.Player.{method}",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        return CommandResult(True, spoken, spoken)

    if command_id == "timer.set":
        try:
            seconds = max(1, int(round(float(args.get("seconds", 60)))))
        except (TypeError, ValueError):
            seconds = 60
        label = str(args.get("label", "timer")).strip() or "timer"
        if ctx.timer_manager is None:
            return CommandResult(False, "Timer service unavailable.")

        async def _on_fire(lbl: str) -> None:
            if ctx.notify_callback:
                await ctx.notify_callback("timer", f"Your {lbl} timer is up.")

        ctx.timer_manager.start_timer(seconds, label, _on_fire)
        spoken = f"Timer set for {format_duration(seconds)}."
        return CommandResult(True, spoken, spoken, earcon="learned")

    if command_id == "timer.cancel":
        if ctx.timer_manager is None:
            return CommandResult(False, "Timer service unavailable.")
        count = ctx.timer_manager.cancel_all()
        spoken = f"Cancelled {count} timer" + ("s." if count != 1 else ".")
        return CommandResult(True, spoken, spoken, earcon="sleep")

    if command_id == "desktop.open_app":
        app = str(args.get("app", "")).strip().lower()
        app_map = {
            "terminal": ["ptyxis", "gnome-terminal", "kgx"],
            "files": ["nautilus"],
            "file manager": ["nautilus"],
            "browser": ["firefox", "google-chrome", "chromium"],
            "web browser": ["firefox", "google-chrome", "chromium"],
            "firefox": ["firefox"],
            "calculator": ["gnome-calculator"],
            "settings": ["gnome-control-center"],
            "text editor": ["gnome-text-editor"],
            "editor": ["gnome-text-editor"],
            "system monitor": ["gnome-system-monitor"],
        }
        if ctx.dry_run:
            if app and (app in app_map or shutil.which(app)):
                spoken = f"Opening {app}."
                return CommandResult(True, spoken, spoken)
            return CommandResult(False, f"I couldn't find an application named {app}.")
        candidates = app_map.get(app, [app] if app else [])
        for bin_name in candidates:
            if bin_name and shutil.which(bin_name):
                subprocess.Popen(
                    [bin_name],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                spoken = f"Opening {app or bin_name}."
                return CommandResult(True, spoken, spoken)
        return CommandResult(False, f"I couldn't find an application named {app}.")

    if command_id == "desktop.lock_screen":
        if ctx.dry_run:
            return CommandResult(True, "Locking your screen.", "Locking screen.")
        subprocess.Popen(
            [
                "gdbus", "call", "--session",
                "--dest", "org.gnome.ScreenSaver",
                "--object-path", "/org/gnome/ScreenSaver",
                "--method", "org.gnome.ScreenSaver.Lock",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        return CommandResult(True, "Locking your screen.", "Locking screen.")

    if command_id == "settings.get":
        cfg = ctx.config.get()
        active = ctx.config.get_active_model()
        v_entry = get_voice_entry(str(cfg.get("tts_voice_id", "")))
        v_name = v_entry["name"] if v_entry else cfg.get("tts_voice_id", "default")
        direct = "enabled" if cfg.get("direct_pointers_in_sleep") else "disabled"
        mode = str(cfg.get("listen_mode") or ("space_to_send" if cfg.get("space_to_send") else "live"))
        mode_label = {
            "live": "live",
            "push_to_talk": "push to talk",
            "space_to_send": "press space to send",
        }.get(mode, "live")
        space_send = "enabled" if mode == "space_to_send" else "disabled"
        earcons = "enabled" if cfg.get("earcons_enabled", True) else "disabled"
        if model_supports_thinking(active):
            thinking = "enabled" if cfg.get("thinking_enabled") else "disabled"
        else:
            thinking = "unavailable on this model"
        spoken = (
            f"Active model is {active.get('label', active.get('model_name'))}. "
            f"Active voice is {v_name} at {cfg.get('tts_speed', 1.0):.2f}x speed and {cfg.get('tts_volume', 90)} percent volume. "
            f"Sleep timeout is {cfg.get('sleep_timeout_sec', 30)} seconds. "
            f"Voice submit delay is {_format_submit_delay(cfg.get('voice_submit_delay_ms', 0))}. "
            f"Direct pointers in sleep mode are {direct}. "
            f"Listening mode is {mode_label}. "
            f"Press space to send is {space_send}. "
            f"Thinking is {thinking}. "
            f"Companion mode is {normalize_companion_mode(cfg.get('companion_mode'))}. "
            f"Audio feedback chimes are {earcons}."
        )
        return CommandResult(True, spoken, spoken)

    if command_id == "settings.update":
        key = str(args.get("key", "")).strip()
        val = args.get("value")

        if key in ("active_model_id", "model", "model_hint"):
            m = ctx.config.set_active_model(str(val or ""))
            if not m:
                return CommandResult(False, f"I couldn't find a configured model matching {val}.")
            label = m.get("label") or m.get("model_name")
            spoken = f"Switched active model to {label}."
            return CommandResult(True, spoken, spoken, earcon="learned", config_changed=True)

        if key in ("tts_voice_id", "voice", "voice_id"):
            v = resolve_voice_hint(str(val or ""), installed_only=True)
            if not v:
                return CommandResult(False, f"I couldn't find an installed voice matching {val}.")
            ctx.config.update({"tts_voice_id": v["id"]})
            spoken = f"Switched voice to {v['name']}."
            return CommandResult(True, spoken, spoken, earcon="learned", config_changed=True)

        if key == "tts_speed":
            cur_speed = float(ctx.config.get_value("tts_speed", 1.0))
            sval = str(val or "").strip().lower()
            if sval == "faster":
                new_speed = min(2.0, round(cur_speed + 0.15, 2))
            elif sval == "slower":
                new_speed = max(0.5, round(cur_speed - 0.15, 2))
            elif sval == "normal":
                new_speed = 1.0
            else:
                num = float(val)
                if num > 5.0:
                    num = num / 100.0
                new_speed = max(0.5, min(2.0, round(num, 2)))
            ctx.config.update({"tts_speed": new_speed})
            spoken = f"Voice speed set to {new_speed:.2f} times."
            return CommandResult(True, spoken, spoken, earcon="learned", config_changed=True)

        if key == "tts_volume":
            cur_vol = int(ctx.config.get_value("tts_volume", 90))
            sval = str(val or "").strip().lower()
            if sval == "louder":
                new_vol = min(150, cur_vol + 15)
            elif sval == "quieter":
                new_vol = max(10, cur_vol - 15)
            else:
                new_vol = max(0, min(150, int(round(float(val)))))
            ctx.config.update({"tts_volume": new_vol})
            spoken = f"Voice volume set to {new_vol} percent."
            return CommandResult(True, spoken, spoken, earcon="learned", config_changed=True)

        if key == "tts_noise_scale":
            sval = str(val or "").strip().lower()
            if sval == "more":
                new_ns = 0.85
            elif sval == "less":
                new_ns = 0.42
            elif sval == "normal":
                new_ns = 0.667
            else:
                num = float(val)
                if num > 1.5:
                    num = num / 100.0
                new_ns = max(0.0, min(1.0, round(num, 3)))
            ctx.config.update({"tts_noise_scale": new_ns})
            spoken = f"Voice expressiveness set to {int(round(new_ns * 100))} percent."
            return CommandResult(True, spoken, spoken, earcon="learned", config_changed=True)

        if key == "tts_noise_w":
            num = float(val)
            if num > 1.5:
                num = num / 100.0
            new_nw = max(0.0, min(1.0, round(num, 3)))
            ctx.config.update({"tts_noise_w": new_nw})
            spoken = f"Voice cadence naturalness set to {int(round(new_nw * 100))} percent."
            return CommandResult(True, spoken, spoken, earcon="learned", config_changed=True)

        if key == "tts_sentence_silence":
            sec = max(0.0, min(1.5, round(float(val), 2)))
            ctx.config.update({"tts_sentence_silence": sec})
            spoken = f"Sentence pause set to {sec:.2f} seconds."
            return CommandResult(True, spoken, spoken, earcon="learned", config_changed=True)

        if key == "sleep_timeout_sec":
            sec = max(5, min(600, int(val)))
            ctx.config.update({"sleep_timeout_sec": sec})
            spoken = f"Sleep inactivity timeout set to {sec} seconds."
            return CommandResult(True, spoken, spoken, earcon="learned", config_changed=True)

        if key == "voice_submit_delay_ms":
            ms = max(0, min(5000, int(round(float(val)))))
            ctx.config.update({"voice_submit_delay_ms": ms})
            spoken = f"Voice submit delay is {_format_submit_delay(ms)}."
            return CommandResult(True, spoken, spoken, earcon="learned", config_changed=True)

        if key == "direct_pointers_in_sleep":
            flag = bool(val)
            ctx.config.update({"direct_pointers_in_sleep": flag})
            state_txt = "enabled" if flag else "disabled"
            spoken = f"Direct pointers in sleep mode {state_txt}."
            return CommandResult(True, spoken, spoken, earcon="learned", config_changed=True)

        if key == "listen_mode":
            mode = normalize_listen_mode(val)
            ctx.config.update({"listen_mode": mode})
            label = {
                "live": "live",
                "push_to_talk": "push to talk",
                "space_to_send": "press space to send",
            }[mode]
            spoken = f"Listening mode is {label}."
            return CommandResult(True, spoken, spoken, earcon="learned", config_changed=True)

        if key == "space_to_send":
            if isinstance(val, str):
                sval = val.strip().lower()
                if sval in ("false", "0", "no", "off", "disable", "disabled"):
                    flag = False
                elif sval in ("true", "1", "yes", "on", "enable", "enabled"):
                    flag = True
                else:
                    flag = bool(val)
            else:
                flag = bool(val)
            ctx.config.update({"space_to_send": flag})
            state_txt = "enabled" if flag else "disabled"
            spoken = f"Press space to send mode {state_txt}."
            return CommandResult(True, spoken, spoken, earcon="learned", config_changed=True)

        if key == "thinking_enabled":
            flag = bool(val) if not isinstance(val, str) else val.strip().lower() not in (
                "false", "0", "no", "off", "disable", "disabled",
            )
            active = ctx.config.get_active_model()
            if flag and not model_supports_thinking(active):
                label = active.get("label") or active.get("model_name") or "This model"
                return CommandResult(False, f"{label} does not support thinking.")
            ctx.config.update({"thinking_enabled": flag})
            state_txt = "enabled" if flag else "disabled"
            spoken = f"Thinking {state_txt}."
            return CommandResult(True, spoken, spoken, earcon="learned" if flag else None, config_changed=True)

        if key == "companion_mode":
            mode = normalize_companion_mode(val, fallback="")
            if mode not in {"companion", "helpful"} or " ".join(
                str(val or "").strip().lower().replace("-", " ").replace("_", " ").split()
            ) not in {"companion", "companion mode", "default", "helpful", "helpful mode"}:
                return CommandResult(False, "I can use companion mode or helpful mode.")
            ctx.config.update({"companion_mode": mode})
            label = "Helpful" if mode == "helpful" else "Companion"
            spoken = f"{label} mode."
            return CommandResult(True, spoken, spoken, earcon="learned", config_changed=True)

        if key == "earcons_enabled":
            flag = bool(val)
            ctx.config.update({"earcons_enabled": flag})
            state_txt = "enabled" if flag else "disabled"
            spoken = f"Audio feedback chimes {state_txt}."
            return CommandResult(True, spoken, spoken, earcon="learned" if flag else None, config_changed=True)

        if key == "tts_rate":
            current_rate = int(ctx.config.get_value("tts_rate", 0))
            if str(val) == "faster":
                new_rate = min(100, current_rate + 15)
            elif str(val) == "slower":
                new_rate = max(-100, current_rate - 15)
            elif str(val) == "normal":
                new_rate = 0
            else:
                new_rate = max(-100, min(100, int(val)))
            ctx.config.update({"tts_rate": new_rate})
            spoken = f"Speech rate set to {new_rate}."
            return CommandResult(True, spoken, spoken, earcon="learned", config_changed=True)

        if key == "open_ui":
            view = str(val or "transcript")
            if ctx.open_ui_callback:
                ctx.open_ui_callback(view)
                return CommandResult(True, f"Opening {view} window.", f"Opened {view} window.")
            return CommandResult(False, "UI launcher unavailable.")

        return CommandResult(False, f"Unknown setting {key}.")

    if command_id in {"tasks.add", "tasks.list", "tasks.done", "tasks.delete"}:
        return _execute_task_command(command_id, args, ctx)

    if command_id == "callie.about":
        report = build_about_report(ctx, str(args.get("topic") or ""), "")
        return CommandResult(True, report["spoken"], report["detail"])

    if command_id == "callie.list_voices":
        installed = [v for v in list_voices_with_status() if v.get("installed")]
        active_id = str(ctx.config.get_value("tts_voice_id", ""))
        names = [v["name"] for v in installed]
        cur = next((v["name"] for v in installed if v["id"] == active_id), active_id)
        spoken = f"Current voice is {cur}. Installed voices are: {', '.join(names)}."
        return CommandResult(True, spoken, spoken)

    if command_id == "callie.list_tools":
        spoken = describe_tools_spoken(ctx.registry)
        return CommandResult(True, spoken, spoken)

    if command_id == "callie.list_commands":
        user_cmds = ctx.registry.list_user_commands()
        builtin_names = [v["name"] for v in BUILTIN_COMMANDS.values()]
        if user_cmds:
            custom_names = ", ".join(c["name"] for c in user_cmds)
            spoken = (
                f"You have {len(user_cmds)} custom command"
                + ("s" if len(user_cmds) != 1 else "")
                + f": {custom_names}. Plus {len(builtin_names)} built-in commands like time, status, timers, volume, phone, and settings."
            )
        else:
            spoken = (
                f"You have {len(builtin_names)} built-in commands including time, date, system status, "
                f"volume, media, timers, phone, and voice settings, and no custom commands yet."
            )
        return CommandResult(True, spoken, spoken)

    if command_id == "callie.recent":
        lookup = ctx.recent_lookup
        if lookup is None:
            return CommandResult(False, "I can't see earlier messages from here.")
        try:
            index = int(args.get("index") or 1)
        except (TypeError, ValueError):
            index = 1
        spoken = str(lookup(max(1, index)) or "").strip() or "There's nothing earlier in this conversation."
        return CommandResult(True, spoken, spoken)

    if command_id == "callie.list_pointers":
        ptrs = ctx.registry.list_pointers()
        if not ptrs:
            return CommandResult(True, "You don't have any voice pointers set right now.")
        desc = "; ".join(f"{p['trigger']} maps to {p['instruction']}" for p in ptrs)
        spoken = f"You have {len(ptrs)} voice pointer" + ("s" if len(ptrs) != 1 else "") + f": {desc}."
        return CommandResult(True, spoken, spoken)

    if command_id == "callie.sleep":
        return CommandResult(
            True,
            "Going to sleep. Say Callie when you need me.",
            "Transitioning to Sleep.",
            earcon="sleep",
            state_transition="sleep",
        )

    if command_id == "callie.disconnect":
        return CommandResult(
            True,
            "Disconnecting microphone.",
            "Disconnected.",
            earcon="sleep",
            state_transition="disconnected",
        )

    if command_id.startswith("phone."):
        return await _execute_phone(command_id, args, ctx)

    return CommandResult(False, f"Unknown built-in command {command_id}.")


def _phone_target(args: dict[str, Any]) -> str:
    raw = str(args.get("target") or args.get("label") or "").strip()
    return re.sub(r"\s+(?:button|icon)$", "", raw, flags=re.IGNORECASE).strip()


async def _phone_call(ctx: CommandContext, fn: Callable[[AdbClient], Any]) -> CommandResult:
    client = ctx.android if ctx.android is not None else AdbClient()
    try:
        result = await asyncio.to_thread(fn, client)
    except AndroidError as exc:
        return CommandResult(False, exc.spoken, exc.spoken)
    except Exception:
        _log.exception("phone command failed")
        return CommandResult(False, "I couldn't reach your phone.")
    return CommandResult(True, result.spoken, result.display or result.spoken)


async def _execute_phone(command_id: str, args: dict[str, Any], ctx: CommandContext) -> CommandResult:
    if command_id == "phone.status":
        if ctx.dry_run:
            return CommandResult(True, "I would check your phone.")
        return await _phone_call(ctx, lambda client: client.status())

    if command_id == "phone.open_app":
        app = str(args.get("app") or "").strip()
        app = re.sub(r"\s+app$", "", app, flags=re.IGNORECASE).strip()
        if not app:
            return CommandResult(False, "Tell me which app to open on your phone.")
        display = spoken_app_name(app)
        if ctx.dry_run:
            return CommandResult(True, f"I would open {display} on your phone.")
        return await _phone_call(ctx, lambda client: client.open_app(app))

    if command_id == "phone.tap":
        target = _phone_target(args)
        if not target:
            return CommandResult(False, "Tell me what to tap on your phone.")
        if ctx.dry_run:
            return CommandResult(True, f"I would tap {spoken_label(target)} on your phone.")
        return await _phone_call(ctx, lambda client: client.tap_label(target))

    if command_id == "phone.read_screen":
        if ctx.dry_run:
            return CommandResult(True, "I would read your phone screen.")
        return await _phone_call(ctx, lambda client: client.read_screen())

    if command_id == "phone.key":
        key = str(args.get("key") or "").strip().lower()
        if key not in {"home", "back", "recents"}:
            return CommandResult(False, "I can press home, back, or recents on your phone.")
        if ctx.dry_run:
            spoken = {
                "home": "I would go home on your phone.",
                "back": "I would press back on your phone.",
                "recents": "I would show recent apps on your phone.",
            }[key]
            return CommandResult(True, spoken)
        return await _phone_call(ctx, lambda client: client.press_key(key))

    return CommandResult(False, f"Unknown built-in command {command_id}.")


async def execute_user_command(cmd: dict[str, Any], user_text: str, ctx: CommandContext) -> CommandResult:
    """Execute a dynamic user-created command from CommandRegistry."""
    kind = cmd.get("kind", "prompt_skill")
    ctx.registry.record_user_command_use(cmd["id"])

    if kind == "composite":
        outputs: list[str] = []
        last_earcon: str | None = None
        state_transition: str | None = None
        config_changed = False
        for step in cmd.get("steps", []):
            cid = step.get("command_id", "")
            cargs = step.get("args") or {}
            if cid in BUILTIN_COMMANDS:
                res = await execute_builtin_command(cid, cargs, ctx)
            else:
                nested = ctx.registry.get_user_command(cid)
                if nested and nested["id"] != cmd["id"]:
                    res = await execute_user_command(nested, user_text, ctx)
                else:
                    continue
            if res.spoken_text:
                outputs.append(res.spoken_text)
            if res.earcon:
                last_earcon = res.earcon
            if res.state_transition:
                state_transition = res.state_transition
            config_changed = config_changed or res.config_changed
        combined = " ".join(outputs) if outputs else f"Ran {cmd['name']}."
        return CommandResult(
            True,
            combined,
            combined,
            earcon=last_earcon,
            state_transition=state_transition,
            config_changed=config_changed,
        )

    if kind == "shell_safe":
        tpl = str(cmd.get("shell_template", ""))
        ok, err = validate_safe_shell(tpl)
        if not ok:
            return CommandResult(False, f"Blocked unsafe command: {err}")
        if ctx.dry_run:
            msg = f"Dry-run {cmd['name']}."
            return CommandResult(True, msg, msg)
        parts = shlex.split(tpl)
        proc = await asyncio.to_thread(
            subprocess.run,
            parts,
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        out = (proc.stdout or "").strip()
        if out:
            first_lines = " ".join(out.splitlines()[:3])
            return CommandResult(True, first_lines, out)
        if proc.returncode == 0:
            return CommandResult(True, f"Ran {cmd['name']}.", f"Ran {cmd['name']}.")
        return CommandResult(False, f"{cmd['name']} exited with code {proc.returncode}.")

    # prompt_skill
    if ctx.llm_runner is None:
        return CommandResult(False, "LLM runner is not configured for prompt commands.")
    prompt = str(cmd.get("prompt_template", "")).replace("{input}", user_text).replace("{time}", dt.datetime.now().strftime("%I:%M %p"))
    reply = await ctx.llm_runner(prompt)
    return CommandResult(True, reply, reply)

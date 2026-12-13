"""Control one USB-debugging Android phone by its labeled controls.

Screenshots are not used. ``uiautomator dump`` returns each control's text,
content description, and bounds, and ``input tap`` presses the center of the
match. Shell arguments are fixed or checked (package names, coordinates, key
codes). Spoken labels never reach the device shell.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Callable

from .registry import normalize_phrase

log = logging.getLogger("callie.android")

_ADB_MISSING = "Android debugging tools aren't installed. I need adb from the android-tools package."
_SCREEN_UNREADABLE = "I couldn't read the phone screen. Unlock it and try again."
_PHONE_LOCKED = "Your phone is locked. Unlock it, then ask me again."
_NO_PHONE = "No phone is connected. Plug it in with USB debugging on."
_UNAUTHORIZED = "Your phone is waiting for USB debugging permission. Unlock it and tap Allow."
_UNRESPONSIVE = "Your phone is plugged in but not responding. Reconnect the cable."
_MANY_PHONES = "More than one phone is connected. Unplug the extra one."
_TIMEOUT = "The phone didn't answer in time."

_SERIAL_RE = re.compile(r"^[A-Za-z0-9._:-]{2,128}$")
_PACKAGE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(\.[A-Za-z][A-Za-z0-9_]*)+$")
_BOUNDS_RE = re.compile(r"\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]")

_KEYCODES = {
    "home": "KEYCODE_HOME",
    "back": "KEYCODE_BACK",
    "recents": "KEYCODE_APP_SWITCH",
}

# Spoken name → package, used only when that package is installed.
_APP_PACKAGES = {
    "gmail": "com.google.android.gm",
    "google mail": "com.google.android.gm",
    "chrome": "com.android.chrome",
    "google chrome": "com.android.chrome",
    "messages": "com.google.android.apps.messaging",
    "google messages": "com.google.android.apps.messaging",
    "maps": "com.google.android.apps.maps",
    "google maps": "com.google.android.apps.maps",
    "youtube": "com.google.android.youtube",
    "photos": "com.google.android.apps.photos",
    "google photos": "com.google.android.apps.photos",
    "settings": "com.android.settings",
    "phone": "com.google.android.dialer",
    "dialer": "com.google.android.dialer",
    "calendar": "com.google.android.calendar",
    "clock": "com.google.android.deskclock",
    "contacts": "com.google.android.contacts",
    "files": "com.google.android.documentsui",
    "play store": "com.android.vending",
    "spotify": "com.spotify.music",
    "whatsapp": "com.whatsapp",
    "slack": "com.Slack",
    "firefox": "org.mozilla.firefox",
    "calculator": "com.google.android.calculator",
}

_APP_DISPLAY = {
    "gmail": "Gmail",
    "google mail": "Gmail",
    "youtube": "YouTube",
    "whatsapp": "WhatsApp",
    "firefox": "Firefox",
    "spotify": "Spotify",
    "chrome": "Chrome",
    "google chrome": "Chrome",
}

_LOCK_LABELS = frozenset({
    "enter pin",
    "enter password",
    "enter your pin",
    "enter your password",
    "emergency",
    "emergency call",
    "swipe up to unlock",
    "swipe to unlock",
})

Runner = Callable[[list[str], float], tuple[int, str, str]]


class AndroidError(Exception):
    """A phone action that should be spoken back as ``spoken``."""

    def __init__(self, message: str, *, spoken: str | None = None) -> None:
        super().__init__(message)
        self.spoken = spoken or message


@dataclass(slots=True)
class AndroidDevice:
    serial: str
    state: str
    model: str = ""


@dataclass(slots=True)
class UiNode:
    text: str = ""
    content_desc: str = ""
    resource_id: str = ""
    class_name: str = ""
    bounds: tuple[int, int, int, int] = (0, 0, 0, 0)
    clickable: bool = False
    enabled: bool = True
    password: bool = False
    children: list[UiNode] = field(default_factory=list)

    def area(self) -> int:
        left, top, right, bottom = self.bounds
        return max(0, right - left) * max(0, bottom - top)

    def center(self) -> tuple[int, int]:
        left, top, right, bottom = self.bounds
        return ((left + right) // 2, (top + bottom) // 2)


@dataclass(slots=True)
class TapTarget:
    label: str
    x: int
    y: int


@dataclass(slots=True)
class PhoneResult:
    spoken: str
    display: str = ""


def spoken_label(text: str) -> str:
    """Capitalize an all-lowercase spoken label without shouting acronyms."""
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return ""
    if cleaned.islower():
        return cleaned[:1].upper() + cleaned[1:]
    return cleaned


def spoken_app_name(name: str) -> str:
    key = normalize_phrase(name)
    if key in _APP_DISPLAY:
        return _APP_DISPLAY[key]
    return " ".join(part.capitalize() for part in key.split()) or spoken_label(name)


def parse_device_list(text: str) -> list[AndroidDevice]:
    devices: list[AndroidDevice] = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or line.lower().startswith("list of devices"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        serial, state = parts[0], parts[1]
        model = ""
        for token in parts[2:]:
            if token.startswith("model:"):
                model = token.split(":", 1)[1].replace("_", " ")
        devices.append(AndroidDevice(serial=serial, state=state, model=model))
    return devices


def parse_battery_level(text: str) -> int | None:
    match = re.search(r"(?m)^\s*level:\s*(\d+)\s*$", text or "")
    if not match:
        return None
    level = int(match.group(1))
    if 0 <= level <= 100:
        return level
    return None


def parse_screen_awake(text: str) -> bool | None:
    match = re.search(r"mWakefulness=([A-Za-z]+)", text or "")
    if not match:
        return None
    return match.group(1).lower() == "awake"


def extract_hierarchy_xml(text: str) -> str:
    raw = text or ""
    start = raw.find("<hierarchy")
    if start < 0:
        return ""
    end = raw.rfind("</hierarchy>")
    if end < 0:
        return ""
    return raw[start:end + len("</hierarchy>")]


def _flag(element: ET.Element, name: str) -> bool:
    return (element.attrib.get(name) or "").lower() == "true"


def _node_from_element(element: ET.Element) -> UiNode:
    bounds = (0, 0, 0, 0)
    match = _BOUNDS_RE.search(element.attrib.get("bounds") or "")
    if match:
        bounds = tuple(int(part) for part in match.groups())  # type: ignore[assignment]
    node = UiNode(
        text=(element.attrib.get("text") or "").strip(),
        content_desc=(element.attrib.get("content-desc") or "").strip(),
        resource_id=(element.attrib.get("resource-id") or "").strip(),
        class_name=(element.attrib.get("class") or "").strip(),
        bounds=bounds,
        clickable=_flag(element, "clickable"),
        enabled=(element.attrib.get("enabled") or "true").lower() != "false",
        password=_flag(element, "password"),
    )
    node.children = [_node_from_element(child) for child in list(element) if child.tag == "node"]
    return node


def parse_ui_dump(xml_text: str) -> UiNode:
    xml = extract_hierarchy_xml(xml_text)
    if not xml:
        raise AndroidError("UI dump had no hierarchy.", spoken=_SCREEN_UNREADABLE)
    try:
        element = ET.fromstring(xml)
    except ET.ParseError as exc:
        raise AndroidError("UI dump was not valid XML.", spoken=_SCREEN_UNREADABLE) from exc
    if element.tag == "hierarchy":
        children = [_node_from_element(child) for child in list(element) if child.tag == "node"]
        bounds = (0, 0, 0, 0)
        if children:
            left = min(child.bounds[0] for child in children)
            top = min(child.bounds[1] for child in children)
            right = max(child.bounds[2] for child in children)
            bottom = max(child.bounds[3] for child in children)
            bounds = (left, top, right, bottom)
        return UiNode(class_name="hierarchy", bounds=bounds, children=children)
    if element.tag == "node":
        return _node_from_element(element)
    raise AndroidError("UI dump had no controls.", spoken=_SCREEN_UNREADABLE)


def walk_nodes(root: UiNode) -> list[UiNode]:
    found: list[UiNode] = []

    def visit(node: UiNode) -> None:
        found.append(node)
        for child in node.children:
            visit(child)

    visit(root)
    return found


def _resource_label(resource_id: str) -> str:
    tail = (resource_id or "").split("/")[-1]
    tail = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", tail)
    return normalize_phrase(tail.replace("_", " ").replace("-", " "))


def _score_label(query: str, label: str) -> int:
    if not query or not label:
        return 0
    if label == query:
        return 100
    if f" {query} " in f" {label} ":
        return 80
    words = label.split()
    if len(query.split()) == 1 and query in words:
        return 80
    if query in label:
        return 55
    if label in query and len(label) >= 3:
        return 45
    return 0


def _match_score(node: UiNode, query: str) -> tuple[int, str]:
    best = 0
    shown = ""
    for raw in (node.text, node.content_desc):
        score = _score_label(query, normalize_phrase(raw))
        if score > best:
            best = score
            shown = raw.strip()
    resource_score = min(_score_label(query, _resource_label(node.resource_id)), 90)
    if resource_score > best:
        best = resource_score
        shown = node.text.strip() or node.content_desc.strip() or spoken_label(_resource_label(node.resource_id))
    return best, shown


def _contains(outer: tuple[int, int, int, int], inner: tuple[int, int, int, int]) -> bool:
    return outer[0] <= inner[0] and outer[1] <= inner[1] and outer[2] >= inner[2] and outer[3] >= inner[3]


def _too_big(node: UiNode, root_area: int) -> bool:
    if root_area <= 0:
        return False
    return node.area() > int(root_area * 0.85)


def _tap_node(node: UiNode, ancestors: list[UiNode], root_area: int) -> UiNode:
    if node.clickable and node.enabled and not _too_big(node, root_area):
        return node
    for ancestor in reversed(ancestors):
        if (
            ancestor.clickable
            and ancestor.enabled
            and not ancestor.password
            and _contains(ancestor.bounds, node.bounds)
            and not _too_big(ancestor, root_area)
        ):
            return ancestor
    return node


def _join_and(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def visible_labels(root: UiNode, limit: int | None = None) -> tuple[list[str], int]:
    """Non-password labels in reading order, top to bottom and left to right.

    ``limit`` is only for short hints. The screen listing passes no limit, so a
    long home screen is not cut off after the first few controls.
    """
    ranked: list[tuple[int, int, str]] = []
    seen: set[str] = set()
    for node in walk_nodes(root):
        if not node.enabled or node.password:
            continue
        raw = (node.text or node.content_desc).strip()
        key = normalize_phrase(raw)
        if len(key) < 2 or key in seen or key == "null":
            continue
        seen.add(key)
        ranked.append((node.bounds[1], node.bounds[0], raw))
    ranked.sort()
    labels = [item[2] for item in ranked]
    if limit is None:
        return labels, 0
    shown = labels[: max(0, limit)]
    return shown, max(0, len(labels) - len(shown))


def looks_like_lockscreen(root: UiNode) -> bool:
    labels = set()
    for node in walk_nodes(root):
        for raw in (node.text, node.content_desc):
            key = normalize_phrase(raw)
            if key:
                labels.add(key)
    if labels & _LOCK_LABELS:
        return True
    digits = {label for label in labels if label in {str(number) for number in range(10)}}
    return len(digits) >= 8 and bool(labels & {"emergency", "delete", "backspace"})


def choose_tap_target(root: UiNode, query: str) -> TapTarget:
    cleaned = " ".join((query or "").split())
    q = normalize_phrase(cleaned)
    if not q:
        raise AndroidError("empty tap target", spoken="Tell me what to tap on your phone.")
    if looks_like_lockscreen(root):
        raise AndroidError("phone locked", spoken=_PHONE_LOCKED)

    root_area = root.area() or 1
    matches: list[tuple[int, UiNode, str]] = []
    password_scores: list[int] = []

    def walk(node: UiNode, ancestors: list[UiNode]) -> None:
        if node.enabled and node.area() > 0:
            score, label = _match_score(node, q)
            if score and node.password:
                password_scores.append(score)
            elif score and not node.password:
                target = _tap_node(node, ancestors, root_area)
                if target.enabled and not target.password and target.area() > 0:
                    matches.append((score, target, label or spoken_label(cleaned)))
        for child in node.children:
            walk(child, ancestors + [node])

    walk(root, [])
    if not matches and password_scores:
        raise AndroidError("password field", spoken="That looks like a password field. I won't tap it.")
    if not matches:
        hints, _extra = visible_labels(root, limit=4)
        name = spoken_label(cleaned)
        if hints:
            raise AndroidError(
                "label not found",
                spoken=f"I don't see {name} on your phone. I can see {_join_and(hints)}.",
            )
        raise AndroidError("label not found", spoken=f"I don't see {name} on your phone.")

    best = max(item[0] for item in matches)
    top = [item for item in matches if item[0] == best]
    top.sort(key=lambda item: (not item[1].clickable, item[1].area()))
    unique: list[tuple[int, UiNode, str]] = []
    for item in top:
        x, y = item[1].center()
        if any(abs(x - other[1].center()[0]) <= 24 and abs(y - other[1].center()[1]) <= 24 for other in unique):
            continue
        unique.append(item)
    if len(unique) > 1:
        raise AndroidError(
            "ambiguous tap target",
            spoken=f"I see {unique[0][2]} in more than one place. Be a little more specific.",
        )
    _score, target, label = unique[0]
    x, y = target.center()
    return TapTarget(label=label, x=x, y=y)


def best_package_match(query: str, packages: set[str]) -> str | None:
    key = normalize_phrase(query)
    compact = key.replace(" ", "")
    tokens = [token for token in key.split() if token not in {"app", "the", "my"}]
    if not compact:
        return None
    scored: list[tuple[int, str]] = []
    for package in packages:
        if not _PACKAGE_RE.match(package):
            continue
        parts = [part for part in package.lower().replace("_", "").split(".") if part]
        tail = parts[-1] if parts else ""
        score = 0
        if tail == compact or compact in parts:
            score = 100
        elif compact and compact in "".join(parts):
            score = 60
        elif tokens and all(any(token in part for part in parts) for token in tokens):
            score = 50
        if score:
            scored.append((score, package))
    if not scored:
        return None
    scored.sort(key=lambda item: (-item[0], len(item[1]), item[1]))
    best_score = scored[0][0]
    tied = [package for score, package in scored if score == best_score]
    if len(tied) == 1:
        return tied[0]
    if best_score < 100:
        return None
    shortest = min(len(package) for package in tied)
    short = [package for package in tied if len(package) == shortest]
    if len(short) == 1:
        return short[0]
    return None


class AdbClient:
    """One ``adb`` binary. Tests pass ``runner`` instead of spawning a process."""

    def __init__(
        self,
        runner: Runner | None = None,
        adb: str | None = None,
        pause: Callable[[float], None] | None = None,
    ) -> None:
        if adb is None:
            adb = shutil.which("adb") or ""
        self.adb = adb
        self._runner = runner
        self._pause = pause or time.sleep

    def _call(self, args: list[str], timeout: float = 8.0, serial: str | None = None) -> tuple[int, str, str]:
        if serial is not None and not _SERIAL_RE.match(serial):
            raise AndroidError("bad serial", spoken="That phone isn't available.")
        cmd = [self.adb or "adb"]
        if serial:
            cmd.extend(["-s", serial])
        cmd.extend(args)
        if self._runner is not None:
            try:
                code, out, err = self._runner(cmd, timeout)
            except subprocess.TimeoutExpired as exc:
                raise AndroidError("adb timed out", spoken=_TIMEOUT) from exc
            return int(code), out or "", err or ""
        if not self.adb:
            raise AndroidError("adb missing", spoken=_ADB_MISSING)
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
        except FileNotFoundError as exc:
            raise AndroidError("adb missing", spoken=_ADB_MISSING) from exc
        except subprocess.TimeoutExpired as exc:
            raise AndroidError("adb timed out", spoken=_TIMEOUT) from exc
        return (
            proc.returncode,
            proc.stdout.decode("utf-8", "replace"),
            proc.stderr.decode("utf-8", "replace"),
        )

    def require_device(self) -> AndroidDevice:
        _code, out, _err = self._call(["devices", "-l"], timeout=15)
        devices = parse_device_list(out)
        online = [device for device in devices if device.state == "device"]
        if len(online) == 1:
            return online[0]
        if len(online) > 1:
            raise AndroidError("multiple phones", spoken=_MANY_PHONES)
        if any(device.state == "unauthorized" for device in devices):
            raise AndroidError("unauthorized", spoken=_UNAUTHORIZED)
        if devices:
            raise AndroidError("phone offline", spoken=_UNRESPONSIVE)
        raise AndroidError("no phone", spoken=_NO_PHONE)

    def _read_dump_xml(self, serial: str) -> str:
        _code, out, err = self._call(
            ["exec-out", "uiautomator", "dump", "/dev/tty"],
            timeout=20,
            serial=serial,
        )
        xml = extract_hierarchy_xml(out) or extract_hierarchy_xml(err)
        if xml:
            return xml
        remote = "/data/local/tmp/callie-ui.xml"
        self._call(["shell", "uiautomator", "dump", remote], timeout=20, serial=serial)
        _code, out, err = self._call(["exec-out", "cat", remote], timeout=8, serial=serial)
        return extract_hierarchy_xml(out) or extract_hierarchy_xml(err)

    def dump_tree(self, serial: str) -> UiNode:
        for attempt in range(2):
            xml = self._read_dump_xml(serial)
            if xml:
                try:
                    return parse_ui_dump(xml)
                except AndroidError as exc:
                    log.info("UI dump parse failed: %s", exc)
            if attempt == 0:
                self._pause(0.4)
        raise AndroidError("empty ui dump", spoken=_SCREEN_UNREADABLE)

    def list_packages(self, serial: str) -> set[str]:
        code, out, _err = self._call(["shell", "pm", "list", "packages"], timeout=12, serial=serial)
        packages = set()
        for line in out.splitlines():
            line = line.strip()
            if line.startswith("package:"):
                name = line.split(":", 1)[1].strip()
                if _PACKAGE_RE.match(name):
                    packages.add(name)
        if code != 0 and not packages:
            raise AndroidError("package list failed", spoken="I couldn't list the apps on your phone.")
        return packages

    def resolve_package(self, serial: str, app_name: str) -> str:
        key = normalize_phrase(app_name)
        display = spoken_app_name(app_name)
        packages = self.list_packages(serial)
        alias = _APP_PACKAGES.get(key)
        if alias and alias in packages:
            return alias
        match = best_package_match(key, packages)
        if match:
            return match
        raise AndroidError("app missing", spoken=f"I couldn't find {display} on your phone.")

    def tap_xy(self, serial: str, x: int, y: int) -> None:
        x = int(x)
        y = int(y)
        if not (0 <= x <= 10000 and 0 <= y <= 10000):
            raise AndroidError("tap offscreen", spoken="That control is off the screen.")
        code, _out, _err = self._call(
            ["shell", "input", "tap", str(x), str(y)],
            timeout=8,
            serial=serial,
        )
        if code != 0:
            raise AndroidError("tap failed", spoken="I couldn't tap the phone screen.")

    def status(self) -> PhoneResult:
        device = self.require_device()
        name = device.model or "Your phone"
        _code, battery_out, _err = self._call(["shell", "dumpsys", "battery"], timeout=8, serial=device.serial)
        _code, power_out, _err = self._call(["shell", "dumpsys", "power"], timeout=8, serial=device.serial)
        level = parse_battery_level(battery_out)
        awake = parse_screen_awake(power_out)
        parts = [f"{name} is connected"]
        if level is not None:
            parts.append(f"Battery is at {level} percent")
        if awake is True:
            parts.append("The screen is on")
        elif awake is False:
            parts.append("The screen is off")
        spoken = ". ".join(parts) + "."
        return PhoneResult(spoken, f"{name} ({device.serial}). {spoken}")

    def open_app(self, app_name: str) -> PhoneResult:
        display = spoken_app_name(app_name)
        if not display:
            raise AndroidError("empty app", spoken="Tell me which app to open on your phone.")
        device = self.require_device()
        package = self.resolve_package(device.serial, app_name)
        code, out, err = self._call(
            [
                "shell", "am", "start",
                "-a", "android.intent.action.MAIN",
                "-c", "android.intent.category.LAUNCHER",
                "-p", package,
            ],
            timeout=12,
            serial=device.serial,
        )
        blob = f"{out}\n{err}"
        if code != 0 or re.search(r"\bError\b", blob):
            log.info("am start failed for %s: %s", package, blob.strip()[:400])
            raise AndroidError("launch failed", spoken=f"I couldn't open {display} on your phone.")
        spoken = f"Opening {display}."
        return PhoneResult(spoken, f"{spoken} ({package})")

    def tap_label(self, label: str) -> PhoneResult:
        device = self.require_device()
        root = self.dump_tree(device.serial)
        target = choose_tap_target(root, label)
        self.tap_xy(device.serial, target.x, target.y)
        spoken = f"Tapping {target.label}."
        return PhoneResult(spoken, f"{spoken[:-1]} at {target.x}, {target.y}.")

    def read_screen(self) -> PhoneResult:
        device = self.require_device()
        root = self.dump_tree(device.serial)
        if looks_like_lockscreen(root):
            raise AndroidError("phone locked", spoken=_PHONE_LOCKED)
        labels, _extra = visible_labels(root)
        if not labels:
            raise AndroidError("no labels", spoken=_SCREEN_UNREADABLE)
        spoken = f"I see {_join_and(labels)}."
        return PhoneResult(spoken, "\n".join(labels))

    def press_key(self, key: str) -> PhoneResult:
        code_name = _KEYCODES.get(normalize_phrase(key))
        if not code_name:
            raise AndroidError("bad key", spoken="I can press home, back, or recents on your phone.")
        device = self.require_device()
        code, _out, _err = self._call(
            ["shell", "input", "keyevent", code_name],
            timeout=8,
            serial=device.serial,
        )
        if code != 0:
            raise AndroidError("key failed", spoken="I couldn't press that on your phone.")
        spoken = {
            "home": "Going home on your phone.",
            "back": "Pressing back on your phone.",
            "recents": "Showing recent apps on your phone.",
        }[normalize_phrase(key)]
        return PhoneResult(spoken, spoken)

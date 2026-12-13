"""USB-debugging phone control: UI hierarchy taps, with no device and no adb process."""

from __future__ import annotations

import asyncio
import unittest

from callie.android import (
    AdbClient,
    AndroidError,
    best_package_match,
    choose_tap_target,
    parse_battery_level,
    parse_device_list,
    parse_screen_awake,
    parse_ui_dump,
)
from callie.builtin_commands import CommandContext, execute_builtin_command
from callie.decision_tree import resolve_builtin_command
from callie.router import HybridRouter

GMAIL_XML = """<?xml version='1.0' encoding='UTF-8' standalone='yes' ?>
<hierarchy rotation="0">
  <node text="" resource-id="" class="android.widget.FrameLayout" content-desc="" clickable="false" enabled="true" password="false" bounds="[0,0][1080,2400]">
    <node text="Search" content-desc="" clickable="true" enabled="true" password="false" bounds="[40,80][900,180]" resource-id="com.google.android.gm:id/search" class="android.widget.TextView" />
    <node text="" content-desc="Search mail" clickable="true" enabled="true" password="false" bounds="[40,200][900,300]" resource-id="" class="android.widget.EditText" />
    <node text="" clickable="true" enabled="true" password="false" bounds="[800,2000][1040,2240]" content-desc="" resource-id="" class="android.widget.FrameLayout">
      <node text="Compose" clickable="false" enabled="true" password="false" bounds="[860,2060][980,2140]" content-desc="Compose" resource-id="com.google.android.gm:id/compose_button" class="android.widget.TextView" />
    </node>
    <node text="OK" clickable="true" enabled="true" bounds="[100,400][300,500]" content-desc="" password="false" resource-id="" class="android.widget.Button" />
    <node text="OK" clickable="true" enabled="true" bounds="[700,400][900,500]" content-desc="" password="false" resource-id="" class="android.widget.Button" />
    <node text="" content-desc="Password" password="true" clickable="true" enabled="true" bounds="[40,600][900,720]" resource-id="" class="android.widget.EditText" />
    <node text="Inbox" clickable="false" enabled="true" password="false" bounds="[40,1400][400,1500]" content-desc="" resource-id="" class="android.widget.TextView" />
  </node>
</hierarchy>
UI hierchary dumped to: /dev/tty
"""

LOCK_XML = """<hierarchy rotation="0">
  <node text="Enter PIN" bounds="[200,200][880,320]" clickable="false" enabled="true" password="false" content-desc="" />
  <node text="1" bounds="[100,800][300,1000]" clickable="true" enabled="true" password="false" content-desc="" />
</hierarchy>"""

INBOX_XML = """<hierarchy rotation="0">
  <node text="" clickable="true" enabled="true" password="false" bounds="[0,0][1080,2400]" content-desc="">
    <node text="Inbox" clickable="false" enabled="true" password="false" bounds="[40,100][400,180]" content-desc="" />
  </node>
</hierarchy>"""

DEVICES = "List of devices attached\nR3C device product:husky model:Pixel_8 device:husky\n"
PACKAGES = "package:com.google.android.gm\npackage:com.android.chrome\npackage:com.Slack\n"


class ScriptedAdb:
    def __init__(self, dump: str = GMAIL_XML, packages: str = PACKAGES, devices: str = DEVICES) -> None:
        self.calls: list[list[str]] = []
        self.dump = dump
        self.packages = packages
        self.devices = devices
        self.dump_failures_left = 0

    def __call__(self, cmd: list[str], timeout: float) -> tuple[int, str, str]:
        self.calls.append(cmd)
        if cmd[-2:] == ["devices", "-l"]:
            return 0, self.devices, ""
        if "uiautomator" in cmd and "/dev/tty" in cmd:
            if self.dump_failures_left > 0:
                self.dump_failures_left -= 1
                return 0, "ERROR: could not get idle state.\n", ""
            return 0, self.dump, ""
        if "uiautomator" in cmd:
            return 0, "UI hierchary dumped to: /data/local/tmp/callie-ui.xml\n", ""
        if cmd[-2:] == ["cat", "/data/local/tmp/callie-ui.xml"] or cmd[-1:] == ["/data/local/tmp/callie-ui.xml"]:
            return 0, self.dump, ""
        if "exec-out" in cmd and "cat" in cmd:
            return 0, self.dump, ""
        if "pm" in cmd and "packages" in cmd:
            return 0, self.packages, ""
        if "am" in cmd and "start" in cmd:
            return 0, "Starting: Intent { act=android.intent.action.MAIN }\n", ""
        if "dumpsys" in cmd and "battery" in cmd:
            return 0, "Current Battery Service state:\n  level: 80\n", ""
        if "dumpsys" in cmd and "power" in cmd:
            return 0, "mWakefulness=Awake\n", ""
        if "input" in cmd and "tap" in cmd:
            return 0, "", ""
        if "keyevent" in cmd:
            return 0, "", ""
        return 1, "", "unexpected " + " ".join(cmd)


class AndroidParseTests(unittest.TestCase):
    def test_device_list_states(self) -> None:
        devices = parse_device_list(DEVICES + "emulator-5554\toffline\nABC\tunauthorized\n")
        self.assertEqual(devices[0].serial, "R3C")
        self.assertEqual(devices[0].model, "Pixel 8")
        self.assertEqual(devices[1].state, "offline")
        self.assertEqual(devices[2].state, "unauthorized")

    def test_battery_and_screen(self) -> None:
        self.assertEqual(parse_battery_level("  level: 80\n"), 80)
        self.assertIsNone(parse_battery_level("level: 150"))
        self.assertTrue(parse_screen_awake("mWakefulness=Awake"))
        self.assertFalse(parse_screen_awake("mWakefulness=Asleep"))

    def test_compose_uses_clickable_parent(self) -> None:
        target = choose_tap_target(parse_ui_dump(GMAIL_XML), "Compose")
        self.assertEqual(target.label, "Compose")
        self.assertEqual((target.x, target.y), (920, 2120))

    def test_exact_search_beats_search_mail(self) -> None:
        target = choose_tap_target(parse_ui_dump(GMAIL_XML), "search")
        self.assertEqual(target.label, "Search")
        self.assertEqual((target.x, target.y), (470, 130))
        mail = choose_tap_target(parse_ui_dump(GMAIL_XML), "search mail")
        self.assertEqual(mail.label, "Search mail")

    def test_ambiguous_and_password_and_lock(self) -> None:
        root = parse_ui_dump(GMAIL_XML)
        with self.assertRaises(AndroidError) as ambiguous:
            choose_tap_target(root, "OK")
        self.assertIn("more than one place", ambiguous.exception.spoken)
        with self.assertRaises(AndroidError) as password:
            choose_tap_target(root, "Password")
        self.assertIn("password", password.exception.spoken.lower())
        with self.assertRaises(AndroidError) as locked:
            choose_tap_target(parse_ui_dump(LOCK_XML), "1")
        self.assertIn("locked", locked.exception.spoken.lower())

    def test_huge_clickable_parent_is_not_the_tap(self) -> None:
        target = choose_tap_target(parse_ui_dump(INBOX_XML), "Inbox")
        self.assertEqual((target.x, target.y), (220, 140))

    def test_package_match(self) -> None:
        packages = {"com.google.android.gm", "com.foo.signal", "org.thoughtcrime.securesms", "com.a.maps", "com.b.maps"}
        self.assertEqual(best_package_match("signal", packages), "com.foo.signal")
        self.assertIsNone(best_package_match("maps", packages))
        self.assertIsNone(best_package_match("gmail", packages))


class AndroidCommandTests(unittest.TestCase):
    def _client(self, script: ScriptedAdb | None = None) -> tuple[AdbClient, ScriptedAdb]:
        script = script or ScriptedAdb()
        return AdbClient(runner=script, adb="adb", pause=lambda _seconds: None), script

    def test_phrases(self) -> None:
        cases = {
            "open Gmail on my phone": ("phone.open_app", {"app": "gmail"}),
            "Can you tap the Compose button on my phone?": ("phone.tap", {"target": "compose"}),
            "open settings on my phone": ("phone.open_app", {"app": "settings"}),
            "what's on my phone?": ("phone.read_screen", {}),
            "go home on my phone": ("phone.key", {"key": "home"}),
            "press the home button on my phone": ("phone.key", {"key": "home"}),
            "is my phone connected": ("phone.status", {}),
            "open terminal": ("desktop.open_app", {"app": "terminal"}),
            "open settings": ("desktop.open_app", {"app": "settings"}),
            "lock the screen": ("desktop.lock_screen", {}),
        }
        for phrase, expected in cases.items():
            hit = resolve_builtin_command(phrase)
            self.assertIsNotNone(hit, phrase)
            assert hit is not None
            self.assertEqual((hit[0], hit[1]), expected, phrase)
        self.assertIsNone(resolve_builtin_command("why do phones have screens"))

    def test_router_requires_the_phone(self) -> None:
        accept = HybridRouter._validate_model_decision(
            None,  # type: ignore[arg-type]
            {"action": "execute_command", "command_id": "phone.tap", "args": {"target": "Compose"}},
            "Tap Compose on my phone",
        )
        reject = HybridRouter._validate_model_decision(
            None,  # type: ignore[arg-type]
            {"action": "execute_command", "command_id": "phone.open_app", "args": {"app": "Gmail"}},
            "open terminal",
        )
        self.assertTrue(accept)
        self.assertFalse(reject)

    def test_tap_sends_coordinates_not_the_label(self) -> None:
        client, script = self._client()
        result = client.tap_label("Compose")
        self.assertEqual(result.spoken, "Tapping Compose.")
        self.assertIn("920, 2120", result.display)
        tap = [cmd for cmd in script.calls if "tap" in cmd][-1]
        self.assertEqual(tap[-3:], ["tap", "920", "2120"])
        self.assertNotIn("Compose", tap)

    def test_dump_falls_back_after_idle_error(self) -> None:
        script = ScriptedAdb()
        script.dump_failures_left = 1
        client, script = self._client(script)
        result = client.tap_label("Search")
        self.assertEqual(result.spoken, "Tapping Search.")
        self.assertTrue(any("cat" in cmd for cmd in script.calls))

    def test_open_gmail_and_status(self) -> None:
        client, script = self._client()
        opened = client.open_app("gmail")
        self.assertEqual(opened.spoken, "Opening Gmail.")
        start = [cmd for cmd in script.calls if "start" in cmd][-1]
        self.assertIn("com.google.android.gm", start)
        status = client.status()
        self.assertIn("Pixel 8 is connected", status.spoken)
        self.assertIn("80 percent", status.spoken)
        self.assertIn("screen is on", status.spoken)

    def test_missing_app_and_missing_phone(self) -> None:
        client, _script = self._client(ScriptedAdb(packages="package:com.android.chrome\n"))
        with self.assertRaises(AndroidError) as missing:
            client.open_app("Gmail")
        self.assertIn("Gmail", missing.exception.spoken)
        empty, _script = self._client(ScriptedAdb(devices="List of devices attached\n"))
        with self.assertRaises(AndroidError) as none:
            empty.status()
        self.assertIn("No phone", none.exception.spoken)
        waiting, _script = self._client(ScriptedAdb(devices="List of devices attached\nR3C unauthorized\n"))
        with self.assertRaises(AndroidError) as auth:
            waiting.status()
        self.assertIn("Allow", auth.exception.spoken)

    def test_read_screen_lists_every_label_in_order(self) -> None:
        rows = "\n".join(
            f'<node text="Item {i}" clickable="true" enabled="true" password="false" '
            f'bounds="[0,{i * 40}][200,{i * 40 + 30}]" content-desc="" />'
            for i in range(1, 11)
        )
        client, _script = self._client(ScriptedAdb(dump=f"<hierarchy rotation=\"0\">{rows}</hierarchy>"))
        result = client.read_screen()
        for i in range(1, 11):
            self.assertIn(f"Item {i}", result.spoken)
            self.assertIn(f"Item {i}", result.display)
        self.assertLess(result.display.index("Item 1"), result.display.index("Item 10"))
        self.assertNotIn("more", result.spoken)

    def test_read_screen_and_lock_and_key(self) -> None:
        client, script = self._client()
        read = client.read_screen()
        self.assertIn("Compose", read.spoken)
        self.assertNotIn("Password", read.spoken)
        locked, _script = self._client(ScriptedAdb(dump=LOCK_XML))
        with self.assertRaises(AndroidError) as err:
            locked.read_screen()
        self.assertIn("locked", err.exception.spoken.lower())
        client.press_key("back")
        key = [cmd for cmd in script.calls if "keyevent" in cmd][-1]
        self.assertIn("KEYCODE_BACK", key)

    def test_builtin_dry_run_does_not_call_adb(self) -> None:
        def explode(cmd: list[str], timeout: float) -> tuple[int, str, str]:
            raise AssertionError(cmd)

        ctx = CommandContext(None, None, dry_run=True, android=AdbClient(runner=explode, adb="adb"))  # type: ignore[arg-type]
        result = asyncio.run(execute_builtin_command("phone.tap", {"target": "compose"}, ctx))
        self.assertTrue(result.ok)
        self.assertEqual(result.spoken_text, "I would tap Compose on your phone.")

    def test_builtin_tap_uses_the_client(self) -> None:
        client, script = self._client()
        ctx = CommandContext(None, None, android=client)  # type: ignore[arg-type]
        result = asyncio.run(execute_builtin_command("phone.open_app", {"app": "Gmail"}, ctx))
        self.assertTrue(result.ok)
        self.assertIn("Gmail", result.spoken_text)
        self.assertTrue(any("com.google.android.gm" in cmd for cmd in script.calls))


if __name__ == "__main__":
    unittest.main()

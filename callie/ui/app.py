"""Single-instance Adw.Application entrypoint for Callie Companion UI."""

from __future__ import annotations

import sys

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gio, GLib

from .commands_dialog import CommandsSettingsWindow
from .ipc import CallieIPCClient
from .models_modal import ManageModelsWindow
from .transcript_window import TranscriptWindow


class CallieDesktopApp(Adw.Application):
    def __init__(self) -> None:
        super().__init__(
            application_id="org.callie.DesktopUI",
            flags=Gio.ApplicationFlags.HANDLES_COMMAND_LINE,
        )
        self.ipc = CallieIPCClient()
        self._transcript_win: TranscriptWindow | None = None
        self._models_win: ManageModelsWindow | None = None
        self._commands_win: CommandsSettingsWindow | None = None

        self.add_main_option(
            "transcript",
            ord("t"),
            GLib.OptionFlags.NONE,
            GLib.OptionArg.NONE,
            "Show Live Transcript window",
            None,
        )
        self.add_main_option(
            "profile",
            0,
            GLib.OptionFlags.NONE,
            GLib.OptionArg.NONE,
            "Show the Profile tab",
            None,
        )
        self.add_main_option(
            "tasks",
            0,
            GLib.OptionFlags.NONE,
            GLib.OptionArg.NONE,
            "Show the Tasks tab",
            None,
        )
        self.add_main_option(
            "memories",
            0,
            GLib.OptionFlags.NONE,
            GLib.OptionArg.NONE,
            "Show Memories tab in Live Transcript window",
            None,
        )
        self.add_main_option(
            "models",
            ord("m"),
            GLib.OptionFlags.NONE,
            GLib.OptionArg.NONE,
            "Show Manage Available Models modal",
            None,
        )
        self.add_main_option(
            "commands",
            ord("c"),
            GLib.OptionFlags.NONE,
            GLib.OptionArg.NONE,
            "Show Commands, Pointers & Settings window",
            None,
        )
        self.add_main_option(
            "voices",
            ord("v"),
            GLib.OptionFlags.NONE,
            GLib.OptionArg.NONE,
            "Show Voices & Speech Settings tab",
            None,
        )
        self.add_main_option(
            "stt",
            0,
            GLib.OptionFlags.NONE,
            GLib.OptionArg.NONE,
            "Show Voice Recognition & Benchmark Settings tab",
            None,
        )

    def do_startup(self) -> None:
        Adw.Application.do_startup(self)
        self.ipc.start_subscription()

    def do_shutdown(self) -> None:
        self.ipc.stop()
        Adw.Application.do_shutdown(self)

    def do_activate(self) -> None:
        self._show_transcript()

    def do_command_line(self, command_line: Gio.ApplicationCommandLine) -> int:
        opts = command_line.get_options_dict()
        if opts.contains("models"):
            self._show_models()
        elif opts.contains("voices"):
            self._show_commands("voices")
        elif opts.contains("stt"):
            self._show_commands("stt")
        elif opts.contains("commands"):
            self._show_commands("registry")
        elif opts.contains("memories"):
            self._show_transcript("memories")
        elif opts.contains("profile"):
            self._show_transcript("profile")
        elif opts.contains("tasks"):
            self._show_transcript("tasks")
        else:
            self._show_transcript("transcript")
        return 0

    def _show_transcript(self, tab: str = "transcript") -> None:
        if self._transcript_win is None or not self._transcript_win.get_visible():
            self._transcript_win = TranscriptWindow(self, self.ipc, initial_tab=tab)
        else:
            self._transcript_win.select_tab(tab)
        self._transcript_win.present()

    def _show_models(self) -> None:
        parent = self._transcript_win if (self._transcript_win and self._transcript_win.get_visible()) else None
        if self._models_win is not None and self._models_win.get_visible():
            self._models_win.present()
            return
        self._models_win = ManageModelsWindow(self.ipc, parent=parent)
        self._models_win.set_application(self)
        self._models_win.present()

    def _show_commands(self, tab: str = "registry") -> None:
        parent = self._transcript_win if (self._transcript_win and self._transcript_win.get_visible()) else None
        if self._commands_win is not None and self._commands_win.get_visible():
            self._commands_win.select_tab(tab)
            self._commands_win.present()
            return
        self._commands_win = CommandsSettingsWindow(self.ipc, parent=parent, initial_tab=tab)
        self._commands_win.set_application(self)
        self._commands_win.present()


def main(argv: list[str] | None = None) -> int:
    app = CallieDesktopApp()
    return app.run(argv if argv is not None else sys.argv)


if __name__ == "__main__":
    raise SystemExit(main())

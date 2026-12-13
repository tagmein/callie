"""Live Input/Output Transcript Window for Callie."""

from __future__ import annotations

import datetime as dt
from typing import Any

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gdk, GLib, Gtk

from ..config import COMPANION_MODES
from ..memory import MEMORY_CATEGORIES, normalize_tags
from .commands_dialog import CommandsSettingsWindow
from .ipc import CallieIPCClient
from .models_modal import ManageModelsWindow


def _resolve_listen_mode(listen_mode: str, space_to_send: bool) -> str:
    mode = (listen_mode or "").strip().lower()
    if mode in ("live", "push_to_talk", "space_to_send"):
        return mode
    return "space_to_send" if space_to_send else "live"


def _resolve_companion_mode(mode: str) -> str:
    text = " ".join((mode or "").strip().lower().replace("-", " ").replace("_", " ").split())
    if text in {"helpful", "helpful mode"}:
        return "helpful"
    return "companion"


def decide_transcript_key_action(
    keyval: int,
    state_mask: int | Gdk.ModifierType,
    *,
    in_editable: bool,
    space_to_send: bool,
    call_state: str,
    processing_state: str,
    has_draft_or_partial: bool,
    commit_in_flight: bool = False,
    listen_mode: str = "",
    ptt_holding: bool = False,
) -> str | None:
    """Determine how TranscriptWindow should handle a key press.

    Returns 'commit', 'discard', 'ptt_start', 'ptt_cancel', 'unfocus_entry', 'consume', or None.
    """
    ctrl_alt_super = (
        int(Gdk.ModifierType.CONTROL_MASK)
        | int(Gdk.ModifierType.ALT_MASK)
        | int(Gdk.ModifierType.SUPER_MASK)
    )
    if int(state_mask) & ctrl_alt_super:
        return None

    if in_editable:
        if keyval == Gdk.KEY_Escape:
            return "unfocus_entry"
        return None

    mode = _resolve_listen_mode(listen_mode, space_to_send)
    if mode == "push_to_talk":
        if keyval in (Gdk.KEY_space, Gdk.KEY_KP_Space):
            if call_state == "connected" and processing_state == "idle":
                return "consume" if ptt_holding else "ptt_start"
            return None
        if keyval == Gdk.KEY_Escape and ptt_holding:
            return "ptt_cancel"
        return None

    if mode != "space_to_send":
        return None

    if keyval in (Gdk.KEY_space, Gdk.KEY_KP_Space):
        if call_state == "connected" and processing_state == "idle":
            return "consume" if commit_in_flight else "commit"
        return None

    if keyval == Gdk.KEY_Escape and has_draft_or_partial:
        return "discard"

    return None


def decide_transcript_key_release(
    keyval: int,
    state_mask: int | Gdk.ModifierType,
    *,
    in_editable: bool,
    space_to_send: bool,
    listen_mode: str = "",
    ptt_holding: bool = False,
) -> str | None:
    """Return 'ptt_stop' when a held Space key should end push-to-talk recording."""
    ctrl_alt_super = (
        int(Gdk.ModifierType.CONTROL_MASK)
        | int(Gdk.ModifierType.ALT_MASK)
        | int(Gdk.ModifierType.SUPER_MASK)
    )
    if int(state_mask) & ctrl_alt_super or in_editable:
        return None
    if _resolve_listen_mode(listen_mode, space_to_send) != "push_to_talk":
        return None
    if not ptt_holding or keyval not in (Gdk.KEY_space, Gdk.KEY_KP_Space):
        return None
    return "ptt_stop"


class TranscriptWindow(Adw.ApplicationWindow):
    """Live transcript viewer for user input audio, routing metadata, Callie TTS output, and memories."""

    def __init__(
        self,
        app: Adw.Application,
        ipc: CallieIPCClient,
        initial_tab: str = "transcript",
    ) -> None:
        super().__init__(
            application=app,
            title="Callie — Live Transcript",
            default_width=680,
            default_height=740,
        )
        self.ipc = ipc
        self._models: list[dict[str, Any]] = []
        self._active_model_id: str = ""
        self._syncing_controls = False
        self._call_state: str = "disconnected"
        self._processing_state: str = "idle"
        self._listen_mode: str = "live"
        self._companion_mode: str = "companion"
        self._space_to_send: bool = False
        self._space_down: bool = False
        self._ptt_holding: bool = False
        self._entry_widgets: dict[str, tuple[Gtk.Label, Gtk.Label, Gtk.Widget]] = {}
        self._pending_card: Gtk.Widget | None = None
        self._thinking_supported: bool = False
        self._pending_draft_text: str = ""
        self._partial_text: str = ""
        self._commit_in_flight: bool = False
        self._memories: list[dict[str, Any]] = []
        self._user_name: str = ""
        self._tasks: list[dict[str, Any]] = []
        self._memory_rows: list[Gtk.Widget] = []
        self._editing_memory_id: str | None = None
        self._memories_error: str = ""

        self._build_ui()
        self.select_tab(initial_tab)
        self.ipc.add_listener(self._on_ipc_event)
        self.connect("close-request", self._on_close)
        self.ipc.call_async({"cmd": "STATUS"}, self._on_status_reply)
        self.ipc.call_async({"cmd": "LIST_MEMORIES"}, self._on_memories_reply)
        self.ipc.call_async({"cmd": "GET_DESK"}, self._on_desk_reply)

    def _on_close(self, *_args) -> bool:
        self.ipc.remove_listener(self._on_ipc_event)
        return False

    def _build_ui(self) -> None:
        tv = Adw.ToolbarView()

        header = Adw.HeaderBar()
        self._title_widget = Adw.WindowTitle(
            title="Callie Live Transcript",
            subtitle="Connecting to daemon…",
        )
        header.set_title_widget(self._title_widget)

        models_btn = Gtk.Button(label="Models", tooltip_text="Manage Available Models")
        models_btn.connect("clicked", lambda *_: self.open_models_modal())
        header.pack_start(models_btn)

        voices_btn = Gtk.Button(label="Voices", tooltip_text="Voices & Speech Settings")
        voices_btn.connect("clicked", lambda *_: self.open_commands_dialog("voices"))
        header.pack_start(voices_btn)

        cmds_btn = Gtk.Button(icon_name="preferences-system-symbolic", tooltip_text="Commands, Pointers & Settings")
        cmds_btn.connect("clicked", lambda *_: self.open_commands_dialog("registry"))
        header.pack_end(cmds_btn)

        tv.add_top_bar(header)

        main_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)

        # --- Top Live Status Strip ---
        ctrl_bar = Gtk.Box(
            orientation=Gtk.Orientation.HORIZONTAL,
            spacing=10,
            margin_top=10,
            margin_bottom=10,
            margin_start=14,
            margin_end=14,
        )

        # Tri-state buttons: Connected / Sleep / Disconnected
        state_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, css_classes=["linked"])
        self._btn_connected = Gtk.ToggleButton(label="Connected")
        self._btn_sleep = Gtk.ToggleButton(label="Sleep", group=self._btn_connected)
        self._btn_disconnected = Gtk.ToggleButton(label="Disconnected", group=self._btn_connected)
        for btn in (self._btn_connected, self._btn_sleep, self._btn_disconnected):
            btn.set_focus_on_click(False)
        self._btn_connected.connect("toggled", lambda b: b.get_active() and self._set_state("connected"))
        self._btn_sleep.connect("toggled", lambda b: b.get_active() and self._set_state("sleep"))
        self._btn_disconnected.connect("toggled", lambda b: b.get_active() and self._set_state("disconnected"))
        state_box.append(self._btn_connected)
        state_box.append(self._btn_sleep)
        state_box.append(self._btn_disconnected)
        ctrl_bar.append(state_box)

        listen_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, css_classes=["linked"])
        self._btn_live = Gtk.ToggleButton(label="Live")
        self._btn_push_to_talk = Gtk.ToggleButton(label="Push to Talk", group=self._btn_live)
        self._btn_space_mode = Gtk.ToggleButton(label="Space to Send", group=self._btn_live)
        self._btn_live.set_tooltip_text("Send each phrase as soon as you finish speaking")
        self._btn_push_to_talk.set_tooltip_text(
            "Hold Space in this window to record. Only that audio is sent"
        )
        self._btn_space_mode.set_tooltip_text(
            "Keep listening, then press Space to send the draft. Esc clears it"
        )
        for btn in (self._btn_live, self._btn_push_to_talk, self._btn_space_mode):
            btn.set_focus_on_click(False)
        self._btn_live.connect("toggled", lambda b: b.get_active() and self._set_listen_mode("live"))
        self._btn_push_to_talk.connect(
            "toggled", lambda b: b.get_active() and self._set_listen_mode("push_to_talk")
        )
        self._btn_space_mode.connect(
            "toggled", lambda b: b.get_active() and self._set_listen_mode("space_to_send")
        )
        listen_box.append(self._btn_live)
        listen_box.append(self._btn_push_to_talk)
        listen_box.append(self._btn_space_mode)
        ctrl_bar.append(listen_box)

        self._btn_thinking = Gtk.ToggleButton(
            label="Thinking",
            tooltip_text="This model does not support thinking",
            sensitive=False,
        )
        self._btn_thinking.set_focus_on_click(False)
        self._btn_thinking.connect("toggled", self._on_thinking_toggled)
        ctrl_bar.append(self._btn_thinking)

        self._mode_dropdown = Gtk.DropDown.new_from_strings([label for _mode_id, label in COMPANION_MODES])
        self._mode_dropdown.set_tooltip_text(
            "Companion is the usual voice. Helpful answers what is clear and does not agree with a false claim."
        )
        self._mode_dropdown.connect("notify::selected", self._on_mode_dropdown_changed)
        ctrl_bar.append(self._mode_dropdown)

        # Mic input level meter
        self._level_bar = Gtk.LevelBar(
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            hexpand=True,
            valign=Gtk.Align.CENTER,
        )
        ctrl_bar.append(self._level_bar)

        # Live model switcher dropdown
        self._model_dropdown = Gtk.DropDown.new_from_strings(["Loading…"])
        self._model_dropdown.connect("notify::selected", self._on_dropdown_model_changed)
        ctrl_bar.append(self._model_dropdown)

        main_box.append(ctrl_bar)
        main_box.append(Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL))

        # --- View Switcher Tabs (Transcript | Memories) ---
        switcher_bar = Gtk.Box(
            orientation=Gtk.Orientation.HORIZONTAL,
            halign=Gtk.Align.CENTER,
            margin_top=6,
            margin_bottom=6,
            margin_start=14,
            margin_end=14,
        )
        self._stack = Adw.ViewStack(vexpand=True, hexpand=True)
        switcher = Adw.ViewSwitcher(stack=self._stack, policy=Adw.ViewSwitcherPolicy.WIDE)
        switcher_bar.append(switcher)
        main_box.append(switcher_bar)
        main_box.append(Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL))

        # --- Tab 1: Transcript Scroll Area ---
        self._scroll = Gtk.ScrolledWindow(vexpand=True, hexpand=True)
        self._feed_box = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL,
            spacing=10,
            margin_top=14,
            margin_bottom=14,
            margin_start=16,
            margin_end=16,
        )
        self._scroll.set_child(self._feed_box)
        self._stack.add_titled_with_icon(
            self._scroll, "transcript", "Transcript", "audio-input-microphone-symbolic"
        )

        # --- Tab 2: Persistent Memories ---
        mem_scroll = Gtk.ScrolledWindow(vexpand=True, hexpand=True)
        mem_box = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL,
            spacing=14,
            margin_top=14,
            margin_bottom=18,
            margin_start=16,
            margin_end=16,
        )
        mem_scroll.set_child(mem_box)

        self._mem_editor_group = Adw.PreferencesGroup(
            title="Add Memory",
            description="Save facts, preferences, or notes Callie can recall across conversations.",
        )
        mem_hdr_actions = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        mem_refresh_btn = Gtk.Button(icon_name="view-refresh-symbolic", tooltip_text="Refresh Memories")
        mem_refresh_btn.connect("clicked", lambda *_: self.refresh_memories())
        self._mem_clear_btn = Gtk.Button(label="Clear All", tooltip_text="Clear all stored memories")
        self._mem_clear_btn.add_css_class("destructive-action")
        self._mem_clear_btn.set_sensitive(False)
        self._mem_clear_btn.connect("clicked", self._on_clear_memories_clicked)
        mem_hdr_actions.append(mem_refresh_btn)
        mem_hdr_actions.append(self._mem_clear_btn)
        self._mem_editor_group.set_header_suffix(mem_hdr_actions)

        self._mem_content_entry = Adw.EntryRow(title="Memory Fact / Note")
        self._mem_content_entry.connect("entry-activated", self._on_save_memory_clicked)
        self._mem_editor_group.add(self._mem_content_entry)

        self._mem_category_row = Adw.ComboRow(title="Category")
        self._mem_category_row.set_model(Gtk.StringList.new(list(MEMORY_CATEGORIES)))
        self._mem_category_row.set_selected(0)
        self._mem_editor_group.add(self._mem_category_row)

        self._mem_tags_entry = Adw.EntryRow(title="Tags (comma-separated, optional)")
        self._mem_tags_entry.connect("entry-activated", self._on_save_memory_clicked)
        self._mem_editor_group.add(self._mem_tags_entry)

        self._mem_pin_switch = Adw.SwitchRow(
            title="Pin as Core Memory",
            subtitle="Keep this memory in Callie's active context across sessions.",
        )
        self._mem_editor_group.add(self._mem_pin_switch)
        mem_box.append(self._mem_editor_group)

        mem_btn_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8, halign=Gtk.Align.END)
        self._mem_cancel_edit_btn = Gtk.Button(label="Cancel Edit", visible=False)
        self._mem_cancel_edit_btn.connect("clicked", lambda *_: self._reset_memory_editor())
        self._mem_save_btn = Gtk.Button(label="Save Memory")
        self._mem_save_btn.add_css_class("suggested-action")
        self._mem_save_btn.connect("clicked", self._on_save_memory_clicked)
        mem_btn_box.append(self._mem_cancel_edit_btn)
        mem_btn_box.append(self._mem_save_btn)
        mem_box.append(mem_btn_box)

        self._mem_status_label = Gtk.Label(
            label="",
            xalign=0.0,
            wrap=True,
            css_classes=["caption", "dim-label"],
            visible=False,
        )
        mem_box.append(self._mem_status_label)

        filter_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self._mem_search_entry = Gtk.SearchEntry(
            placeholder_text="Search memories by text, tag, or ID…",
            hexpand=True,
        )
        self._mem_search_entry.connect("changed", lambda *_: self._render_memories())
        self._mem_filter_options = ["All Categories", "Pinned Only", *MEMORY_CATEGORIES]
        self._mem_filter_dropdown = Gtk.DropDown.new_from_strings(self._mem_filter_options)
        self._mem_filter_dropdown.connect("notify::selected", lambda *_: self._render_memories())
        filter_box.append(self._mem_search_entry)
        filter_box.append(self._mem_filter_dropdown)
        mem_box.append(filter_box)

        self._memories_list_group = Adw.PreferencesGroup(title="Stored Memories (0)")
        mem_box.append(self._memories_list_group)

        self._memories_page = self._stack.add_titled_with_icon(
            mem_scroll, "memories", "Memories", "user-bookmarks-symbolic"
        )
        self._build_profile_page()
        self._build_tasks_page()
        self._stack.connect("notify::visible-child-name", self._on_visible_tab_changed)
        main_box.append(self._stack)

        # --- Live Partial Speech Preview Banner ---
        self._partial_revealer = Gtk.Revealer(reveal_child=False)
        partial_box = Gtk.Box(
            orientation=Gtk.Orientation.HORIZONTAL,
            spacing=8,
            margin_top=6,
            margin_bottom=6,
            margin_start=16,
            margin_end=16,
        )
        partial_prefix = Gtk.Label(label="Listening:", css_classes=["caption", "dim-label"])
        self._partial_label = Gtk.Label(
            label="",
            xalign=0.0,
            wrap=True,
            hexpand=True,
            css_classes=["body"],
        )
        partial_box.append(partial_prefix)
        partial_box.append(self._partial_label)
        self._partial_revealer.set_child(partial_box)
        main_box.append(self._partial_revealer)

        # --- Pending Voice Draft Banner (Space-to-Send mode) ---
        self._draft_revealer = Gtk.Revealer(reveal_child=False)
        draft_card = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL,
            spacing=6,
            margin_top=6,
            margin_bottom=6,
            margin_start=14,
            margin_end=14,
            css_classes=["card"],
        )
        draft_inner = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL,
            spacing=4,
            margin_top=8,
            margin_bottom=8,
            margin_start=12,
            margin_end=12,
        )
        draft_hdr = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self._draft_status_label = Gtk.Label(
            label="Space-to-Send Mode — speak, then press Space to send",
            xalign=0.0,
            hexpand=True,
            css_classes=["caption", "accent"],
        )
        self._draft_discard_btn = Gtk.Button(label="Discard (Esc)", css_classes=["flat"])
        self._draft_discard_btn.set_focus_on_click(False)
        self._draft_discard_btn.connect("clicked", self._discard_voice_draft)
        self._draft_send_btn = Gtk.Button(label="Send (Space)", css_classes=["suggested-action"])
        self._draft_send_btn.set_focus_on_click(False)
        self._draft_send_btn.connect("clicked", self._commit_voice_draft)
        draft_hdr.append(self._draft_status_label)
        draft_hdr.append(self._draft_discard_btn)
        draft_hdr.append(self._draft_send_btn)

        self._draft_body_label = Gtk.Label(
            label="Waiting for voice input…",
            xalign=0.0,
            wrap=True,
            selectable=False,
            css_classes=["body"],
        )
        draft_inner.append(draft_hdr)
        draft_inner.append(self._draft_body_label)
        draft_card.append(draft_inner)
        self._draft_revealer.set_child(draft_card)
        main_box.append(self._draft_revealer)

        main_box.append(Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL))

        # --- Quick Text Input Bar ---
        input_bar = Gtk.Box(
            orientation=Gtk.Orientation.HORIZONTAL,
            spacing=8,
            margin_top=10,
            margin_bottom=10,
            margin_start=14,
            margin_end=14,
        )
        self._text_entry = Gtk.Entry(
            placeholder_text='Send command or query (e.g. "What\'s the time" or "buckaboo")…',
            hexpand=True,
        )
        self._text_entry.connect("activate", self._on_send_text)
        send_btn = Gtk.Button(label="Send")
        send_btn.add_css_class("suggested-action")
        send_btn.connect("clicked", self._on_send_text)
        clear_btn = Gtk.Button(icon_name="edit-clear-all-symbolic", tooltip_text="Clear Transcript Feed")
        clear_btn.connect("clicked", self._clear_feed)

        input_bar.append(self._text_entry)
        input_bar.append(send_btn)
        input_bar.append(clear_btn)
        main_box.append(input_bar)

        tv.set_content(main_box)
        self.set_content(tv)

        key_ctrl = Gtk.EventControllerKey()
        key_ctrl.set_propagation_phase(Gtk.PropagationPhase.CAPTURE)
        key_ctrl.connect("key-pressed", self._on_key_pressed)
        key_ctrl.connect("key-released", self._on_key_released)
        self.add_controller(key_ctrl)
        self.connect("notify::is-active", self._on_window_active)

    def open_models_modal(self) -> None:
        win = ManageModelsWindow(self.ipc, parent=self)
        win.present()

    def open_commands_dialog(self, tab: str = "registry") -> None:
        win = CommandsSettingsWindow(self.ipc, parent=self, initial_tab=tab)
        win.present()

    def _build_profile_page(self) -> None:
        scroll = Gtk.ScrolledWindow(vexpand=True, hexpand=True)
        box = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL,
            spacing=14,
            margin_top=14,
            margin_bottom=18,
            margin_start=16,
            margin_end=16,
        )
        scroll.set_child(box)
        group = Adw.PreferencesGroup(
            title="My Profile",
            description="Callie asks for this when you connect, until a name is saved.",
        )
        self._name_row = Adw.EntryRow(title="Your name")
        group.add(self._name_row)
        save = Gtk.Button(label="Save name")
        save.add_css_class("suggested-action")
        save.set_halign(Gtk.Align.START)
        save.connect("clicked", self._on_save_name)
        box.append(group)
        box.append(save)
        self._stack.add_titled_with_icon(scroll, "profile", "Profile", "avatar-default-symbolic")

    def _build_tasks_page(self) -> None:
        scroll = Gtk.ScrolledWindow(vexpand=True, hexpand=True)
        box = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL,
            spacing=14,
            margin_top=14,
            margin_bottom=18,
            margin_start=16,
            margin_end=16,
        )
        scroll.set_child(box)
        editor = Adw.PreferencesGroup(
            title="Add a task",
            description="You means the person in Profile. Callie means her. Any other name is someone else.",
        )
        self._task_title_row = Adw.EntryRow(title="Task")
        editor.add(self._task_title_row)
        self._task_who_row = Adw.ComboRow(title="For")
        self._task_who_row.set_model(Gtk.StringList.new(["You", "Callie", "Someone else"]))
        self._task_who_row.connect("notify::selected", self._on_task_who_changed)
        editor.add(self._task_who_row)
        self._task_other_row = Adw.EntryRow(title="Their name")
        self._task_other_row.set_visible(False)
        editor.add(self._task_other_row)
        add = Gtk.Button(label="Add task")
        add.add_css_class("suggested-action")
        add.set_halign(Gtk.Align.START)
        add.connect("clicked", self._on_add_task)
        box.append(editor)
        box.append(add)
        self._tasks_group = Adw.PreferencesGroup(title="Open tasks")
        self._task_rows: list[Gtk.Widget] = []
        box.append(self._tasks_group)
        self._tasks_page = self._stack.add_titled_with_icon(scroll, "tasks", "Tasks", "view-list-symbolic")

    def _on_task_who_changed(self, combo: Adw.ComboRow, _pspec: Any) -> None:
        self._task_other_row.set_visible(int(combo.get_selected()) == 2)

    def _on_save_name(self, *_args) -> None:
        name = self._name_row.get_text().strip()
        if not name:
            return
        self.ipc.call_async({"cmd": "SET_USER_NAME", "name": name}, self._on_desk_reply)

    def _task_assignee_from_form(self) -> str:
        who = int(self._task_who_row.get_selected())
        if who == 1:
            return "agent"
        if who == 2:
            return self._task_other_row.get_text().strip() or "user"
        return "user"

    def _on_add_task(self, *_args) -> None:
        title = self._task_title_row.get_text().strip()
        if not title:
            return
        self.ipc.call_async(
            {"cmd": "ADD_TASK", "title": title, "assignee": self._task_assignee_from_form()},
            self._on_task_added,
        )

    def _on_task_added(self, res: dict[str, Any]) -> None:
        if res.get("ok"):
            self._task_title_row.set_text("")
        self._on_desk_reply(res)

    def _on_desk_reply(self, res: dict[str, Any]) -> None:
        if res.get("ok") or isinstance(res.get("tasks"), list):
            self._apply_desk(res)

    def _apply_desk(self, data: dict[str, Any]) -> None:
        self._user_name = str(data.get("user_name") or "")
        self._tasks = list(data.get("tasks") or [])
        if hasattr(self, "_name_row") and not self._name_row.has_focus():
            self._name_row.set_text(self._user_name)
        self._render_tasks()

    def _render_tasks(self) -> None:
        if not hasattr(self, "_tasks_group"):
            return
        for row in self._task_rows:
            self._tasks_group.remove(row)
        self._task_rows.clear()
        open_tasks = [task for task in self._tasks if not task.get("done")]
        open_tasks.sort(key=lambda task: 0 if task.get("in_progress") else 1)
        done_tasks = [task for task in self._tasks if task.get("done")]
        self._tasks_group.set_title(f"Tasks ({len(open_tasks)} open)")
        if hasattr(self, "_tasks_page"):
            self._tasks_page.set_badge_number(len(open_tasks))
        if not self._tasks:
            empty = Adw.ActionRow(title="Nothing on the list")
            self._tasks_group.add(empty)
            self._task_rows.append(empty)
            return
        for task in [*open_tasks, *done_tasks]:
            task_id = str(task.get("id") or "")
            who = {"user": "You", "agent": "Me, Callie"}.get(str(task.get("assignee")), str(task.get("assignee") or ""))
            if task.get("in_progress") and not task.get("done"):
                who = f"{who} · In progress"
            row = Adw.ActionRow(title=str(task.get("title") or ""), subtitle=who)
            check = Gtk.CheckButton(active=bool(task.get("done")))
            check.connect("toggled", self._on_task_check, task_id)
            play = Gtk.Button(
                icon_name="media-playback-start-symbolic",
                css_classes=["flat"],
                tooltip_text="Send to Callie",
            )
            play.connect("clicked", self._on_play_task, task_id)
            delete = Gtk.Button(icon_name="user-trash-symbolic", css_classes=["flat"], tooltip_text="Delete task")
            delete.connect("clicked", self._on_delete_task, task_id)
            row.add_prefix(check)
            row.add_suffix(play)
            row.add_suffix(delete)
            self._tasks_group.add(row)
            self._task_rows.append(row)

    def _on_task_check(self, btn: Gtk.CheckButton, task_id: str) -> None:
        self.ipc.call_async(
            {"cmd": "UPDATE_TASK", "id": task_id, "done": bool(btn.get_active())},
            self._on_desk_reply,
        )

    def _on_play_task(self, _btn: Gtk.Button, task_id: str) -> None:
        self.ipc.call_async({"cmd": "START_TASK", "id": task_id}, self._on_desk_reply)

    def _on_delete_task(self, _btn: Gtk.Button, task_id: str) -> None:
        self.ipc.call_async({"cmd": "DELETE_TASK", "id": task_id}, self._on_desk_reply)

    def select_tab(self, tab: str) -> None:
        if tab in ("transcript", "memories", "profile", "tasks") and hasattr(self, "_stack"):
            self._stack.set_visible_child_name(tab)
            if tab == "memories":
                self.refresh_memories()
            elif tab in ("profile", "tasks"):
                self.refresh_desk()

    def refresh_memories(self) -> None:
        self.ipc.call_async({"cmd": "LIST_MEMORIES"}, self._on_memories_reply)

    def refresh_desk(self) -> None:
        self.ipc.call_async({"cmd": "GET_DESK"}, self._on_desk_reply)

    def _on_visible_tab_changed(self, stack: Adw.ViewStack, _pspec: Any) -> None:
        name = stack.get_visible_child_name()
        if name == "memories":
            self.refresh_memories()
        elif name in ("profile", "tasks"):
            self.refresh_desk()

    def _set_state(self, state: str) -> None:
        if self._syncing_controls:
            return
        self.ipc.call_async({"cmd": "SET_STATE", "state": state})

    def _set_listen_mode(self, mode: str) -> None:
        if self._syncing_controls or mode == self._listen_mode:
            return
        self.ipc.call_async({"cmd": "UPDATE_CONFIG", "patch": {"listen_mode": mode}})

    def _on_mode_dropdown_changed(self, dropdown: Gtk.DropDown, _pspec: Any) -> None:
        if self._syncing_controls:
            return
        idx = int(dropdown.get_selected())
        if idx < 0 or idx >= len(COMPANION_MODES):
            return
        mode = COMPANION_MODES[idx][0]
        if mode == self._companion_mode:
            return
        self._companion_mode = mode
        self.ipc.call_async({"cmd": "UPDATE_CONFIG", "patch": {"companion_mode": mode}})

    def _on_thinking_toggled(self, btn: Gtk.ToggleButton) -> None:
        if self._syncing_controls or not self._thinking_supported:
            return
        self.ipc.call_async({"cmd": "UPDATE_CONFIG", "patch": {"thinking_enabled": bool(btn.get_active())}})

    def _is_editable_focused(self) -> bool:
        focus = self.get_focus()
        if focus is None:
            return False
        if isinstance(focus, (Gtk.Editable, Gtk.TextView)):
            return True
        return focus.get_ancestor(Gtk.Editable) is not None or focus.get_ancestor(Gtk.TextView) is not None

    def _on_key_pressed(
        self,
        _controller: Gtk.EventControllerKey,
        keyval: int,
        _keycode: int,
        state: Gdk.ModifierType,
    ) -> bool:
        action = decide_transcript_key_action(
            keyval=keyval,
            state_mask=state,
            in_editable=self._is_editable_focused(),
            space_to_send=self._space_to_send,
            call_state=self._call_state,
            processing_state=self._processing_state,
            has_draft_or_partial=bool(self._pending_draft_text or self._partial_text),
            commit_in_flight=self._commit_in_flight,
            listen_mode=self._listen_mode,
            ptt_holding=self._space_down,
        )
        if action == "commit":
            self._commit_voice_draft()
            return True
        if action == "discard":
            self._discard_voice_draft()
            return True
        if action == "ptt_start":
            self._space_down = True
            self._update_draft_banner()
            self.ipc.call_async({"cmd": "PTT_BEGIN"}, self._on_ptt_begin_reply)
            return True
        if action == "ptt_cancel":
            self._space_down = False
            self._update_draft_banner()
            self.ipc.call_async({"cmd": "PTT_CANCEL"}, self._on_ptt_reply)
            return True
        if action == "unfocus_entry":
            self.set_focus(None)
            return True
        if action == "consume":
            return True
        return False

    def _on_key_released(
        self,
        _controller: Gtk.EventControllerKey,
        keyval: int,
        _keycode: int,
        state: Gdk.ModifierType,
    ) -> bool:
        action = decide_transcript_key_release(
            keyval,
            state,
            in_editable=self._is_editable_focused(),
            space_to_send=self._space_to_send,
            listen_mode=self._listen_mode,
            ptt_holding=self._space_down,
        )
        if action == "ptt_stop":
            self._space_down = False
            self._update_draft_banner()
            self.ipc.call_async({"cmd": "PTT_END"}, self._on_ptt_reply)
            return True
        return False

    def _on_window_active(self, *_args) -> None:
        if self.is_active() or not self._space_down:
            return
        self._space_down = False
        self._update_draft_banner()
        self.ipc.call_async({"cmd": "PTT_END"}, self._on_ptt_reply)

    def _on_ptt_begin_reply(self, res: dict[str, Any]) -> None:
        if not res.get("ok"):
            self._space_down = False
        self._on_ptt_reply(res)

    def _on_ptt_reply(self, res: dict[str, Any]) -> None:
        if res.get("status"):
            self._apply_status(res["status"])
        else:
            self._update_draft_banner()

    def _commit_voice_draft(self, *_args) -> None:
        if self._commit_in_flight:
            return
        if self._call_state != "connected" or self._processing_state != "idle":
            return
        self._commit_in_flight = True
        self._update_draft_banner()
        self.ipc.call_async({"cmd": "COMMIT_VOICE_DRAFT"}, self._on_commit_reply)

    def _on_commit_reply(self, res: dict[str, Any]) -> None:
        self._commit_in_flight = False
        if res.get("status"):
            self._apply_status(res["status"])
        else:
            self._update_draft_banner()

    def _discard_voice_draft(self, *_args) -> None:
        self._pending_draft_text = ""
        self._partial_text = ""
        self._partial_label.set_text("")
        self._partial_revealer.set_reveal_child(False)
        self._update_draft_banner()
        self.ipc.call_async({"cmd": "DISCARD_VOICE_DRAFT"}, self._on_discard_reply)

    def _on_discard_reply(self, res: dict[str, Any]) -> None:
        if res.get("status"):
            self._apply_status(res["status"])

    def _sync_listen_buttons(self) -> None:
        if self._listen_mode == "push_to_talk":
            self._btn_push_to_talk.set_active(True)
        elif self._listen_mode == "space_to_send":
            self._btn_space_mode.set_active(True)
        else:
            self._btn_live.set_active(True)

    def _sync_mode_dropdown(self) -> None:
        selected = 0
        for idx, (mode_id, _label) in enumerate(COMPANION_MODES):
            if mode_id == self._companion_mode:
                selected = idx
                break
        self._mode_dropdown.set_selected(selected)

    def _update_draft_banner(self) -> None:
        combined = " ".join(p for p in (self._pending_draft_text, self._partial_text) if p).strip()
        ptt = self._listen_mode == "push_to_talk"
        holding = self._space_down or self._ptt_holding
        show_draft = (self._space_to_send and self._call_state == "connected") or bool(self._pending_draft_text)
        show_ptt = ptt and (self._call_state == "connected" or holding)
        if show_ptt:
            self._partial_revealer.set_reveal_child(False)
            self._draft_revealer.set_reveal_child(True)
            self._draft_send_btn.set_visible(False)
            self._draft_discard_btn.set_visible(False)
            if holding:
                self._draft_status_label.set_text("Push to Talk — recording")
                self._draft_body_label.set_text("Release Space to send this audio. Esc cancels.")
            else:
                self._draft_status_label.set_text("Push to Talk")
                self._draft_body_label.set_text("Hold Space to record. Only the audio while Space is held is sent.")
            return
        self._draft_send_btn.set_visible(True)
        self._draft_discard_btn.set_visible(True)
        if show_draft:
            self._partial_revealer.set_reveal_child(False)
            self._draft_revealer.set_reveal_child(True)
            if self._commit_in_flight:
                self._draft_status_label.set_text("Sending voice draft…")
                self._draft_body_label.set_text(combined or "Flushing spoken audio…")
            elif combined:
                self._draft_status_label.set_text("Voice Draft — press Space to send, Esc to clear")
                self._draft_body_label.set_text(combined)
            else:
                self._draft_status_label.set_text("Space-to-Send Mode — speak, then press Space to send")
                self._draft_body_label.set_text("Waiting for voice input…")
            can_send = (
                self._call_state == "connected"
                and self._processing_state == "idle"
                and not self._commit_in_flight
            )
            self._draft_send_btn.set_sensitive(can_send)
            self._draft_discard_btn.set_sensitive(bool(combined) and not self._commit_in_flight)
        else:
            self._draft_revealer.set_reveal_child(False)
            if self._partial_text:
                self._partial_label.set_text(self._partial_text)
                self._partial_revealer.set_reveal_child(True)
            else:
                self._partial_label.set_text("")
                self._partial_revealer.set_reveal_child(False)

    def _on_dropdown_model_changed(self, dropdown: Gtk.DropDown, _pspec) -> None:
        if self._syncing_controls:
            return
        idx = dropdown.get_selected()
        if 0 <= idx < len(self._models):
            chosen_id = self._models[idx]["id"]
            if chosen_id != self._active_model_id:
                self.ipc.call_async({"cmd": "SET_MODEL", "model_id": chosen_id})

    def _on_send_text(self, *_args) -> None:
        txt = self._text_entry.get_text().strip()
        if not txt:
            return
        self._text_entry.set_text("")
        self.ipc.call_async({"cmd": "SEND_TEXT", "text": txt, "bypass_wake": True, "speak": True})

    def _clear_feed(self, *_args) -> None:
        self._entry_widgets.clear()
        self._pending_card = None
        child = self._feed_box.get_first_child()
        while child is not None:
            nxt = child.get_next_sibling()
            self._feed_box.remove(child)
            child = nxt

    def _on_status_reply(self, res: dict[str, Any]) -> None:
        if res.get("status"):
            self._apply_status(res["status"])
        if isinstance(res.get("memories"), list):
            self._memories_error = ""
            self._apply_memories(res["memories"])
        if isinstance(res.get("history"), list):
            self._clear_feed()
            for item in res["history"]:
                self._append_entry(
                    role=item.get("role", "input"),
                    text=item.get("text", ""),
                    meta=item.get("meta", ""),
                    timestamp=item.get("timestamp", ""),
                    entry_id=str(item.get("id") or ""),
                    pending=bool(item.get("pending")),
                )

    def _on_ipc_event(self, evt: dict[str, Any]) -> None:
        ev = evt.get("event")
        data = evt.get("data") or {}

        if ev == "offline":
            self._title_widget.set_subtitle("callied offline — waiting to reconnect…")
            return
        if ev == "status":
            self._apply_status(data)
        elif ev == "config_updated":
            if "listen_mode" in data or "space_to_send" in data or "companion_mode" in data:
                if "listen_mode" in data or "space_to_send" in data:
                    self._listen_mode = _resolve_listen_mode(
                        str(data.get("listen_mode") or ""),
                        bool(data.get("space_to_send", False)),
                    )
                    self._space_to_send = self._listen_mode == "space_to_send"
                if "companion_mode" in data:
                    self._companion_mode = _resolve_companion_mode(str(data.get("companion_mode") or ""))
                self._syncing_controls = True
                try:
                    if "listen_mode" in data or "space_to_send" in data:
                        self._sync_listen_buttons()
                    if "companion_mode" in data:
                        self._sync_mode_dropdown()
                finally:
                    self._syncing_controls = False
                self._update_draft_banner()
        elif ev == "mic_level":
            self._level_bar.set_value(float(data.get("level", 0.0)))
        elif ev == "transcript_partial":
            self._partial_text = str(data.get("text", "")).strip()
            self._update_draft_banner()
        elif ev == "voice_draft":
            self._pending_draft_text = str(data.get("text", "")).strip()
            self._partial_text = ""
            self._update_draft_banner()
        elif ev == "transcript_input":
            self._partial_text = ""
            self._update_draft_banner()
            self._append_entry(
                role="input",
                text=str(data.get("text", "")),
                meta=str(data.get("meta", "Input Audio")),
                timestamp=str(data.get("timestamp", "")),
                entry_id=str(data.get("id") or ""),
            )
        elif ev == "transcript_tool":
            self._append_entry(
                role="tool",
                text=str(data.get("text", "")),
                meta=str(data.get("meta", "Tool Call")),
                timestamp=str(data.get("timestamp", "")),
                entry_id=str(data.get("id") or ""),
            )
        elif ev == "transcript_output":
            self._append_entry(
                role="output",
                text=str(data.get("text", "")),
                meta=str(data.get("meta", "Output Audio (TTS)")),
                timestamp=str(data.get("timestamp", "")),
                entry_id=str(data.get("id") or ""),
                pending=bool(data.get("pending")),
                replaces=str(data.get("replaces") or ""),
            )
        elif ev == "desk_updated":
            self._apply_desk(data)
        elif ev == "memories_updated":
            if isinstance(data.get("memories"), list):
                self._memories_error = ""
                self._apply_memories(data["memories"])
            else:
                self.refresh_memories()

    def _apply_status(self, st: dict[str, Any]) -> None:
        state = st.get("call_state", "disconnected")
        proc = st.get("processing_state", "idle")
        rem = st.get("sleep_remaining_sec")
        active_label = st.get("active_model_label") or st.get("active_model_id") or ""
        self._listen_mode = _resolve_listen_mode(
            str(st.get("listen_mode") or ""),
            bool(st.get("space_to_send", False)),
        )
        self._companion_mode = _resolve_companion_mode(str(st.get("companion_mode") or ""))
        space_to_send = self._listen_mode == "space_to_send"
        ptt = self._listen_mode == "push_to_talk"
        pending_draft = str(st.get("pending_voice_draft", "")).strip()

        self._call_state = state
        self._processing_state = proc
        self._space_to_send = space_to_send
        self._ptt_holding = bool(st.get("ptt_holding", False))
        self._pending_draft_text = pending_draft

        if state == "connected":
            if proc == "thinking":
                extra = " · Thinking…"
            elif proc == "speaking":
                extra = " · Speaking"
            elif proc != "idle":
                extra = f" · {proc}"
            elif self._ptt_holding or self._space_down:
                extra = " · Push to Talk · recording"
            elif pending_draft:
                extra = " · Draft ready (press Space)"
            elif ptt:
                extra = (
                    f" · Push to Talk · sleep in {int(rem)}s"
                    if isinstance(rem, (int, float))
                    else " · Push to Talk"
                )
            elif space_to_send:
                extra = (
                    f" · Space-to-Send · sleep in {int(rem)}s"
                    if isinstance(rem, (int, float))
                    else " · Space-to-Send"
                )
            elif isinstance(rem, (int, float)):
                extra = f" · sleep in {int(rem)}s"
            else:
                extra = ""
            helpful = " · Helpful" if self._companion_mode == "helpful" else ""
            self._title_widget.set_subtitle(f"Connected{extra}{helpful} · {active_label}")
        elif state == "sleep":
            mode_tag = " · Push to Talk" if ptt else (" · Space-to-Send" if space_to_send else "")
            helpful = " · Helpful" if self._companion_mode == "helpful" else ""
            self._title_widget.set_subtitle(f'Sleep (say "Callie" or "Kaly"){mode_tag}{helpful} · {active_label}')
        else:
            mode_tag = " · Push to Talk" if ptt else (" · Space-to-Send" if space_to_send else "")
            helpful = " · Helpful" if self._companion_mode == "helpful" else ""
            self._title_widget.set_subtitle(f"Disconnected{mode_tag}{helpful} · {active_label}")

        self._syncing_controls = True
        try:
            if state == "connected":
                self._btn_connected.set_active(True)
            elif state == "sleep":
                self._btn_sleep.set_active(True)
            else:
                self._btn_disconnected.set_active(True)

            self._sync_listen_buttons()
            self._sync_mode_dropdown()

            supported = bool(st.get("thinking_supported", False))
            thinking_on = bool(st.get("thinking_enabled", False)) and supported
            self._thinking_supported = supported
            self._btn_thinking.set_sensitive(supported)
            self._btn_thinking.set_tooltip_text(
                "Reason before answering" if supported else "This model does not support thinking"
            )
            self._btn_thinking.set_active(thinking_on)

            models = st.get("models") or []
            active_id = st.get("active_model_id", "")
            old_ids = [m["id"] for m in self._models]
            new_ids = [m["id"] for m in models]
            if old_ids != new_ids:
                self._models = models
                labels = [m.get("label") or m.get("model_name") or m["id"] for m in models] or ["No models"]
                self._model_dropdown.set_model(Gtk.StringList.new(labels))
            self._active_model_id = active_id
            for idx, m in enumerate(self._models):
                if m["id"] == active_id:
                    self._model_dropdown.set_selected(idx)
                    break
        finally:
            self._syncing_controls = False

        self._update_draft_banner()

    def _append_entry(
        self,
        role: str,
        text: str,
        meta: str = "",
        timestamp: str = "",
        entry_id: str = "",
        pending: bool = False,
        replaces: str = "",
    ) -> None:
        if replaces and replaces in self._entry_widgets:
            meta_lbl, body_lbl, _card = self._entry_widgets[replaces]
            body_lbl.set_text(text or "…")
            meta_lbl.set_label(f"{meta} · {timestamp}" if meta and timestamp else (meta or timestamp))
            if pending:
                body_lbl.add_css_class("dim-label")
            else:
                body_lbl.remove_css_class("dim-label")
                self._pending_card = None
            return
        if entry_id and entry_id in self._entry_widgets:
            return
        if not text:
            return
        ts = timestamp or dt.datetime.now().strftime("%H:%M:%S")
        card = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL,
            spacing=4,
            margin_top=2,
            margin_bottom=2,
            css_classes=["card"],
        )
        inner = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL,
            spacing=4,
            margin_top=10,
            margin_bottom=10,
            margin_start=12,
            margin_end=12,
        )

        hdr = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        if role == "input":
            who = "You (Input Audio)"
        elif role == "tool":
            who = "Callie Tool Call"
        else:
            who = "Callie (Output Audio)"
        who_lbl = Gtk.Label(
            label=who,
            xalign=0.0,
            css_classes=["heading"],
        )
        if role == "output":
            who_lbl.add_css_class("accent")
        elif role == "tool":
            who_lbl.add_css_class("success")
        meta_lbl = Gtk.Label(
            label=f"{meta} · {ts}" if meta else ts,
            xalign=1.0,
            hexpand=True,
            css_classes=["caption", "dim-label"],
        )
        hdr.append(who_lbl)
        hdr.append(meta_lbl)

        body = Gtk.Label(
            label=text,
            xalign=0.0,
            wrap=True,
            selectable=True,
            css_classes=["body"],
        )
        inner.append(hdr)
        inner.append(body)
        card.append(inner)
        self._feed_box.append(card)
        if pending:
            body.add_css_class("dim-label")
            self._pending_card = card
        if entry_id:
            self._entry_widgets[entry_id] = (meta_lbl, body, card)
        if role == "tool" and self._pending_card is not None and card is not self._pending_card:
            self._feed_box.reorder_child_after(self._pending_card, card)

        GLib.idle_add(self._scroll_to_bottom)

    def _scroll_to_bottom(self) -> bool:
        adj = self._scroll.get_vadjustment()
        adj.set_value(max(0.0, adj.get_upper() - adj.get_page_size()))
        return False

    # ------------------------------------------------------------------
    # Memories Tab Management
    # ------------------------------------------------------------------

    def _set_mem_status(self, text: str) -> None:
        cleaned = text.strip()
        self._mem_status_label.set_text(cleaned)
        self._mem_status_label.set_visible(bool(cleaned))

    def _reset_memory_editor(self) -> None:
        self._editing_memory_id = None
        self._mem_editor_group.set_title("Add Memory")
        self._mem_save_btn.set_label("Save Memory")
        self._mem_cancel_edit_btn.set_visible(False)
        self._mem_content_entry.set_text("")
        self._mem_category_row.set_selected(0)
        self._mem_tags_entry.set_text("")
        self._mem_pin_switch.set_active(False)

    def _start_edit_memory(self, mem: dict[str, Any]) -> None:
        self._editing_memory_id = mem.get("id")
        self._mem_editor_group.set_title(f"Edit Memory ({self._editing_memory_id})")
        self._mem_save_btn.set_label("Update Memory")
        self._mem_cancel_edit_btn.set_visible(True)
        self._mem_content_entry.set_text(str(mem.get("content") or ""))
        cat = str(mem.get("category") or "general")
        idx = MEMORY_CATEGORIES.index(cat) if cat in MEMORY_CATEGORIES else 0
        self._mem_category_row.set_selected(idx)
        self._mem_tags_entry.set_text(", ".join(mem.get("tags") or []))
        self._mem_pin_switch.set_active(bool(mem.get("pinned", False)))
        self._set_mem_status(f"Editing {self._editing_memory_id}.")
        self._mem_content_entry.grab_focus()

    def _on_save_memory_clicked(self, *_args) -> None:
        content = self._mem_content_entry.get_text().strip()
        if not content:
            self._set_mem_status("Enter a fact or note before saving.")
            return
        cat_idx = self._mem_category_row.get_selected()
        category = (
            MEMORY_CATEGORIES[cat_idx]
            if 0 <= cat_idx < len(MEMORY_CATEGORIES)
            else "general"
        )
        tags = normalize_tags(self._mem_tags_entry.get_text())
        pinned = bool(self._mem_pin_switch.get_active())

        if self._editing_memory_id:
            payload = {
                "cmd": "UPDATE_MEMORY",
                "memory_id": self._editing_memory_id,
                "content": content,
                "category": category,
                "tags": tags,
                "pinned": pinned,
            }
        else:
            payload = {
                "cmd": "SAVE_MEMORY",
                "content": content,
                "category": category,
                "tags": tags,
                "pinned": pinned,
                "source": "manual",
            }
        self._mem_save_btn.set_sensitive(False)
        self.ipc.call_async(payload, self._on_memory_mutated)

    def _on_memory_mutated(self, res: dict[str, Any]) -> None:
        self._mem_save_btn.set_sensitive(True)
        if not res.get("ok"):
            self._set_mem_status(f"Memory update failed: {res.get('error', 'unknown error')}")
            return
        self._memories_error = ""
        if isinstance(res.get("memories"), list):
            self._apply_memories(res["memories"])
        else:
            self.refresh_memories()
        if self._editing_memory_id:
            self._set_mem_status(f"Updated memory {self._editing_memory_id}.")
        elif res.get("deduplicated"):
            self._set_mem_status("Merged with existing matching memory.")
        elif res.get("memory"):
            self._set_mem_status(f"Saved memory {res['memory'].get('id', '')}.")
        elif "deleted_count" in res:
            cnt = int(res.get("deleted_count", 0))
            self._set_mem_status(f"Cleared {cnt} memor" + ("y." if cnt == 1 else "ies."))
        else:
            self._set_mem_status("")
        self._reset_memory_editor()

    def _toggle_pin_memory(self, memory_id: str, pinned: bool) -> None:
        self.ipc.call_async(
            {"cmd": "UPDATE_MEMORY", "memory_id": memory_id, "pinned": pinned},
            self._on_memory_mutated,
        )

    def _delete_memory(self, memory_id: str) -> None:
        if self._editing_memory_id == memory_id:
            self._reset_memory_editor()
        self.ipc.call_async(
            {"cmd": "DELETE_MEMORY", "memory_id": memory_id},
            lambda res: self._on_delete_reply(memory_id, res),
        )

    def _on_delete_reply(self, memory_id: str, res: dict[str, Any]) -> None:
        if not res.get("ok"):
            self._set_mem_status(f"Could not delete {memory_id}: {res.get('error', 'not found')}")
            return
        self._memories_error = ""
        if isinstance(res.get("memories"), list):
            self._apply_memories(res["memories"])
        else:
            self.refresh_memories()
        self._set_mem_status(f"Deleted memory {memory_id}.")

    def _on_clear_memories_clicked(self, *_args) -> None:
        if not self._memories:
            return
        dialog = Adw.AlertDialog(
            heading="Clear All Saved Memories?",
            body=f"This will permanently delete all {len(self._memories)} stored memories.",
        )
        dialog.add_response("cancel", "Cancel")
        dialog.add_response("clear", "Clear All")
        dialog.set_response_appearance("clear", Adw.ResponseAppearance.DESTRUCTIVE)
        dialog.set_default_response("cancel")
        dialog.set_close_response("cancel")
        dialog.choose(self, None, self._on_clear_dialog_response)

    def _on_clear_dialog_response(self, dialog: Adw.AlertDialog, result: Any) -> None:
        if dialog.choose_finish(result) == "clear":
            self._reset_memory_editor()
            self.ipc.call_async({"cmd": "CLEAR_MEMORIES"}, self._on_memory_mutated)

    def _on_memories_reply(self, res: dict[str, Any]) -> None:
        if not res.get("ok"):
            err = str(res.get("error") or "Failed to load memories.")
            if "Unknown command" in err:
                self._memories_error = (
                    "Running callied daemon needs a restart to enable memory RPCs "
                    "(systemctl --user restart callied.service)."
                )
            else:
                self._memories_error = err
            self._render_memories()
            return
        self._memories_error = ""
        self._apply_memories(res.get("memories") or [])

    def _apply_memories(self, memories: list[dict[str, Any]]) -> None:
        self._memories = list(memories)
        self._render_memories()

    def _render_memories(self) -> None:
        for row in self._memory_rows:
            self._memories_list_group.remove(row)
        self._memory_rows.clear()

        total = len(self._memories)
        self._mem_clear_btn.set_sensitive(total > 0)
        self._memories_page.set_badge_number(total)

        if self._memories_error:
            self._memories_list_group.set_title("Stored Memories")
            err_row = Adw.ActionRow()
            err_row.set_use_markup(False)
            err_row.set_title("Unable to load memories from daemon")
            err_row.set_subtitle(self._memories_error)
            self._memories_list_group.add(err_row)
            self._memory_rows.append(err_row)
            return

        q = self._mem_search_entry.get_text().strip().lower()
        f_idx = self._mem_filter_dropdown.get_selected()
        f_val = (
            self._mem_filter_options[f_idx]
            if 0 <= f_idx < len(self._mem_filter_options)
            else "All Categories"
        )

        filtered: list[dict[str, Any]] = []
        for mem in self._memories:
            if f_val == "Pinned Only" and not bool(mem.get("pinned")):
                continue
            if f_val not in ("All Categories", "Pinned Only") and mem.get("category") != f_val:
                continue
            if q:
                haystack = " ".join([
                    str(mem.get("id") or ""),
                    str(mem.get("content") or ""),
                    str(mem.get("category") or ""),
                    " ".join(mem.get("tags") or []),
                ]).lower()
                if q not in haystack:
                    continue
            filtered.append(mem)

        if len(filtered) == total:
            self._memories_list_group.set_title(f"Stored Memories ({total})")
        else:
            self._memories_list_group.set_title(f"Matching Memories ({len(filtered)} of {total})")

        if not self._memories:
            empty = Adw.ActionRow()
            empty.set_use_markup(False)
            empty.set_title("No memories saved yet")
            empty.set_subtitle('Say e.g. "Callie, remember that I prefer black coffee" or add a memory above.')
            self._memories_list_group.add(empty)
            self._memory_rows.append(empty)
            return

        if not filtered:
            empty = Adw.ActionRow()
            empty.set_use_markup(False)
            empty.set_title("No memories match your filter")
            empty.set_subtitle("Clear the search query or choose All Categories to view all saved memories.")
            self._memories_list_group.add(empty)
            self._memory_rows.append(empty)
            return

        for mem in filtered:
            mem_id = str(mem.get("id") or "")
            is_pinned = bool(mem.get("pinned", False))
            sub_parts: list[str] = []
            if is_pinned:
                sub_parts.append("PINNED")
            sub_parts.append(f"#{mem_id}")
            sub_parts.append(str(mem.get("category") or "general"))
            tags = mem.get("tags") or []
            if tags:
                sub_parts.append("tags: " + ", ".join(tags))
            ts = float(mem.get("updated_at") or mem.get("created_at") or 0.0)
            if ts > 0:
                sub_parts.append(dt.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M"))
            acc = int(mem.get("access_count") or 0)
            if acc > 0:
                sub_parts.append(f"recalled {acc}x")

            row = Adw.ActionRow()
            row.set_use_markup(False)
            row.set_title(str(mem.get("content") or ""))
            row.set_subtitle(" · ".join(sub_parts))
            row.set_title_lines(0)

            pin_btn = Gtk.Button(
                icon_name="starred-symbolic" if is_pinned else "non-starred-symbolic",
                valign=Gtk.Align.CENTER,
                tooltip_text="Unpin Core Memory" if is_pinned else "Pin as Core Memory",
            )
            if is_pinned:
                pin_btn.add_css_class("accent")
            pin_btn.connect(
                "clicked",
                lambda _b, mid=mem_id, target=(not is_pinned): self._toggle_pin_memory(mid, target),
            )
            row.add_suffix(pin_btn)

            edit_btn = Gtk.Button(
                icon_name="document-edit-symbolic",
                valign=Gtk.Align.CENTER,
                tooltip_text="Edit Memory",
            )
            edit_btn.connect("clicked", lambda _b, item=mem: self._start_edit_memory(item))
            row.add_suffix(edit_btn)

            del_btn = Gtk.Button(
                icon_name="user-trash-symbolic",
                valign=Gtk.Align.CENTER,
                tooltip_text="Delete Memory",
            )
            del_btn.connect("clicked", lambda _b, mid=mem_id: self._delete_memory(mid))
            row.add_suffix(del_btn)

            self._memories_list_group.add(row)
            self._memory_rows.append(row)

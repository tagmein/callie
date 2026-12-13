"""Commands, Voice Pointers, Voices & Speech, Voice Recognition, and Settings window for Callie."""

from __future__ import annotations

from typing import Any

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gtk

from ..config import COMPANION_MODES
from ..stt_benchmark import BENCHMARK_PROMPTS, STT_PRESETS, detect_matching_preset
from .ipc import CallieIPCClient


class CommandsSettingsWindow(Adw.Window):
    """Inspect/delete pointers & commands, tune neural voices, calibrate STT/VAD, and run benchmarks."""

    def __init__(
        self,
        ipc: CallieIPCClient,
        parent: Gtk.Window | None = None,
        initial_tab: str = "registry",
    ) -> None:
        super().__init__(
            title="Callie Settings, Voices & Commands",
            default_width=840,
            default_height=740,
        )
        self.ipc = ipc
        if parent is not None:
            self.set_transient_for(parent)
            self.set_modal(True)

        self._updating_ui = False
        self._pointer_rows: list[Gtk.Widget] = []
        self._user_cmd_rows: list[Gtk.Widget] = []
        self._builtin_rows: list[Gtk.Widget] = []
        self._installed_voice_rows: list[Gtk.Widget] = []
        self._catalog_voice_rows: list[Gtk.Widget] = []
        self._voices_data: list[dict[str, Any]] = []
        self._active_voice_id: str = ""

        # Voice recognition & benchmark state
        self._bench_session: dict[str, dict[str, Any]] = {}
        self._bench_recording_step: str | None = None
        self._bench_running: bool = False
        self._calibrating: bool = False
        self._bench_prompt_widgets: dict[str, tuple[Adw.ActionRow, Gtk.Button, dict[str, Any]]] = {}
        self._bench_result_rows: list[Gtk.Widget] = []
        self._last_report: dict[str, Any] | None = None

        self._build_ui()
        self.select_tab(initial_tab)
        self.ipc.add_listener(self._on_ipc_event)
        self.connect("close-request", self._on_close)
        self.refresh()

    def select_tab(self, tab: str) -> None:
        if tab in ("registry", "voices", "stt", "settings"):
            self._stack.set_visible_child_name(tab)

    def _on_close(self, *_args) -> bool:
        self.ipc.remove_listener(self._on_ipc_event)
        return False

    def _build_ui(self) -> None:
        tv = Adw.ToolbarView()
        header = Adw.HeaderBar()
        self._stack = Adw.ViewStack()
        switcher = Adw.ViewSwitcher(stack=self._stack, policy=Adw.ViewSwitcherPolicy.WIDE)
        header.set_title_widget(switcher)
        tv.add_top_bar(header)

        # --- Tab 1: Voices & Speech ---
        voice_scroll = Gtk.ScrolledWindow(vexpand=True, hexpand=True)
        voice_box = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL,
            spacing=16,
            margin_top=16,
            margin_bottom=20,
            margin_start=16,
            margin_end=16,
        )
        voice_scroll.set_child(voice_box)

        voice_params_group = Adw.PreferencesGroup(
            title="Voice Parameters",
            description="Adjust Piper neural synthesis prosody, cadence, speed, and volume in real time.",
        )

        action_hdr = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        test_btn = Gtk.Button(label="Test Voice")
        test_btn.add_css_class("suggested-action")
        test_btn.connect("clicked", lambda *_: self.ipc.call_async({"cmd": "PREVIEW_VOICE"}))
        reset_btn = Gtk.Button(label="Reset Defaults")
        reset_btn.connect("clicked", self._on_reset_voice_defaults)
        action_hdr.append(test_btn)
        action_hdr.append(reset_btn)
        voice_params_group.set_header_suffix(action_hdr)

        self._speed_spin = Adw.SpinRow.new_with_range(0.50, 2.00, 0.05)
        self._speed_spin.set_digits(2)
        self._speed_spin.set_title("Speaking Speed (0.50x – 2.00x)")
        self._speed_spin.set_subtitle("Higher values speak faster; 1.00x is natural baseline cadence.")
        self._speed_spin.connect("notify::value", self._on_setting_changed)
        voice_params_group.add(self._speed_spin)

        self._volume_spin = Adw.SpinRow.new_with_range(0, 150, 5)
        self._volume_spin.set_title("Voice Volume (0% – 150%)")
        self._volume_spin.set_subtitle("Output gain applied to spoken TTS audio.")
        self._volume_spin.connect("notify::value", self._on_setting_changed)
        voice_params_group.add(self._volume_spin)

        self._noise_scale_spin = Adw.SpinRow.new_with_range(0.00, 1.00, 0.05)
        self._noise_scale_spin.set_digits(2)
        self._noise_scale_spin.set_title("Expressiveness &amp; Inflection (0.00 – 1.00)")
        self._noise_scale_spin.set_subtitle("Lower is calmer and steadier; higher adds richer vocal inflection (default: 0.67).")
        self._noise_scale_spin.connect("notify::value", self._on_setting_changed)
        voice_params_group.add(self._noise_scale_spin)

        self._noise_w_spin = Adw.SpinRow.new_with_range(0.00, 1.00, 0.05)
        self._noise_w_spin.set_digits(2)
        self._noise_w_spin.set_title("Rhythm &amp; Cadence Naturalness (0.00 – 1.00)")
        self._noise_w_spin.set_subtitle("Phoneme timing variation across words (default: 0.80).")
        self._noise_w_spin.connect("notify::value", self._on_setting_changed)
        voice_params_group.add(self._noise_w_spin)

        self._pause_spin = Adw.SpinRow.new_with_range(0.00, 1.50, 0.05)
        self._pause_spin.set_digits(2)
        self._pause_spin.set_title("Sentence Pause (seconds)")
        self._pause_spin.set_subtitle("Silence inserted between sentences (default: 0.22s).")
        self._pause_spin.connect("notify::value", self._on_setting_changed)
        voice_params_group.add(self._pause_spin)

        voice_box.append(voice_params_group)

        self._installed_voices_group = Adw.PreferencesGroup(
            title="Installed Voices",
            description="Local neural Piper voices (CPU ONNX) plus system Speech Dispatcher fallback.",
        )
        voice_box.append(self._installed_voices_group)

        self._catalog_voices_group = Adw.PreferencesGroup(
            title="Download More Neural Voices",
            description="One-click install additional voices from the Piper neural voice library.",
        )
        voice_box.append(self._catalog_voices_group)

        self._voice_dl_status = Gtk.Label(
            label="",
            xalign=0.0,
            wrap=True,
            css_classes=["dim-label"],
        )
        voice_box.append(self._voice_dl_status)

        self._stack.add_titled_with_icon(voice_scroll, "voices", "Voices & Speech", "audio-speakers-symbolic")

        # --- Tab 2: Voice Recognition & Sentence Benchmark ---
        self._build_stt_tab()

        # --- Tab 3: Pointers & Commands ---
        reg_scroll = Gtk.ScrolledWindow(vexpand=True, hexpand=True)
        reg_box = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL,
            spacing=16,
            margin_top=16,
            margin_bottom=20,
            margin_start=16,
            margin_end=16,
        )
        reg_scroll.set_child(reg_box)

        self._pointers_group = Adw.PreferencesGroup(
            title="Voice Trigger Pointers",
            description='Created dynamically by saying e.g. "Tell me the time when I say buckaboo".',
        )
        reg_box.append(self._pointers_group)

        self._user_cmds_group = Adw.PreferencesGroup(
            title="User-Created Commands",
            description="Custom composite, prompt-backed, or desktop commands in the registry.",
        )
        reg_box.append(self._user_cmds_group)

        self._builtins_group = Adw.PreferencesGroup(
            title="Built-in Commands",
        )
        reg_box.append(self._builtins_group)

        self._stack.add_titled_with_icon(reg_scroll, "registry", "Registry", "view-list-symbolic")

        # --- Tab 4: Call & Wake Settings ---
        cfg_scroll = Gtk.ScrolledWindow(vexpand=True, hexpand=True)
        cfg_box = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL,
            spacing=16,
            margin_top=16,
            margin_bottom=20,
            margin_start=16,
            margin_end=16,
        )
        cfg_scroll.set_child(cfg_box)

        call_group = Adw.PreferencesGroup(
            title="Tri-State Call &amp; Wake Settings",
            description='All settings below can also be changed by voice (e.g. "set sleep timeout to 45 seconds").',
        )

        self._sleep_spin = Adw.SpinRow.new_with_range(5, 600, 5)
        self._sleep_spin.set_title("Auto-Sleep Inactivity Timeout (seconds)")
        self._sleep_spin.set_subtitle("Connected transitions to Sleep after this much silence (default: 30s).")
        self._sleep_spin.connect("notify::value", self._on_setting_changed)
        call_group.add(self._sleep_spin)

        self._direct_ptr_switch = Adw.SwitchRow(
            title="Allow Direct Pointers in Sleep Mode",
            subtitle='When on, triggers like "buckaboo" run directly during Sleep without saying "Callie" first.',
        )
        self._direct_ptr_switch.connect("notify::active", self._on_setting_changed)
        call_group.add(self._direct_ptr_switch)

        self._listen_mode_combo = Adw.ComboRow(
            title="Listening Mode",
            subtitle="Live sends each phrase. Push to Talk records only while Space is held. Space to Send waits for Space.",
        )
        self._listen_mode_combo.set_model(Gtk.StringList.new(["Live", "Push to Talk", "Space to Send"]))
        self._listen_mode_combo.connect("notify::selected", self._on_setting_changed)
        call_group.add(self._listen_mode_combo)

        self._companion_mode_combo = Adw.ComboRow(
            title="Companion Mode",
            subtitle="Companion is the usual voice. Helpful answers what is clear and does not agree with a false claim.",
        )
        self._companion_mode_combo.set_model(Gtk.StringList.new([label for _mode_id, label in COMPANION_MODES]))
        self._companion_mode_combo.connect("notify::selected", self._on_setting_changed)
        call_group.add(self._companion_mode_combo)

        audio_group = Adw.PreferencesGroup(title="Audio Feedback Chimes")

        self._earcons_switch = Adw.SwitchRow(
            title="Non-Verbal Audio Feedback Chimes",
            subtitle="Play subtle harmonic chimes on wake, processing, learned pointer, and sleep.",
        )
        self._earcons_switch.connect("notify::active", self._on_setting_changed)
        audio_group.add(self._earcons_switch)

        cfg_box.append(call_group)
        cfg_box.append(audio_group)
        self._stack.add_titled_with_icon(cfg_scroll, "settings", "Call Settings", "preferences-system-symbolic")

        tv.set_content(self._stack)
        self.set_content(tv)

    def _build_stt_tab(self) -> None:
        stt_scroll = Gtk.ScrolledWindow(vexpand=True, hexpand=True)
        stt_box = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL,
            spacing=16,
            margin_top=16,
            margin_bottom=20,
            margin_start=16,
            margin_end=16,
        )
        stt_scroll.set_child(stt_box)

        # Group 1: Microphone & Recognition Settings
        stt_group = Adw.PreferencesGroup(
            title="Microphone &amp; Recognition Settings",
            description="Filter static and hum, prevent false phantom 'Hey' triggers, and tune Whisper decoding.",
        )
        stt_hdr = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self._stt_calibrate_btn = Gtk.Button(label="Calibrate Mic (3s)")
        self._stt_calibrate_btn.add_css_class("suggested-action")
        self._stt_calibrate_btn.set_tooltip_text("Stay quiet for 3 seconds to measure room static and auto-tune thresholds")
        self._stt_calibrate_btn.connect("clicked", self._on_calibrate_mic)
        stt_reset_btn = Gtk.Button(label="Reset Defaults")
        stt_reset_btn.connect("clicked", self._on_reset_stt_defaults)
        stt_hdr.append(self._stt_calibrate_btn)
        stt_hdr.append(stt_reset_btn)
        stt_group.set_header_suffix(stt_hdr)

        preset_names = [p["name"] for p in STT_PRESETS] + ["Custom"]
        self._stt_preset_combo = Adw.ComboRow(
            title="Recognition Preset",
            subtitle="Quickly switch between balanced, static-resistant, beam-search accuracy, or fast presets.",
        )
        self._stt_preset_combo.set_use_markup(False)
        self._stt_preset_combo.set_model(Gtk.StringList.new(preset_names))
        self._stt_preset_combo.connect("notify::selected", self._on_stt_preset_selected)
        stt_group.add(self._stt_preset_combo)

        self._stt_spectral_switch = Adw.SwitchRow(
            title="Spectral Static Filter",
            subtitle="Requires speech-band formants and rejects flat broadband mic hiss before Whisper runs.",
        )
        self._stt_spectral_switch.connect("notify::active", self._on_stt_setting_changed)
        stt_group.add(self._stt_spectral_switch)

        self._stt_nr_switch = Adw.SwitchRow(
            title="Stationary Noise Reduction",
            subtitle="Suppresses steady background fan/mic hiss prior to speech transcription.",
        )
        self._stt_nr_switch.connect("notify::active", self._on_stt_setting_changed)
        stt_group.add(self._stt_nr_switch)

        self._stt_nr_strength_spin = Adw.SpinRow.new_with_range(0.00, 1.00, 0.05)
        self._stt_nr_strength_spin.set_digits(2)
        self._stt_nr_strength_spin.set_title("Noise Reduction Strength (0.00 – 1.00)")
        self._stt_nr_strength_spin.set_subtitle("Higher values attenuate more static (default: 0.70).")
        self._stt_nr_strength_spin.connect("notify::value", self._on_stt_setting_changed)
        stt_group.add(self._stt_nr_strength_spin)

        self._stt_highpass_spin = Adw.SpinRow.new_with_range(0, 250, 5)
        self._stt_highpass_spin.set_title("High-Pass Filter Cutoff (Hz)")
        self._stt_highpass_spin.set_subtitle("Removes DC offset, desk thumps, and 50/60 Hz hum (default: 85 Hz).")
        self._stt_highpass_spin.connect("notify::value", self._on_stt_setting_changed)
        stt_group.add(self._stt_highpass_spin)

        self._stt_thresh_spin = Adw.SpinRow.new_with_range(0.005, 0.150, 0.002)
        self._stt_thresh_spin.set_digits(3)
        self._stt_thresh_spin.set_title("Min Speech Threshold (RMS)")
        self._stt_thresh_spin.set_subtitle("Minimum vocal-band energy required to open capture (default: 0.020).")
        self._stt_thresh_spin.connect("notify::value", self._on_stt_setting_changed)
        stt_group.add(self._stt_thresh_spin)

        self._stt_mult_spin = Adw.SpinRow.new_with_range(1.50, 6.00, 0.10)
        self._stt_mult_spin.set_digits(2)
        self._stt_mult_spin.set_title("Adaptive Noise Multiplier")
        self._stt_mult_spin.set_subtitle("Triggers only when speech exceeds ambient noise floor by this factor (default: 2.80).")
        self._stt_mult_spin.connect("notify::value", self._on_stt_setting_changed)
        stt_group.add(self._stt_mult_spin)

        self._stt_onset_spin = Adw.SpinRow.new_with_range(40, 400, 20)
        self._stt_onset_spin.set_title("Speech Onset Delay (ms)")
        self._stt_onset_spin.set_subtitle("Consecutive speech energy needed to begin an utterance (default: 100 ms).")
        self._stt_onset_spin.connect("notify::value", self._on_stt_setting_changed)
        stt_group.add(self._stt_onset_spin)

        self._stt_silence_end_spin = Adw.SpinRow.new_with_range(250, 2000, 50)
        self._stt_silence_end_spin.set_title("End-of-Speech Pause (ms)")
        self._stt_silence_end_spin.set_subtitle("Trailing silence before ending a sentence; higher values prevent mid-sentence splits (default: 700 ms).")
        self._stt_silence_end_spin.connect("notify::value", self._on_stt_setting_changed)
        stt_group.add(self._stt_silence_end_spin)

        self._voice_delay_spin = Adw.SpinRow.new_with_range(0, 5000, 50)
        self._voice_delay_spin.set_title("Submit Delay (ms)")
        self._voice_delay_spin.set_subtitle(
            "Wait after you finish speaking before the words are sent. "
            "A follow-on phrase during the wait is included. Default is 0."
        )
        self._voice_delay_spin.connect("notify::value", self._on_stt_setting_changed)
        stt_group.add(self._voice_delay_spin)

        self._stt_min_conf_spin = Adw.SpinRow.new_with_range(0.00, 0.95, 0.05)
        self._stt_min_conf_spin.set_digits(2)
        self._stt_min_conf_spin.set_title("Min Whisper Confidence (0.00 – 0.95)")
        self._stt_min_conf_spin.set_subtitle("Discards low-probability static hallucinations (default: 0.45).")
        self._stt_min_conf_spin.connect("notify::value", self._on_stt_setting_changed)
        stt_group.add(self._stt_min_conf_spin)

        self._stt_no_speech_spin = Adw.SpinRow.new_with_range(0.10, 0.95, 0.05)
        self._stt_no_speech_spin.set_digits(2)
        self._stt_no_speech_spin.set_title("Whisper No-Speech Threshold (0.10 – 0.95)")
        self._stt_no_speech_spin.set_subtitle("Controls Whisper's internal non-speech suppression sensitivity (default: 0.55).")
        self._stt_no_speech_spin.connect("notify::value", self._on_stt_setting_changed)
        stt_group.add(self._stt_no_speech_spin)

        self._stt_beam_spin = Adw.SpinRow.new_with_range(1, 5, 1)
        self._stt_beam_spin.set_title("Whisper Beam Size (1 = Fast, 2–3 = Higher Accuracy)")
        self._stt_beam_spin.set_subtitle("Beam search improves phrasing accuracy at slightly higher STT latency (default: 1).")
        self._stt_beam_spin.connect("notify::value", self._on_stt_setting_changed)
        stt_group.add(self._stt_beam_spin)

        self._stt_prompt_switch = Adw.SwitchRow(
            title="Wake &amp; Trigger Prompt Bias",
            subtitle="Primes Whisper with Callie context and your active voice pointer triggers.",
        )
        self._stt_prompt_switch.connect("notify::active", self._on_stt_setting_changed)
        stt_group.add(self._stt_prompt_switch)

        stt_box.append(stt_group)

        self._stt_cal_status = Gtk.Label(
            label="",
            xalign=0.0,
            wrap=True,
            css_classes=["caption", "dim-label"],
            visible=False,
        )
        stt_box.append(self._stt_cal_status)

        # Group 2: Interactive Sentence-Reading Benchmark
        bench_group = Adw.PreferencesGroup(
            title="Sentence-Reading Benchmark",
            description="Record the 4s silence baseline and read the 5 sentences below, then run the benchmark to compare presets on your voice and mic.",
        )
        bench_hdr = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self._bench_clear_btn = Gtk.Button(label="Clear Takes")
        self._bench_clear_btn.connect("clicked", self._on_bench_clear)
        self._bench_run_btn = Gtk.Button(label="Run Benchmark")
        self._bench_run_btn.add_css_class("suggested-action")
        self._bench_run_btn.connect("clicked", self._on_bench_run)
        bench_hdr.append(self._bench_clear_btn)
        bench_hdr.append(self._bench_run_btn)
        bench_group.set_header_suffix(bench_hdr)

        # Live mic meter + status row inside benchmark group
        meter_card = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL,
            spacing=6,
            margin_top=6,
            margin_bottom=6,
            margin_start=6,
            margin_end=6,
        )
        meter_top = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        meter_lbl = Gtk.Label(label="Mic Level", css_classes=["caption", "dim-label"])
        self._bench_level_bar = Gtk.LevelBar(
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            hexpand=True,
            valign=Gtk.Align.CENTER,
        )
        self._bench_status_label = Gtk.Label(
            label="Record at least the silence baseline or sample sentences to benchmark.",
            xalign=0.0,
            wrap=True,
            css_classes=["caption", "dim-label"],
        )
        meter_top.append(meter_lbl)
        meter_top.append(self._bench_level_bar)
        meter_card.append(meter_top)
        meter_card.append(self._bench_status_label)

        self._bench_progress_bar = Gtk.ProgressBar(visible=False, show_text=True)
        meter_card.append(self._bench_progress_bar)

        meter_row = Adw.PreferencesRow(activatable=False, selectable=False)
        meter_row.set_child(meter_card)
        bench_group.add(meter_row)

        self._bench_prompt_widgets.clear()
        sentence_num = 0
        for prompt in BENCHMARK_PROMPTS:
            sid = prompt["id"]
            if prompt["kind"] == "silence":
                row_title = f"0. {prompt['title']} ({int(prompt['max_sec'])}s)"
            else:
                sentence_num += 1
                row_title = f'{sentence_num}. "{prompt["text"]}"'

            row = Adw.ActionRow(title=row_title, subtitle="Not recorded yet")
            row.set_use_markup(False)
            rec_btn = Gtk.Button(label="Record", valign=Gtk.Align.CENTER)
            rec_btn.connect("clicked", lambda _b, step=sid: self._on_bench_record_toggle(step))
            row.add_suffix(rec_btn)
            bench_group.add(row)
            self._bench_prompt_widgets[sid] = (row, rec_btn, prompt)

        stt_box.append(bench_group)

        # Group 3: Benchmark Comparison Results
        self._bench_results_group = Adw.PreferencesGroup(
            title="Benchmark Comparison Results",
            description="No benchmark run yet. Record takes above and click Run Benchmark.",
        )
        stt_box.append(self._bench_results_group)

        self._stack.add_titled_with_icon(
            stt_scroll,
            "stt",
            "Voice Recognition",
            "audio-input-microphone-symbolic",
        )

    def refresh(self) -> None:
        self.ipc.call_async({"cmd": "GET_REGISTRY"}, self._on_registry)
        self.ipc.call_async({"cmd": "GET_CONFIG"}, self._on_config)
        self.ipc.call_async({"cmd": "LIST_VOICES"}, self._on_voices_list)
        self.ipc.call_async({"cmd": "BENCHMARK_STATUS"}, self._on_benchmark_status)

    def _on_ipc_event(self, evt: dict[str, Any]) -> None:
        ev = evt.get("event")
        data = evt.get("data") or {}
        if ev == "registry_updated":
            self.ipc.call_async({"cmd": "GET_REGISTRY"}, self._on_registry)
        elif ev == "config_updated":
            self._apply_config(data)
            self.ipc.call_async({"cmd": "LIST_VOICES"}, self._on_voices_list)
            if self._last_report is not None:
                self._render_benchmark_report(self._last_report)
        elif ev == "mic_level":
            self._bench_level_bar.set_value(float(data.get("level", 0.0)))
        elif ev == "stt_benchmark_state":
            self._bench_recording_step = data.get("recording_step")
            self._bench_running = bool(data.get("running", False))
            self._calibrating = bool(data.get("calibrating", False))
            self._update_bench_controls()
        elif ev == "stt_benchmark_recorded":
            if isinstance(data.get("session"), dict):
                self._bench_session = data["session"]
            self._bench_recording_step = None
            sid = str(data.get("step_id", ""))
            stats = data.get("stats") or {}
            if data.get("recorded"):
                self._bench_status_label.set_text(
                    f"Saved {sid}: {stats.get('duration_sec', 0):.1f}s · "
                    f"speech RMS {stats.get('speech_rms', 0):.4f} · flatness {stats.get('median_flatness', 0):.2f}"
                )
            else:
                self._bench_status_label.set_text(f"Recording {sid} produced no audio.")
            self._update_bench_controls()
        elif ev == "stt_benchmark_progress":
            if data.get("done") and isinstance(data.get("report"), dict):
                self._bench_running = False
                self._bench_progress_bar.set_visible(False)
                self._render_benchmark_report(data["report"])
                self._update_bench_controls()
            elif "index" in data and "total" in data:
                idx = max(0, int(data["index"]))
                tot = max(1, int(data["total"]))
                self._bench_progress_bar.set_visible(True)
                self._bench_progress_bar.set_fraction(min(1.0, idx / tot))
                self._bench_progress_bar.set_text(
                    f"Evaluating {data.get('preset_name', '')} ({idx}/{tot}) — {data.get('overall_score', 0):.1f}/100"
                )
        elif ev == "voice_download_progress":
            vid = data.get("voice_id", "")
            pct = data.get("percent", 0)
            if data.get("error"):
                self._voice_dl_status.set_text(f"Download failed for {vid}: {data['error']}")
            elif data.get("done"):
                self._voice_dl_status.set_text(f"Installed voice {vid}.")
                self.ipc.call_async({"cmd": "LIST_VOICES"}, self._on_voices_list)
            else:
                self._voice_dl_status.set_text(f"Downloading {vid}… {pct}%")

    def _on_voices_list(self, res: dict[str, Any]) -> None:
        if not res.get("ok"):
            return
        self._voices_data = res.get("voices") or []
        self._active_voice_id = res.get("active_voice_id") or self._active_voice_id
        self._render_voices()

    def _render_voices(self) -> None:
        for r in self._installed_voice_rows:
            self._installed_voices_group.remove(r)
        self._installed_voice_rows.clear()
        for r in self._catalog_voice_rows:
            self._catalog_voices_group.remove(r)
        self._catalog_voice_rows.clear()

        installed = [v for v in self._voices_data if v.get("installed")]
        downloadable = [v for v in self._voices_data if not v.get("installed")]

        for v in installed:
            is_active = v.get("id") == self._active_voice_id
            sub_parts = [v.get("accent", ""), v.get("gender", ""), v.get("quality", "")]
            if is_active:
                sub_parts.insert(0, "ACTIVE")
            row = Adw.ActionRow(
                title=v.get("name", v["id"]),
                subtitle=" · ".join(p for p in sub_parts if p),
            )
            row.set_use_markup(False)

            prev_btn = Gtk.Button(label="Preview", valign=Gtk.Align.CENTER)
            prev_btn.connect(
                "clicked",
                lambda _b, vid=v["id"]: self.ipc.call_async({"cmd": "PREVIEW_VOICE", "voice_id": vid}),
            )
            row.add_suffix(prev_btn)

            use_btn = Gtk.Button(
                label="Active" if is_active else "Use Voice",
                valign=Gtk.Align.CENTER,
            )
            use_btn.set_sensitive(not is_active)
            if not is_active:
                use_btn.add_css_class("suggested-action")
                use_btn.connect(
                    "clicked",
                    lambda _b, vid=v["id"]: self.ipc.call_async(
                        {"cmd": "SET_VOICE", "voice_id": vid},
                        lambda _r: self.refresh(),
                    ),
                )
            row.add_suffix(use_btn)

            self._installed_voices_group.add(row)
            self._installed_voice_rows.append(row)

        self._catalog_voices_group.set_visible(bool(downloadable))
        for v in downloadable:
            row = Adw.ActionRow(
                title=v.get("name", v["id"]),
                subtitle=f"{v.get('accent', '')} · {v.get('gender', '')} · {v.get('quality', '')} (~{v.get('size_mb', 63)} MB)",
            )
            row.set_use_markup(False)
            dl_btn = Gtk.Button(label="Download", valign=Gtk.Align.CENTER)
            dl_btn.connect(
                "clicked",
                lambda b, vid=v["id"]: (
                    b.set_sensitive(False),
                    self._voice_dl_status.set_text(f"Starting download for {vid}…"),
                    self.ipc.call_async({"cmd": "DOWNLOAD_VOICE", "voice_id": vid}, timeout=300.0),
                ),
            )
            row.add_suffix(dl_btn)
            self._catalog_voices_group.add(row)
            self._catalog_voice_rows.append(row)

    def _on_registry(self, res: dict[str, Any]) -> None:
        if not res.get("ok"):
            return
        for row in self._pointer_rows:
            self._pointers_group.remove(row)
        self._pointer_rows.clear()

        pointers = res.get("pointers") or []
        if not pointers:
            empty = Adw.ActionRow(title="No voice pointers registered yet")
            self._pointers_group.add(empty)
            self._pointer_rows.append(empty)
        else:
            for p in pointers:
                trig = p.get("trigger", "")
                target = p.get("command_id") or p.get("instruction", "")
                uses = p.get("use_count", 0)
                row = Adw.ActionRow(
                    title=f'"{trig}"',
                    subtitle=f'→ {p.get("instruction", "")} ({target}) · used {uses}x',
                )
                row.set_use_markup(False)
                del_btn = Gtk.Button(icon_name="user-trash-symbolic", valign=Gtk.Align.CENTER)
                del_btn.connect(
                    "clicked",
                    lambda _b, t=trig: self.ipc.call_async(
                        {"cmd": "DELETE_POINTER", "trigger": t},
                        lambda _r: self.refresh(),
                    ),
                )
                row.add_suffix(del_btn)
                self._pointers_group.add(row)
                self._pointer_rows.append(row)

        for row in self._user_cmd_rows:
            self._user_cmds_group.remove(row)
        self._user_cmd_rows.clear()

        ucmds = res.get("user_commands") or []
        if not ucmds:
            empty = Adw.ActionRow(title="No custom commands yet")
            self._user_cmds_group.add(empty)
            self._user_cmd_rows.append(empty)
        else:
            for c in ucmds:
                row = Adw.ActionRow(
                    title=c.get("name", ""),
                    subtitle=f"[{c.get('kind')}] {c.get('description', '')}",
                )
                row.set_use_markup(False)
                del_btn = Gtk.Button(icon_name="user-trash-symbolic", valign=Gtk.Align.CENTER)
                del_btn.connect(
                    "clicked",
                    lambda _b, cid=c["id"]: self.ipc.call_async(
                        {"cmd": "DELETE_COMMAND", "command_id": cid},
                        lambda _r: self.refresh(),
                    ),
                )
                row.add_suffix(del_btn)
                self._user_cmds_group.add(row)
                self._user_cmd_rows.append(row)

        if not self._builtin_rows:
            for b in res.get("builtin_commands") or []:
                ex = ", ".join(b.get("examples") or [])
                row = Adw.ActionRow(
                    title=f"{b.get('name')} ({b.get('id')})",
                    subtitle=f"{b.get('description')} · e.g. {ex}",
                )
                row.set_use_markup(False)
                self._builtins_group.add(row)
                self._builtin_rows.append(row)

    def _on_config(self, res: dict[str, Any]) -> None:
        if res.get("ok") and res.get("config"):
            self._apply_config(res["config"])

    def _sync_preset_combo_from_dict(self, cfg: dict[str, Any]) -> None:
        preset_id = detect_matching_preset(cfg)
        ids = [p["id"] for p in STT_PRESETS]
        idx = ids.index(preset_id) if preset_id in ids else len(STT_PRESETS)
        self._stt_preset_combo.set_selected(idx)

    def _apply_config(self, cfg: dict[str, Any]) -> None:
        self._updating_ui = True
        try:
            self._active_voice_id = str(cfg.get("tts_voice_id", self._active_voice_id))
            self._speed_spin.set_value(float(cfg.get("tts_speed", 1.0)))
            self._volume_spin.set_value(float(cfg.get("tts_volume", 90)))
            self._noise_scale_spin.set_value(float(cfg.get("tts_noise_scale", 0.667)))
            self._noise_w_spin.set_value(float(cfg.get("tts_noise_w", 0.80)))
            self._pause_spin.set_value(float(cfg.get("tts_sentence_silence", 0.22)))
            self._sleep_spin.set_value(float(cfg.get("sleep_timeout_sec", 30)))
            self._direct_ptr_switch.set_active(bool(cfg.get("direct_pointers_in_sleep", False)))
            mode = str(cfg.get("listen_mode") or "")
            if mode not in ("live", "push_to_talk", "space_to_send"):
                mode = "space_to_send" if cfg.get("space_to_send") else "live"
            self._listen_mode_combo.set_selected({"live": 0, "push_to_talk": 1, "space_to_send": 2}[mode])
            companion = str(cfg.get("companion_mode") or "companion")
            companion_ids = [mode_id for mode_id, _label in COMPANION_MODES]
            self._companion_mode_combo.set_selected(
                companion_ids.index(companion) if companion in companion_ids else 0
            )
            self._earcons_switch.set_active(bool(cfg.get("earcons_enabled", True)))

            self._stt_spectral_switch.set_active(bool(cfg.get("stt_spectral_vad", True)))
            self._stt_nr_switch.set_active(bool(cfg.get("stt_noise_reduction", True)))
            self._stt_nr_strength_spin.set_value(float(cfg.get("stt_noise_reduction_strength", 0.70)))
            self._stt_highpass_spin.set_value(float(cfg.get("stt_highpass_hz", 85)))
            self._stt_thresh_spin.set_value(float(cfg.get("stt_vad_threshold", 0.020)))
            self._stt_mult_spin.set_value(float(cfg.get("stt_vad_multiplier", 2.80)))
            self._stt_onset_spin.set_value(float(cfg.get("stt_onset_ms", 100)))
            self._stt_silence_end_spin.set_value(float(cfg.get("stt_silence_end_ms", 700)))
            self._voice_delay_spin.set_value(float(cfg.get("voice_submit_delay_ms", 0)))
            self._stt_min_conf_spin.set_value(float(cfg.get("stt_min_confidence", 0.45)))
            self._stt_no_speech_spin.set_value(float(cfg.get("stt_no_speech_thold", 0.55)))
            self._stt_beam_spin.set_value(float(cfg.get("stt_beam_size", 1)))
            self._stt_prompt_switch.set_active(bool(cfg.get("stt_use_initial_prompt", True)))
            self._sync_preset_combo_from_dict(cfg)
        finally:
            self._updating_ui = False
        if self._voices_data:
            self._render_voices()

    def _on_reset_voice_defaults(self, *_args) -> None:
        self.ipc.call_async(
            {
                "cmd": "UPDATE_CONFIG",
                "patch": {
                    "tts_speed": 1.0,
                    "tts_volume": 90,
                    "tts_noise_scale": 0.667,
                    "tts_noise_w": 0.80,
                    "tts_sentence_silence": 0.22,
                },
            },
            self._on_config,
        )

    def _on_setting_changed(self, *_args) -> None:
        if self._updating_ui:
            return
        patch = {
            "tts_speed": round(float(self._speed_spin.get_value()), 2),
            "tts_volume": int(round(float(self._volume_spin.get_value()))),
            "tts_noise_scale": round(float(self._noise_scale_spin.get_value()), 3),
            "tts_noise_w": round(float(self._noise_w_spin.get_value()), 3),
            "tts_sentence_silence": round(float(self._pause_spin.get_value()), 2),
            "sleep_timeout_sec": int(self._sleep_spin.get_value()),
            "direct_pointers_in_sleep": bool(self._direct_ptr_switch.get_active()),
            "listen_mode": ("live", "push_to_talk", "space_to_send")[idx]
            if (idx := int(self._listen_mode_combo.get_selected())) in (0, 1, 2)
            else "live",
            "companion_mode": COMPANION_MODES[mode_idx][0]
            if (mode_idx := int(self._companion_mode_combo.get_selected())) in range(len(COMPANION_MODES))
            else "companion",
            "earcons_enabled": bool(self._earcons_switch.get_active()),
        }
        self.ipc.call_async({"cmd": "UPDATE_CONFIG", "patch": patch})

    def _collect_stt_patch(self) -> dict[str, Any]:
        return {
            "stt_spectral_vad": bool(self._stt_spectral_switch.get_active()),
            "stt_noise_reduction": bool(self._stt_nr_switch.get_active()),
            "stt_noise_reduction_strength": round(float(self._stt_nr_strength_spin.get_value()), 2),
            "stt_highpass_hz": int(round(float(self._stt_highpass_spin.get_value()))),
            "stt_vad_threshold": round(float(self._stt_thresh_spin.get_value()), 3),
            "stt_vad_multiplier": round(float(self._stt_mult_spin.get_value()), 2),
            "stt_onset_ms": int(round(float(self._stt_onset_spin.get_value()))),
            "stt_silence_end_ms": int(round(float(self._stt_silence_end_spin.get_value()))),
            "voice_submit_delay_ms": int(round(float(self._voice_delay_spin.get_value()))),
            "stt_min_confidence": round(float(self._stt_min_conf_spin.get_value()), 2),
            "stt_no_speech_thold": round(float(self._stt_no_speech_spin.get_value()), 2),
            "stt_beam_size": int(round(float(self._stt_beam_spin.get_value()))),
            "stt_use_initial_prompt": bool(self._stt_prompt_switch.get_active()),
        }

    def _on_stt_preset_selected(self, combo: Adw.ComboRow, _pspec: Any) -> None:
        if self._updating_ui:
            return
        idx = int(combo.get_selected())
        if 0 <= idx < len(STT_PRESETS):
            patch = dict(STT_PRESETS[idx]["config"])
            self.ipc.call_async({"cmd": "UPDATE_CONFIG", "patch": patch}, self._on_config)

    def _on_stt_setting_changed(self, *_args) -> None:
        if self._updating_ui:
            return
        patch = self._collect_stt_patch()
        self._updating_ui = True
        try:
            self._sync_preset_combo_from_dict(patch)
        finally:
            self._updating_ui = False
        self.ipc.call_async({"cmd": "UPDATE_CONFIG", "patch": patch})

    def _on_reset_stt_defaults(self, *_args) -> None:
        patch = dict(STT_PRESETS[0]["config"])
        patch["voice_submit_delay_ms"] = 0
        self.ipc.call_async({"cmd": "UPDATE_CONFIG", "patch": patch}, self._on_config)

    def _on_calibrate_mic(self, *_args) -> None:
        if self._calibrating or self._bench_running or self._bench_recording_step is not None:
            return
        self._calibrating = True
        self._stt_cal_status.set_text("Measuring ambient room & mic noise for 3 seconds… stay quiet.")
        self._stt_cal_status.set_visible(True)
        self._update_bench_controls()
        self.ipc.call_async({"cmd": "CALIBRATE_MIC", "duration_sec": 3.0, "apply": True}, self._on_calibrate_reply, timeout=15.0)

    def _on_calibrate_reply(self, res: dict[str, Any]) -> None:
        self._calibrating = False
        self._update_bench_controls()
        if not res.get("ok"):
            self._stt_cal_status.set_text(f"Calibration failed: {res.get('error', 'unknown error')}")
            self._stt_cal_status.set_visible(True)
            return
        if res.get("config"):
            self._apply_config(res["config"])
        cal = res.get("calibration") or {}
        rec = cal.get("recommended_patch") or {}
        self._stt_cal_status.set_text(
            f"Calibrated: ambient speech RMS {cal.get('speech_rms', 0):.4f}, "
            f"flatness {cal.get('median_flatness', 0):.2f} → applied threshold "
            f"{rec.get('stt_vad_threshold', 0.02):.3f}, multiplier {rec.get('stt_vad_multiplier', 2.8):.1f}x, "
            f"noise reduction {int(round(float(rec.get('stt_noise_reduction_strength', 0.7)) * 100))}%."
        )
        self._stt_cal_status.set_visible(True)

    def _on_benchmark_status(self, res: dict[str, Any]) -> None:
        if not res.get("ok"):
            return
        self._bench_session = res.get("session") or {}
        self._bench_recording_step = res.get("recording_step")
        self._bench_running = bool(res.get("running", False))
        self._calibrating = bool(res.get("calibrating", False))
        last_cal = res.get("last_calibration")
        if isinstance(last_cal, dict):
            rec = last_cal.get("recommended_patch") or {}
            self._stt_cal_status.set_text(
                f"Last calibration: ambient RMS {last_cal.get('speech_rms', 0):.4f}, "
                f"flatness {last_cal.get('median_flatness', 0):.2f} (threshold {rec.get('stt_vad_threshold', 0.02):.3f})."
            )
            self._stt_cal_status.set_visible(True)
        if isinstance(res.get("report"), dict):
            self._render_benchmark_report(res["report"])
        self._update_bench_controls()

    def _update_bench_controls(self) -> None:
        busy = self._bench_running or self._calibrating
        self._stt_calibrate_btn.set_sensitive(not busy and self._bench_recording_step is None)
        recorded_count = sum(1 for item in self._bench_session.values() if item.get("recorded"))
        self._bench_run_btn.set_sensitive((recorded_count > 0) and (not busy) and (self._bench_recording_step is None))
        self._bench_clear_btn.set_sensitive((recorded_count > 0) and (not busy) and (self._bench_recording_step is None))

        for sid, (row, btn, prompt) in self._bench_prompt_widgets.items():
            take = self._bench_session.get(sid) or {}
            is_rec = self._bench_recording_step == sid
            if is_rec:
                btn.set_label("Stop")
                btn.add_css_class("destructive-action")
                btn.set_sensitive(True)
                row.set_subtitle(f"Recording… ({prompt['instruction']})")
            else:
                btn.remove_css_class("destructive-action")
                btn.set_sensitive((not busy) and (self._bench_recording_step is None))
                if take.get("recorded"):
                    btn.set_label("Re-record")
                    row.set_subtitle(
                        f"Recorded {take.get('duration_sec', 0):.1f}s · "
                        f"speech RMS {take.get('speech_rms', 0):.4f} · "
                        f"flatness {take.get('median_flatness', 0):.2f} · "
                        f"SNR ~{take.get('estimated_snr_db', 0):.1f} dB"
                    )
                else:
                    btn.set_label("Record")
                    row.set_subtitle(f"Not recorded · {prompt['instruction']}")

    def _on_bench_record_toggle(self, step_id: str) -> None:
        if self._bench_recording_step == step_id:
            self._bench_status_label.set_text(f"Stopping {step_id}…")
            self.ipc.call_async({"cmd": "BENCHMARK_RECORD_STOP", "step_id": step_id}, self._on_record_stop_reply)
        elif self._bench_recording_step is None and not self._bench_running and not self._calibrating:
            self._bench_recording_step = step_id
            prompt = self._bench_prompt_widgets[step_id][2]
            if prompt["kind"] == "silence":
                self._bench_status_label.set_text("Stay quiet… recording 4s ambient baseline.")
            else:
                self._bench_status_label.set_text(f'Recording… read aloud: "{prompt["text"]}" (click Stop when finished)')
            self._update_bench_controls()
            self.ipc.call_async({"cmd": "BENCHMARK_RECORD_START", "step_id": step_id}, self._on_record_start_reply)

    def _on_record_start_reply(self, res: dict[str, Any]) -> None:
        if not res.get("ok"):
            self._bench_recording_step = None
            self._bench_status_label.set_text(f"Unable to record: {res.get('error', 'unknown error')}")
            self._update_bench_controls()

    def _on_record_stop_reply(self, res: dict[str, Any]) -> None:
        self._bench_recording_step = None
        if res.get("ok") and isinstance(res.get("session"), dict):
            self._bench_session = res["session"]
        elif not res.get("ok"):
            self._bench_status_label.set_text(f"Stop error: {res.get('error', 'unknown error')}")
        self._update_bench_controls()

    def _on_bench_clear(self, *_args) -> None:
        self.ipc.call_async({"cmd": "BENCHMARK_CLEAR"}, self._on_benchmark_cleared)

    def _on_benchmark_cleared(self, res: dict[str, Any]) -> None:
        self._last_report = None
        for r in self._bench_result_rows:
            self._bench_results_group.remove(r)
        self._bench_result_rows.clear()
        self._bench_results_group.set_description(
            "Cleared benchmark takes. Record the baseline and sample sentences above to run again."
        )
        self._bench_status_label.set_text("Cleared recorded benchmark takes.")
        self._on_benchmark_status(res)

    def _on_bench_run(self, *_args) -> None:
        if self._bench_running or self._calibrating or self._bench_recording_step is not None:
            return
        self._bench_running = True
        self._bench_progress_bar.set_visible(True)
        self._bench_progress_bar.set_fraction(0.05)
        self._bench_progress_bar.set_text("Evaluating current settings & presets…")
        self._bench_status_label.set_text("Running Whisper + VAD benchmark across presets…")
        self._update_bench_controls()
        self.ipc.call_async({"cmd": "BENCHMARK_RUN"}, self._on_bench_run_reply, timeout=240.0)

    def _on_bench_run_reply(self, res: dict[str, Any]) -> None:
        self._bench_running = False
        self._bench_progress_bar.set_visible(False)
        if not res.get("ok"):
            self._bench_status_label.set_text(f"Benchmark error: {res.get('error', 'unknown error')}")
            self._update_bench_controls()
            return
        report = res.get("report")
        if isinstance(report, dict):
            self._render_benchmark_report(report)
            self._bench_status_label.set_text(
                f"Benchmark finished — recommended preset: {report.get('recommended_preset_name', '')}."
            )
        self._update_bench_controls()

    def _apply_preset_config(self, config_patch: dict[str, Any], name: str) -> None:
        self._bench_status_label.set_text(f"Applied settings from {name}.")
        self.ipc.call_async({"cmd": "UPDATE_CONFIG", "patch": config_patch}, self._on_config)

    def _render_benchmark_report(self, report: dict[str, Any]) -> None:
        self._last_report = report
        for row in self._bench_result_rows:
            self._bench_results_group.remove(row)
        self._bench_result_rows.clear()

        rec_id = report.get("recommended_preset_id", "")
        rec_name = report.get("recommended_preset_name", "")
        ts = report.get("timestamp", "")
        self._bench_results_group.set_description(
            f"Recommended: {rec_name} · Evaluated {ts}" if rec_name else f"Evaluated {ts}"
        )

        results = report.get("results") or []
        if not results:
            empty = Adw.ActionRow(title="No benchmark results available")
            empty.set_use_markup(False)
            self._bench_results_group.add(empty)
            self._bench_result_rows.append(empty)
            return

        for item in results:
            is_best = item.get("preset_id") == rec_id
            star = " ★ BEST" if is_best else ""
            exp = Adw.ExpanderRow(
                title=f"{item.get('name', item.get('preset_id'))} — {item.get('overall_score', 0):.1f}/100{star}",
            )
            exp.set_use_markup(False)

            sub_parts = [
                f"Word Acc {item.get('word_accuracy_pct', 0):.1f}%",
                f"Smoothness {item.get('smoothness_pct', 0):.0f}%",
                f"Avg {item.get('avg_latency_ms', 0):.0f}ms",
            ]
            if item.get("silence_evaluated"):
                trig_n = int(item.get("silence_false_triggers", 0))
                hals = item.get("silence_hallucinations") or []
                sil_txt = f"Silence false triggers: {trig_n}"
                if hals:
                    sil_txt += f" (heard: {', '.join(repr(h) for h in hals[:3])})"
                sub_parts.append(sil_txt)
            exp.set_subtitle(" · ".join(sub_parts))

            if item.get("applicable", True) and isinstance(item.get("config"), dict):
                apply_btn = Gtk.Button(label="Apply", valign=Gtk.Align.CENTER)
                if is_best:
                    apply_btn.add_css_class("suggested-action")
                apply_btn.connect(
                    "clicked",
                    lambda _b, cfg=dict(item["config"]), nm=item.get("name", "preset"): self._apply_preset_config(cfg, nm),
                )
                exp.add_suffix(apply_btn)

            if item.get("silence_evaluated"):
                hals = item.get("silence_hallucinations") or []
                sil_detail = (
                    f"False triggers: {item.get('silence_false_triggers', 0)}"
                    + (" (VAD locked on static)" if item.get("silence_vad_locked") else "")
                    + (f" · Hallucinations: {', '.join(hals)}" if hals else " · Hallucinations: none")
                )
                sil_row = Adw.ActionRow(title="0. Silence / Static Baseline", subtitle=sil_detail)
                sil_row.set_use_markup(False)
                exp.add_row(sil_row)

            for s in item.get("sentences") or []:
                conf_txt = f" · conf {s['confidence']:.2f}" if s.get("confidence") is not None else ""
                s_row = Adw.ActionRow(
                    title=f"{s.get('title', s.get('step_id'))} ({s.get('word_accuracy_pct', 0):.1f}% acc · {s.get('latency_ms', 0):.0f}ms · {s.get('chunks', 0)} chunk{conf_txt})",
                    subtitle=f"Expected: {s.get('expected', '')}\nHeard: {s.get('actual') or '(nothing recognized)'}",
                )
                s_row.set_use_markup(False)
                exp.add_row(s_row)

            self._bench_results_group.add(exp)
            self._bench_result_rows.append(exp)

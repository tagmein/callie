"""Manage Available Models modal dialog (Local Ollama spectrum + OpenAI-compatible URLs)."""

from __future__ import annotations

import uuid
from typing import Any

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gtk

from ..config import model_supports_thinking
from ..ollama_binary import discover_ollama_binaries, resolve_ollama_binary
from .ipc import CallieIPCClient


class ManageModelsWindow(Adw.Window):
    """Modal window to configure, pull, benchmark, and toggle local/remote models."""

    def __init__(self, ipc: CallieIPCClient, parent: Gtk.Window | None = None) -> None:
        super().__init__(
            title="Manage Available Models",
            default_width=720,
            default_height=640,
        )
        self.ipc = ipc
        if parent is not None:
            self.set_transient_for(parent)
            self.set_modal(True)

        self._config: dict[str, Any] = {}
        self._installed_ollama: list[dict[str, Any]] = []
        self._discovered_remote: list[str] = []

        self._build_ui()
        self.ipc.add_listener(self._on_ipc_event)
        self.connect("close-request", self._on_close)
        self.refresh()

    def _on_close(self, *_args) -> bool:
        self.ipc.remove_listener(self._on_ipc_event)
        return False

    def _build_ui(self) -> None:
        toolbar_view = Adw.ToolbarView()
        header = Adw.HeaderBar()

        self._stack = Adw.ViewStack()
        switcher = Adw.ViewSwitcher(stack=self._stack, policy=Adw.ViewSwitcherPolicy.WIDE)
        header.set_title_widget(switcher)

        refresh_btn = Gtk.Button(icon_name="view-refresh-symbolic", tooltip_text="Refresh Models")
        refresh_btn.connect("clicked", lambda *_: self.refresh())
        header.pack_end(refresh_btn)

        toolbar_view.add_top_bar(header)

        # --- Tab 1: Local Ollama Spectrum ---
        local_scroll = Gtk.ScrolledWindow(vexpand=True, hexpand=True)
        local_box = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL,
            spacing=16,
            margin_top=16,
            margin_bottom=20,
            margin_start=16,
            margin_end=16,
        )
        local_scroll.set_child(local_box)

        server_group = Adw.PreferencesGroup(
            title="Ollama Server",
            description="Which ollama binary the local service starts. A change restarts that service.",
        )
        self._ollama_binary_combo = Adw.ComboRow(title="Server binary")
        self._ollama_binary_ids: list[str] = []
        self._setting_ollama_binary = False
        self._ollama_binary_combo.connect("notify::selected", self._on_ollama_binary_selected)
        server_group.add(self._ollama_binary_combo)
        local_box.append(server_group)

        self._local_group = Adw.PreferencesGroup(
            title="Local Ollama Spectrum",
            description="Toggle which tiers appear in the top-bar menu, or click Use Now to hot-switch mid-session.",
        )
        local_box.append(self._local_group)
        self._local_rows: list[Gtk.Widget] = []

        pull_group = Adw.PreferencesGroup(
            title="Install / Pull Ollama Model",
            description="Pull any Ollama tag (e.g. qwen3:14b, gemma3:12b, llama3.2:3b) to add it to Callie.",
        )
        self._pull_entry = Adw.EntryRow(title="Model Name / Tag")
        self._pull_entry.set_text("")
        self._pull_btn = Gtk.Button(label="Pull Model", valign=Gtk.Align.CENTER)
        self._pull_btn.add_css_class("suggested-action")
        self._pull_btn.connect("clicked", self._on_pull_clicked)
        self._pull_entry.add_suffix(self._pull_btn)
        pull_group.add(self._pull_entry)

        self._pull_status = Gtk.Label(
            label="",
            xalign=0.0,
            wrap=True,
            css_classes=["dim-label"],
        )
        local_box.append(pull_group)
        local_box.append(self._pull_status)

        self._unregistered_group = Adw.PreferencesGroup(
            title="Other Installed Ollama Models",
            description="Models installed in Ollama that are not yet in Callie's menu list.",
        )
        local_box.append(self._unregistered_group)
        self._unregistered_rows: list[Gtk.Widget] = []

        self._stack.add_titled_with_icon(
            local_scroll, "local", "Local Ollama", "computer-symbolic"
        )

        # --- Tab 2: OpenAI-Compatible Endpoints ---
        remote_scroll = Gtk.ScrolledWindow(vexpand=True, hexpand=True)
        remote_box = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL,
            spacing=16,
            margin_top=16,
            margin_bottom=20,
            margin_start=16,
            margin_end=16,
        )
        remote_scroll.set_child(remote_box)

        add_prov_group = Adw.PreferencesGroup(
            title="Add OpenAI-Compatible Endpoint",
            description="Point Callie at any OpenAI-compatible URL (vLLM, llama-server, LiteLLM, OpenRouter, OpenAI).",
        )
        self._prov_name_entry = Adw.EntryRow(title="Provider Name")
        self._prov_name_entry.set_text("Custom OpenAI Server")
        self._prov_url_entry = Adw.EntryRow(title="Base URL (e.g. http://127.0.0.1:8000/v1)")
        self._prov_key_entry = Adw.PasswordEntryRow(title="API Key (optional)")
        self._prov_model_entry = Adw.EntryRow(title="Model ID (or fetch below)")
        self._prov_label_entry = Adw.EntryRow(title="Menu Display Label (optional)")

        btn_row = Gtk.Box(
            orientation=Gtk.Orientation.HORIZONTAL,
            spacing=8,
            halign=Gtk.Align.END,
            margin_top=8,
        )
        fetch_btn = Gtk.Button(label="Fetch /v1/models")
        fetch_btn.connect("clicked", self._on_fetch_remote_clicked)
        save_remote_btn = Gtk.Button(label="Add Endpoint & Model")
        save_remote_btn.add_css_class("suggested-action")
        save_remote_btn.connect("clicked", self._on_add_remote_clicked)
        btn_row.append(fetch_btn)
        btn_row.append(save_remote_btn)

        add_prov_group.add(self._prov_name_entry)
        add_prov_group.add(self._prov_url_entry)
        add_prov_group.add(self._prov_key_entry)
        add_prov_group.add(self._prov_model_entry)
        add_prov_group.add(self._prov_label_entry)
        remote_box.append(add_prov_group)
        remote_box.append(btn_row)

        self._remote_fetch_status = Gtk.Label(
            label="",
            xalign=0.0,
            wrap=True,
            css_classes=["dim-label"],
        )
        remote_box.append(self._remote_fetch_status)

        self._remote_fetched_group = Adw.PreferencesGroup(
            title="Discovered Endpoint Models",
        )
        self._remote_fetched_rows: list[Gtk.Widget] = []
        remote_box.append(self._remote_fetched_group)

        self._remote_models_group = Adw.PreferencesGroup(
            title="Configured OpenAI-Compatible Models",
        )
        self._remote_model_rows: list[Gtk.Widget] = []
        remote_box.append(self._remote_models_group)

        self._stack.add_titled_with_icon(
            remote_scroll, "remote", "OpenAI-Compatible", "network-server-symbolic"
        )

        toolbar_view.set_content(self._stack)
        self.set_content(toolbar_view)

    def refresh(self) -> None:
        self.ipc.call_async({"cmd": "GET_CONFIG"}, self._on_config_loaded)
        self.ipc.call_async({"cmd": "LIST_OLLAMA_MODELS"}, self._on_ollama_listed)

    def _on_ipc_event(self, evt: dict[str, Any]) -> None:
        ev = evt.get("event")
        data = evt.get("data") or {}
        if ev == "pull_progress":
            status = data.get("status", "")
            total = data.get("total") or 0
            completed = data.get("completed") or 0
            if total > 0:
                pct = int((completed * 100) / total)
                self._pull_status.set_text(f"Pulling {data.get('model')}: {status} ({pct}%)")
            else:
                self._pull_status.set_text(f"Pulling {data.get('model')}: {status}")
            if data.get("done"):
                self._pull_btn.set_sensitive(True)
                self.refresh()
        elif ev in ("config_updated", "status"):
            if ev == "config_updated":
                self._config = data
                self._render_lists()

    def _on_config_loaded(self, res: dict[str, Any]) -> None:
        if res.get("ok") and res.get("config"):
            self._config = res["config"]
            self._render_lists()

    def _on_ollama_listed(self, res: dict[str, Any]) -> None:
        if res.get("ok"):
            self._installed_ollama = res.get("models") or []
            self._render_lists()

    def _clear_group(self, group: Adw.PreferencesGroup, rows: list[Gtk.Widget]) -> None:
        for r in rows:
            group.remove(r)
        rows.clear()

    def _render_lists(self) -> None:
        cfg = self._config
        if not cfg:
            return
        active_id = cfg.get("active_model_id", "")
        models = cfg.get("models", [])
        providers = {p["id"]: p for p in cfg.get("providers", [])}

        # Render Local Ollama models
        self._clear_group(self._local_group, self._local_rows)
        local_names = set()
        for m in models:
            if m.get("provider_id") != "ollama":
                continue
            local_names.add(m.get("model_name"))
            row = self._build_model_row(m, active_id)
            self._local_group.add(row)
            self._local_rows.append(row)

        # Render other installed Ollama models not yet registered
        self._clear_group(self._unregistered_group, self._unregistered_rows)
        extras = [om for om in self._installed_ollama if om.get("name") not in local_names]
        self._unregistered_group.set_visible(bool(extras))
        for om in extras:
            name = om.get("name", "")
            size_gb = round(float(om.get("size", 0)) / (1024 ** 3), 2)
            row = Adw.ActionRow(
                title=name,
                subtitle=f"{size_gb:.2f} GiB installed in Ollama",
            )
            row.set_use_markup(False)
            add_btn = Gtk.Button(label="Add to Menu", valign=Gtk.Align.CENTER)
            add_btn.connect("clicked", lambda _b, mn=name, sg=size_gb: self._add_ollama_model(mn, sg))
            row.add_suffix(add_btn)
            self._unregistered_group.add(row)
            self._unregistered_rows.append(row)

        # Render configured OpenAI-compatible models
        self._clear_group(self._remote_models_group, self._remote_model_rows)
        remote_models = [m for m in models if m.get("provider_id") != "ollama"]
        for m in remote_models:
            prov = providers.get(m.get("provider_id", ""), {})
            row = self._build_model_row(m, active_id, extra_sub=prov.get("base_url", ""), removable=True)
            self._remote_models_group.add(row)
            self._remote_model_rows.append(row)
        self._sync_ollama_binary_combo()

    def _sync_ollama_binary_combo(self) -> None:
        binaries = discover_ollama_binaries()
        auto_path = resolve_ollama_binary("", binaries)
        auto_version = next((str(item["version"]) for item in binaries if item["path"] == auto_path), "")
        auto_label = f"Auto — {auto_path}"
        if auto_version:
            auto_label += f" {auto_version}"
        ids = [""]
        labels = [auto_label]
        for item in binaries:
            version = str(item["version"] or "unknown version")
            note = "" if item.get("qwen35") else ", too old for qwen3.5"
            ids.append(str(item["path"]))
            labels.append(f"{item['path']} — {version}{note}")
        chosen = str((self._config or {}).get("ollama_binary") or "")
        if chosen and chosen not in ids:
            ids.append(chosen)
            labels.append(chosen)
        self._setting_ollama_binary = True
        try:
            if ids != self._ollama_binary_ids:
                self._ollama_binary_combo.set_model(Gtk.StringList.new(labels))
                self._ollama_binary_ids = ids
            self._ollama_binary_combo.set_selected(ids.index(chosen) if chosen in ids else 0)
        finally:
            self._setting_ollama_binary = False

    def _on_ollama_binary_selected(self, combo: Adw.ComboRow, _pspec: Any) -> None:
        if self._setting_ollama_binary or not self._config:
            return
        index = combo.get_selected()
        if index < 0 or index >= len(self._ollama_binary_ids):
            return
        chosen = self._ollama_binary_ids[index]
        if chosen == str(self._config.get("ollama_binary") or ""):
            return
        self.ipc.call_async({"cmd": "UPDATE_CONFIG", "patch": {"ollama_binary": chosen}})

    def _build_model_row(
        self,
        m: dict[str, Any],
        active_id: str,
        extra_sub: str = "",
        removable: bool = False,
    ) -> Adw.ActionRow:
        is_active = m.get("id") == active_id
        parts = []
        if m.get("benchmark_tok_s"):
            parts.append(f"{m['benchmark_tok_s']} tok/s")
        if m.get("ttft_ms"):
            parts.append(f"TTFT {m['ttft_ms']} ms")
        if m.get("size_gb"):
            parts.append(f"{m['size_gb']} GiB")
        if m.get("gpu_offload_pct") is not None:
            parts.append(f"{m['gpu_offload_pct']}% GPU")
        if extra_sub:
            parts.append(extra_sub)
        if is_active:
            parts.insert(0, "ACTIVE")

        row = Adw.ActionRow(
            title=m.get("label") or m.get("model_name") or m.get("id"),
            subtitle=" · ".join(parts) if parts else m.get("model_name", ""),
        )
        row.set_use_markup(False)

        use_btn = Gtk.Button(
            label="Active" if is_active else "Use Now",
            valign=Gtk.Align.CENTER,
        )
        use_btn.set_sensitive(not is_active)
        if not is_active:
            use_btn.connect("clicked", lambda _b, mid=m["id"]: self._activate_model(mid))
        row.add_suffix(use_btn)

        switch = Gtk.Switch(
            active=bool(m.get("enabled_in_menu", True)),
            valign=Gtk.Align.CENTER,
            tooltip_text="Show in top-bar menu",
        )
        switch.connect("notify::active", lambda sw, _p, mid=m["id"]: self._toggle_menu_model(mid, sw.get_active()))
        row.add_suffix(switch)

        if removable:
            del_btn = Gtk.Button(
                icon_name="user-trash-symbolic",
                valign=Gtk.Align.CENTER,
                tooltip_text="Remove model",
            )
            del_btn.connect("clicked", lambda _b, mid=m["id"]: self._remove_model(mid))
            row.add_suffix(del_btn)

        return row

    def _activate_model(self, model_id: str) -> None:
        self.ipc.call_async({"cmd": "SET_MODEL", "model_id": model_id}, lambda _r: self.refresh())

    def _toggle_menu_model(self, model_id: str, enabled: bool) -> None:
        models = list(self._config.get("models", []))
        for m in models:
            if m["id"] == model_id:
                m["enabled_in_menu"] = bool(enabled)
        self.ipc.call_async(
            {"cmd": "UPDATE_CONFIG", "patch": {"models": models}},
            lambda res: self._on_config_loaded(res),
        )

    def _add_ollama_model(self, model_name: str, size_gb: float) -> None:
        models = list(self._config.get("models", []))
        new_id = f"ollama:{model_name}"
        if any(m["id"] == new_id for m in models):
            return
        models.append({
            "id": new_id,
            "provider_id": "ollama",
            "model_name": model_name,
            "label": f"Custom · {model_name}",
            "level": 8,
            "tier_name": "Custom",
            "enabled_in_menu": True,
            "size_gb": size_gb,
            "supports_thinking": model_supports_thinking({"model_name": model_name}),
            "disable_thinking": False,
            "num_ctx": 4096,
        })
        self.ipc.call_async({"cmd": "UPDATE_CONFIG", "patch": {"models": models}}, self._on_config_loaded)

    def _remove_model(self, model_id: str) -> None:
        models = [m for m in self._config.get("models", []) if m["id"] != model_id]
        self.ipc.call_async({"cmd": "UPDATE_CONFIG", "patch": {"models": models}}, self._on_config_loaded)

    def _on_pull_clicked(self, *_args) -> None:
        tag = self._pull_entry.get_text().strip()
        if not tag:
            return
        self._pull_btn.set_sensitive(False)
        self._pull_status.set_text(f"Starting pull for {tag}…")
        self.ipc.call_async({"cmd": "PULL_OLLAMA_MODEL", "model": tag}, timeout=600.0)

    def _on_fetch_remote_clicked(self, *_args) -> None:
        base_url = self._prov_url_entry.get_text().strip()
        api_key = self._prov_key_entry.get_text().strip()
        if not base_url:
            self._remote_fetch_status.set_text("Enter a Base URL first.")
            return
        self._remote_fetch_status.set_text(f"Querying {base_url} /v1/models…")
        self.ipc.call_async(
            {"cmd": "PROBE_OPENAI_MODELS", "base_url": base_url, "api_key": api_key},
            self._on_remote_probed,
        )

    def _on_remote_probed(self, res: dict[str, Any]) -> None:
        self._clear_group(self._remote_fetched_group, self._remote_fetched_rows)
        if not res.get("ok"):
            self._remote_fetch_status.set_text(f"Error: {res.get('error', 'request failed')}")
            return
        models = res.get("models") or []
        self._remote_fetch_status.set_text(f"Found {len(models)} models at endpoint.")
        for mid in models[:25]:
            row = Adw.ActionRow(title=mid)
            row.set_use_markup(False)
            add_btn = Gtk.Button(label="Use / Add", valign=Gtk.Align.CENTER)
            add_btn.connect("clicked", lambda _b, mname=mid: self._select_probed_model(mname))
            row.add_suffix(add_btn)
            self._remote_fetched_group.add(row)
            self._remote_fetched_rows.append(row)

    def _select_probed_model(self, model_name: str) -> None:
        self._prov_model_entry.set_text(model_name)
        self._on_add_remote_clicked()

    def _on_add_remote_clicked(self, *_args) -> None:
        name = self._prov_name_entry.get_text().strip() or "OpenAI-Compatible"
        base_url = self._prov_url_entry.get_text().strip()
        api_key = self._prov_key_entry.get_text().strip()
        model_name = self._prov_model_entry.get_text().strip()
        label = self._prov_label_entry.get_text().strip() or f"Remote · {model_name}"

        if not base_url or not model_name:
            self._remote_fetch_status.set_text("Base URL and Model ID are required.")
            return

        # Reuse matching provider by base_url if already saved
        providers = list(self._config.get("providers", []))
        prov_id = None
        for p in providers:
            if p.get("kind") == "openai_compat" and p.get("base_url", "").rstrip("/") == base_url.rstrip("/"):
                prov_id = p["id"]
                if api_key:
                    p["api_key"] = api_key
                p["name"] = name
                break
        if not prov_id:
            prov_id = f"openai_{uuid.uuid4().hex[:8]}"
            providers.append({
                "id": prov_id,
                "name": name,
                "kind": "openai_compat",
                "base_url": base_url.rstrip("/"),
                "api_key": api_key,
            })

        models = list(self._config.get("models", []))
        new_id = f"{prov_id}:{model_name}"
        if not any(m["id"] == new_id for m in models):
            models.append({
                "id": new_id,
                "provider_id": prov_id,
                "model_name": model_name,
                "label": label,
                "level": 10,
                "tier_name": "Remote",
                "enabled_in_menu": True,
                "disable_thinking": False,
                "num_ctx": 8192,
            })

        self.ipc.call_async(
            {"cmd": "UPDATE_CONFIG", "patch": {"providers": providers, "models": models}},
            self._on_config_loaded,
        )
        self._remote_fetch_status.set_text(f"Added {label} to available models.")

import Gio from 'gi://Gio';
import GLib from 'gi://GLib';
import GObject from 'gi://GObject';
import St from 'gi://St';

import {Extension} from 'resource:///org/gnome/shell/extensions/extension.js';
import * as Main from 'resource:///org/gnome/shell/ui/main.js';
import * as PanelMenu from 'resource:///org/gnome/shell/ui/panelMenu.js';
import * as PopupMenu from 'resource:///org/gnome/shell/ui/popupMenu.js';

const CallieIndicator = GObject.registerClass(
class CallieIndicator extends PanelMenu.Button {
    _init(extensionPath) {
        super._init(0.0, 'Callie Voice Assistant');

        this._extensionPath = extensionPath;
        this._cancellable = new Gio.Cancellable();
        this._subCancellable = null;
        this._subConn = null;
        this._reconnectSourceId = 0;
        this._destroyed = false;

        this._currentState = 'disconnected';
        this._activeModelId = '';
        this._modelsSignature = '';
        this._activeVoiceId = '';
        this._voicesSignature = '';
        this._listenMode = 'live';
        this._companionMode = 'companion';
        this._syncingListenMode = false;
        this._syncingCompanionMode = false;
        this._syncingThinkingSwitch = false;
        this._thinkingSupported = false;
        this._icons = {
            connected: Gio.FileIcon.new(Gio.File.new_for_path(`${extensionPath}/icons/callie-active.svg`)),
            sleep: Gio.FileIcon.new(Gio.File.new_for_path(`${extensionPath}/icons/callie-idle.svg`)),
            disconnected: Gio.FileIcon.new(Gio.File.new_for_path(`${extensionPath}/icons/callie-off.svg`)),
        };

        this._icon = new St.Icon({
            gicon: this._icons.disconnected,
            style_class: 'system-status-icon callie-panel-icon',
        });
        this.add_child(this._icon);

        this._statusItem = new PopupMenu.PopupMenuItem('Callie: connecting...', {
            reactive: false,
            can_focus: false,
        });
        this._statusItem.label.add_style_class_name('callie-status-label');

        this._modelHintItem = new PopupMenu.PopupMenuItem('Model: loading...', {
            reactive: false,
            can_focus: false,
        });
        this._modelHintItem.label.add_style_class_name('callie-sub-label');

        this._connectItem = new PopupMenu.PopupMenuItem('Start Listening (Connect)');
        this._sleepItem = new PopupMenu.PopupMenuItem('Sleep (Wake on "Callie")');
        this._disconnectItem = new PopupMenu.PopupMenuItem('Stop Listening (Disconnect)');
        this._liveItem = new PopupMenu.PopupMenuItem('Live');
        this._pushToTalkItem = new PopupMenu.PopupMenuItem('Push to Talk');
        this._spaceToSendItem = new PopupMenu.PopupMenuItem('Space to Send');
        this._thinkingItem = new PopupMenu.PopupSwitchMenuItem('Thinking', false);
        this._thinkingItem.setSensitive(false);

        this._connectItem.connect('activate', () => this._sendRpc({cmd: 'SET_STATE', state: 'connected'}));
        this._sleepItem.connect('activate', () => this._sendRpc({cmd: 'SET_STATE', state: 'sleep'}));
        this._disconnectItem.connect('activate', () => this._sendRpc({cmd: 'SET_STATE', state: 'disconnected'}));
        this._liveItem.connect('activate', () => this._setListenMode('live'));
        this._pushToTalkItem.connect('activate', () => this._setListenMode('push_to_talk'));
        this._spaceToSendItem.connect('activate', () => this._setListenMode('space_to_send'));
        this._thinkingItem.connect('toggled', (_item, state) => {
            if (this._syncingThinkingSwitch || !this._thinkingSupported)
                return;
            this._sendRpc({cmd: 'UPDATE_CONFIG', patch: {thinking_enabled: Boolean(state)}});
        });

        this._modeSubmenu = new PopupMenu.PopupSubMenuMenuItem('Mode: Companion');
        this._companionModeItem = new PopupMenu.PopupMenuItem('Companion');
        this._helpfulModeItem = new PopupMenu.PopupMenuItem('Helpful');
        this._companionModeItem.connect('activate', () => this._setCompanionMode('companion'));
        this._helpfulModeItem.connect('activate', () => this._setCompanionMode('helpful'));
        this._modeSubmenu.menu.addMenuItem(this._companionModeItem);
        this._modeSubmenu.menu.addMenuItem(this._helpfulModeItem);

        this._modelSubmenu = new PopupMenu.PopupSubMenuMenuItem('Active Model');
        this._manageModelsItem = new PopupMenu.PopupMenuItem('Manage Available Models…');
        this._manageModelsItem.connect('activate', () => this._launchUi('--models'));

        this._voiceSubmenu = new PopupMenu.PopupSubMenuMenuItem('Active Voice');
        this._voiceSettingsItem = new PopupMenu.PopupMenuItem('Voice & Speech Settings…');
        this._voiceSettingsItem.connect('activate', () => this._launchUi('--voices'));

        this._transcriptItem = new PopupMenu.PopupMenuItem('Show Live Transcript');
        this._transcriptItem.connect('activate', () => this._launchUi('--transcript'));

        this._memoriesItem = new PopupMenu.PopupMenuItem('Show Memories');
        this._memoriesItem.connect('activate', () => this._launchUi('--memories'));

        this._profileItem = new PopupMenu.PopupMenuItem('Show Profile');
        this._profileItem.connect('activate', () => this._launchUi('--profile'));

        this._tasksItem = new PopupMenu.PopupMenuItem('Show Tasks');
        this._tasksItem.connect('activate', () => this._launchUi('--tasks'));

        this._commandsItem = new PopupMenu.PopupMenuItem('Commands, Pointers & Settings…');
        this._commandsItem.connect('activate', () => this._launchUi('--commands'));

        this.menu.addMenuItem(this._statusItem);
        this.menu.addMenuItem(this._modelHintItem);
        this.menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());
        this.menu.addMenuItem(this._connectItem);
        this.menu.addMenuItem(this._sleepItem);
        this.menu.addMenuItem(this._disconnectItem);
        this.menu.addMenuItem(this._liveItem);
        this.menu.addMenuItem(this._pushToTalkItem);
        this.menu.addMenuItem(this._spaceToSendItem);
        this.menu.addMenuItem(this._thinkingItem);
        this.menu.addMenuItem(this._modeSubmenu);
        this.menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());
        this.menu.addMenuItem(this._modelSubmenu);
        this.menu.addMenuItem(this._manageModelsItem);
        this.menu.addMenuItem(this._voiceSubmenu);
        this.menu.addMenuItem(this._voiceSettingsItem);
        this.menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());
        this.menu.addMenuItem(this._transcriptItem);
        this.menu.addMenuItem(this._memoriesItem);
        this.menu.addMenuItem(this._profileItem);
        this.menu.addMenuItem(this._tasksItem);
        this.menu.addMenuItem(this._commandsItem);

        this._menuOpenId = this.menu.connect('open-state-changed', (_menu, isOpen) => {
            if (isOpen)
                this._sendRpc({cmd: 'STATUS'});
        });

        this._sendRpc({cmd: 'STATUS'});
        this._startSubscription();
    }

    _socketPath() {
        return GLib.build_filenamev([GLib.get_user_runtime_dir(), 'callie.sock']);
    }

    _setListenMode(mode) {
        if (this._syncingListenMode || mode === this._listenMode)
            return;
        this._sendRpc({cmd: 'UPDATE_CONFIG', patch: {listen_mode: mode}});
    }

    _setCompanionMode(mode) {
        if (this._syncingCompanionMode || mode === this._companionMode)
            return;
        this._sendRpc({cmd: 'UPDATE_CONFIG', patch: {companion_mode: mode}});
    }

    _launchUi(flag) {
        const uiBin = GLib.build_filenamev([GLib.get_home_dir(), '.local', 'bin', 'callie-ui']);
        try {
            Gio.Subprocess.new([uiBin, flag], Gio.SubprocessFlags.NONE);
        } catch (e) {
            logError(e, `Callie: failed to launch ${uiBin} ${flag}`);
        }
    }

    _applyStatus(status) {
        if (this._destroyed || !status)
            return;

        const state = status.call_state || 'disconnected';
        this._currentState = state;

        this._icon.gicon = this._icons[state] ?? this._icons.disconnected;

        this._connectItem.setSensitive(state !== 'connected');
        this._sleepItem.setSensitive(state !== 'sleep');
        this._disconnectItem.setSensitive(state !== 'disconnected');

        const listenMode = status.listen_mode || (status.space_to_send ? 'space_to_send' : 'live');
        this._listenMode = listenMode;
        this._liveItem.setSensitive(listenMode !== 'live');
        this._pushToTalkItem.setSensitive(listenMode !== 'push_to_talk');
        this._spaceToSendItem.setSensitive(listenMode !== 'space_to_send');

        const thinkingSupported = Boolean(status.thinking_supported);
        const thinkingOn = Boolean(status.thinking_enabled) && thinkingSupported;
        this._thinkingSupported = thinkingSupported;
        this._thinkingItem.setSensitive(thinkingSupported);
        this._thinkingItem.label.text = thinkingSupported ? 'Thinking' : 'Thinking (not on this model)';
        this._syncingThinkingSwitch = true;
        try {
            this._thinkingItem.setToggleState(thinkingOn);
        } finally {
            this._syncingThinkingSwitch = false;
        }

        const companionMode = status.companion_mode === 'helpful' ? 'helpful' : 'companion';
        this._companionMode = companionMode;
        this._modeSubmenu.label.text = companionMode === 'helpful' ? 'Mode: Helpful' : 'Mode: Companion';
        this._syncingCompanionMode = true;
        try {
            this._companionModeItem.setOrnament(
                companionMode === 'companion' ? PopupMenu.Ornament.DOT : PopupMenu.Ornament.NONE
            );
            this._helpfulModeItem.setOrnament(
                companionMode === 'helpful' ? PopupMenu.Ornament.DOT : PopupMenu.Ornament.NONE
            );
        } finally {
            this._syncingCompanionMode = false;
        }

        let statusText = 'Callie: Disconnected';
        if (state === 'connected') {
            const rem = status.sleep_remaining_sec;
            const proc = status.processing_state;
            const hasDraft = Boolean(status.has_pending_voice_draft);
            const holding = Boolean(status.ptt_holding);
            const modeLabel = listenMode === 'push_to_talk'
                ? 'Push to Talk'
                : (listenMode === 'space_to_send' ? 'Space-to-Send' : 'Live');
            if (proc === 'speaking')
                statusText = 'Callie: Connected · Speaking';
            else if (proc === 'thinking')
                statusText = 'Callie: Connected · Thinking…';
            else if (holding)
                statusText = 'Callie: Connected · Push to Talk · recording';
            else if (hasDraft)
                statusText = 'Callie: Connected · Draft ready (Space)';
            else if (typeof rem === 'number' && rem >= 0)
                statusText = `Callie: Connected · ${modeLabel} · sleep in ${Math.ceil(rem)}s`;
            else
                statusText = `Callie: Connected · ${modeLabel}`;
        } else if (state === 'sleep') {
            statusText = 'Callie: Sleep · Say "Callie" or "Kaly"';
        }
        this._statusItem.label.text = statusText;

        const activeId = status.active_model_id || '';
        const activeLabel = status.active_model_label || activeId || 'None';
        const activeVoiceId = status.active_voice_id || '';
        const activeVoiceLabel = status.active_voice_label || activeVoiceId || 'Default';
        const ptrCount = status.pointer_count ?? 0;
        const memCount = status.memory_count;
        const memPart = typeof memCount === 'number' ? ` · ${memCount} mems` : '';
        const modePrefix = this._companionMode === 'helpful' ? 'Helpful · ' : '';
        this._modelHintItem.label.text = `${modePrefix}${activeLabel} · Voice: ${activeVoiceLabel} · ${ptrCount} ptrs${memPart}`;

        const models = Array.isArray(status.models) ? status.models : [];
        const sig = `${activeId}::` + models.map(m => `${m.id}:${m.label}`).join('|');
        if (sig !== this._modelsSignature) {
            this._modelsSignature = sig;
            this._activeModelId = activeId;
            this._rebuildModelsMenu(models, activeId);
        }

        const voices = Array.isArray(status.voices) ? status.voices : [];
        const vSig = `${activeVoiceId}::` + voices.map(v => `${v.id}:${v.name}`).join('|');
        if (vSig !== this._voicesSignature) {
            this._voicesSignature = vSig;
            this._activeVoiceId = activeVoiceId;
            this._rebuildVoicesMenu(voices, activeVoiceId);
        }
    }

    _rebuildModelsMenu(models, activeId) {
        this._modelSubmenu.menu.removeAll();
        if (!models.length) {
            const emptyItem = new PopupMenu.PopupMenuItem('No enabled models', {
                reactive: false,
                can_focus: false,
            });
            this._modelSubmenu.menu.addMenuItem(emptyItem);
            return;
        }

        for (const m of models) {
            const label = m.label || m.model_name || m.id;
            const item = new PopupMenu.PopupMenuItem(label);
            item.setOrnament(
                m.id === activeId ? PopupMenu.Ornament.DOT : PopupMenu.Ornament.NONE
            );
            item.connect('activate', () => {
                this._sendRpc({cmd: 'SET_MODEL', model_id: m.id});
            });
            this._modelSubmenu.menu.addMenuItem(item);
        }
    }

    _rebuildVoicesMenu(voices, activeVoiceId) {
        this._voiceSubmenu.menu.removeAll();
        if (!voices.length) {
            const emptyItem = new PopupMenu.PopupMenuItem('No voices available', {
                reactive: false,
                can_focus: false,
            });
            this._voiceSubmenu.menu.addMenuItem(emptyItem);
            return;
        }

        for (const v of voices) {
            const item = new PopupMenu.PopupMenuItem(v.name || v.id);
            item.setOrnament(
                v.id === activeVoiceId ? PopupMenu.Ornament.DOT : PopupMenu.Ornament.NONE
            );
            item.connect('activate', () => {
                this._sendRpc({cmd: 'SET_VOICE', voice_id: v.id});
            });
            this._voiceSubmenu.menu.addMenuItem(item);
        }
    }

    _sendRpc(payloadObj) {
        if (this._destroyed || !this._cancellable)
            return;

        const address = Gio.UnixSocketAddress.new(this._socketPath());
        const client = new Gio.SocketClient();

        client.connect_async(address, this._cancellable, (src, res) => {
            if (this._destroyed)
                return;

            let conn = null;
            try {
                conn = src.connect_finish(res);
                const out = conn.get_output_stream();
                const bytes = new TextEncoder().encode(`${JSON.stringify(payloadObj)}\n`);
                out.write_all(bytes, this._cancellable);
                out.flush(this._cancellable);

                const input = new Gio.DataInputStream({
                    base_stream: conn.get_input_stream(),
                });
                input.read_line_async(GLib.PRIORITY_DEFAULT, this._cancellable, (inSrc, inRes) => {
                    try {
                        const [line] = inSrc.read_line_finish_utf8(inRes);
                        if (line) {
                            const msg = JSON.parse(line);
                            if (msg.status)
                                this._applyStatus(msg.status);
                        }
                    } catch (e) {
                        if (!e.matches(Gio.IOErrorEnum, Gio.IOErrorEnum.CANCELLED))
                            logError(e, 'Callie: failed reading RPC reply');
                    } finally {
                        try {
                            conn?.close(null);
                        } catch (_ignore) {
                        }
                    }
                });
            } catch (e) {
                try {
                    conn?.close(null);
                } catch (_ignore) {
                }
                if (!e.matches(Gio.IOErrorEnum, Gio.IOErrorEnum.CANCELLED)) {
                    this._statusItem.label.text = 'Callie: daemon offline';
                    this._icon.gicon = this._icons.disconnected;
                }
            }
        });
    }

    _startSubscription() {
        if (this._destroyed)
            return;

        this._stopSubscription();
        this._subCancellable = new Gio.Cancellable();

        const address = Gio.UnixSocketAddress.new(this._socketPath());
        const client = new Gio.SocketClient();
        client.connect_async(address, this._subCancellable, (src, res) => {
            if (this._destroyed)
                return;
            try {
                const conn = src.connect_finish(res);
                this._subConn = conn;
                const out = conn.get_output_stream();
                const payload = new TextEncoder().encode(`${JSON.stringify({cmd: 'SUBSCRIBE'})}\n`);
                out.write_all(payload, this._subCancellable);
                out.flush(this._subCancellable);

                const input = new Gio.DataInputStream({
                    base_stream: conn.get_input_stream(),
                });
                this._readNextEvent(input);
            } catch (e) {
                if (!e.matches(Gio.IOErrorEnum, Gio.IOErrorEnum.CANCELLED))
                    this._scheduleReconnect();
            }
        });
    }

    _readNextEvent(input) {
        if (this._destroyed || !this._subCancellable)
            return;

        input.read_line_async(GLib.PRIORITY_DEFAULT, this._subCancellable, (src, res) => {
            if (this._destroyed)
                return;
            try {
                const [line] = src.read_line_finish_utf8(res);
                if (line === null) {
                    this._scheduleReconnect();
                    return;
                }
                if (line.trim()) {
                    const evt = JSON.parse(line);
                    if (evt.status)
                        this._applyStatus(evt.status);
                    else if (evt.event === 'status' && evt.data)
                        this._applyStatus(evt.data);
                }
                this._readNextEvent(input);
            } catch (e) {
                if (!e.matches(Gio.IOErrorEnum, Gio.IOErrorEnum.CANCELLED))
                    this._scheduleReconnect();
            }
        });
    }

    _scheduleReconnect() {
        this._stopSubscription();
        if (this._destroyed || this._reconnectSourceId)
            return;
        this._statusItem.label.text = 'Callie: reconnecting…';
        this._icon.gicon = this._icons.disconnected;
        this._reconnectSourceId = GLib.timeout_add_seconds(GLib.PRIORITY_DEFAULT, 2, () => {
            this._reconnectSourceId = 0;
            if (!this._destroyed)
                this._startSubscription();
            return GLib.SOURCE_REMOVE;
        });
    }

    _stopSubscription() {
        if (this._subCancellable) {
            this._subCancellable.cancel();
            this._subCancellable = null;
        }
        if (this._subConn) {
            try {
                this._subConn.close(null);
            } catch (_ignore) {
            }
            this._subConn = null;
        }
    }

    destroy() {
        this._destroyed = true;
        if (this._reconnectSourceId) {
            GLib.source_remove(this._reconnectSourceId);
            this._reconnectSourceId = 0;
        }
        if (this._menuOpenId) {
            this.menu.disconnect(this._menuOpenId);
            this._menuOpenId = 0;
        }
        this._stopSubscription();
        this._cancellable?.cancel();
        this._cancellable = null;
        super.destroy();
    }
});

export default class CallieExtension extends Extension {
    enable() {
        this._indicator = new CallieIndicator(this.path);
        Main.panel.addToStatusArea(this.uuid, this._indicator);
    }

    disable() {
        this._indicator?.destroy();
        this._indicator = null;
    }
}

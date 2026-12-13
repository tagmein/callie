# Callie

**Callie** is a local-first Linux desktop voice assistant that combines a `<2 ms` deterministic decision tree, local speech recognition (`whisper.cpp`), neural text-to-speech (`piper`), persistent long-term memories, custom voice trigger pointers, and hot-swappable local or OpenAI-compatible LLMs—integrated cleanly with PipeWire, systemd, a GTK4/Libadwaita companion app, and a GNOME Shell top-bar extension.

---

## Key Features & Architecture

### 1. Tri-State Call Lifecycle
* **Disconnected** — Microphone capture stopped.
* **Sleep** — Low-overhead listening solely for the wake word (`"Callie"` or `"Kaly"`, plus curated phonetic STT variants like `"Kaylee"`, `"Collie"`, etc.), with an optional toggle to trigger saved voice pointers directly without saying the wake word first.
* **Connected** — Active conversation with a configurable auto-sleep inactivity timer (default `30s`). Listening is **Live** (send each phrase), **Push to Talk** (hold `Space` and send only that audio), or **Space to Send** (buffer a draft, `Space` to send, `Esc` to discard).

### 2. Hybrid 3-Tier Router (`callie/router.py`)
* **Tier 0 — Deterministic Decision Tree (`callie/decision_tree.py`)**: Instant `<2 ms` local execution with zero LLM tokens for time/date, CPU/RAM/disk/battery status, PipeWire volume/mute, MPRIS media playback, countdown timers, desktop app launching, screen locking, live model/voice/setting changes, user commands, and **Voice Trigger Pointers**.
* **Tier 0.5 & Tier 1 — Intent Gate & JSON Decision Router**: Fast bypass for ordinary conversation and memory queries, with structured JSON schema classification and post-decision semantic validation for natural-language command variations and dynamic command creation.
* **Tier 2 — Conversational LLM + Persistent Memory Tools (`callie/memory.py`)**: TTS-friendly prose generation (stripped of markdown, LaTeX, thinking tags, and emojis) with 6 persistent memory tools (`save_memory`, `search_memories`, `list_memories`, `update_memory`, `delete_memory`, `clear_memories`) and proactive memory context injection.

### 3. Audio DSP, Spectral VAD & Local Whisper STT (`callie/audio.py`, `callie/stt.py`)
* 16 kHz mono PCM capture over PipeWire (`pw-record`), FFT high-pass filtering (removes DC offset and 50/60 Hz hum), and 50%-overlap STFT Wiener stationary noise reduction.
* Spectral-flatness VAD and duplex echo gating (ignores mic audio during TTS and harmonic earcon chimes) to prevent static lockups and self-triggering.
* Local `whisper.cpp` (`pywhispercpp`) decoding with adaptive encoder context sizing, confidence gating, and anti-hallucination filtering.
* Built-in **3-second mic calibration** and an interactive **5-sentence STT preset benchmark** (`Balanced`, `Noisy / Static Mic`, `High Accuracy`, `Quiet Room / Fast`) accessible via `callie-ui --stt` or `./scripts/benchmark_stt.py --record`.

### 4. Neural Voices & Hot-Swappable Models (`callie/voices.py`, `callie/tts.py`, `callie/llm_client.py`)
* **Local Neural Piper TTS**: Ships with 5 pre-installed voices (`Callie`, `Lessac HD`, `Amy`, `Ryan HD`, `Cori HD`) plus one-click catalog downloads and Speech Dispatcher fallback—with live speed, volume, expressiveness, cadence, and sentence-pause controls.
* **Local Ollama Spectrum + OpenAI-Compatible APIs**: Hot-swap mid-session between local Ollama tiers (`L1 · Reflex qwen3:0.6b` through `L4 · Adept qwen3.5:4b` and `L6 · Max Ceiling qwen3:30b-instruct`) or any OpenAI-compatible endpoint (`vLLM`, `llama-server`, `LiteLLM`, `OpenRouter`, `OpenAI`) in `callie-ui --models`. A Thinking switch in the top-bar menu and live transcript turns reasoning on or off for models that support it.

### 5. Desktop Integration
* **GNOME Shell Extension (`gnome-extension/callie@local`)**: Supports GNOME Shell 45–51 with top-bar status indicator, call state controls, Live / Push to Talk / Space to Send, and live model/voice menus.
* **GTK4 + Libadwaita Companion App (`callie-ui`)**: Live transcript feed, Memory manager tab, Models manager, Voices & Speech tuning, Voice Recognition calibration/benchmarking, and Registry inspector communicating with `callied` over a `0600` Unix domain socket.

---

## Requirements

* **OS**: Linux desktop with PipeWire + WirePlumber (`pw-record`, `pw-play`, `wpctl`)
* **UI / Shell**: GTK 4, Libadwaita, PyGObject (`gi`), and optionally GNOME Shell 45–51 for the panel indicator (`callie-ui` works standalone on any desktop)
* **Python**: 3.11+
* **LLM Backend**: Local [Ollama](https://ollama.com/) 0.30.0 or newer (`http://127.0.0.1:11434`; current `qwen3.5` library builds refuse older servers) or any OpenAI-compatible HTTP endpoint
* **Optional**: `playerctl` for MPRIS media control, `speech-dispatcher` (`python3-speechd`) for fallback TTS

---

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/tagmein/callie.git
cd callie
```

### 2. Install dependencies & speech models
On Fedora Linux:
```bash
./scripts/install_deps.sh
```
This installs the required Fedora packages, downloads Whisper's `ggml-base.en.bin` (~142 MB) to `~/.local/share/callie/models/whisper/`, downloads the default Piper neural voices to `~/.local/share/callie/models/piper/`, and verifies Python imports. Fedora 45's Ollama package is 0.24.0, which cannot pull `qwen3.5`. When `/usr/bin/ollama` is older than 0.30.0, the script upgrades the Ollama packages (`ollama`, `ollama-base`, `ollama-rocm`, `ollama-vulkan`) from Fedora Rawhide.

On other Linux distributions:
1. Install system packages for PipeWire utilities (`pw-record`, `pw-play`), WirePlumber (`wpctl`), GTK 4, Libadwaita, PyGObject (`python3-gi` / `python3-gobject`), `curl`, and Ollama 0.30.0 or newer.
2. Install Python dependencies in your environment:
   ```bash
   pip install -r requirements.txt
   ```
   *(Or install the package in editable mode with `pip install -e .`.)*
3. Download `ggml-base.en.bin` and Piper voices using the URLs in `scripts/install_deps.sh` (or download voices later inside `callie-ui --voices`).

### 3. Install user services, desktop launcher & GNOME extension
```bash
./scripts/install.sh
```
This script:
1. Installs `~/.local/bin/callie-ui` and `~/.local/share/applications/org.callie.DesktopUI.desktop`.
2. Installs and starts user systemd services `callie-ollama.service` and `callied.service`.
3. Packs, installs, and enables `callie@local` in GNOME Shell.

> **Notes:**
> * On GNOME Shell / Wayland, you may need to log out and back in once for GNOME Shell to discover a newly installed extension UUID (`callie@local`).
> * `systemd/callie-ollama.service` enables `OLLAMA_VULKAN=1` and binds `127.0.0.1:11434`. The binary it starts is chosen in Manage Models (Local Ollama). An empty choice uses the newest installed `ollama` that can load qwen3.5. If you already run a system-wide `ollama.service` or use NVIDIA CUDA/ROCm, edit or mask `~/.config/systemd/user/callie-ollama.service` accordingly.

### 4. Optional: Pull & benchmark models or calibrate your mic
Pull and benchmark the local Ollama spectrum:
```bash
./scripts/benchmark_models.py
```
Calibrate your microphone and benchmark STT presets interactively (or use the **Voice Recognition** tab in `callie-ui --stt`):
```bash
./scripts/benchmark_stt.py --record --apply-best
```

---

## Launching the UI

```bash
callie-ui              # Live Transcript & Memories
callie-ui --models     # Local Ollama & OpenAI-compatible endpoint manager
callie-ui --voices     # Piper neural voices & speech parameters
callie-ui --stt        # Mic calibration & STT preset benchmark
callie-ui --commands   # Voice pointers, custom commands & call settings
```

---

## Voice Command Examples

| Category | Example Utterances |
| :--- | :--- |
| **Wake / Sleep** | `"Callie"`, `"Hey Callie, what's the time?"`, `"Go to sleep"`, `"Disconnect"` |
| **System & Desktop** | `"What's today's date?"`, `"System status"`, `"Open terminal"`, `"Lock screen"` |
| **Audio & Media** | `"Turn volume up by 15 percent"`, `"Mute audio"`, `"Pause music"`, `"Next song"` |
| **Timers** | `"Set a timer for two and a half minutes for tea"`, `"Cancel all timers"` |
| **Voice Pointers** | `"Tell me the time when I say pineapple"` → `"pineapple"` → `"Unset that pointer"` |
| **Custom Commands** | `"Create a command called morning check that reports time and status"` → `"Run morning check"` |
| **Long-Term Memory** | `"Remember that I prefer oat milk lattes"`, `"List my memories"`, `"Forget that"` |
| **Live Settings** | `"Switch to level 2"`, `"Use British voice"`, `"Speak faster"`, `"Switch to push to talk"`, `"Enable press space to send"` |

---

## Configuration, State & Privacy

All runtime configuration, models, and personal memories stay local on your machine outside the repository:

| Path | Purpose | Permissions |
| :--- | :--- | :--- |
| `~/.config/callie/config.json` | Providers, API keys, active model/voice, VAD/STT settings | `0600` |
| `~/.local/share/callie/registry.json` | Dynamic user commands and voice trigger pointers | `0600` |
| `~/.local/share/callie/memories.json` | Persistent long-term user memories | `0600` |
| `~/.local/share/callie/models/` | Downloaded Whisper and Piper ONNX model files | User-owned |
| `$XDG_RUNTIME_DIR/callie.sock` | Local daemon Unix domain IPC socket | `0600` |

---

## Development & Testing

Run the automated unit and integration test suite (uses local mock HTTP servers; requires no live mic or GPU):
```bash
python3 -B -m unittest discover -s tests -v
```

Run the multi-turn conversational & routing evaluation harness against local Ollama:
```bash
./scripts/eval_responses.py
```

---

## Uninstalling

Remove systemd services, launcher scripts, desktop entry, and the GNOME extension:
```bash
./scripts/uninstall.sh
```
To also delete saved configuration, memories, voice pointers, and downloaded models (`~/.config/callie` and `~/.local/share/callie`):
```bash
./scripts/uninstall.sh --purge
```

---

## License

Licensed under the [MIT License](LICENSE).

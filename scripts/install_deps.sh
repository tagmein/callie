#!/usr/bin/env bash
set -euo pipefail

PKGS=(
    ollama
    python3-pywhispercpp
    python3-numpy
    python3-onnxruntime
    python3-piper-tts
    python3-httpx
    python3-rapidfuzz
    python3-psutil
    python3-gobject
    gtk4
    libadwaita
    python3-speechd
    speech-dispatcher
    pipewire-utils
    wireplumber
    curl
)

MISSING=()
for pkg in "${PKGS[@]}"; do
    if ! rpm -q "$pkg" >/dev/null 2>&1; then
        MISSING+=("$pkg")
    fi
done

for opt_pkg in ollama-base ollama-vulkan; do
    if ! rpm -q "$opt_pkg" >/dev/null 2>&1 && dnf info -q "$opt_pkg" >/dev/null 2>&1; then
        MISSING+=("$opt_pkg")
    fi
done

if (( ${#MISSING[@]} > 0 )); then
    echo "Installing missing Fedora packages: ${MISSING[*]}"
    pkexec dnf install -y --repo=fedora --repo=updates "${MISSING[@]}"
else
    echo "All required Fedora packages are already installed."
fi

MODEL_DIR="${HOME}/.local/share/callie/models/whisper"
MODEL_PATH="${MODEL_DIR}/ggml-base.en.bin"
MODEL_URL="https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin"

mkdir -p "${MODEL_DIR}"
if [[ ! -s "${MODEL_PATH}" ]]; then
    echo "Downloading whisper.cpp ggml-base.en.bin (~142 MB) to ${MODEL_PATH}..."
    curl -L --fail --progress-bar -o "${MODEL_PATH}.tmp" "${MODEL_URL}"
    mv "${MODEL_PATH}.tmp" "${MODEL_PATH}"
else
    echo "Whisper model already present at ${MODEL_PATH}"
fi

PIPER_DIR="${HOME}/.local/share/callie/models/piper"
PIPER_BASE="https://huggingface.co/rhasspy/piper-voices/resolve/main"
PIPER_VOICES=(
    "en/en_US/hfc_female/medium/en_US-hfc_female-medium"
    "en/en_US/lessac/high/en_US-lessac-high"
    "en/en_US/amy/medium/en_US-amy-medium"
    "en/en_US/ryan/high/en_US-ryan-high"
    "en/en_GB/cori/high/en_GB-cori-high"
)

mkdir -p "${PIPER_DIR}"
for rel in "${PIPER_VOICES[@]}"; do
    base_name="$(basename "${rel}")"
    for ext in ".onnx" ".onnx.json"; do
        dst="${PIPER_DIR}/${base_name}${ext}"
        if [[ ! -s "${dst}" ]]; then
            echo "Downloading Piper voice ${base_name}${ext}..."
            curl -L --fail --progress-bar -o "${dst}.tmp" "${PIPER_BASE}/${rel}${ext}"
            mv "${dst}.tmp" "${dst}"
        else
            echo "Piper voice file already present: ${dst}"
        fi
    done
done

echo "Verifying Python imports..."
python3 -B - <<'PY'
import inspect
import gi
gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Gtk, Adw
import numpy
import onnxruntime
import speechd
import httpx
import rapidfuzz
import psutil
from pywhispercpp.model import Model
import piper
import piper.voice
import piper.config

print("Imports OK! pywhispercpp.model.Model signature:", inspect.signature(Model.__init__))
print("Model.transcribe signature:", inspect.signature(Model.transcribe))
print("piper.voice exports:", [x for x in dir(piper.voice) if not x.startswith("_")])
print("PiperVoice.load:", inspect.signature(piper.voice.PiperVoice.load))
print("PiperVoice.synthesize:", inspect.signature(piper.voice.PiperVoice.synthesize))
print("PiperVoice.synthesize_wav:", inspect.signature(piper.voice.PiperVoice.synthesize_wav))
if hasattr(piper.config, "SynthesisConfig"):
    print("SynthesisConfig:", inspect.signature(piper.config.SynthesisConfig))
PY

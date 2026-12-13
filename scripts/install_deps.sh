#!/usr/bin/env bash
set -euo pipefail

PKGS=(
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
    android-tools
)

MISSING=()
for pkg in "${PKGS[@]}"; do
    if ! rpm -q "$pkg" >/dev/null 2>&1; then
        MISSING+=("$pkg")
    fi
done

if (( ${#MISSING[@]} > 0 )); then
    echo "Installing missing Fedora packages: ${MISSING[*]}"
    pkexec dnf install -y --repo=fedora --repo=updates "${MISSING[@]}"
else
    echo "All required Fedora packages are already installed."
fi

# qwen3.5 library builds set requires=0.30.0. Fedora 45 ships Ollama 0.24.0,
# which answers those pulls with HTTP 412. Rawhide's ollama packages are a
# closed set (ollama, ollama-base, ollama-rocm, ollama-vulkan) and do not
# pull the rest of Rawhide.
OLLAMA_MIN="0.30.0"
RAWHIDE_REPO="https://dl.fedoraproject.org/pub/fedora/linux/development/rawhide/Everything/x86_64/os/"

ollama_client_version() {
    local bin="$1"
    [[ -x "$bin" ]] || return 1
    OLLAMA_HOST=127.0.0.1:1 "$bin" --version 2>&1 | sed -n 's/.*client version is //p' | head -n 1
}

version_at_least() {
    local ver="$1" min="$2" lowest
    [[ "$ver" =~ ^[0-9]+(\.[0-9]+){1,2}$ ]] || return 1
    lowest="$(printf '%s\n%s\n' "$min" "$ver" | sort -V | head -n 1)"
    [[ "$lowest" == "$min" ]]
}

echo "Checking Ollama (qwen3.5 needs ${OLLAMA_MIN} or newer)..."
OLLAMA_VER="$(ollama_client_version /usr/bin/ollama || true)"
if version_at_least "$OLLAMA_VER" "$OLLAMA_MIN"; then
    echo "Distro Ollama ${OLLAMA_VER} can load qwen3.5."
else
    echo "Distro Ollama is ${OLLAMA_VER:-not installed}. Upgrading the Ollama packages from Fedora Rawhide..."
    pkexec dnf install -y --setopt=install_weak_deps=False \
        --repofrompath=rawhide,"${RAWHIDE_REPO}" \
        --repo=rawhide \
        ollama
    OLLAMA_VER="$(ollama_client_version /usr/bin/ollama || true)"
    if ! version_at_least "$OLLAMA_VER" "$OLLAMA_MIN"; then
        echo "Ollama is still ${OLLAMA_VER:-missing} after the upgrade; qwen3.5 needs ${OLLAMA_MIN}." >&2
        exit 1
    fi
    echo "Distro Ollama is now ${OLLAMA_VER}."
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

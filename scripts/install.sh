#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCAL_BIN="${HOME}/.local/bin"
SYSTEMD_USER_DIR="${HOME}/.config/systemd/user"
APPS_DIR="${HOME}/.local/share/applications"
EXT_SRC="${PROJECT_DIR}/gnome-extension/callie@local"
EXT_BUILD="$(mktemp -d)"
trap 'rm -rf "${EXT_BUILD}"' EXIT

echo "1. Installing callie-ui launcher and desktop entry..."
mkdir -p "${LOCAL_BIN}" "${SYSTEMD_USER_DIR}" "${APPS_DIR}"

cat > "${LOCAL_BIN}/callie-ui" <<EOF
#!/usr/bin/env bash
export PYTHONPATH="${PROJECT_DIR}\${PYTHONPATH:+:\$PYTHONPATH}"
exec /usr/bin/python3 -m callie.ui.app "\$@"
EOF
chmod +x "${LOCAL_BIN}/callie-ui"

cat > "${APPS_DIR}/org.callie.DesktopUI.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Callie Live Transcript
Comment=Live audio transcript, models manager, and voice pointer settings for Callie
Exec=${LOCAL_BIN}/callie-ui --transcript
Icon=audio-input-microphone
Terminal=false
Categories=Utility;AudioVideo;
EOF

echo "2. Installing and starting user systemd services..."
cp "${PROJECT_DIR}/systemd/callie-ollama.service" "${SYSTEMD_USER_DIR}/callie-ollama.service"
python3 -B - "${PROJECT_DIR}/systemd/callied.service" "${SYSTEMD_USER_DIR}/callied.service" "${PROJECT_DIR}" <<'PY'
import pathlib, sys
src, dst, proj = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
dst.write_text(src.read_text(encoding="utf-8").replace("@PROJECT_DIR@", proj), encoding="utf-8")
PY
systemctl --user daemon-reload
systemctl --user enable --now callie-ollama.service
systemctl --user enable --now callied.service
systemctl --user restart callied.service

echo "3. Packing and installing GNOME Shell extension (callie@local)..."
gnome-extensions pack "${EXT_SRC}" \
    --force \
    --out-dir="${EXT_BUILD}" \
    --extra-source="icons" \
    --extra-source="stylesheet.css"

gnome-extensions install --force "${EXT_BUILD}/callie@local.shell-extension.zip"
if ! gnome-extensions enable callie@local 2>/dev/null; then
    echo "GNOME Shell has not hot-discovered callie@local yet; pre-enabling in gsettings for next login..."
    python3 - <<'PY'
import ast, subprocess
raw = subprocess.check_output(["gsettings", "get", "org.gnome.shell", "enabled-extensions"], text=True).strip()
exts = ast.literal_eval(raw) if raw.startswith("[") else []
if "callie@local" not in exts:
    exts.append("callie@local")
    subprocess.run(["gsettings", "set", "org.gnome.shell", "enabled-extensions", str(exts)], check=True)
print("org.gnome.shell enabled-extensions:", exts)
PY
fi

echo "4. Installation summary:"
systemctl --user is-active callie-ollama.service callied.service
gnome-extensions info callie@local 2>&1 || echo "Note: callie@local is unpacked at ~/.local/share/gnome-shell/extensions/callie@local and pre-enabled; log out & back in once so GNOME Shell on Wayland discovers the new UUID."

#!/usr/bin/env bash
set -euo pipefail

PURGE=false
for arg in "$@"; do
    case "$arg" in
        --purge)
            PURGE=true
            ;;
        -h|--help)
            echo "Usage: $0 [--purge]"
            echo "  --purge   Also delete ~/.config/callie and ~/.local/share/callie (config, memories, models)"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 1
            ;;
    esac
done

LOCAL_BIN="${HOME}/.local/bin"
SYSTEMD_USER_DIR="${HOME}/.config/systemd/user"
APPS_DIR="${HOME}/.local/share/applications"

echo "1. Stopping and removing user systemd services..."
systemctl --user disable --now callied.service 2>/dev/null || true
systemctl --user disable --now callie-ollama.service 2>/dev/null || true
rm -f "${SYSTEMD_USER_DIR}/callied.service" "${SYSTEMD_USER_DIR}/callie-ollama.service"
systemctl --user daemon-reload 2>/dev/null || true

echo "2. Removing GNOME Shell extension (callie@local)..."
gnome-extensions disable callie@local 2>/dev/null || true
gnome-extensions uninstall callie@local 2>/dev/null || true

echo "3. Removing launcher and desktop entry..."
rm -f "${LOCAL_BIN}/callie-ui" "${APPS_DIR}/org.callie.DesktopUI.desktop"

if [[ "${PURGE}" == "true" ]]; then
    echo "4. Purging Callie config, memories, and downloaded models..."
    rm -rf "${HOME}/.config/callie" "${HOME}/.local/share/callie"
else
    echo "4. Preserved user config, memories, voice pointers, and models in:"
    echo "   - ${HOME}/.config/callie"
    echo "   - ${HOME}/.local/share/callie"
    echo "   Re-run with --purge to delete those directories too."
fi

echo "Uninstall complete."

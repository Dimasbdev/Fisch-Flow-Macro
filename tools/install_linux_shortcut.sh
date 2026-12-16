#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_DIR="${HOME}/.local/share/applications"
DESKTOP_FILE="${APP_DIR}/fischflow.desktop"

mkdir -p "${APP_DIR}"

cat > "${DESKTOP_FILE}" <<EOF
[Desktop Entry]
Name=FischFlow
Comment=Cross-platform fishing automation utility for Roblox Fisch
Exec=/usr/bin/env python3 ${REPO_DIR}/main.py
Path=${REPO_DIR}
Icon=input-gaming
Terminal=false
Type=Application
Categories=Game;Utility;
StartupNotify=true
EOF

chmod +x "${DESKTOP_FILE}"
if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "${APP_DIR}" >/dev/null 2>&1 || true
fi

echo "Installed desktop launcher: ${DESKTOP_FILE}"

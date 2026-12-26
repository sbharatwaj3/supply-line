#!/bin/sh
# Installs Supply Line as one global command called: supplyline
# It uses pipx when you have it. Without pipx it makes a private Python folder and links the command.
set -eu
cd "$(dirname "$0")"

case "$(uname)" in
    MINGW* | MSYS* | CYGWIN*) exec cmd.exe //c install.cmd ;; # Git Bash on Windows
esac

PY=""
for name in python3.14 python3.13 python3.12 python3.11 python3 python; do
    if command -v "$name" >/dev/null 2>&1 &&
        "$name" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then
        PY=$(command -v "$name")
        break
    fi
done
if [ -z "$PY" ]; then
    echo "Supply Line needs Python 3.11 or newer. Get it from python.org, then run this again."
    exit 1
fi

if command -v pipx >/dev/null 2>&1; then
    PIPX="pipx"
elif "$PY" -m pipx --version >/dev/null 2>&1; then
    PIPX="$PY -m pipx"
else
    PIPX=""
fi

if [ -n "$PIPX" ]; then
    $PIPX install --force --python "$PY" .
    BIN=$($PIPX environment --value PIPX_BIN_DIR 2>/dev/null || echo "$HOME/.local/bin")
    if [ "$(uname)" = "Darwin" ]; then # the spare solver needs macOS 15 or newer; optional
        $PIPX inject supplyline cbcbox >/dev/null 2>&1 || true
    fi
    $PIPX ensurepath >/dev/null 2>&1 || true
else
    echo "pipx is not here, so I am making a private Python folder instead."
    APP="$HOME/.local/share/supplyline"
    BIN="$HOME/.local/bin"
    "$PY" -m venv --clear "$APP"
    "$APP/bin/python" -m pip install --disable-pip-version-check --quiet .
    if [ "$(uname)" = "Darwin" ]; then
        "$APP/bin/python" -m pip install --disable-pip-version-check --quiet cbcbox >/dev/null 2>&1 || true
    fi
    mkdir -p "$BIN"
    ln -sf "$APP/bin/supplyline" "$BIN/supplyline"
fi

echo
case ":$PATH:" in
    *":$BIN:"*) echo "Done! From any folder, type: supplyline" ;;
    *)
        echo "Done! Open a new terminal window and type: supplyline"
        echo "If it says 'command not found', add this line to your shell's start-up file:"
        echo "    export PATH=\"$BIN:\$PATH\""
        ;;
esac

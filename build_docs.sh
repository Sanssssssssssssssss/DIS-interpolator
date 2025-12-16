#!/usr/bin/env bash
set -euo pipefail

# 1) Go to repo root (prefer git root; fallback to script dir)
if git rev-parse --show-toplevel >/dev/null 2>&1; then
  cd "$(git rev-parse --show-toplevel)"
else
  cd "$(dirname "$0")"
fi

echo "Checking Sphinx installation..."
if ! python -c 'import importlib.util; raise SystemExit(0 if importlib.util.find_spec("sphinx") else 1)'; then
  echo "Sphinx not found. Attempting to install into current environment..."

  # Ensure pip exists for this python
  if ! python -m pip --version >/dev/null 2>&1; then
    echo "Error: pip is not available for this Python interpreter."
    echo "Try:"
    echo "  python -m ensurepip --upgrade"
    exit 1
  fi

  # Upgrade pip tooling (best-effort)
  python -m pip install -U pip setuptools wheel >/dev/null 2>&1 || true

  # Install Sphinx (and optionally common docs deps)
  python -m pip install sphinx

  # Optional: uncomment if your docs use these
  # python -m pip install sphinx-rtd-theme myst-parser sphinx-autodoc-typehints

  # Re-check
  if ! python -c 'import sphinx; print("Sphinx version:", sphinx.__version__)' >/dev/null 2>&1; then
    echo "Error: Sphinx installation failed."
    exit 1
  fi

  echo "Sphinx installed successfully."
fi


echo "Building Sphinx documentation..."
python -m sphinx -b html docs docs/_build/html -W

INDEX="docs/_build/html/index.html"

if [[ ! -f "$INDEX" ]]; then
  echo "Build completed, but index.html was not found at: $INDEX"
  exit 1
fi

# Absolute path to index.html (Linux-style path even in WSL)
ABS_INDEX="$(cd "$(dirname "$INDEX")" && pwd)/$(basename "$INDEX")"

is_wsl() {
  grep -qiE "microsoft|wsl" /proc/version 2>/dev/null || [[ -n "${WSL_INTEROP-}" ]]
}

# Convert an absolute Linux path to a Windows file:// URL if in WSL
# Example:
#   /mnt/d/cx272/docs/_build/html/index.html
# -> file:///D:/cx272/docs/_build/html/index.html
make_file_url() {
  local abs_path="$1"

  if is_wsl; then
    local win_path
    win_path="$(wslpath -w "$abs_path")"                  # D:\cx272\docs\_build\html\index.html
    local win_slash="${win_path//\\//}"                   # D:/cx272/docs/_build/html/index.html
    local url="file:///${win_slash}"                      # file:///D:/...
    url="${url// /%20}"                                   # encode spaces (basic)
    echo "$url"
  else
    local url="file://$abs_path"
    url="${url// /%20}"
    echo "$url"
  fi
}

open_in_default_browser() {
  local url="$1"

  if is_wsl; then
    # Prefer wslview if available; else use Windows PowerShell Start-Process
    if command -v wslview >/dev/null 2>&1; then
      wslview "$url" >/dev/null 2>&1 || true
    else
      powershell.exe -NoProfile -Command "Start-Process '$url'" >/dev/null 2>&1 || true
    fi
  else
    if command -v xdg-open >/dev/null 2>&1; then
      xdg-open "$url" >/dev/null 2>&1 || true
    else
      open "$url" >/dev/null 2>&1 || true
    fi
  fi
}

FILE_URL="$(make_file_url "$ABS_INDEX")"

echo
echo "The HTML pages are in: docs/_build/html"
echo "HTML documentation built at:"
echo "  $ABS_INDEX"
echo
echo "Open in a standard browser via (file://):"
echo "  $FILE_URL"
echo

echo "Opening documentation in default browser..."
open_in_default_browser "$FILE_URL"

echo "Done."

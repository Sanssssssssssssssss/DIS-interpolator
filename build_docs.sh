#!/usr/bin/env bash
set -euo pipefail

# 1. go to script directory
cd "$(dirname "$0")"

cd docs

echo "Building Sphinx HTML documentation..."

# 2. make clean the old build and build HTML
if command -v make >/dev/null 2>&1; then
    make clean || true
    make html
else
    # if no make available turn back to sphinx-build
    sphinx-build -b html . _build/html
fi

echo
echo "Done. Open docs/_build/html/index.html in your browser (file:// URL)."

HTML_PATH="_build/html/index.html"

# 3. Automatically open the browser (attempt based on platform/environment)
if command -v wslview >/dev/null 2>&1; then
    # WSL →  Windows browser
    wslview "$HTML_PATH" || true
elif command -v xdg-open >/dev/null 2>&1; then
    # Linux
    xdg-open "$HTML_PATH" || true
elif command -v open >/dev/null 2>&1; then
    # macOS
    open "$HTML_PATH" || true
else
    echo "Could not auto-open a browser."
    echo "Please open docs/_build/html/index.html manually."
fi



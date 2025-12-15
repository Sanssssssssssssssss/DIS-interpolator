#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

FRONTEND_URL="http://localhost:3000"

echo "Building and starting backend + frontend via docker compose (detached)..."
docker compose up --build -d

echo
echo "Containers are starting up... (this may take a few seconds)"

# If curl is available, poll whether the frontend is reachable; 
# if curl is unavailable, fall back to a simple sleep.
if command -v curl >/dev/null 2>&1; then
    echo "Waiting for frontend to become reachable at $FRONTEND_URL ..."
    for i in {1..30}; do
        if curl -fsS "$FRONTEND_URL" >/dev/null 2>&1; then
            echo "Frontend is up ✅"
            break
        fi
        sleep 1
    done
else
    echo "curl not found, falling back to a short sleep..."
    sleep 5 || true
fi

echo
echo "Trying to open $FRONTEND_URL in your default browser..."

# WSL：wslview for Windows browser
if command -v wslview >/dev/null 2>&1; then
    wslview "$FRONTEND_URL" >/dev/null 2>&1 || true

# Linux：xdg-open
elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$FRONTEND_URL" >/dev/null 2>&1 || true

# macOS：open
elif command -v open >/dev/null 2>&1; then
    open "$FRONTEND_URL" >/dev/null 2>&1 || true

else
    echo "Could not auto-open a browser."
    echo "Please open the URLs manually in your browser:"
    echo "  Frontend UI   -> $FRONTEND_URL"
    echo "  Backend docs  -> http://localhost:8000/docs"
fi

echo
echo "Stack is running in the background. To stop it, run:"
echo "  docker compose down"


echo
echo "Current containers:"
docker compose ps

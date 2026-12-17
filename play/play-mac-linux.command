#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PORT=8080
URL="http://127.0.0.1:${PORT}/"

open_browser() {
  sleep 0.6
  if command -v open >/dev/null 2>&1; then
    open "$URL" >/dev/null 2>&1 || true
  elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$URL" >/dev/null 2>&1 || true
  fi
}

echo "=========================================="
echo "  GAF! 3D Game server is starting..."
echo "  Open: $URL"
echo "  Keep this window open while playing."
echo "  Press Ctrl+C to stop."
echo "=========================================="

if command -v python3 >/dev/null 2>&1; then
  open_browser &
  exec python3 -c "import http.server,mimetypes,socketserver; mimetypes.add_type('application/javascript','.js'); mimetypes.add_type('model/gltf-binary','.glb'); socketserver.TCPServer.allow_reuse_address=True; socketserver.TCPServer(('127.0.0.1',${PORT}),http.server.SimpleHTTPRequestHandler).serve_forever()"
elif command -v python >/dev/null 2>&1; then
  open_browser &
  exec python -c "import http.server,mimetypes,socketserver; mimetypes.add_type('application/javascript','.js'); mimetypes.add_type('model/gltf-binary','.glb'); socketserver.TCPServer.allow_reuse_address=True; socketserver.TCPServer(('127.0.0.1',${PORT}),http.server.SimpleHTTPRequestHandler).serve_forever()"
elif command -v npx >/dev/null 2>&1; then
  open_browser &
  exec npx --yes serve -l "tcp://127.0.0.1:${PORT}" .
else
  echo "Python 3 or Node.js (npx) is required to serve the game locally."
  exit 1
fi

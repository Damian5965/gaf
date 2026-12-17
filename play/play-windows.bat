@echo off
title GAF! - 3D Game
cd /d "%~dp0"

where powershell >nul 2>nul
if %errorlevel%==0 (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0server.ps1"
  if %errorlevel%==0 goto :eof
)

where python >nul 2>nul
if %errorlevel%==0 (
  echo Starting local Python server on http://127.0.0.1:8080/ ...
  start "" http://127.0.0.1:8080/
  python -c "import http.server,mimetypes,socketserver; mimetypes.add_type('application/javascript','.js'); mimetypes.add_type('model/gltf-binary','.glb'); socketserver.TCPServer.allow_reuse_address=True; socketserver.TCPServer(('127.0.0.1',8080),http.server.SimpleHTTPRequestHandler).serve_forever()"
  goto :eof
)

where py >nul 2>nul
if %errorlevel%==0 (
  echo Starting local Python server on http://127.0.0.1:8080/ ...
  start "" http://127.0.0.1:8080/
  py -c "import http.server,mimetypes,socketserver; mimetypes.add_type('application/javascript','.js'); mimetypes.add_type('model/gltf-binary','.glb'); socketserver.TCPServer.allow_reuse_address=True; socketserver.TCPServer(('127.0.0.1',8080),http.server.SimpleHTTPRequestHandler).serve_forever()"
  goto :eof
)

echo Could not start local web server automatically.
echo Please open this folder with any local HTTP server (e.g. "npx serve ." or VS Code Live Server).
pause

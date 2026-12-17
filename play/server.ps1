param(
  [int]$StartPort = 8080
)

$ErrorActionPreference = 'Stop'
$root = [System.IO.Path]::GetFullPath($PSScriptRoot)
$sep = [System.IO.Path]::DirectorySeparatorChar
$rootPrefix = if ($root.EndsWith($sep)) { $root } else { $root + $sep }

$mime = @{
  '.html' = 'text/html; charset=utf-8'
  '.htm'  = 'text/html; charset=utf-8'
  '.js'   = 'application/javascript; charset=utf-8'
  '.mjs'  = 'application/javascript; charset=utf-8'
  '.css'  = 'text/css; charset=utf-8'
  '.json' = 'application/json; charset=utf-8'
  '.glb'  = 'model/gltf-binary'
  '.gltf' = 'model/gltf+json'
  '.png'  = 'image/png'
  '.jpg'  = 'image/jpeg'
  '.jpeg' = 'image/jpeg'
  '.webp' = 'image/webp'
  '.svg'  = 'image/svg+xml'
  '.ico'  = 'image/x-icon'
  '.wasm' = 'application/wasm'
  '.txt'  = 'text/plain; charset=utf-8'
}

$listener = $null
$port = $StartPort
for ($p = $StartPort; $p -lt ($StartPort + 25); $p++) {
  $candidate = New-Object System.Net.HttpListener
  $candidate.Prefixes.Add("http://127.0.0.1:$p/")
  try {
    $candidate.Start()
    $listener = $candidate
    $port = $p
    break
  } catch {
    $candidate.Close()
  }
}

if (-not $listener) {
  Write-Error "Could not bind any port in range $StartPort..$($StartPort + 24)."
  exit 1
}

$url = "http://127.0.0.1:$port/"
Write-Host "=========================================="
Write-Host "  GAF! 3D Game server is running!"
Write-Host "  Open: $url"
Write-Host "  Keep this window open while playing."
Write-Host "  Press Ctrl+C or close window to stop."
Write-Host "=========================================="

try { Start-Process $url } catch {}

try {
  while ($listener.IsListening) {
    $ctx = $listener.GetContext()
    $req = $ctx.Request
    $resp = $ctx.Response
    try {
      $rawPath = [System.Uri]::UnescapeDataString($req.Url.AbsolutePath)
      if ($rawPath -eq '/' -or [string]::IsNullOrEmpty($rawPath)) {
        $rawPath = '/index.html'
      }
      $relPath = $rawPath.TrimStart('/').Replace('/', [System.IO.Path]::DirectorySeparatorChar)
      $fullPath = [System.IO.Path]::GetFullPath((Join-Path $root $relPath))

      if (-not $fullPath.StartsWith($rootPrefix, [System.StringComparison]::OrdinalIgnoreCase) -or -not (Test-Path -LiteralPath $fullPath -PathType Leaf)) {
        $resp.StatusCode = 404
        $resp.Close()
        continue
      }

      $ext = [System.IO.Path]::GetExtension($fullPath).ToLowerInvariant()
      if ($mime.ContainsKey($ext)) {
        $resp.ContentType = $mime[$ext]
      } else {
        $resp.ContentType = 'application/octet-stream'
      }

      $fi = Get-Item -LiteralPath $fullPath
      $resp.ContentLength64 = $fi.Length
      $resp.Headers.Add('Cache-Control', 'no-cache')

      if ($req.HttpMethod -ne 'HEAD') {
        $fs = [System.IO.File]::OpenRead($fullPath)
        try {
          $fs.CopyTo($resp.OutputStream)
        } finally {
          $fs.Dispose()
        }
      }
      $resp.OutputStream.Close()
    } catch {
      try { $resp.StatusCode = 500; $resp.Close() } catch {}
    }
  }
} finally {
  $listener.Stop()
  $listener.Close()
}

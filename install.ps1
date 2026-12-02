<#
.SYNOPSIS
  Install and start the whole platform with one command (Windows). Safe to run again: it then updates and restarts.

.DESCRIPTION
  1. Checks Docker (starts Docker Desktop if it is installed but not running).
  2. Makes .env with random passwords if there is none (an existing .env is never overwritten).
  3. With -Gpu, switches on docker-compose.gpu.yml in .env (NVIDIA GPU for Ollama and the reranker).
  4. Builds and starts every service (docker compose up -d --build).
  5. Waits until the console, the chat page and the local models are ready, then opens the console.

  Run from the repository folder:
    powershell -ExecutionPolicy Bypass -File .\install.ps1
    powershell -ExecutionPolicy Bypass -File .\install.ps1 -Gpu
  Passwords are never printed. The first start downloads about 14 GB.

.PARAMETER Gpu
  Use the NVIDIA GPU (needs Docker Desktop with WSL 2). Writes COMPOSE_FILE into .env, so later
  `docker compose` commands use it too.

.PARAMETER NoBrowser
  Don't open the console in the browser at the end.

.PARAMETER TimeoutMinutes
  How long to wait for everything to be ready (default 60; the first model download is the slow part).
#>
param(
  [switch]$Gpu,
  [switch]$NoBrowser,
  [int]$TimeoutMinutes = 60
)

# 'Continue', not 'Stop': in Windows PowerShell 5.1 a native command that writes to a redirected stderr would
# otherwise abort the script. Every docker call is checked with $LASTEXITCODE instead.
$ErrorActionPreference = 'Continue'
Set-Location -LiteralPath $PSScriptRoot

function Write-Step([string]$text) { Write-Host "==> $text" -ForegroundColor Cyan }
function Stop-Install([string]$text) { Write-Host "ERROR: $text" -ForegroundColor Red; exit 1 }

function Get-EnvValue([string]$key, [string]$default) {
  foreach ($line in Get-Content -LiteralPath '.env') {
    if ($line -match "^$key=(.*)$") { if ($Matches[1]) { return $Matches[1] } }
  }
  return $default
}

function Test-Url([string]$url) {
  try {
    $r = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 5 -MaximumRedirection 0 -ErrorAction Stop
    return $r.StatusCode -lt 500
  } catch {
    $resp = $_.Exception.Response
    return ($null -ne $resp) -and ([int]$resp.StatusCode -lt 500)
  }
}

# ---------------------------------------------------------------- 1. Docker
Write-Step 'Checking Docker'
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
  Stop-Install 'Docker is not installed. Install Docker Desktop (https://www.docker.com/products/docker-desktop/), then run this again.'
}
docker info *> $null
if ($LASTEXITCODE -ne 0) {
  $desktop = Join-Path $env:ProgramFiles 'Docker\Docker\Docker Desktop.exe'
  if (-not (Test-Path -LiteralPath $desktop)) { Stop-Install 'Docker is not running. Start Docker Desktop, then run this again.' }
  Write-Host '    Starting Docker Desktop...'
  Start-Process -FilePath $desktop
  $until = (Get-Date).AddMinutes(3)
  do { Start-Sleep -Seconds 5; docker info *> $null } while ($LASTEXITCODE -ne 0 -and (Get-Date) -lt $until)
  if ($LASTEXITCODE -ne 0) { Stop-Install 'Docker Desktop did not start within 3 minutes. Start it, then run this again.' }
}
docker compose version *> $null
if ($LASTEXITCODE -ne 0) { Stop-Install 'Docker Compose v2 is missing. Update Docker Desktop, then run this again.' }

# ---------------------------------------------------------------- 2. .env
if (Test-Path -LiteralPath '.env') {
  Write-Step '.env found; keeping it'
} else {
  Write-Step 'Making .env with random passwords'
  docker run --rm -v "${PWD}:/work" -w /work python:3.12-alpine python scripts/make_env.py
  if ($LASTEXITCODE -ne 0) { Stop-Install 'Could not make .env (see above).' }
}

# ---------------------------------------------------------------- 3. GPU
$envText = Get-Content -LiteralPath '.env' -Raw
$gpuOn = $envText -match '(?m)^COMPOSE_FILE=.*docker-compose\.gpu\.yml'
if ($Gpu -and -not $gpuOn) {
  Write-Step 'Switching on the GPU in .env'
  $lines = @(Get-Content -LiteralPath '.env' | Where-Object { $_ -notmatch '^#?\s*COMPOSE_(FILE|PATH_SEPARATOR)=' })
  $lines += 'COMPOSE_PATH_SEPARATOR=:'
  $lines += 'COMPOSE_FILE=docker-compose.yml:docker-compose.gpu.yml'
  [System.IO.File]::WriteAllText((Join-Path $PWD '.env'), (($lines -join "`n") + "`n"))
  $gpuOn = $true
} elseif (-not $gpuOn -and (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
  Write-Host '    An NVIDIA GPU was found. Run again with -Gpu to use it (local answers many times faster).' -ForegroundColor Yellow
}
# docker compose reads COMPOSE_FILE from .env itself; say which mode this is
Write-Host ('    Mode: ' + $(if ($gpuOn) { 'GPU' } else { 'CPU' }))

# ---------------------------------------------------------------- 4. Build and start
Write-Step 'Building and starting the services (the first time downloads about 14 GB)'
docker compose up -d --build
if ($LASTEXITCODE -ne 0) {
  Stop-Install "Starting failed. See 'docker compose ps' and 'docker compose logs <service>' (for example migrate)."
}

# ---------------------------------------------------------------- 5. Wait until ready
$adminPort = Get-EnvValue 'ADMIN_PORT' '5510'
$apiPort = Get-EnvValue 'API_PORT' '5530'
$adminUser = Get-EnvValue 'ADMIN_USER' 'admin'
# Where each port listens (change 0056): 127.0.0.1 or 0.0.0.0 are reached as localhost, one other address as itself
function Get-Reach([string]$address) {
  if ($address -in @('', '0.0.0.0', '::', '127.0.0.1', 'localhost', '::1')) { return 'localhost' }
  if ($address.Contains(':')) { return "[$address]" }
  return $address
}
$console = "http://$(Get-Reach (Get-EnvValue 'CONSOLE_BIND_ADDRESS' '127.0.0.1')):$adminPort"
$api = "http://$(Get-Reach (Get-EnvValue 'API_BIND_ADDRESS' '127.0.0.1')):$apiPort"
$public = (Get-EnvValue 'PUBLIC_API_URL' '').TrimEnd('/')
if (-not $public) { $public = $api }
$chat = "$public/chat"
$deadline = (Get-Date).AddMinutes($TimeoutMinutes)

Write-Step 'Waiting for the console and the chat page'
while (-not ((Test-Url "$console/health") -and (Test-Url "$api/health"))) {
  if ((Get-Date) -gt $deadline) { Stop-Install "Not ready after $TimeoutMinutes minutes. See 'docker compose ps' and 'docker compose logs'." }
  Start-Sleep -Seconds 5
}

Write-Step 'Waiting for the local models (first start: several GB, can take a while)'
$lastShown = ''
while ($true) {
  $log = (docker compose logs --no-color worker 2>$null) -join "`n"
  if ($log -match 'worker \S+ started') { break }
  $pulling = [regex]::Matches($log, 'pulling Ollama model (\S+)')
  if ($pulling.Count -gt 0) {
    $now = $pulling[$pulling.Count - 1].Groups[1].Value
    if ($now -ne $lastShown) { Write-Host "    Downloading $now..."; $lastShown = $now }
  }
  if ((Get-Date) -gt $deadline) {
    Stop-Install "Models not ready after $TimeoutMinutes minutes. Follow with 'docker compose logs -f worker'; run this again to keep waiting."
  }
  Start-Sleep -Seconds 10
}

Write-Host ''
Write-Host 'Ready.' -ForegroundColor Green
Write-Host "  Console:  $console   (sign in as '$adminUser'; the password is ADMIN_PASSWORD in .env)"
Write-Host "  Chat:     $chat"
Write-Host "  API docs: $public/docs"
Write-Host '  Next: on the dashboard, click "Add the sample knowledge base", then ask questions in the chat.'
if (-not $NoBrowser) { Start-Process $console }

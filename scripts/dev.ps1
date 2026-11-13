# Run the app locally on Windows, no make needed: database, API, frontend.
#
#   powershell -ExecutionPolicy Bypass -File scripts\dev.ps1
#
# Opens two windows (API and frontend; close them to stop) and the browser.
# Ports default away from 8000/5173, which other local apps often hold.

param(
    [int]$ApiPort = 8020,
    [int]$WebPort = 5181
)

# Not "Stop": Windows PowerShell 5.1 turns a native tool's stderr (alembic
# logs there) into errors. Exit codes are checked explicitly instead.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

foreach ($port in $ApiPort, $WebPort) {
    if (Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue) {
        throw "Port $port is taken. Pick another: scripts\dev.ps1 -ApiPort 8030 -WebPort 5190"
    }
}

# Docker Desktop must be up for Postgres and Redis.
cmd /c "docker info >nul 2>&1"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Starting Docker Desktop..."
    Start-Process "C:\Program Files\Docker\Docker\Docker Desktop.exe"
    for ($i = 0; $i -lt 60; $i++) {
        Start-Sleep -Seconds 3
        cmd /c "docker info >nul 2>&1"
        if ($LASTEXITCODE -eq 0) { break }
    }
    if ($LASTEXITCODE -ne 0) { throw "Docker Desktop did not start." }
}

Write-Host "Database..."
docker compose up -d postgres redis
Push-Location backend
try {
    # Postgres needs a moment after its container starts.
    for ($i = 0; $i -lt 20; $i++) {
        uv run alembic upgrade head
        if ($LASTEXITCODE -eq 0) { break }
        Start-Sleep -Seconds 2
    }
    if ($LASTEXITCODE -ne 0) { throw "Migrations failed." }
    uv run python -m app.infrastructure.db.load_templates ../ml/artifacts/templates-v2.json
} finally {
    Pop-Location
}

Push-Location frontend
try {
    if (-not (Test-Path node_modules)) { npm install }
    if (-not (Test-Path public/mediapipe/hand_landmarker.task)) { npm run vendor }
} finally {
    Pop-Location
}

Write-Host "API on :$ApiPort, frontend on :$WebPort"
Start-Process powershell -ArgumentList "-NoExit", "-Command",
    "`$host.UI.RawUI.WindowTitle = 'sign API'; cd '$root\backend'; uv run uvicorn app.main:app --reload --port $ApiPort"
Start-Process powershell -ArgumentList "-NoExit", "-Command",
    "`$host.UI.RawUI.WindowTitle = 'sign web'; cd '$root\frontend'; `$env:API_PORT = '$ApiPort'; npm run dev -- --port $WebPort --strictPort"

# Open the page once the frontend answers.
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Seconds 1
    try {
        Invoke-WebRequest -UseBasicParsing "http://localhost:$WebPort/health" -TimeoutSec 2 | Out-Null
        break
    } catch {}
}
Start-Process "http://localhost:$WebPort"

<#
.SYNOPSIS
  Start the detection API on Windows with the settings in .env.

.EXAMPLE
  cd C:\Users\HP\Desktop\warehouse_27june2026
  powershell -ExecutionPolicy Bypass -File scripts\run_api.ps1
#>
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$VenvPython = Join-Path $Root "GroundingDINO\.venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) { throw "GroundingDINO\.venv is missing. Run scripts\setup_windows.ps1 first." }
if (-not (Test-Path ".env")) { throw ".env is missing. Run scripts\setup_windows.ps1 first." }

$settings = @{}
foreach ($line in Get-Content ".env") {
    if ($line -match '^\s*([A-Z_][A-Z0-9_]*)\s*=(.*)$') { $settings[$Matches[1]] = $Matches[2].Trim() }
}
$listenHost = if ($settings["HOST"]) { $settings["HOST"] } else { "127.0.0.1" }
$listenPort = if ($settings["PORT"]) { $settings["PORT"] } else { "8100" }

# quieter console; these do not change behaviour
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:PYTHONWARNINGS = "ignore::FutureWarning,ignore::SyntaxWarning"

Write-Host "Detection API on http://${listenHost}:${listenPort}  (first start loads the model; wait for 'Application startup complete')" -ForegroundColor Cyan
& $VenvPython -m uvicorn app.main:app --host $listenHost --port $listenPort --env-file .env --workers 1

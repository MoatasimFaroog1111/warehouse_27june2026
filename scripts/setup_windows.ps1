<#
.SYNOPSIS
  One-time setup of the GroundingDINO detection API on Windows (CPU).

.DESCRIPTION
  Safe to run again: every step is skipped when it is already done.
    1. Clones the upstream GroundingDINO repository into .\GroundingDINO
    2. Creates the virtual environment .\GroundingDINO\.venv
    3. Installs CPU PyTorch, the model requirements and the API requirements
    4. Downloads the SwinT checkpoint (about 662 MB) into .\GroundingDINO\weights
    5. Creates .env from .env.example with a random API key, HOST=127.0.0.1, PORT=8100
       (an existing .env is never overwritten)
    6. Optionally writes VISION_BACKEND / VISION_URL / VISION_API_KEY into a
       CofeSystem .env so both sides share the same key

.EXAMPLE
  cd C:\Users\HP\Desktop\warehouse_27june2026
  powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1 -CofeSystemEnv C:\Users\HP\Desktop\CofeSystem\.env
#>
param(
    [string]$Python = "",
    [int]$Port = 8100,
    [string]$CofeSystemEnv = ""
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Utf8NoBom = New-Object System.Text.UTF8Encoding $false

function Step($text) { Write-Host ""; Write-Host "==> $text" -ForegroundColor Cyan }
function Ok($text)   { Write-Host "    OK  $text" -ForegroundColor Green }
function Test-Python([string]$code) {
    # Windows PowerShell 5.1 turns redirected native stderr into errors; probe with Continue
    $ErrorActionPreference = "Continue"
    & $VenvPython -c $code 2>$null | Out-Null
    return ($LASTEXITCODE -eq 0)
}
function Run($exe, [string[]]$arguments) {
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { throw "command failed ($LASTEXITCODE): $exe $($arguments -join ' ')" }
}

# ---------------------------------------------------------------- 1. upstream clone
Step "GroundingDINO source"
if (Test-Path "GroundingDINO\groundingdino\util\inference.py") {
    Ok "already present"
} else {
    Run "git" @("clone", "--depth", "1", "https://github.com/IDEA-Research/GroundingDINO.git", "GroundingDINO")
    Ok "cloned"
}

# ---------------------------------------------------------------- 2. virtual environment
Step "Virtual environment GroundingDINO\.venv"
$VenvPython = Join-Path $Root "GroundingDINO\.venv\Scripts\python.exe"
if (Test-Path $VenvPython) {
    Ok "already present"
} else {
    if (-not $Python) {
        $candidate = Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"
        if (Test-Path $candidate) { $Python = $candidate }
        elseif (Get-Command py -ErrorAction SilentlyContinue) { $Python = "py" }
        else { throw "Python 3.12 not found. Pass -Python C:\path\to\python.exe" }
    }
    if ($Python -eq "py") { Run "py" @("-3.12", "-m", "venv", "GroundingDINO\.venv") }
    else { Run $Python @("-m", "venv", "GroundingDINO\.venv") }
    Ok "created"
}
Run $VenvPython @("-m", "pip", "install", "--quiet", "--upgrade", "pip")

# ---------------------------------------------------------------- 3. packages
Step "PyTorch (CPU build)"
if (Test-Python "import torch") {
    Ok "already installed"
} else {
    Run $VenvPython @("-m", "pip", "install", "torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cpu")
}

Step "Model and API requirements"
Run $VenvPython @("-m", "pip", "install", "-r", "requirements-model.txt", "-r", "requirements-api.txt")
if (-not (Test-Python "from transformers import BertModel; import sys; sys.exit(0 if hasattr(BertModel, 'get_extended_attention_mask') else 1)")) { throw "installed transformers is not compatible with GroundingDINO (need < 5)" }
Ok "transformers is compatible with GroundingDINO"

# ---------------------------------------------------------------- 4. checkpoint
Step "Checkpoint groundingdino_swint_ogc.pth"
$Weights = Join-Path $Root "GroundingDINO\weights\groundingdino_swint_ogc.pth"
$MinBytes = 600MB
if ((Test-Path $Weights) -and ((Get-Item $Weights).Length -ge $MinBytes)) {
    Ok ("already present ({0:N0} MB)" -f ((Get-Item $Weights).Length / 1MB))
} else {
    New-Item -ItemType Directory -Force (Split-Path $Weights) | Out-Null
    Run "curl.exe" @("-L", "--fail", "-o", $Weights,
        "https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth")
    $size = (Get-Item $Weights).Length
    if ($size -lt $MinBytes) { throw ("checkpoint download incomplete: {0:N0} MB" -f ($size / 1MB)) }
    Ok ("downloaded ({0:N0} MB)" -f ($size / 1MB))
}

# ---------------------------------------------------------------- 5. .env
Step ".env"
if (Test-Path ".env") {
    Ok "already present (left unchanged)"
} else {
    $key = [guid]::NewGuid().ToString("N") + [guid]::NewGuid().ToString("N")
    $cfg = (Get-Content ".env.example") `
        -replace '^API_KEY=.*', "API_KEY=$key" `
        -replace '^HOST=.*', 'HOST=127.0.0.1' `
        -replace '^PORT=.*', "PORT=$Port" `
        -replace '^APP_ENV=.*', 'APP_ENV=development' `
        -replace '^PRELOAD_MODEL=.*', 'PRELOAD_MODEL=true' `
        -replace '^RESULT_TTL_SECONDS=.*', 'RESULT_TTL_SECONDS=3600'
    [System.IO.File]::WriteAllLines((Join-Path $Root ".env"), $cfg, $Utf8NoBom)
    Ok "created with a new random API key"
}

# ---------------------------------------------------------------- 6. CofeSystem link
if ($CofeSystemEnv) {
    Step "Linking CofeSystem ($CofeSystemEnv)"
    if (-not (Test-Path $CofeSystemEnv)) { throw "CofeSystem .env not found: $CofeSystemEnv" }
    $envLines = Get-Content ".env"
    $keyLine = $envLines | Where-Object { $_ -match '^API_KEY=' } | Select-Object -First 1
    $portLine = $envLines | Where-Object { $_ -match '^PORT=' } | Select-Object -First 1
    $apiKey = if ($keyLine) { $keyLine.Substring(8).Trim() } else { "" }
    $apiPort = if ($portLine) { $portLine.Substring(5).Trim() } else { "$Port" }
    $kept = Get-Content $CofeSystemEnv | Where-Object { $_ -notmatch '^\s*VISION_(BACKEND|URL|API_KEY)\s*=' }
    $new = @($kept) + "VISION_BACKEND=http" + "VISION_URL=http://127.0.0.1:$apiPort" + "VISION_API_KEY=$apiKey"
    [System.IO.File]::WriteAllLines($CofeSystemEnv, $new, $Utf8NoBom)
    Ok "VISION_BACKEND=http, VISION_URL=http://127.0.0.1:$apiPort, VISION_API_KEY set"
}

Write-Host ""
Write-Host "Setup complete. Start the API with:" -ForegroundColor Green
Write-Host "  powershell -ExecutionPolicy Bypass -File scripts\run_api.ps1"

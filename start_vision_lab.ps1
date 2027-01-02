# ChronoSpace Task 003/004 - one-click launcher for the independent Vision Lab
# (Grounding DINO detection + SAM 2.1 Tiny instance segmentation and smart crops).
#
# Usage (from the repository root):
#   powershell -ExecutionPolicy Bypass -File .\start_vision_lab.ps1
#   powershell -ExecutionPolicy Bypass -File .\start_vision_lab.ps1 -NoBrowser -Port 8503
#
# This launcher uses ONLY the independent .venv-vision environment and the
# isolated lab database under experiments/vision_lab/. It never starts or
# modifies the main ChronoSpace app/database.

[CmdletBinding()]
param(
    [int]$Port = 8503,
    [ValidateSet("auto", "cpu", "cuda")]
    [string]$Device = "auto",
    [string]$DatasetDir = "",
    [string]$LabDataDir = "",
    [switch]$NoBrowser
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$projectRoot = $PSScriptRoot
$venvPython = Join-Path $projectRoot ".venv-vision\Scripts\python.exe"
$appScript = Join-Path $projectRoot "vision_lab.py"
$modelFile = Join-Path $projectRoot "models\grounding-dino-tiny\model.safetensors"
$samModelFile = Join-Path $projectRoot "models\sam2.1-hiera-tiny\model.safetensors"

if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    throw "Independent vision environment not found at .venv-vision. Run setup_vision.ps1 first."
}
if (-not (Test-Path -LiteralPath $appScript -PathType Leaf)) {
    throw "Vision Lab entry not found: $appScript"
}
if (-not (Test-Path -LiteralPath $modelFile -PathType Leaf)) {
    throw "Local Grounding DINO Tiny weights not found. Run setup_vision.ps1 first."
}
if (-not (Test-Path -LiteralPath $samModelFile -PathType Leaf)) {
    Write-Warning "Local SAM 2.1 Tiny weights not found. Detection still works, but segmentation requires setup_vision.ps1 or scripts\download_sam_model.py."
}
if ($Port -lt 1 -or $Port -gt 65535) {
    throw "Port must be between 1 and 65535."
}

$env:PYTHONUTF8 = "1"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:HF_DATASETS_OFFLINE = "1"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:CHRONOSPACE_LAB_DEVICE = $Device
if ($DatasetDir) {
    $env:CHRONOSPACE_LAB_DATASET_DIR = (Resolve-Path -LiteralPath $DatasetDir).Path
}
if ($LabDataDir) {
    if (-not (Test-Path -LiteralPath $LabDataDir)) {
        New-Item -ItemType Directory -Path $LabDataDir -Force | Out-Null
    }
    $env:CHRONOSPACE_LAB_DATA_DIR = (Resolve-Path -LiteralPath $LabDataDir).Path
}

$headless = if ($NoBrowser) { "true" } else { "false" }
Write-Host "==============================================================="
Write-Host " ChronoSpace Vision Lab (Task 003/004: DINO + SAM 2.1)"
Write-Host " URL: http://127.0.0.1:$Port"
Write-Host " Device: $Device | Images are processed locally and never uploaded"
Write-Host " Press Ctrl+C in this window to stop the lab."
Write-Host "==============================================================="
Set-Location -LiteralPath $projectRoot
& $venvPython -m streamlit run $appScript `
    --server.address 127.0.0.1 `
    --server.port $Port `
    --server.headless $headless `
    --browser.gatherUsageStats false
if ($LASTEXITCODE -ne 0) {
    throw "Vision Lab exited with code $LASTEXITCODE."
}

# ChronoSpace Task 002/003/004 - one-click setup for the isolated vision environment.
#
# Usage (from the repository root):
#   powershell -ExecutionPolicy Bypass -File .\setup_vision.ps1
#   .\setup_vision.ps1 -CpuOnly
#   .\setup_vision.ps1 -Recreate
#   .\setup_vision.ps1 -SkipModel
#   .\setup_vision.ps1 -SkipSamModel
#
# Defaults:
#   - installs CUDA 12.8 PyTorch 2.7.1 + torchvision 0.22.1 into .venv-vision (NOT .venv);
#   - if nvidia-smi is not available, installs the CPU build instead;
#   - downloads the pinned IDEA-Research/grounding-dino-tiny snapshot to models/grounding-dino-tiny;
#   - downloads the pinned facebook/sam2.1-hiera-tiny snapshot to models/sam2.1-hiera-tiny;
#   - verifies the environment and local model at the end.
# This script NEVER installs into .venv, never uploads photos, and never makes a git commit.

[CmdletBinding()]
param(
    [switch]$CpuOnly,
    [switch]$ForceGpu,
    [switch]$Recreate,
    [switch]$SkipModel,
    [switch]$SkipSamModel,
    [string]$ModelDir = "",
    [string]$SamModelDir = "",
    [string]$Python = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$projectRoot = $PSScriptRoot
$venvDir = Join-Path $projectRoot ".venv-vision"
$venvPython = Join-Path $venvDir "Scripts\python.exe"
$requirements = Join-Path $projectRoot "requirements-vision.txt"
$env:PYTHONUTF8 = "1"
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"

function Invoke-Probe {
    param([scriptblock]$Command)
    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $output = & $Command 2>$null
        $code = $LASTEXITCODE
    }
    catch {
        $output = $null
        $code = 1
    }
    finally {
        $ErrorActionPreference = $previous
    }
    return @{ Code = $code; Output = $output }
}

function Find-BasePython {
    $candidates = @()
    if ($Python) { $candidates += $Python }
    if ($env:CHRONOSPACE_VISION_PYTHON) { $candidates += $env:CHRONOSPACE_VISION_PYTHON }

    $uv = Get-Command uv -ErrorAction SilentlyContinue
    if ($uv) {
        $probe = Invoke-Probe { & $uv.Source python find 3.11 }
        if ($probe.Code -eq 0 -and $probe.Output) {
            $candidates += ($probe.Output | Select-Object -First 1).ToString().Trim()
        }
    }
    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        $probe = Invoke-Probe { & $pyLauncher.Source -3.11 -c "import sys; print(sys.executable)" }
        if ($probe.Code -eq 0 -and $probe.Output) {
            $candidates += ($probe.Output | Select-Object -First 1).ToString().Trim()
        }
    }
    foreach ($name in @("python", "python3")) {
        $command = Get-Command $name -ErrorAction SilentlyContinue
        if ($command) { $candidates += $command.Source }
    }

    foreach ($candidate in $candidates) {
        if (-not $candidate) { continue }
        if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) {
            $resolved = Get-Command $candidate -ErrorAction SilentlyContinue
            if (-not $resolved) { continue }
            $candidate = $resolved.Source
        }
        $probe = Invoke-Probe { & $candidate -c "import sys; print('%d.%d' % sys.version_info[:2])" }
        if ($probe.Code -eq 0 -and $probe.Output -and ("$($probe.Output)" ).Trim() -eq "3.11") {
            return (Resolve-Path -LiteralPath $candidate).Path
        }
    }
    throw @"
Python 3.11 was not found.
Install Python 3.11 x64, or pass its executable explicitly:
  .\setup_vision.ps1 -Python "C:\Path\To\Python311\python.exe"
or set CHRONOSPACE_VISION_PYTHON to that path.
"@
}

function Install-Packages {
    param([string[]]$PipArguments)
    $uv = Get-Command uv -ErrorAction SilentlyContinue
    if ($uv) {
        & $uv.Source pip install --python $venvPython @PipArguments
    }
    else {
        & $venvPython -m pip install @PipArguments
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Package installation failed (exit code $LASTEXITCODE). Fix the network or dependency error above and rerun."
    }
}

Write-Host "==============================================================="
Write-Host " ChronoSpace Vision Setup (Task 002-004: DINO + SAM 2.1)"
Write-Host "==============================================================="
if (-not (Test-Path -LiteralPath $projectRoot -PathType Container)) {
    throw "Project root does not exist: $projectRoot"
}
Set-Location -LiteralPath $projectRoot

# ---------------------------------------------------------------- 1. venv
if ($Recreate -and (Test-Path -LiteralPath $venvDir)) {
    $resolvedVenv = (Resolve-Path -LiteralPath $venvDir).Path
    if ((Split-Path -Leaf $resolvedVenv) -ne ".venv-vision") {
        throw "Refusing to remove a directory that is not .venv-vision: $resolvedVenv"
    }
    Write-Host "[1/5] Removing the isolated vision environment (.venv-vision only)..."
    Remove-Item -LiteralPath $resolvedVenv -Recurse -Force
}

if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    if (Test-Path -LiteralPath $venvDir) {
        throw "Existing .venv-vision is incomplete. Rerun with -Recreate to rebuild only the vision environment."
    }
    Write-Host "[1/5] Creating an isolated Python 3.11 environment at .venv-vision ..."
    $basePython = Find-BasePython
    Write-Host "      Base interpreter: $basePython"
    & $basePython -m venv $venvDir
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
        throw "Failed to create .venv-vision with $basePython. Check the Python 3.11 installation."
    }
}
else {
    Write-Host "[1/5] Reusing the existing isolated environment .venv-vision."
}

# ---------------------------------------------------------------- 2. PyTorch
$hasNvidiaSmi = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
$useGpu = -not $CpuOnly
if ($useGpu -and -not $hasNvidiaSmi) {
    if ($ForceGpu) {
        Write-Host "      nvidia-smi was not found on PATH, but -ForceGpu was requested; installing CUDA wheels."
    }
    else {
        Write-Host "      nvidia-smi was not found; installing the CPU build (forced CPU fallback)."
        $useGpu = $false
    }
}

if ($useGpu) {
    Write-Host "[2/5] Installing GPU PyTorch (CUDA 12.8): torch 2.7.1+cu128, torchvision 0.22.1+cu128 ..."
    # cu128 wheels include sm_120 kernels required by RTX 50-series (e.g. RTX 5060 Laptop).
    Install-Packages @(
        "--index-url", "https://download.pytorch.org/whl/cu128",
        "torch==2.7.1+cu128", "torchvision==0.22.1+cu128"
    )
}
else {
    Write-Host "[2/5] Installing CPU PyTorch: torch 2.7.1+cpu, torchvision 0.22.1+cpu ..."
    Install-Packages @(
        "--index-url", "https://download.pytorch.org/whl/cpu",
        "torch==2.7.1+cpu", "torchvision==0.22.1+cpu"
    )
}

# ---------------------------------------------------------------- 3. Other deps
Write-Host "[3/5] Installing Transformers / tokenizers / safetensors / Pillow / pydantic ..."
Install-Packages @("--requirement", $requirements)

# ---------------------------------------------------------------- 4. Model
$downloadScript = Join-Path $projectRoot "scripts\download_vision_model.py"
if (-not $SkipModel) {
    Write-Host "[4/5] Downloading IDEA-Research/grounding-dino-tiny to the local model directory ..."
    $downloadArgs = @($downloadScript)
    if ($ModelDir) { $downloadArgs += @("--output-dir", $ModelDir) }
    & $venvPython @downloadArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Model download failed. Check network access to huggingface.co, then rerun setup_vision.ps1."
    }
}
else {
    Write-Host "[4/5] Skipping model download because -SkipModel was specified."
}

$samDownloadScript = Join-Path $projectRoot "scripts\download_sam_model.py"
if (-not $SkipSamModel) {
    Write-Host "[4/5] Downloading facebook/sam2.1-hiera-tiny to the local model directory ..."
    $samDownloadArgs = @($samDownloadScript)
    if ($SamModelDir) { $samDownloadArgs += @("--output-dir", $SamModelDir) }
    & $venvPython @samDownloadArgs
    if ($LASTEXITCODE -ne 0) {
        throw "SAM model download failed. Check network access to huggingface.co, then rerun setup_vision.ps1."
    }
}
else {
    Write-Host "[4/5] Skipping SAM model download because -SkipSamModel was specified."
}

# ---------------------------------------------------------------- 5. Verify
Write-Host "[5/5] Checking the installed runtime, GPU and local models (DINO + SAM 2.1) ..."
$checkScript = Join-Path $projectRoot "check_environment.py"
$checkArgs = @($checkScript)
if ($ModelDir) { $checkArgs += @("--model-dir", $ModelDir) }
if ($SamModelDir) { $checkArgs += @("--sam-model-dir", $SamModelDir) }
& $venvPython @checkArgs
$checkCode = $LASTEXITCODE
if ($checkCode -eq 1) {
    throw "Environment check failed. Fix the problem reported above and rerun."
}
if ($checkCode -eq 3 -and -not ($SkipModel -or $SkipSamModel)) {
    throw "A local model is incomplete. Rerun setup_vision.ps1 (or scripts\download_vision_model.py / scripts\download_sam_model.py)."
}
if ($checkCode -eq 3 -and ($SkipModel -or $SkipSamModel)) {
    Write-Host "      Environment is usable, but one or more local models are not downloaded yet."
}

Write-Host ""
Write-Host "==============================================================="
Write-Host " Setup finished. The independent vision environment is ready."
Write-Host "==============================================================="
Write-Host "Test with your own photo (processed only on this computer, never uploaded):"
Write-Host "  .\.venv-vision\Scripts\python.exe test_inference.py C:\path\to\photo.jpg --device auto"
Write-Host "Force CPU fallback:"
Write-Host "  .\.venv-vision\Scripts\python.exe test_inference.py C:\path\to\photo.jpg --device cpu"
Write-Host "Re-check the environment:"
Write-Host "  .\.venv-vision\Scripts\python.exe check_environment.py"
Write-Host "Start the vision lab (Task 004 adds SAM 2.1 instance segmentation and smart crops):"
Write-Host "  powershell -ExecutionPolicy Bypass -File .\start_vision_lab.ps1"
Write-Host "See docs\vision.md, docs\vision_lab.md and docs\segmentation.md."

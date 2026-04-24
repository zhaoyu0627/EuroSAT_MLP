param(
    [string]$DriveLetter = "X",
    [switch]$RunMain,
    [switch]$RemoveMappingAfterRun
)

$ErrorActionPreference = "Stop"

# Resolve paths from script location to avoid hardcoded machine-specific paths.
$projectRoot = $PSScriptRoot
$workspaceRoot = Split-Path -Parent $projectRoot
$projectName = Split-Path -Leaf $projectRoot
$drive = ($DriveLetter.TrimEnd(':')).ToUpper()
$mappedProjectPath = "${drive}:\$projectName"

Write-Host "[1/5] Mapping drive ${drive}: to workspace: $workspaceRoot"
cmd /c "subst ${drive}: \"$workspaceRoot\"" | Out-Null

if (-not (Test-Path $mappedProjectPath)) {
    throw "Mapped project path not found: $mappedProjectPath"
}

Push-Location $mappedProjectPath
try {
    Write-Host "[2/5] Activating virtual environment"
    $activateScript = Join-Path $PWD ".venv\Scripts\Activate.ps1"
    if (-not (Test-Path $activateScript)) {
        throw "Virtual environment activate script not found: $activateScript"
    }
    . $activateScript

    Write-Host "[3/5] Configuring CUDA_PATH and PATH from venv nvidia packages"
    $cudaRuntimeRoot = Join-Path $PWD ".venv\Lib\site-packages\nvidia\cuda_runtime"
    if (-not (Test-Path (Join-Path $cudaRuntimeRoot "bin"))) {
        throw "CUDA runtime bin not found in venv: $cudaRuntimeRoot\bin"
    }

    $env:CUDA_PATH = $cudaRuntimeRoot

    $nvidiaRoot = Join-Path $PWD ".venv\Lib\site-packages\nvidia"
    if (-not (Test-Path $nvidiaRoot)) {
        throw "NVIDIA package root not found in venv: $nvidiaRoot"
    }

    $nvidiaBins = Get-ChildItem $nvidiaRoot -Directory |
        ForEach-Object { Join-Path $_.FullName "bin" } |
        Where-Object { Test-Path $_ }

    foreach ($binDir in $nvidiaBins) {
        if ($env:Path -notlike "*$binDir*") {
            $env:Path = "$binDir;$env:Path"
        }
    }

    Write-Host "CUDA_PATH=$env:CUDA_PATH"

    Write-Host "[4/5] Verifying CuPy GPU execution"
    $verifyCmd = "import cupy as cp; x=cp.arange(5,dtype=cp.float32); print('sum=', float(cp.sum(x)), 'gpu_count=', cp.cuda.runtime.getDeviceCount())"
    & python -c $verifyCmd
    if ($LASTEXITCODE -ne 0) {
        throw "CuPy verification failed"
    }

    if ($RunMain) {
        Write-Host "[5/5] Running main.py"
        & python main.py
        if ($LASTEXITCODE -ne 0) {
            throw "main.py failed"
        }
    }
    else {
        Write-Host "[5/5] Skipping main.py (use -RunMain to run)"
    }

    Write-Host "Done. Environment is ready in this terminal session."
}
finally {
    Pop-Location
    if ($RemoveMappingAfterRun) {
        cmd /c "subst ${drive}: /d" | Out-Null
        Write-Host "Removed mapping ${drive}:"
    }
}

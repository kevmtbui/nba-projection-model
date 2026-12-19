# One-time setup on the Windows PC.
# From the project folder:
#   powershell -ExecutionPolicy Bypass -File .\scripts\windows\setup.ps1
$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $root

function Find-BasePython {
    foreach ($ver in @("-3.13", "-3.12", "-3.11")) {
        try {
            $exe = & py $ver -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $exe) { return $exe.Trim() }
        }
        catch { }
    }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    throw "Install Python 3.13 from python.org and check 'py launcher' plus 'Add python.exe to PATH'."
}

Write-Output "Project: $root"
$base = Find-BasePython
Write-Output "Python: $base"

& $base -m venv (Join-Path $root ".venv")
$python = Join-Path $root ".venv\Scripts\python.exe"
& $python -m pip install -U pip
& $python -m pip install -e $root
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (-not (Test-Path (Join-Path $root ".env"))) {
    Write-Warning ".env is missing. Copy it from the laptop or the jobs cannot post to Discord or pull odds."
}
$lake = Join-Path $root "data\parquet"
if (-not (Test-Path $lake)) {
    Write-Warning "data\parquet is missing. Copy the laptop data folder or the model has no history."
}

try {
    powercfg /change standby-timeout-ac 0 | Out-Null
    powercfg /change hibernate-timeout-ac 0 | Out-Null
    powercfg /change monitor-timeout-ac 30 | Out-Null
    Write-Output "Sleep while plugged in is off. The screen still sleeps after 30 minutes."
}
catch {
    Write-Warning "Could not change power settings. Turn sleep off yourself: Settings, System, Power, Screen and sleep, plugged in, Never."
}

& (Join-Path $PSScriptRoot "register_tasks.ps1")
Write-Output ""
Write-Output "Installed. Leave this user signed in and lock the screen. Signing out skips the jobs."
Write-Output "Test with:  powershell -ExecutionPolicy Bypass -File .\scripts\windows\afternoon_run.ps1"
Write-Output "Logs land in data\logs."

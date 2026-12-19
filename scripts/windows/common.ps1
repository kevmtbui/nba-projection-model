# Shared helpers for the Windows scheduled jobs.
# Job scripts live next to this file and call Initialize-NbaBot.

$script:NbaRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path

function Get-EasternDate {
    param([int]$OffsetDays = 0)
    $tz = [TimeZoneInfo]::FindSystemTimeZoneById("Eastern Standard Time")
    $now = [TimeZoneInfo]::ConvertTimeFromUtc([DateTime]::UtcNow, $tz)
    return $now.AddDays($OffsetDays).ToString("yyyy-MM-dd")
}

function Import-DotEnv {
    param([string]$Path)
    if (-not (Test-Path $Path)) { return }
    Get-Content -Path $Path | ForEach-Object {
        $line = $_.Trim()
        if ($line -eq "" -or $line.StartsWith("#")) { return }
        $split = $line.IndexOf("=")
        if ($split -lt 1) { return }
        $name = $line.Substring(0, $split).Trim()
        $value = $line.Substring($split + 1).Trim().Trim('"').Trim("'")
        Set-Item -Path "Env:$name" -Value $value
    }
}

function Initialize-NbaBot {
    param([Parameter(Mandatory = $true)][string]$LogName)
    Set-Location $script:NbaRoot
    $env:PYTHONUNBUFFERED = "1"
    $env:PYTHONIOENCODING = "utf-8"
    Import-DotEnv (Join-Path $script:NbaRoot ".env")

    $python = Join-Path $script:NbaRoot ".venv\Scripts\python.exe"
    if (-not (Test-Path $python)) {
        throw "Missing $python. Run scripts\windows\setup.ps1 first."
    }
    $script:Python = $python

    $logDir = Join-Path $script:NbaRoot "data\logs"
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    $script:LogPath = Join-Path $logDir "$LogName.log"
    Start-Transcript -Path $script:LogPath -Append | Out-Null
    Write-Output "=== $LogName $(Get-Date -Format o) ==="
}

function Stop-NbaBotLog {
    try { Stop-Transcript | Out-Null } catch { }
}

function Invoke-Py {
    & $script:Python @args
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

function Invoke-CloseSnapshot {
    param([Parameter(Mandatory = $true)][string]$Date)
    $snap = Join-Path $env:TEMP "close_$Date.json"
    $env:CLOSE_SNAPSHOT = $snap
    $pyfile = Join-Path $env:TEMP "nba_close_snapshot.py"
    $code = @'
from src.markets.odds import OddsClient
import os

path = os.environ["CLOSE_SNAPSHOT"]
with OddsClient() as client:
    snapshot = client.fetch_snapshot(
        regions="us,eu",
        markets=("h2h", "spreads", "totals"),
    )
with open(path, "w", encoding="utf-8") as handle:
    handle.write(snapshot.model_dump_json())
'@
    $utf8 = New-Object System.Text.UTF8Encoding $false
    [System.IO.File]::WriteAllText($pyfile, $code, $utf8)
    Invoke-Py $pyfile
    Invoke-Py -m src.pipeline.cli close --date $Date --snapshot $snap
}

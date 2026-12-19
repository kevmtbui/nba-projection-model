# Weekdays 3:30 PM, weekends 12:15 PM. The PC clock must be Eastern.
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "common.ps1")
Initialize-NbaBot -LogName "afternoon_run"
try {
    $today = Get-EasternDate
    Invoke-Py -m src.pipeline.cli run --date $today --bankroll 10000 --record --discord --show-players
}
finally {
    Stop-NbaBotLog
}

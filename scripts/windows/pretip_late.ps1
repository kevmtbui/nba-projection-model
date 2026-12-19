# Weekdays 6:35 PM, weekends 5:35 PM. The PC clock must be Eastern.
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "common.ps1")
Initialize-NbaBot -LogName "pretip_late"
try {
    $today = Get-EasternDate
    Invoke-Py -m src.pipeline.cli pretip-check --date $today --bankroll 10000 --record --discord
    Invoke-CloseSnapshot -Date $today
}
finally {
    Stop-NbaBotLog
}

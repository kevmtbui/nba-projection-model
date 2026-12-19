# 10:00 AM local time, every day. The PC clock must be Eastern.
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "common.ps1")
Initialize-NbaBot -LogName "morning_grade"
try {
    Invoke-Py -m src.ingestion.cli backfill --seasons 2026-27
    $yesterday = Get-EasternDate -OffsetDays -1
    Invoke-Py -m src.pipeline.cli grade --date $yesterday --discord
}
finally {
    Stop-NbaBotLog
}

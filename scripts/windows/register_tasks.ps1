# Registers the four NBA jobs in Task Scheduler. Times are local.
# Set the PC timezone to Eastern Time (US & Canada) before running this.
param([switch]$Unregister)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$taskPath = "\NBA\"

$jobs = @(
    @{
        Name   = "Morning Grade"
        Script = "morning_grade.ps1"
        Hours  = 6
        Triggers = @(
            @{ Days = "Monday,Tuesday,Wednesday,Thursday,Friday,Saturday,Sunday"; At = "10:00" }
        )
    },
    @{
        Name   = "Afternoon Run"
        Script = "afternoon_run.ps1"
        Hours  = 3
        Triggers = @(
            @{ Days = "Monday,Tuesday,Wednesday,Thursday,Friday"; At = "15:30" },
            @{ Days = "Saturday,Sunday"; At = "12:15" }
        )
    },
    @{
        Name   = "Pretip"
        Script = "pretip_run.ps1"
        Hours  = 2
        Triggers = @(
            @{ Days = "Monday,Tuesday,Wednesday,Thursday,Friday"; At = "16:50" },
            @{ Days = "Saturday,Sunday"; At = "14:35" }
        )
    },
    @{
        Name   = "Pretip Late"
        Script = "pretip_late.ps1"
        Hours  = 2
        Triggers = @(
            @{ Days = "Monday,Tuesday,Wednesday,Thursday,Friday"; At = "18:35" },
            @{ Days = "Saturday,Sunday"; At = "17:35" }
        )
    }
)

foreach ($job in $jobs) {
    Unregister-ScheduledTask -TaskName $job.Name -TaskPath $taskPath -Confirm:$false -ErrorAction SilentlyContinue
    if ($Unregister) {
        Write-Output "Removed $($job.Name)"
        continue
    }

    $script = Join-Path $PSScriptRoot $job.Script
    $arg = "-NoProfile -ExecutionPolicy Bypass -File `"$script`""
    $action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $arg -WorkingDirectory $root
    $triggers = foreach ($spec in $job.Triggers) {
        $days = $spec.Days -split ","
        New-ScheduledTaskTrigger -Weekly -DaysOfWeek $days -At $spec.At
    }
    $settings = New-ScheduledTaskSettingsSet `
        -StartWhenAvailable `
        -AllowStartIfOnBatteries `
        -DontStopIfGoingOnBatteries `
        -WakeToRun `
        -MultipleInstances IgnoreNew `
        -ExecutionTimeLimit (New-TimeSpan -Hours $job.Hours)
    $user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
    $principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
    Register-ScheduledTask `
        -TaskName $job.Name `
        -TaskPath $taskPath `
        -Action $action `
        -Trigger $triggers `
        -Settings $settings `
        -Principal $principal `
        -Description "NBA projection bot. Requires the PC timezone to be Eastern." | Out-Null
    Write-Output "Registered $taskPath$($job.Name)"
}

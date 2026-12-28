param([switch]$VerifyOnly)
$ErrorActionPreference='Stop'
$tradeintelRoot=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$tradeintelRuntime=if ($env:TRADEINTEL_RUNTIME) { $env:TRADEINTEL_RUNTIME } else { Join-Path $tradeintelRoot 'runtime' }
$tradeintelTaskName='TradeIntel - Daily Research'
$tradeintelPython=Join-Path $tradeintelRuntime 'ml-env\Scripts\pythonw.exe'
$tradeintelScript=Join-Path $tradeintelRoot 'scripts\run_daily_research.py'
if (-not (Test-Path -LiteralPath $tradeintelPython) -or -not (Test-Path -LiteralPath $tradeintelScript)) { throw 'TradeIntel entry point or isolated runtime is missing' }
if ((Get-TimeZone).Id -ne 'India Standard Time') { throw 'The computer timezone must be India Standard Time; it was not changed automatically' }
if (-not $VerifyOnly) {
    $tradeintelExisting=Get-ScheduledTask -TaskName $tradeintelTaskName -ErrorAction SilentlyContinue
    if ($tradeintelExisting -and ($tradeintelExisting.Actions.Execute -ne $tradeintelPython -or $tradeintelExisting.Actions.Arguments -notlike '*run_daily_research.py*')) { throw 'A different task already uses this name; it was not overwritten' }
    $tradeintelConfig=Get-Content -LiteralPath (Join-Path $tradeintelRuntime 'daily\config.json') -Raw | ConvertFrom-Json
    $tradeintelAccount=$tradeintelConfig.task_account
    if (-not $tradeintelAccount) { throw 'The intended non-elevated task account is not configured' }
    $tradeintelAction=New-ScheduledTaskAction -Execute $tradeintelPython -Argument ('-B "'+$tradeintelScript+'"') -WorkingDirectory $tradeintelRoot
    $tradeintelClose=New-ScheduledTaskTrigger -Daily -At '18:30'
    $tradeintelRetry=New-ScheduledTaskTrigger -Daily -At '21:30'
    $tradeintelBoot=New-ScheduledTaskTrigger -AtStartup -RandomDelay (New-TimeSpan -Minutes 2)
    $tradeintelLogin=New-ScheduledTaskTrigger -AtLogOn -User $tradeintelAccount -RandomDelay (New-TimeSpan -Minutes 1)
    $tradeintelSettings=New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 45) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 15) -Priority 7 -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -RunOnlyIfNetworkAvailable
    # S4U stores no password and runs at the user's limited privilege level.
    # The workflow uses local D: files and anonymous public HTTPS, never
    # network shares, encrypted files or Windows-authenticated services.
    $tradeintelPrincipal=New-ScheduledTaskPrincipal -UserId $tradeintelAccount -LogonType S4U -RunLevel Limited
    $tradeintelTask=New-ScheduledTask -Action $tradeintelAction -Trigger @($tradeintelClose,$tradeintelRetry,$tradeintelBoot,$tradeintelLogin) -Settings $tradeintelSettings -Principal $tradeintelPrincipal -Description 'Free TradeIntel research at 18:30 IST, 21:30 retry/special sessions, startup/logon catch-up. Verified NSE calendar, immutable forward predictions, frozen models, gated challengers, no promotion or live orders. Logs/reports on D:.'
    Register-ScheduledTask -TaskName $tradeintelTaskName -InputObject $tradeintelTask -Force -ErrorAction Stop | Out-Null
}
$tradeintelRegistered=Get-ScheduledTask -TaskName $tradeintelTaskName
$tradeintelXml=Export-ScheduledTask -TaskName $tradeintelTaskName
$tradeintelXml | Set-Content -LiteralPath (Join-Path $tradeintelRuntime 'daily\setup\scheduled_task.xml') -Encoding Unicode
$tradeintelInfo=Get-ScheduledTaskInfo -TaskName $tradeintelTaskName
[pscustomobject]@{TaskName=$tradeintelRegistered.TaskName;State=$tradeintelRegistered.State.ToString();Account=$tradeintelRegistered.Principal.UserId;LogonType=$tradeintelRegistered.Principal.LogonType.ToString();RunLevel=$tradeintelRegistered.Principal.RunLevel.ToString();StartWhenAvailable=$tradeintelRegistered.Settings.StartWhenAvailable;MultipleInstances=$tradeintelRegistered.Settings.MultipleInstances.ToString();NextRunTime=$tradeintelInfo.NextRunTime;LastRunTime=$tradeintelInfo.LastRunTime;LastTaskResult=$tradeintelInfo.LastTaskResult;Action=$tradeintelRegistered.Actions.Execute;Arguments=$tradeintelRegistered.Actions.Arguments} | ConvertTo-Json | Tee-Object -FilePath (Join-Path $tradeintelRuntime 'daily\setup\scheduler_status.json')

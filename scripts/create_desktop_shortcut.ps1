$DesktopPath = [System.Environment]::GetFolderPath([System.Environment+SpecialFolder]::Desktop)

if (-not $DesktopPath -or -not (Test-Path $DesktopPath)) {
    if (Test-Path "$env:USERPROFILE\OneDrive\Desktop") {
        $DesktopPath = "$env:USERPROFILE\OneDrive\Desktop"
    } else {
        $DesktopPath = "$env:USERPROFILE\Desktop"
    }
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ShortcutPath = Join-Path $DesktopPath "TradeIntel.lnk"
$TargetPath = Join-Path $RepoRoot "launch_dashboard.bat"
$WorkingDir = $RepoRoot

$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = $TargetPath
$Shortcut.WorkingDirectory = $WorkingDir
$Shortcut.Description = "AI Trading Intelligence - Private Research Dashboard"
$Shortcut.IconLocation = "shell32.dll,43"
$Shortcut.Save()

if (Test-Path $ShortcutPath) {
    Write-Host "SUCCESS: Desktop shortcut verified at: $ShortcutPath"
} else {
    Write-Error "FAILED: Shortcut not found at: $ShortcutPath"
}

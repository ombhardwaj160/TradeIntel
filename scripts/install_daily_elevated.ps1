$ErrorActionPreference='Stop'
$tradeintelRuntime = if ($env:TRADEINTEL_RUNTIME) { $env:TRADEINTEL_RUNTIME } else { Join-Path (Resolve-Path (Join-Path $PSScriptRoot '..')).Path 'runtime' }
$tradeintelResult = Join-Path $tradeintelRuntime 'daily\setup\elevation_result.json'
$tradeintelLocalLog = Join-Path $PSScriptRoot 'scheduler_install.log'
('Installer started '+(Get-Date).ToString('o')+'; runtime available '+(Test-Path -LiteralPath $tradeintelRuntime)) | Set-Content -LiteralPath $tradeintelLocalLog
try {
    & (Join-Path $PSScriptRoot 'install_daily_research.ps1') *>> $tradeintelLocalLog
    $tradeintelBody=[pscustomobject]@{ok=$true;installed_at=(Get-Date).ToString('o')} | ConvertTo-Json
    $tradeintelBody | Set-Content -LiteralPath (Join-Path $PSScriptRoot 'scheduler_install_result.json') -Encoding UTF8
    $tradeintelBody | Set-Content -LiteralPath $tradeintelResult -Encoding UTF8
} catch {
    $tradeintelBody=[pscustomobject]@{ok=$false;error=$_.Exception.Message;at=(Get-Date).ToString('o')} | ConvertTo-Json
    $tradeintelBody | Add-Content -LiteralPath $tradeintelLocalLog
    $tradeintelBody | Set-Content -LiteralPath (Join-Path $PSScriptRoot 'scheduler_install_result.json') -Encoding UTF8
    if (Test-Path -LiteralPath (Split-Path $tradeintelResult)) { $tradeintelBody | Set-Content -LiteralPath $tradeintelResult -Encoding UTF8 }
    exit 1
}

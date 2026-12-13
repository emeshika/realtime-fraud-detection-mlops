[CmdletBinding(DefaultParameterSetName = 'Local')]
param(
    [Parameter(Mandatory = $true, ParameterSetName = 'Local')]
    [int]$ApiProcessId,
    [Parameter(Mandatory = $true, ParameterSetName = 'Compose')]
    [switch]$Compose,
    [string]$Python = 'python',
    [string]$ApiUrl = 'http://127.0.0.1:8000',
    [string]$TrackingUri = $env:MLFLOW_TRACKING_URI,
    [string]$TargetVersion,
    [int]$Seconds = 30
)

$ErrorActionPreference = 'Stop'

function Get-ApiStart {
    if ($Compose) {
        $containerId = docker compose ps -q api
        if ($LASTEXITCODE -ne 0 -or -not $containerId) {
            throw 'Could not find the running Compose API container.'
        }
        $started = docker inspect --format '{{.State.StartedAt}}' "$containerId"
        if ($LASTEXITCODE -ne 0) { throw 'Could not inspect the API container.' }
        return "$containerId $started"
    }

    $process = Get-Process -Id $ApiProcessId
    return "$ApiProcessId $($process.StartTime.ToUniversalTime().ToString('o'))"
}

Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $before = Get-ApiStart
    $probeArgs = @('-m', 'scripts.reload_check', '--url', $ApiUrl, '--seconds', "$Seconds",
                   '--interval', '0.05', '--switch-champion')
    if (-not $TrackingUri -and $Compose) { $TrackingUri = 'http://127.0.0.1:5000' }
    if ($TrackingUri) { $probeArgs += @('--tracking-uri', $TrackingUri) }
    if ($TargetVersion) { $probeArgs += @('--target-version', $TargetVersion) }
    & $Python @probeArgs
    $result = $LASTEXITCODE
    $after = Get-ApiStart
    Write-Output "API start before : $before"
    Write-Output "API start after  : $after"
    if ($after -ne $before) { throw 'The API process or container restarted during the demo.' }
    if ($result -ne 0) { throw "The prediction probe failed (exit code $result)." }
} finally {
    Pop-Location
}

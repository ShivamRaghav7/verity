param(
    [ValidateRange(1024, 65535)][int]$Port = 8016,
    [string]$Storage,
    [switch]$NoBrowser,
    [switch]$NoCache,
    [switch]$Setup
)
$ErrorActionPreference = 'Stop'
$projectPath = Split-Path -Parent $PSScriptRoot
$pythonPath = Join-Path $projectPath '.venv-ml\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath -PathType Leaf)) {
    throw 'The local demo needs the project .venv-ml environment. See docs/VERITY_LOCAL_DEMO.md.'
}
if ($Setup) {
    $previousOffline = $env:HF_HUB_OFFLINE
    Push-Location -LiteralPath $projectPath
    try {
        $env:HF_HUB_OFFLINE = '0'
        & $pythonPath -m pip --isolated install --no-deps --index-url https://pypi.org/simple bitsandbytes==0.50.2 accelerate==1.10.1
        if ($LASTEXITCODE -ne 0) { throw 'Installation of the local quantization runtime failed.' }
        Write-Host 'Caching the exact ReasonKE++ checkpoint. This one-time setup downloads about 15.2 GB.'
        & $pythonPath -m editguard_reasonke.laptop --download
        if ($LASTEXITCODE -ne 0) { throw 'The checkpoint cache is incomplete. Run setup again to reuse the completed files.' }
        Write-Host 'Setup complete. Run .\scripts\run-verity-local.ps1 to open Verity offline.'
    } finally {
        $env:HF_HUB_OFFLINE = $previousOffline
        Pop-Location
    }
    return
}
$demoUrl = "http://127.0.0.1:$Port/"
$existingDemo = $null
try { $existingDemo = Invoke-RestMethod ($demoUrl + 'api/status') -TimeoutSec 2 } catch { }
if ($existingDemo) {
    $modelManifest = Get-Content -Raw -LiteralPath (Join-Path $projectPath 'configs\reasonke-model.json') | ConvertFrom-Json
    if ($Storage -or $NoCache -or -not $existingDemo.model.ready -or $existingDemo.model.name -ne $modelManifest.model_id -or
        $existingDemo.model.revision -ne $modelManifest.revision -or $existingDemo.retrieval.context_policy -ne 'iterative') {
        throw "Port $Port is already serving another Verity session. Stop that session or use -Port."
    }
    Write-Host "ReasonKE++ is already ready at $demoUrl"
    if (-not $NoBrowser) { Start-Process $demoUrl }
    return
}
if (-not $Storage) {
    $sessionId = [guid]::NewGuid().ToString('N').Substring(0, 8)
    $Storage = Join-Path $projectPath "runtime\verity-reasonke\$sessionId"
} else {
    if (-not [System.IO.Path]::IsPathRooted($Storage)) {
        $Storage = Join-Path (Get-Location).Path $Storage
    }
    $Storage = [System.IO.Path]::GetFullPath($Storage)
}

$serverArgs = @('-m', 'editguard_reasonke.laptop', '--port', $Port, '--storage', $Storage)
if (-not $NoBrowser) { $serverArgs += '--open-browser' }
if ($NoCache) { $serverArgs += '--no-cache' }
Write-Host "Workspace: $Storage"
Write-Host "Keep this window open during the demo. Press Ctrl+C to stop Verity."
$previousOffline = $env:HF_HUB_OFFLINE
Push-Location -LiteralPath $projectPath
try {
    $env:HF_HUB_OFFLINE = '1'
    & $pythonPath @serverArgs
    if ($LASTEXITCODE -ne 0) { throw 'Verity could not stay running. See the error above.' }
} finally {
    $env:HF_HUB_OFFLINE = $previousOffline
    Pop-Location
}

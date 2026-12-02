param([switch]$Stop, [switch]$NoBrowser, [switch]$Live)
$ErrorActionPreference = 'Stop'
$projectDir = Split-Path $PSScriptRoot -Parent
$pythonExe = Join-Path $projectDir '.venv\Scripts\python.exe'
$logDir = Join-Path $projectDir 'data\logs'
$pidFile = Join-Path $logDir 'demo-server.pid'
$url = 'http://127.0.0.1:5045'

function Find-DemoProcess {
    if (-not (Test-Path -LiteralPath $pidFile)) { return $null }
    $savedPid = 0
    if (-not [int]::TryParse((Get-Content -LiteralPath $pidFile -Raw).Trim(), [ref]$savedPid)) { return $null }
    $process = Get-CimInstance Win32_Process -Filter "ProcessId=$savedPid" -ErrorAction Stop
    if ($process -and $process.CommandLine -like '*uvicorn server.main:app*' -and
        $process.CommandLine.Contains($pythonExe)) { return $process }
    return $null
}

$running = Find-DemoProcess
if ($Stop) {
    if ($running) {
        & taskkill.exe /PID $running.ProcessId /T /F
        if ($LASTEXITCODE -ne 0) { throw 'Could not stop the demo process.' }
        Write-Host 'Demo stopped.'
    } else { Write-Host 'No managed demo server is running.' }
    exit 0
}

if ($running) {
    $currentStatus = Invoke-RestMethod "$url/api/status" -TimeoutSec 3
    if (($Live -and $currentStatus.mock_mode) -or (-not $Live -and -not $currentStatus.mock_mode)) {
        throw 'Another mode is running. Use stop_demo.bat first, then start the desired mode.'
    }
    Write-Host "Demo already running: $url"
    if (-not $NoBrowser) { Start-Process $url }
    exit 0
}
if (-not (Test-Path -LiteralPath $pythonExe)) { throw 'Run setup.bat first.' }
$probe = New-Object System.Net.Sockets.TcpClient
$occupied = $false
try { $probe.Connect('127.0.0.1', 5045); $occupied = $true } catch { } finally { $probe.Dispose() }
if ($occupied) { throw 'Port 5045 is occupied. Stop the existing server before starting demo mode.' }

New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
if ($Live) {
    $env:MOCK_MODE = 'false'
    $env:LLM_DISABLE = '0'
} else {
    $env:MOCK_MODE = 'true'
    $env:LLM_DISABLE = '1'
}
$env:ANONYMIZED_TELEMETRY = 'False'
$env:APP_PORT = '5045'
$process = Start-Process -FilePath $pythonExe -ArgumentList '-m uvicorn server.main:app --host 127.0.0.1 --port 5045' `
    -WorkingDirectory $projectDir -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $logDir 'demo-stdout.log') `
    -RedirectStandardError (Join-Path $logDir 'demo-stderr.log')
Set-Content -LiteralPath $pidFile -Value $process.Id -Encoding ASCII
$ready = $false
for ($attempt = 0; $attempt -lt 40; $attempt++) {
    $process.Refresh()
    if ($process.HasExited) { throw "Server exited. See data\logs\demo-stderr.log" }
    try {
        $status = Invoke-RestMethod "$url/api/status" -TimeoutSec 2
        $schema = Invoke-RestMethod "$url/openapi.json" -TimeoutSec 2
        if ($status.app -eq 'travel-assistant' -and $schema.paths.'/api/plans/{plan_id}/preferences') {
            $process.Refresh()
            if (-not $process.HasExited) { $ready = $true; break }
        }
    } catch { Start-Sleep -Milliseconds 250 }
}
if (-not $ready) { throw "Startup timed out. See data\logs\demo-stderr.log" }
Write-Host "Travel assistant ready: $url (Live=$Live)"
Write-Host 'Use stop_demo.bat to stop. Existing .env settings were not changed.'
if (-not $NoBrowser) { Start-Process $url }

# Keep World Model IDS (FastAPI :8000, React Observatory :4173, Streamlit :8501) running in background.
$ErrorActionPreference = "SilentlyContinue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$PyExe = Join-Path $Root ".venv\Scripts\python.exe"
$LogDir = Join-Path $Root "artifacts\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Test-PortOpen {
    param([int]$Port)
    try {
        $c = New-Object System.Net.Sockets.TcpClient("127.0.0.1", $Port)
        $c.Close()
        return $true
    } catch {
        return $false
    }
}

if (-not (Test-PortOpen 8000)) {
    Start-Process -FilePath $PyExe -ArgumentList "scripts/run_api.py" -WorkingDirectory $Root -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $LogDir "api.out.log") -RedirectStandardError (Join-Path $LogDir "api.err.log")
}

if (-not (Test-PortOpen 4173)) {
    Start-Process -FilePath "npm.cmd" -ArgumentList "--prefix", "ui", "run", "preview", "--", "--port", "4173", "--host", "127.0.0.1", "--strictPort" `
        -WorkingDirectory $Root -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $LogDir "ui.out.log") -RedirectStandardError (Join-Path $LogDir "ui.err.log")
}

if (-not (Test-PortOpen 8501)) {
    Start-Process -FilePath $PyExe -ArgumentList "-m", "streamlit", "run", "app.py", "--server.port", "8501", "--server.headless", "true" `
        -WorkingDirectory $Root -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $LogDir "streamlit.out.log") -RedirectStandardError (Join-Path $LogDir "streamlit.err.log")
}

Write-Host "World Model IDS services active:"
Write-Host "  React Observatory : http://127.0.0.1:4173/#/login"
Write-Host "  FastAPI Backend   : http://127.0.0.1:8000/api/health"
Write-Host "  Streamlit Demo    : http://127.0.0.1:8501"

$ErrorActionPreference = 'Stop'
$projectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
Push-Location -LiteralPath $projectRoot
try {
    if (-not (Test-Path -LiteralPath '.venv-platform\Scripts\python.exe')) { throw 'Run .\scripts\setup-platform.ps1 first.' }
    if (-not (Test-Path -LiteralPath 'web\dist\index.html')) { throw 'Frontend is not built. Run .\scripts\setup-platform.ps1 first.' }
    Write-Host 'PaperPilot: http://localhost:8000 (Ctrl+C to stop)'
    & '.\.venv-platform\Scripts\python.exe' -m uvicorn server.app.main:app --host 127.0.0.1 --port 8000
    if ($LASTEXITCODE -ne 0) { throw 'Server did not start. Check whether port 8000 is already in use.' }
} finally { Pop-Location }

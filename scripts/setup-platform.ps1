param([switch]$DownloadSystemPapers, [switch]$DownloadSemanticModel)
$ErrorActionPreference = 'Stop'
$projectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
Push-Location -LiteralPath $projectRoot
try {
    if (-not (Test-Path -LiteralPath '.venv-platform\Scripts\python.exe')) {
        if (Test-Path -LiteralPath '.venv\Scripts\python.exe') {
            & '.\.venv\Scripts\python.exe' -c 'import sys; assert (3,11) <= sys.version_info[:2] < (3,13), "Python 3.11 or 3.12 is required"'
            if ($LASTEXITCODE -ne 0) { throw 'Please install Python 3.12, then create .venv-platform with py -3.12 -m venv .venv-platform' }
            & '.\.venv\Scripts\python.exe' -m venv .venv-platform
        } elseif (Get-Command py -ErrorAction SilentlyContinue) {
            & py -3.12 -m venv .venv-platform
        } else {
            & python -c 'import sys; assert (3,11) <= sys.version_info[:2] < (3,13), "Python 3.11 or 3.12 is required"'
            if ($LASTEXITCODE -ne 0) { throw 'Please install Python 3.12 first.' }
            & python -m venv .venv-platform
        }
        if ($LASTEXITCODE -ne 0) { throw 'Could not create the platform virtual environment.' }
    }
    & '.\.venv-platform\Scripts\python.exe' -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'Python dependency installation failed.' }
    Push-Location -LiteralPath (Join-Path $projectRoot 'web')
    try {
        & npm.cmd ci --no-audit --no-fund
        if ($LASTEXITCODE -ne 0) { throw 'Frontend dependency installation failed.' }
        & npm.cmd run build
        if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed.' }
    } finally { Pop-Location }
    if ($DownloadSystemPapers) {
        & '.\.venv-platform\Scripts\python.exe' -m server.app.catalog --download
        if ($LASTEXITCODE -ne 0) { throw 'System paper installation failed.' }
    }
    if ($DownloadSemanticModel) {
        & '.\.venv-platform\Scripts\python.exe' -m server.app.semantic_index --download-model
        if ($LASTEXITCODE -ne 0) { throw 'Semantic model installation failed.' }
    }
    Write-Host 'Ready. Run .\scripts\start-platform.ps1, then open http://localhost:8000'
} finally { Pop-Location }

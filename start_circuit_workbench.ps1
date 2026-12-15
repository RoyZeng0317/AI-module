$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (!(Test-Path $python)) {
    $python = "python"
}
& $python -c "import fastapi, uvicorn"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Install FastAPI and Uvicorn in your project venv before starting." -ForegroundColor Yellow
    exit 1
}
Write-Host "Open http://127.0.0.1:8097/circuit (Ctrl+C to stop)." -ForegroundColor Cyan
& $python ".\web\backend\circuit_workbench.py"
exit $LASTEXITCODE

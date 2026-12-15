param(
    [string]$GemmaHome,
    [ValidateRange(1024, 65535)][int]$Port = 8080
)
$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'AI-module .venv Python not found. Prepare the existing Web backend environment first.'
}
if (-not $GemmaHome) {
    $choices = @(Get-ChildItem -LiteralPath (Join-Path $env:USERPROFILE 'Downloads') -Directory -Filter 'AI-module*LLM*v0.1*' |
        ForEach-Object { Join-Path $_.FullName '.ai-module-llm' } |
        Where-Object {
            (Test-Path -LiteralPath (Join-Path $_ 'vulkan\llama-server.exe') -PathType Leaf) -and
            (Test-Path -LiteralPath (Join-Path $_ 'gemma-3-4b-it-Q4_K_M.gguf') -PathType Leaf)
        })
    if ($choices.Count -ne 1) { throw 'Pass -GemmaHome with the full path of the existing .ai-module-llm folder.' }
    $GemmaHome = $choices[0]
}
$homePath = (Resolve-Path -LiteralPath $GemmaHome).Path
if (-not (Test-Path -LiteralPath (Join-Path $homePath 'vulkan\llama-server.exe') -PathType Leaf) -or
    -not (Test-Path -LiteralPath (Join-Path $homePath 'gemma-3-4b-it-Q4_K_M.gguf') -PathType Leaf)) {
    throw 'The folder must contain the installed GGUF and vulkan\llama-server.exe.'
}
$oldEnabled = $env:AI_MODULE_GEMMA_WEB
$oldHome = $env:AI_MODULE_GEMMA_HOME
$env:AI_MODULE_GEMMA_WEB = '1'
$env:AI_MODULE_GEMMA_HOME = $homePath
try {
    Write-Host "AI-module Web chat: http://127.0.0.1:$Port/"
    Write-Host 'In chat type /model gemma, then send a message. Ctrl+C stops the backend.'
    & $python -B -m uvicorn app:app --app-dir (Join-Path $PSScriptRoot 'web\backend') --host 127.0.0.1 --port $Port --no-proxy-headers
    if ($LASTEXITCODE -ne 0) { throw "Web backend exited with code $LASTEXITCODE." }
} finally {
    $env:AI_MODULE_GEMMA_WEB = $oldEnabled
    $env:AI_MODULE_GEMMA_HOME = $oldHome
}

param([string]$Request)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw 'Project Python not found.' }
[Console]::OutputEncoding = New-Object Text.UTF8Encoding($false)
$env:PYTHONIOENCODING = 'utf-8'
$choices = @(Get-ChildItem -LiteralPath (Join-Path $env:USERPROFILE 'Downloads') -Directory -Filter 'AI-module*LLM*v0.1*' |
    ForEach-Object { Join-Path $_.FullName '.ai-module-llm\gemma-3-4b-it-Q4_K_M.gguf' } |
    Where-Object { Test-Path -LiteralPath $_ -PathType Leaf })
if ($choices.Count -eq 1) { $env:AI_MODULE_DESK_GEMMA_GGUF = $choices[0] }
if ($PSBoundParameters.ContainsKey('Request')) {
    & $python -B -m lib.agent_cor.personal_agent --request $Request
} else {
    & $python -B -m lib.agent_cor.personal_agent
}
exit $LASTEXITCODE

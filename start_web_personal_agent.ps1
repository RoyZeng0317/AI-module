param([ValidateRange(1024,65535)][int]$Port=8093,[switch]$EnableTailnet,[ValidateRange(1024,65535)][int]$HttpsPort=8443)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$python=Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if(!(Test-Path -LiteralPath $python -PathType Leaf)){ throw 'AI-module venv is missing.' }
if(!$env:AI_MODULE_DESK_GEMMA_GGUF){
  $models=@(Get-ChildItem -LiteralPath (Join-Path $env:USERPROFILE 'Downloads') -Directory -Filter 'AI-module*LLM*v0.1*' |
      ForEach-Object {Join-Path $_.FullName '.ai-module-llm\gemma-3-4b-it-Q4_K_M.gguf'} |
      Where-Object {Test-Path -LiteralPath $_ -PathType Leaf})
  if($models.Count -eq 1){ $env:AI_MODULE_DESK_GEMMA_GGUF=$models[0] }
}
if($EnableTailnet){
  $ts='C:\Program Files\Tailscale\tailscale.exe'
  $status=(& $ts status --json | ConvertFrom-Json)
  if($LASTEXITCODE -ne 0 -or $status.BackendState -ne 'Running'){ throw 'Tailscale is not connected.' }
  $user=$status.User.PSObject.Properties["$($status.Self.UserID)"].Value
  if(!$user.LoginName -or !$status.Self.DNSName){ throw 'Could not verify the Tailscale owner and device name.' }
  $env:AI_MODULE_DESK_TAIL_OWNER=$user.LoginName
  $env:AI_MODULE_DESK_TAIL_HOST=$status.Self.DNSName.TrimEnd('.')+':'+$HttpsPort
}
Write-Host "AI-module offline personal assistant: http://127.0.0.1:$Port/assistant"
Write-Host "Press Ctrl+C to stop. This process is not accessible from other devices."
& $python -B -m uvicorn personal_agent_web:app --app-dir (Join-Path $PSScriptRoot 'web\backend') --host 127.0.0.1 --port $Port --no-proxy-headers
exit $LASTEXITCODE

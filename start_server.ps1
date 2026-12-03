# 启动 BGE-M3 服务
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$env:BGE_DEVICE     = if ($env:BGE_DEVICE)     { $env:BGE_DEVICE }     else { "cuda" }
$env:BGE_DTYPE      = if ($env:BGE_DTYPE)      { $env:BGE_DTYPE }      else { "fp16" }
$env:BGE_MAX_LENGTH = if ($env:BGE_MAX_LENGTH) { $env:BGE_MAX_LENGTH } else { "512" }
$env:BGE_BATCH_SIZE = if ($env:BGE_BATCH_SIZE) { $env:BGE_BATCH_SIZE } else { "4" }
$env:BGE_HOST       = if ($env:BGE_HOST)       { $env:BGE_HOST }       else { "127.0.0.1" }
$env:BGE_PORT       = if ($env:BGE_PORT)       { $env:BGE_PORT }       else { "11555" }
# 给局域网用：$env:BGE_HOST = "0.0.0.0"; $env:BGE_API_KEY = "your-key"

Write-Host "监听 $($env:BGE_HOST):$($env:BGE_PORT)，本机网卡地址:" -ForegroundColor Cyan
Get-NetIPAddress -AddressFamily IPv4 |
  Where-Object { $_.IPAddress -notmatch '^(127\.|169\.254\.)' } |
  ForEach-Object { Write-Host ("  http://{0}:{1}" -f $_.IPAddress, $env:BGE_PORT) }

& "$PSScriptRoot\.venv\Scripts\python.exe" -m src.server

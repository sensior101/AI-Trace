# 긴 작업을 세션과 분리된 프로세스로 띄운다. 로그·PID는 AITRACE_DATA/logs/<name>.*
#   powershell -File scripts/start_bg.ps1 cache_features -m ml.cache_features --workers 12
param([Parameter(Mandatory)][string]$Name, [Parameter(ValueFromRemainingArguments)][string[]]$PyArgs)
$repo = Split-Path -Parent $PSScriptRoot
$data = if ($env:AITRACE_DATA) { $env:AITRACE_DATA } else { Join-Path (Split-Path -Parent $repo) "ai-trace-data" }
$logs = Join-Path $data "logs"; New-Item -ItemType Directory -Force $logs | Out-Null
$env:PYTHONIOENCODING = "utf-8"; $env:TRANSFORMERS_VERBOSITY = "error"; $env:PYTHONUNBUFFERED = "1"
$p = Start-Process -FilePath "uv" -ArgumentList (@("run", "python") + $PyArgs) -WorkingDirectory $repo -WindowStyle Hidden -PassThru `
  -RedirectStandardOutput (Join-Path $logs "$Name.log") -RedirectStandardError (Join-Path $logs "$Name.err.log")
$p.Id | Out-File -Encoding ascii (Join-Path $logs "$Name.pid")
"$Name PID $($p.Id) → $logs\$Name.log"

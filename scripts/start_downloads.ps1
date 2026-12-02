# T1 백그라운드 다운로드 (세션이 끝나도 계속 돈다, 다시 실행하면 이어받기)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$data = if ($env:AITRACE_DATA) { $env:AITRACE_DATA } else { Join-Path (Split-Path -Parent $repo) "ai-trace-data" }
$logs = Join-Path $data "logs"; New-Item -ItemType Directory -Force $logs | Out-Null
$raw = Join-Path $data "raw"; New-Item -ItemType Directory -Force (Join-Path $raw "kinetics") | Out-Null

# 1) GenVideo-Val에서 AI 영상 200개만 Range 요청으로 추출
$p1 = Start-Process -FilePath "uv" -ArgumentList @("run","python","-m","data.remote_zip","fetch",(Join-Path $raw "ai_select.txt")) `
  -WorkingDirectory $repo -WindowStyle Hidden -PassThru `
  -RedirectStandardOutput (Join-Path $logs "dl_genvideo.log") -RedirectStandardError (Join-Path $logs "dl_genvideo.err.log")
$p1.Id | Out-File -Encoding ascii (Join-Path $logs "dl_genvideo.pid")

# 2) Kinetics-400 val part_0 (1.5GB, curl -C - 로 이어받기)
$tar = Join-Path $raw "kinetics\k400_val_part_0.tar.gz"
$p2 = Start-Process -FilePath "curl.exe" -ArgumentList @("-L","-C","-","--retry","10","--retry-delay","5","-o","`"$tar`"","https://s3.amazonaws.com/kinetics/400/val/part_0.tar.gz") `
  -WindowStyle Hidden -PassThru `
  -RedirectStandardOutput (Join-Path $logs "dl_kinetics.log") -RedirectStandardError (Join-Path $logs "dl_kinetics.err.log")
$p2.Id | Out-File -Encoding ascii (Join-Path $logs "dl_kinetics.pid")
"genvideo PID $($p1.Id), kinetics PID $($p2.Id)"

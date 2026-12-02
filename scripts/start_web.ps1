# 데모용 웹 서버 두 개(백엔드 8000, 프런트 5173)를 분리 실행한다.
#   powershell -File scripts/start_web.ps1            # 스텁 예측기
#   powershell -File scripts/start_web.ps1 -Real      # 실제 모델
param([switch]$Real)
$repo = Split-Path -Parent $PSScriptRoot
$data = if ($env:AITRACE_DATA) { $env:AITRACE_DATA } else { Join-Path (Split-Path -Parent $repo) "ai-trace-data" }
$logs = Join-Path $data "logs"; New-Item -ItemType Directory -Force $logs | Out-Null
$env:PYTHONIOENCODING = "utf-8"; $env:TRANSFORMERS_VERBOSITY = "error"
$env:AITRACE_PREDICTOR = if ($Real) { "real" } else { "stub" }
$b = Start-Process -FilePath "uv" -ArgumentList @("run", "uvicorn", "backend.app:app", "--host", "127.0.0.1", "--port", "8000") `
  -WorkingDirectory $repo -WindowStyle Hidden -PassThru `
  -RedirectStandardOutput (Join-Path $logs "web_backend.log") -RedirectStandardError (Join-Path $logs "web_backend.err.log")
$b.Id | Out-File -Encoding ascii (Join-Path $logs "web_backend.pid")
$f = Start-Process -FilePath "npm.cmd" -ArgumentList @("run", "dev", "--", "--host", "127.0.0.1") `
  -WorkingDirectory (Join-Path $repo "frontend") -WindowStyle Hidden -PassThru `
  -RedirectStandardOutput (Join-Path $logs "web_frontend.log") -RedirectStandardError (Join-Path $logs "web_frontend.err.log")
$f.Id | Out-File -Encoding ascii (Join-Path $logs "web_frontend.pid")
"backend PID $($b.Id) (predictor=$env:AITRACE_PREDICTOR), frontend PID $($f.Id) → http://127.0.0.1:5173"

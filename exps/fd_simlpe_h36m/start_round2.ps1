$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $projectRoot
$env:PYTHONPATH = Join-Path $projectRoot '.round2_deps'
$pythonExecutable = 'E:\miniconda\envs\pdanet\python.exe'
$process = Start-Process -FilePath $pythonExecutable -ArgumentList @('-u', 'exps/fd_simlpe_h36m/run_parallel.py', '--queue', 'exps/fd_simlpe_h36m/configs/round2_queue.json', '--workers', '1') -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput 'reports/round2/scheduler.stdout.log' -RedirectStandardError 'reports/round2/scheduler.stderr.log' -PassThru
$process.Id | Set-Content reports/round2/scheduler.pid
Write-Output "Started scheduler PID=$($process.Id), workers=1, GPU=0"

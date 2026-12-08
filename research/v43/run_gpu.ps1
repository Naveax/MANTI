$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (-not (Get-Command nvcc -ErrorAction SilentlyContinue)) { throw 'CUDA Toolkit nvcc is not in PATH' }
& nvcc -O3 -std=c++17 -arch=sm_86 gpu.cu -o uacg42_gpu.exe
if ($LASTEXITCODE -ne 0) { throw 'CUDA build failed' }
& .\uacg42_gpu.exe --seed=42 | Set-Content -Encoding ascii gpu_train.csv
if ($LASTEXITCODE -ne 0) { throw 'GPU benchmark failed' }
& .\uacg42_gpu.exe --seed=43 | Set-Content -Encoding ascii gpu_hold.csv
if ($LASTEXITCODE -ne 0) { throw 'GPU holdout failed' }

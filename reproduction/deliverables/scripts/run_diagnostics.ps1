$ErrorActionPreference = 'Stop'
$env:PYTHONHASHSEED = '0'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:PYTHONPATH = ''
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONIOENCODING = 'utf-8'
$python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
& $python -u (Join-Path $PSScriptRoot 'diagnose_differences.py') 2>&1 | Tee-Object -FilePath (Join-Path $PSScriptRoot 'diagnostics.log') -Append
if ($LASTEXITCODE -ne 0) { throw 'Difference diagnosis failed; inspect diagnostics.log' }

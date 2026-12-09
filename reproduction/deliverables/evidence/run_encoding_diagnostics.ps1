$ErrorActionPreference = 'Stop'
$env:PYTHONHASHSEED = '0'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:PYTHONPATH = ''
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONIOENCODING = 'utf-8'
$python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
& $python -u (Join-Path $PSScriptRoot 'diagnose_encoding.py') 2>&1 | Tee-Object -FilePath (Join-Path $PSScriptRoot 'encoding_diagnostics.log') -Append
if ($LASTEXITCODE -ne 0) { throw 'Original image batch probe failed' }
$env:ORIGINAL_BATCH_PROBE = '1'
& $python -u (Join-Path $PSScriptRoot 'diagnose_differences.py') 2>&1 | Tee-Object -FilePath (Join-Path $PSScriptRoot 'encoding_diagnostics.log') -Append
if ($LASTEXITCODE -ne 0) { throw 'Original batch decoding probe failed' }

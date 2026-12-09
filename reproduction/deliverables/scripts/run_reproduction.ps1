param([int]$ImageBatch = 80, [int]$DecodeBatch = 24)
$ErrorActionPreference = 'Stop'
$env:PYTHONHASHSEED = '0'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:PYTHONPATH = ''
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONFAULTHANDLER = '1'
$env:PYTHONIOENCODING = 'utf-8'
$python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
& $python (Join-Path $PSScriptRoot 'inspect_environment.py')
if ($LASTEXITCODE -ne 0) { throw 'Environment inspection failed' }
foreach ($split in @('Validation', 'Test')) {
    $log = Join-Path $PSScriptRoot ($split + '_ib' + $ImageBatch + '_db' + $DecodeBatch + '.log')
    & $python -u (Join-Path $PSScriptRoot 'reproduce.py') --split $split --image-batch $ImageBatch --batch $DecodeBatch --workers 0 2>&1 | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) { throw "$split failed: $LASTEXITCODE. See $log" }
}

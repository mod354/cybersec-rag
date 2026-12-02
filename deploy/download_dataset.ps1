param([string]$Destination = (Join-Path (Split-Path $PSScriptRoot -Parent) 'data\raw'))
$ErrorActionPreference='Stop'
New-Item -ItemType Directory -Path $Destination -Force | Out-Null
$Target=Join-Path $Destination 'train.jsonl'
Invoke-WebRequest -Uri 'https://huggingface.co/datasets/uninhibited-scholar/cybersec-qa-dataset-zh/resolve/a823a84d8782d21ed93925bc23c6f19e6dd8609b/train.jsonl' -OutFile $Target -TimeoutSec 180
$Actual=(Get-FileHash -LiteralPath $Target -Algorithm SHA256).Hash.ToLowerInvariant()
if($Actual -ne '12e733da9b66b5ea5d73bad45d239a8c07e9ac2c85863f2ad8e99bf06a08ba2b'){throw 'Dataset SHA256 mismatch'}
Write-Output 'Dataset SHA256 verified.'

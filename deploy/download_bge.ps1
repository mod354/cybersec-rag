param([string]$Destination = (Join-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) 'models\bge-small-zh-v1.5'))
$ErrorActionPreference='Stop'
$BgeRevision='7999e1d3359715c523056ef9478215996d62a620'
New-Item -ItemType Directory -Path $Destination -Force | Out-Null
foreach($BgeFile in @('config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.txt','model.safetensors')) {
  Invoke-WebRequest -Uri ('https://huggingface.co/BAAI/bge-small-zh-v1.5/resolve/'+$BgeRevision+'/'+$BgeFile) -OutFile (Join-Path $Destination $BgeFile) -TimeoutSec 180
}
$BgeRevision | Set-Content -LiteralPath (Join-Path $Destination 'revision.txt')
Get-FileHash -LiteralPath (Join-Path $Destination 'model.safetensors') -Algorithm SHA256

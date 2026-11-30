# Create a working environment for this repo.
#
# Why Python 3.12 and not your system Python: PyTorch wheels lag the newest
# interpreter releases, and recent GPUs need a CUDA 12.8+ build of torch.
#
#   powershell -ExecutionPolicy Bypass -File scripts/bootstrap.ps1
#
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

Write-Host "==> Creating .venv with Python 3.12"
uv venv --python 3.12 "$root/.venv"

Write-Host "==> Installing PyTorch (CUDA 12.8)"
uv pip install --python "$root/.venv/Scripts/python.exe" `
    --index-url https://download.pytorch.org/whl/cu128 `
    torch torchaudio

Write-Host "==> Installing project"
uv pip install --python "$root/.venv/Scripts/python.exe" -e "$root" --extra export

Write-Host "==> Checking GPU"
& "$root/.venv/Scripts/python.exe" -c @"
import torch
print('torch', torch.__version__)
print('cuda available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('device:', torch.cuda.get_device_name(0))
    print('capability:', torch.cuda.get_device_capability(0))
    print('bf16 supported:', torch.cuda.is_bf16_supported())
"@

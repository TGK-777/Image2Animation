# Week-1 smoke-test environment. Everything big lives in E:\Image2Animation\.work (git-ignored locally). Never C:.
param([string]$Work = "")
$ErrorActionPreference = "Stop"
$Repo = Split-Path (Split-Path $PSScriptRoot)          # repo root (this file is <repo>\Code\smoke\)
if (-not $Work) { $Work = Join-Path $Repo ".work" }    # keep it on a big data drive, never C:
$TP = "$Work\third_party"
New-Item -ItemType Directory -Force -Path $Work, $TP, "$Work\cache", "$Work\out" | Out-Null

# Caches on E: for this process and the user (pip/uv/HF/torch/rtmlib)
$env:UV_CACHE_DIR = "$Work\cache\uv"
$env:PIP_CACHE_DIR = "$Work\cache\pip"
$env:HF_HOME = "$Work\cache\hf"
$env:TORCH_HOME = "$Work\cache\torch"   # rtmlib also downloads its ONNX models here

# T1/T2: light venv (Python 3.11) for rtmlib + image tools
if (-not (Test-Path "$Work\venv-pose")) { uv venv "$Work\venv-pose" --python 3.11 }
uv pip install --python "$Work\venv-pose\Scripts\python.exe" rtmlib onnxruntime-gpu opencv-python pillow numpy

# T3: Sprite Sheet Diffusion venv (Python 3.10, torch 2.0.1 + CUDA 11.8 as the repo pins)
if (-not (Test-Path "$Work\venv-ssd")) { uv venv "$Work\venv-ssd" --python 3.10 }
uv pip install --python "$Work\venv-ssd\Scripts\python.exe" torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118

# Shallow clones
function Get-Repo($url, $dir) { if (-not (Test-Path "$TP\$dir")) { git clone --depth 1 $url "$TP\$dir" } }
Get-Repo https://github.com/chenganhsieh/Sprite-Sheet-Diffusion.git Sprite-Sheet-Diffusion
Get-Repo https://github.com/LiberatedPixelCup/Universal-LPC-Spritesheet-Character-Generator.git LPC
Get-Repo https://github.com/facebookresearch/AnimatedDrawings.git AnimatedDrawings

uv pip install --python "$Work\venv-ssd\Scripts\python.exe" -r "$TP\Sprite-Sheet-Diffusion\ModelTraining\requirements.txt" gdown huggingface_hub
Write-Host "Environment ready under $Work"

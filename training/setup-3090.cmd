@echo off
setlocal
cd /d "%~dp0.."
if not exist ".venv-training\Scripts\python.exe" (
    py -3.12 -m venv .venv-training
    if errorlevel 1 exit /b 1
)
set "TRAIN_PY=.venv-training\Scripts\python.exe"
"%TRAIN_PY%" -m pip install torch==2.7.1+cu128 --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 exit /b 1
"%TRAIN_PY%" -m pip install -r training/requirements.txt
if errorlevel 1 exit /b 1
"%TRAIN_PY%" -m pip check
if errorlevel 1 exit /b 1
"%TRAIN_PY%" -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0), torch.version.cuda, 'BF16:', torch.cuda.is_bf16_supported())"
exit /b %errorlevel%

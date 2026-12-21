@echo off
setlocal
cd /d "%~dp0.."
set "RUN_DIR=local/full-3090"
if not "%~1"=="" set "RUN_DIR=%~1"
if exist "%RUN_DIR%/report.json" (
    echo Training already completed. See "%RUN_DIR%/report.json".
    exit /b 0
)
if not exist ".venv-training\Scripts\python.exe" (
    call training\setup-3090.cmd
    if errorlevel 1 exit /b 1
)
set "PYTHONUTF8=1"
set "TRAIN_PY=.venv-training\Scripts\python.exe"
"%TRAIN_PY%" -c "import torch, transformers, peft, accelerate; assert torch.cuda.is_available(), 'CUDA unavailable'"
if errorlevel 1 (
    echo Run training\setup-3090.cmd to install or repair the training environment.
    exit /b 1
)
"%TRAIN_PY%" -u -m training.run --mode train --device cuda --epochs 3 --batch-size 4 --gradient-accumulation 4 --checkpoint-steps 100 --resume --output "%RUN_DIR%"
exit /b %errorlevel%

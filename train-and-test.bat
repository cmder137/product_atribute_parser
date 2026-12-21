@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "TRAIN_PY=.venv-training\Scripts\python.exe"
set "RUN_DIR=local/full-5070"
if not "%~1"=="" set "RUN_DIR=%~1"

if not exist "%TRAIN_PY%" goto setup
"%TRAIN_PY%" -c "import torch, transformers, peft, accelerate, pyarrow; assert torch.cuda.is_available(), 'CUDA unavailable'"
if errorlevel 1 goto setup
goto run

:setup
echo Installing the training environment...
call training\setup-3090.cmd
if errorlevel 1 goto failed

:run
"%TRAIN_PY%" -u -m training.pipeline --output "%RUN_DIR%"
if errorlevel 1 goto failed
echo.
echo Finished. The archive path is printed above.
pause
exit /b 0

:failed
echo.
echo A stage failed. See the error above. Run this BAT again to resume.
pause
exit /b 1

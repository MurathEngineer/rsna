@echo off
chcp 65001 >nul
set "OPENBLAS_NUM_THREADS=2"
set "OMP_NUM_THREADS=2"
set "MKL_NUM_THREADS=2"
set "PYTHONPATH=%~dp0..\src"
title W13 FastAPI AI Engine (127.0.0.1:8000)
echo ============================================================================
echo  W13 FASTAPI AI ENGINE BASLATILIYOR (http://127.0.0.1:8000)
echo  PYTHONPATH=%PYTHONPATH%
echo ============================================================================
call "%~dp0_env.bat"
if errorlevel 1 (
    pause
    exit /b 1
)
echo  Python: %VENV_PY%
"%VENV_PY%" -m uvicorn rsna_w13.deploy.app:app --host 127.0.0.1 --port 8000
pause

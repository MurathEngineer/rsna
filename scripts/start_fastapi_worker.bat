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
set "VENV_PY=D:\w14\rsna_w13_venv\Scripts\python.exe"
if not exist "%VENV_PY%" set "VENV_PY=D:\rsna_w13_venv\Scripts\python.exe"
"%VENV_PY%" -m uvicorn rsna_w13.deploy.app:app --host 127.0.0.1 --port 8000
pause

@echo off
chcp 65001 >nul
set "OPENBLAS_NUM_THREADS=2"
set "OMP_NUM_THREADS=2"
set "MKL_NUM_THREADS=2"
set "PYTHONPATH=%~dp0src"
title W13 RSNA - Klinik CV + Grad-CAM + Ajan Web Paneli
echo ========================================================================
echo  W13 RSNA KLINIK WEB PANELI BASLATILIYOR (http://127.0.0.1:8000)
echo  CV Gorsel Galerisi: http://127.0.0.1:8000/gallery
echo ========================================================================
set "VENV_PY=D:\w14\rsna_w13_venv\Scripts\python.exe"
if not exist "%VENV_PY%" set "VENV_PY=D:\rsna_w13_venv\Scripts\python.exe"
start "" "http://127.0.0.1:8000"
"%VENV_PY%" -m uvicorn rsna_w13.deploy.app:app --host 127.0.0.1 --port 8000
pause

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
call "%~dp0scripts\_env.bat"
if errorlevel 1 (
    pause
    exit /b 1
)
for /f "tokens=5" %%P in ('netstat -ano ^| findstr ":8000 " ^| findstr "LISTENING" 2^>nul') do (
    echo [OTOMATIK] Port 8000 mesgul (PID %%P) - eski sunucu kapatiliyor...
    taskkill /F /PID %%P >nul 2>&1
    timeout /t 1 /nobreak >nul
)
start "" "http://127.0.0.1:8000"
"%VENV_PY%" -m uvicorn rsna_w13.deploy.app:app --host 127.0.0.1 --port 8000
pause

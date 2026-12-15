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
for /f "tokens=5" %%P in ('netstat -ano ^| findstr ":8000 " ^| findstr "LISTENING" 2^>nul') do (
    echo [OTOMATIK] Port 8000 mesgul, PID %%P kapatiliyor...
    taskkill /F /PID %%P >nul 2>&1
    timeout /t 1 /nobreak >nul
)
set "BIND_HOST=%RSNA_BIND_HOST%"
if not defined BIND_HOST set "BIND_HOST=127.0.0.1"
echo  Python: %VENV_PY%
echo  Bind  : http://%BIND_HOST%:8000
"%VENV_PY%" -m uvicorn rsna_w13.deploy.app:app --host %BIND_HOST% --port 8000
pause

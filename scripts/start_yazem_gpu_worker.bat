@echo off
chcp 65001 >nul
title SUBU YAZEM - Arka Plan RTX GPU Destek Motoru (Tailscale -> Nitro 5)
set "PYTHONPATH=%~dp0..\src"
set "RSNA_BIND_HOST=0.0.0.0"
set "RSNA_GPU_WORKER_URL="

call "%~dp0_env.bat"
if errorlevel 1 (
    echo [HATA] rsna_w13_venv hazir degil! Once 0_Kurulum_Yerel_Venv.bat calistirin.
    if /i not "%~1"=="startup" pause
    exit /b 1
)

:WORKER_LOOP
for /f "tokens=5" %%P in ('netstat -ano ^| findstr ":8000 " ^| findstr "LISTENING" 2^>nul') do (
    taskkill /F /PID %%P >nul 2>&1
    timeout /t 1 /nobreak >nul
)
echo ============================================================================
echo  SUBU YAZEM RTX GPU DESTEK MOTORU AKTIF (Tailscale 100.100.111.6:8000)
echo  Nitro 5 ve P30 Pro internet acikken GPU islerini otomatik buraya aktarir.
echo  Python: %VENV_PY%
echo ============================================================================
"%VENV_PY%" -m uvicorn rsna_w13.deploy.app:app --host 0.0.0.0 --port 8000
echo [UYARI] GPU destek motoru durdu - 5 saniye sonra otomatik yeniden baslatilacak...
timeout /t 5 /nobreak >nul
goto WORKER_LOOP

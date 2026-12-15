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

rem Eger .tunnel_token mevcutsa HA (yedekli) Cloudflare Tunnel baglantisini da arka planda baslat
set "TOKEN_FILE="
for %%T in ("C:\w14\rsna_w13_artifacts\.tunnel_token" "D:\w14\rsna_w13_artifacts\.tunnel_token" "W:\rsna_w13_artifacts\.tunnel_token") do (
    if not defined TOKEN_FILE if exist "%%~T" set "TOKEN_FILE=%%~T"
)
set "CLOUDFLARED_EXE="
for %%C in ("C:\Program Files (x86)\cloudflared\cloudflared.exe" "C:\Program Files\cloudflared\cloudflared.exe" "%LOCALAPPDATA%\Microsoft\WinGet\Links\cloudflared.exe") do (
    if not defined CLOUDFLARED_EXE if exist "%%~C" set "CLOUDFLARED_EXE=%%~C"
)
if not defined CLOUDFLARED_EXE (
    for /f "delims=" %%C in ('where cloudflared 2^>nul') do (
        if not defined CLOUDFLARED_EXE set "CLOUDFLARED_EXE=%%C"
    )
)
if defined TOKEN_FILE if defined CLOUDFLARED_EXE call :START_HA_TUNNEL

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

:START_HA_TUNNEL
tasklist /FI "IMAGENAME eq cloudflared.exe" 2>nul | find /I "cloudflared.exe" >nul
if not errorlevel 1 exit /b 0
set /p CF_TUNNEL_TOKEN=<"%TOKEN_FILE%"
if not defined CF_TUNNEL_TOKEN exit /b 0
echo [TUNNEL-HA] subu-api.gmmengineering.com yedekli Cloudflare Tunnel baslatiliyor...
start /min "YAZEM Cloudflare Tunnel HA" "%CLOUDFLARED_EXE%" tunnel run --token "%CF_TUNNEL_TOKEN%"
exit /b 0

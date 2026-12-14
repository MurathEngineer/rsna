@echo off
chcp 65001 >nul
title W13 RSNA - Canli AI Sunucu + Cloudflare Tunnel (subu-api.gmmengineering.com)

set "IS_STARTUP=0"
if /i "%~1"=="startup" set "IS_STARTUP=1"

:WAIT_TOKEN
set "TOKEN_FILE="
for %%T in ("C:\w14\rsna_w13_artifacts\.tunnel_token" "D:\w14\rsna_w13_artifacts\.tunnel_token" "D:\rsna_w13_artifacts\.tunnel_token" "W:\rsna_w13_artifacts\.tunnel_token" "%~dp0..\W14\rsna_w13_artifacts\.tunnel_token") do (
    if not defined TOKEN_FILE if exist "%%~T" set "TOKEN_FILE=%%~T"
)
if not defined TOKEN_FILE (
    if "%IS_STARTUP%"=="1" (
        echo [BEKLENIYOR] .tunnel_token henuz hazir degil, 10 sn sonra tekrar denenecek...
        timeout /t 10 /nobreak >nul
        goto WAIT_TOKEN
    )
    echo [HATA] .tunnel_token bulunamadi! Kontrol edilen yollar:
    echo   - C:\w14\rsna_w13_artifacts\.tunnel_token
    echo   - D:\w14\rsna_w13_artifacts\.tunnel_token
    echo   - D:\rsna_w13_artifacts\.tunnel_token
    echo   - W:\rsna_w13_artifacts\.tunnel_token
    pause
    exit /b 1
)
set /p CF_TUNNEL_TOKEN=<"%TOKEN_FILE%"

echo ============================================================================
echo  GMM ENGINEERING / POWEREDBY / SUBU - CANLI AI SUNUCU + CLOUDFLARE TUNNEL
echo  Web Portali : https://gmmengineering.com/poweredby/subu/
echo  Canli API   : https://subu-api.gmmengineering.com
echo  Lokal API   : http://127.0.0.1:8000
echo ============================================================================
echo.
echo [1/2] FastAPI PyTorch + Grad-CAM + Ajan Sunucusu baslatiliyor...
if "%IS_STARTUP%"=="1" (
    start /min "W13 FastAPI AI Engine" "%~dp0scripts\start_fastapi_worker.bat"
) else (
    start "W13 FastAPI AI Engine" "%~dp0scripts\start_fastapi_worker.bat"
)

timeout /t 5 /nobreak >nul
if "%IS_STARTUP%"=="0" start "" "https://gmmengineering.com/poweredby/subu/"

:TUNNEL_LOOP
echo [2/2] Internet baglantisi kontrol ediliyor...
ping -n 1 -w 2000 1.1.1.1 >nul 2>&1
if errorlevel 1 (
    echo [CEVRIMDISI] Internet yok - 10 saniye sonra tekrar kontrol edilecek...
    timeout /t 10 /nobreak >nul
    goto TUNNEL_LOOP
)

echo [ONLINE] Internet hazir. Cloudflare Tunnel (subu-api.gmmengineering.com) baglaniyor...
"C:\Program Files (x86)\cloudflared\cloudflared.exe" tunnel run --token "%CF_TUNNEL_TOKEN%"
echo [UYARI] Cloudflare Tunnel durdu veya internet koptu. 10 saniye sonra yeniden baglanilacak...
timeout /t 10 /nobreak >nul
goto TUNNEL_LOOP

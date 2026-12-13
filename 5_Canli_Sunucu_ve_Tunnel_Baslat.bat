@echo off
chcp 65001 >nul
title W13 RSNA - Canli AI Sunucu + Cloudflare Tunnel (subu-api.gmmengineering.com)

set "TOKEN_FILE="
for %%T in ("C:\w14\rsna_w13_artifacts\.tunnel_token" "D:\w14\rsna_w13_artifacts\.tunnel_token" "D:\rsna_w13_artifacts\.tunnel_token" "W:\rsna_w13_artifacts\.tunnel_token") do (
    if not defined TOKEN_FILE if exist "%%~T" set "TOKEN_FILE=%%~T"
)
if not defined TOKEN_FILE (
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
start "W13 FastAPI AI Engine" "%~dp0scripts\start_fastapi_worker.bat"

timeout /t 5 /nobreak >nul
echo [2/2] Cloudflare Tunnel (subu-api.gmmengineering.com) baglaniyor...
start "" "https://gmmengineering.com/poweredby/subu/"
"C:\Program Files (x86)\cloudflared\cloudflared.exe" tunnel run --token "%CF_TUNNEL_TOKEN%"
pause

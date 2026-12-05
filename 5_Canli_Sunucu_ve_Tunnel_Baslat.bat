@echo off
chcp 65001 >nul
set OPENBLAS_NUM_THREADS=2
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
set PYTHONPATH=%~dp0src
title W13 RSNA - Canli AI Sunucu + Cloudflare Tunnel (subu-api.gmmengineering.com)

if not exist "D:\rsna_w13_artifacts\.tunnel_token" (
    echo [HATA] D:\rsna_w13_artifacts\.tunnel_token bulunamadi!
    pause
    exit /b 1
)
set /p CF_TUNNEL_TOKEN=<"D:\rsna_w13_artifacts\.tunnel_token"

echo ============================================================================
echo  GMM ENGINEERING / POWEREDBY / SUBU - CANLI AI SUNUCU + CLOUDFLARE TUNNEL
echo  Web Portali : https://gmmengineering.com/poweredby/subu/
echo  Canli API   : https://subu-api.gmmengineering.com
echo  Lokal API   : http://127.0.0.1:8000
echo ============================================================================
echo.
echo [1/2] FastAPI PyTorch + Grad-CAM + Ajan Sunucusu baslatiliyor...
start "W13 FastAPI AI Engine" cmd /k "set OPENBLAS_NUM_THREADS=2&& set OMP_NUM_THREADS=2&& set MKL_NUM_THREADS=2&& set PYTHONPATH=%~dp0src&& D:\rsna_w13_venv\Scripts\python.exe -m uvicorn rsna_w13.deploy.app:app --host 127.0.0.1 --port 8000"

timeout /t 4 /nobreak >nul
echo [2/2] Cloudflare Tunnel (subu-api.gmmengineering.com) baglaniyor...
start "" "https://gmmengineering.com/poweredby/subu/"
"C:\Program Files (x86)\cloudflared\cloudflared.exe" tunnel run --token "%CF_TUNNEL_TOKEN%"
pause

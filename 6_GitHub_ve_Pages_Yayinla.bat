@echo off
chcp 65001 >nul
set "PATH=C:\Program Files\Git\cmd;C:\Program Files\GitHub CLI;%PATH%"
cd /d "%~dp0"
title W13 RSNA - GitHub Push & Cloudflare Pages 7/24 Yayinla

echo ============================================================================
echo  W13 RSNA V61.5 - GITHUB REPO PUSH + CLOUDFLARE PAGES 7/24 YAYINLAMA
echo ============================================================================
echo.
echo [1/3] GitHub oturumu kontrol ediliyor...
gh auth status >nul 2>&1
if errorlevel 1 (
    echo GitHub girisi aciliyor (tarayicidan onaylayin)...
    gh auth login --hostname github.com --git-protocol https --web
)

echo.
echo [2/3] GitHub deposu (rsna-knee-mri-subu-w13) olusturulup push ediliyor...
git remote get-url origin >nul 2>&1
if errorlevel 1 (
    gh repo create rsna-knee-mri-subu-w13 --public --description "RSNA Knee MRI 2026 - Leak-Free 2.5D CV + 1D Seriation + Grad-CAM XAI + Multi-Agent (SUBU BMM 517 / GMM Engineering)" --source=. --remote=origin --push
) else (
    git push -u origin main
)

echo.
echo [3/3] Cloudflare Pages (subu-knee-mri.pages.dev) 7/24 tam PDF/Galeri yayini...
echo (Tarayicidan Cloudflare izni istenirse onaylayin; istemezseniz CTRL+C ile gecin)
npx -y wrangler pages deploy "%~dp0web_portal" --project-name=subu-knee-mri --branch=main

echo.
echo ============================================================================
echo  TAMAMLANDI! Canli Adres: https://gmmengineering.com/poweredby/subu/
echo ============================================================================
pause

@echo off
chcp 65001 >nul
title MR4I AI & RTX GPU Motoru - Sistem Tepsisi (Tray) Kurulumu
echo ============================================================================
echo  MR4I AI ^& RTX GPU MOTORU - SISTEM TEPSISI (TRAY) + OTOMATIK BASLANGIC
echo  - Hem SUBU YAZEM PC hem Acer Nitro 5 icin otomatik rol algilar.
echo  - Gorev Yoneticisi (Islemler ^& Baslangic) icinde net gorunur.
echo  - Siyah CMD penceresi acmadan sag alt sistem tepsisine kuculur.
echo ============================================================================
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\install_tray_app.ps1" %*
echo.
pause

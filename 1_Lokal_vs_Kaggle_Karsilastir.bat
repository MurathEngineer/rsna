@echo off
chcp 65001 >nul
set OPENBLAS_NUM_THREADS=2
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
title W13 RSNA - Lokal vs Kaggle 1:1 Karsilastirma
echo ========================================================================
echo  W13 RSNA V61.5 - LOKAL CPU vs KAGGLE GPU 1:1 KARSILASTIRMA
echo  (w13_run_manifest_kaggle.json dosyasi Downloads veya W13 icinde aranir)
echo ========================================================================
echo.
call "%~dp0scripts\_env.bat"
if errorlevel 1 (
    pause
    exit /b 1
)
set "ART_DIR="
for %%A in ("C:\w14\rsna_w13_artifacts" "D:\w14\rsna_w13_artifacts" "D:\rsna_w13_artifacts" "W:\rsna_w13_artifacts") do (
    if not defined ART_DIR if exist "%%~A" set "ART_DIR=%%~A"
)
"%VENV_PY%" "%~dp0scripts\compare_local_vs_kaggle.py" "%ART_DIR%\w13_run_manifest_local.json"
echo.
pause

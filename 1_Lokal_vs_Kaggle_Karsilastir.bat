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
set "VENV_PY=D:\w14\rsna_w13_venv\Scripts\python.exe"
if not exist "%VENV_PY%" set "VENV_PY=D:\rsna_w13_venv\Scripts\python.exe"
set "ART_DIR=D:\w14\rsna_w13_artifacts"
if not exist "%ART_DIR%" set "ART_DIR=D:\rsna_w13_artifacts"
"%VENV_PY%" "%~dp0scripts\compare_local_vs_kaggle.py" "%ART_DIR%\w13_run_manifest_local.json"
echo.
pause

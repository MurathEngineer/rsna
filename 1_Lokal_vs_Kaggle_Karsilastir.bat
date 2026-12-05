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
"D:\rsna_w13_venv\Scripts\python.exe" "%~dp0scripts\compare_local_vs_kaggle.py" "D:\rsna_w13_artifacts\w13_run_manifest_local.json"
echo.
pause

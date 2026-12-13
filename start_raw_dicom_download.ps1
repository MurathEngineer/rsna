# İki Diskli (D: + C: NTFS Junction) Tam Ham RSNA DICOM İndirici Başlatıcı
# D: diskinde 40 GB kalana dek (~422 GB) D:\rsna_raw_dicom'a, kalanı (~148 GB) C:\rsna_raw_dicom_part2'ye yazar
# ve tüm çalışmaları D:\rsna_raw_dicom altında tek klasör gibi birleştirir.
param(
    [int]$Workers = 8
)

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Py = "D:\w14\rsna_w13_venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    $Py = "D:\rsna_w13_venv\Scripts\python.exe"
}
if (-not (Test-Path $Py)) {
    $Py = "python"
}
$Script = Join-Path $ProjectRoot "scripts\download_raw_dicom_dual_disk.py"

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " RSNA HAM DICOM IKI DISKLI INDIRICI (D: + C: NTFS Junction)" -ForegroundColor Cyan
Write-Host " Durdurup tekrar baslatirsaniz kaldigi yerden devam eder." -ForegroundColor Yellow
Write-Host "============================================================" -ForegroundColor Cyan
& $Py $Script --workers $Workers

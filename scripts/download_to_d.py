"""D: Diskine Akıllı ve Disk-Korumalı RSNA Knee Veri İndirici.

ÖNEMLİ DONANIM UYARISI:
- RSNA Knee Abnormality Detection ham DICOM veri seti ~570 GB boyutundadır.
- D: diskinizde ~476 GB boş alan varsa ham .zip arşivi diski doldurup yarıda kesilir!
- Bu araç indirmeden önce D: diskini denetler ve 4 güvenli mod sunar:
    1) metadata        : Sadece CSV dosyaları (~10 MB) - anında çalışır.
    2) preprocessed    : Kaggle'daki sıkıştırılmış PNG/JPG/NPZ ön-işlenmiş veri seti (~5-40 GB, ÖNERİLEN).
    3) selective-dicom : Gold58 + örneklem test/eğitim çalışmalarını dosya-bazlı indirir (D: diskine sığar).
    4) full-dicom      : Tam ham yarışma verisi (sadece D: >= 620 GB boş alan varsa izin verir).

Kullanım:
    D:\\rsna_w13_venv\\Scripts\\python.exe scripts/download_to_d.py --mode status
    D:\\rsna_w13_venv\\Scripts\\python.exe scripts/download_to_d.py --mode preprocessed --dataset <owner/dataset-slug>
    D:\\rsna_w13_venv\\Scripts\\python.exe scripts/download_to_d.py --mode selective-dicom --max-studies 80
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

COMPETITION = "rsna-knee-abnormality-detection"
_W14_DATA = Path(r"D:\w14\rsna-knee-abnormality-detection")
_LEG_DATA = Path(r"D:\rsna-knee-abnormality-detection")
DEFAULT_DEST = _W14_DATA if (_W14_DATA.exists() or (not _LEG_DATA.exists() and Path(r"D:\w14").exists())) else _LEG_DATA
W08_FALLBACK = Path(
    r"G:\My Drive\13 Gmm Engineering\55 academy\26W39 SUBU (Sakarya Uygulamalı Bilimler Üniversitesi)\0926 Season I"
    r"\W2T 10-13 BMM 517 - BİYOMEDİKAL MÜHENDİSLİĞİNDE YAPAY ZEKÂ TEKNİKLERİ\W08 data"
)


def free_gb(path: Path) -> float:
    root = Path(path.drive + "\\") if path.drive else path
    usage = shutil.disk_usage(root)
    return usage.free / (1024**3)


def has_kaggle_auth() -> bool:
    if os.environ.get("KAGGLE_API_TOKEN"):
        return True
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    kdir = Path.home() / ".kaggle"
    return (kdir / "kaggle.json").exists() or (kdir / "access_token").exists()


def kaggle_exe() -> str:
    cand = Path(sys.executable).parent / "kaggle.exe"
    if cand.exists():
        return str(cand)
    return "kaggle"


def sync_local_csvs(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if not W08_FALLBACK.exists():
        return
    for name in ("train.csv", "train_series.csv", "test.csv", "test_series.csv", "sample_submission.csv"):
        src = W08_FALLBACK / name
        dst = dest / name
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            print(f"[SYNC] W08 data -> {dst}")


def print_auth_help() -> None:
    print("\n[UYARI] Kaggle API kimlik doğrulaması bulunamadı!")
    print("Yöntem A (En Kolay - OAuth): `D:\\rsna_w13_venv\\Scripts\\kaggle.exe auth login`")
    print("Yöntem B (API Token): https://www.kaggle.com/settings/api -> 'Generate New Token'")
    print(f"   Token'ı `{Path.home() / '.kaggle' / 'access_token'}` dosyasına veya `$env:KAGGLE_API_TOKEN` değişkenine verin.")
    print("Yarışma kurallarını kabul edin: https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/rules\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="D: Diskine Disk-Korumalı RSNA Knee İndirici")
    parser.add_argument(
        "--mode",
        choices=["status", "metadata", "search-preprocessed", "preprocessed", "selective-dicom", "full-dicom"],
        default="status",
    )
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--dataset", type=str, default="", help="Kaggle ön-işlenmiş dataset slug (owner/name)")
    parser.add_argument("--max-studies", type=int, default=61, help="selective-dicom için maksimum çalışma sayısı (58 Gold + 3 Test)")
    parser.add_argument("--force", action="store_true", help="Disk boyut uyarısını yoksay")
    args = parser.parse_args()

    args.dest.mkdir(parents=True, exist_ok=True)
    sync_local_csvs(args.dest)
    avail = free_gb(args.dest)
    auth_ok = has_kaggle_auth()

    print(f"Hedef Dizin      : {args.dest}")
    print(f"D: Boş Alan      : {avail:.2f} GB")
    print(f"Kaggle Yetkisi   : {'HAZIR' if auth_ok else 'EKSIK (~/.kaggle/kaggle.json yok)'}")

    csvs = [f.name for f in args.dest.glob("*.csv")]
    print(f"Mevcut CSV'ler   : {csvs}")

    if args.mode == "status":
        if avail < 620.0:
            print(
                "\n[DISK ANALİZİ] Ham RSNA DICOM veri seti ~570 GB'dir (zipli + açılmış alan ~620 GB+)."
                f" D: diskinde {avail:.1f} GB boş alan olduğundan tam ham indirme yerine:"
                "\n  - ÖNERİLEN 1: `--mode search-preprocessed` ile sıkıştırılmış PNG/JPG veri seti bulun ve `--mode preprocessed` ile indirin."
                "\n  - ÖNERİLEN 2: `--mode selective-dicom --max-studies 61` ile 58 Gold + 3 Test çalışmasını (yaklaşık ~10-15 GB) indirin."
            )
        if not auth_ok:
            print_auth_help()
        return 0

    if not auth_ok:
        print_auth_help()
        return 2

    exe = kaggle_exe()

    if args.mode == "metadata":
        for fname in ("train.csv", "train_series.csv", "test.csv", "test_series.csv", "sample_submission.csv"):
            cmd = [exe, "competitions", "download", "-c", COMPETITION, "-f", fname, "-p", str(args.dest)]
            print("[RUN]", " ".join(cmd))
            subprocess.run(cmd, check=False)
        return 0

    if args.mode == "search-preprocessed":
        cmd = [exe, "datasets", "list", "-s", "rsna knee"]
        print("[RUN]", " ".join(cmd))
        return subprocess.run(cmd, check=False).returncode

    if args.mode == "preprocessed":
        if not args.dataset:
            print("[HATA] `--dataset owner/dataset-name` belirtmelisiniz. Önce `--mode search-preprocessed` çalıştırın.")
            return 2
        out_sub = args.dest / "preprocessed"
        out_sub.mkdir(parents=True, exist_ok=True)
        cmd = [exe, "datasets", "download", "-d", args.dataset, "-p", str(out_sub), "--unzip"]
        print("[RUN]", " ".join(cmd))
        return subprocess.run(cmd, check=False).returncode

    if args.mode == "selective-dicom":
        import pandas as pd

        train_csv = args.dest / "train.csv"
        test_csv = args.dest / "test.csv"
        target_uids = []
        if train_csv.exists():
            df = pd.read_csv(train_csv)
            gold_uids = df.loc[df["ACL"].notna(), "StudyInstanceUID"].tolist()
            other_uids = df.loc[df["ACL"].isna(), "StudyInstanceUID"].tolist()
            target_uids.extend(gold_uids)
            rem = max(0, args.max_studies - len(target_uids) - 3)
            target_uids.extend(other_uids[:rem])
        if test_csv.exists():
            tdf = pd.read_csv(test_csv)
            target_uids.extend(tdf["StudyInstanceUID"].tolist())

        print(f"[SELECTIVE] Toplam {len(target_uids)} çalışma için Kaggle dosya listesi sorgulanıyor...")
        # Kaggle API ile dosya listesini çekip sadece seçili UID'leri indir
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        uid_set = set(target_uids)
        downloaded = 0
        next_page = None
        while True:
            resp = api.competition_list_files(COMPETITION, page_token=next_page, page_size=200)
            files = getattr(resp, "files", resp) or []
            for fobj in files:
                name = str(getattr(fobj, "name", fobj))
                parts = name.split("/")
                if len(parts) >= 2 and parts[1] in uid_set:
                    if free_gb(args.dest) < 25.0:
                        print("[DURDURULDU] D: diskinde 25 GB güvenlik sınırı kaldı!")
                        return 0
                    local_file = args.dest / name
                    if not local_file.exists():
                        args.dest.mkdir(parents=True, exist_ok=True)
                        api.competition_download_file(COMPETITION, name, path=str(args.dest), quiet=True)
                        downloaded += 1
                        if downloaded % 25 == 0:
                            print(f"  İndirilen kesit: {downloaded} | D: Boş: {free_gb(args.dest):.1f} GB")
            next_page = getattr(resp, "next_page_token", None)
            if not next_page:
                break
        print(f"[TAMAMLANDI] Toplam indirilen DICOM kesiti: {downloaded}")
        return 0

    if args.mode == "full-dicom":
        if avail < 620.0 and not args.force:
            print(
                f"[ENGEL] D: diskinde {avail:.1f} GB boş alan var, tam DICOM indirme ~620 GB gerektirir."
                "\nDevam etmek için gerçekten eminseniz `--force` ekleyin veya `--mode selective-dicom` kullanın."
            )
            return 3
        cmd = [exe, "competitions", "download", "-c", COMPETITION, "-p", str(args.dest)]
        print("[RUN]", " ".join(cmd))
        return subprocess.run(cmd, check=False).returncode

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

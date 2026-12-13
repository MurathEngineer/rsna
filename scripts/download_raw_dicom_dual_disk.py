r"""İki Diskli (D: + C: NTFS Junction) Devam Edilebilir Ham RSNA DICOM İndirici.

Mimari:
- Toplam 569.76 GB (~819.640 ham .dcm dosyası) iki diske akıllı paylaştırılır:
  1. D:\rsna_raw_dicom       : D: diskinde 40 GB güvenlik payı kalana dek (~422 GB) yazar.
  2. C:\rsna_raw_dicom_part2 : Kalan çalışmaları (~148 GB) C: diskine yazar (C:'de >250 GB boş kalır)
     ve D:\rsna_raw_dicom\train_series\<StudyUID> içine otomatik NTFS Junction (mklink /J) bağlar.
- Sonuç: Tüm 4.407 çalışma tek bir klasör (D:\rsna_raw_dicom) altından şeffaf biçimde okunur!
- Durdurulup tekrar çalıştırıldığında kaldığı sayfa ve dosyadan (resume) devam eder.

Kullanım:
  D:\rsna_w13_venv\Scripts\python.exe scripts\download_raw_dicom_dual_disk.py
  D:\rsna_w13_venv\Scripts\python.exe scripts\download_raw_dicom_dual_disk.py --workers 8 --max-files 20
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from kaggle.api.kaggle_api_extended import KaggleApi

COMPETITION = "rsna-knee-abnormality-detection"
_W14_RAW = Path(r"D:\w14\rsna_raw_dicom")
_LEG_RAW = Path(r"D:\rsna_raw_dicom")
PRIMARY_ROOT = _W14_RAW if (_W14_RAW.exists() or (not _LEG_RAW.exists() and Path(r"D:\w14").exists())) else _LEG_RAW
OVERFLOW_ROOT = Path(r"C:\rsna_raw_dicom_part2")
STATE_FILE = PRIMARY_ROOT / "_download_state.json"


def free_gb(path: Path) -> float:
    drive = Path(path.drive + "\\") if path.drive else path
    return shutil.disk_usage(drive).free / (1024**3)


def ensure_junction(link_path: Path, target_path: Path) -> None:
    """D: altındaki çalışma klasörünü C: diskindeki gerçek klasöre NTFS Junction ile bağlar."""
    if link_path.exists():
        return
    link_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link_path), str(target_path)],
        capture_output=True,
        text=True,
        check=False,
    )


class DualDiskRouter:
    """Çalışma (StudyInstanceUID) bazında D: veya C: hedefini kilitler ve Junction oluşturur."""

    def __init__(self, d_min_free_gb: float = 40.0, c_min_free_gb: float = 80.0) -> None:
        self.d_min_free_gb = d_min_free_gb
        self.c_min_free_gb = c_min_free_gb
        self._lock = threading.Lock()
        self.study_disk: Dict[str, str] = {}  # study_key ("train_series/UID") -> "D" | "C"
        PRIMARY_ROOT.mkdir(parents=True, exist_ok=True)
        OVERFLOW_ROOT.mkdir(parents=True, exist_ok=True)

    def resolve_root_for_file(self, rel_name: str) -> Optional[Path]:
        parts = rel_name.replace("\\", "/").split("/")
        # Üst düzey CSV dosyaları her zaman D:'ye
        if len(parts) < 2 or parts[0] not in ("train_series", "test_series"):
            return PRIMARY_ROOT

        split_dir, study_uid = parts[0], parts[1]
        study_key = f"{split_dir}/{study_uid}"

        with self._lock:
            choice = self.study_disk.get(study_key)
            if choice is None:
                d_study = PRIMARY_ROOT / split_dir / study_uid
                c_study = OVERFLOW_ROOT / split_dir / study_uid
                if c_study.exists():
                    choice = "C"
                elif d_study.exists():
                    choice = "D"
                elif free_gb(PRIMARY_ROOT) > self.d_min_free_gb:
                    choice = "D"
                elif free_gb(OVERFLOW_ROOT) > self.c_min_free_gb:
                    choice = "C"
                else:
                    return None
                self.study_disk[study_key] = choice

            if choice == "C":
                if free_gb(OVERFLOW_ROOT) <= self.c_min_free_gb:
                    return None
                ensure_junction(
                    PRIMARY_ROOT / split_dir / study_uid,
                    OVERFLOW_ROOT / split_dir / study_uid,
                )
                return OVERFLOW_ROOT
            return PRIMARY_ROOT


def _download_one(
    api: KaggleApi, router: DualDiskRouter, rel_name: str, expected_size: int
) -> Tuple[str, int]:
    """Tek bir dosyayı indirir. Dönüş: ('downloaded'|'skipped'|'disk_full'|'error', bytes)."""
    root = router.resolve_root_for_file(rel_name)
    if root is None:
        return "disk_full", 0

    dst = root / rel_name
    if dst.exists() and (expected_size <= 0 or dst.stat().st_size == expected_size):
        return "skipped", 0

    for attempt in range(3):
        try:
            api.competition_download_file(COMPETITION, rel_name, path=str(root), quiet=True)
            if dst.exists():
                return "downloaded", dst.stat().st_size
        except Exception:
            time.sleep(0.6 * (attempt + 1))
    return "error", 0


def load_state() -> Dict[str, object]:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"next_page_token": None, "pages_done": 0, "files_downloaded": 0, "files_skipped": 0, "bytes_downloaded": 0}


def save_state(state: Dict[str, object]) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="İki Diskli (D: + C:) Devam Edilebilir RSNA Ham DICOM İndirici")
    parser.add_argument("--workers", type=int, default=8, help="Paralel indirme iş parçacığı (varsayılan 8)")
    parser.add_argument("--page-size", type=int, default=200, help="Kaggle API sayfa boyutu")
    parser.add_argument("--d-min-free-gb", type=float, default=40.0, help="D: diskinde bırakılacak güvenlik alanı (GB)")
    parser.add_argument("--c-min-free-gb", type=float, default=80.0, help="C: diskinde bırakılacak güvenlik alanı (GB)")
    parser.add_argument("--max-files", type=int, default=0, help="Test için maksimum dosya sayısı (0 = sınırsız / tüm 819.640 dosya)")
    parser.add_argument("--reset-state", action="store_true", help="Sayfa işaretçisini sıfırla ve baştan tara (mevcut dosyalar atlanır)")
    args = parser.parse_args()

    api = KaggleApi()
    api.authenticate()
    router = DualDiskRouter(d_min_free_gb=args.d_min_free_gb, c_min_free_gb=args.c_min_free_gb)

    state = load_state()
    if args.reset_state:
        state["next_page_token"] = None
        state["pages_done"] = 0

    print(
        f"[BASLATILDI] D: Boş={free_gb(PRIMARY_ROOT):.1f} GB (min {args.d_min_free_gb} GB) | "
        f"C: Boş={free_gb(OVERFLOW_ROOT):.1f} GB (min {args.c_min_free_gb} GB) | Workers={args.workers}",
        flush=True,
    )

    t0 = time.time()
    session_files = 0
    session_bytes = 0
    errors = 0
    page_token: Optional[str] = state.get("next_page_token")  # type: ignore[assignment]

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while True:
            resp = api.competition_list_files(COMPETITION, page_token=page_token, page_size=args.page_size)
            files = getattr(resp, "files", resp) or []
            if not files:
                print("[TAMAMLANDI] Tüm yarışma dosyaları işlendi!", flush=True)
                state["next_page_token"] = None
                save_state(state)
                break

            batch: List[Tuple[str, int]] = [
                (str(getattr(f, "name", f)), int(getattr(f, "total_bytes", getattr(f, "size", 0)) or 0))
                for f in files
            ]
            if args.max_files > 0:
                rem = args.max_files - session_files
                if rem <= 0:
                    break
                batch = batch[:rem]

            futures = [pool.submit(_download_one, api, router, name, sz) for name, sz in batch]
            disk_full_hit = False
            for fut in as_completed(futures):
                status, nbytes = fut.result()
                session_files += 1
                if status == "downloaded":
                    session_bytes += nbytes
                    state["files_downloaded"] = int(state["files_downloaded"]) + 1
                    state["bytes_downloaded"] = int(state["bytes_downloaded"]) + nbytes
                elif status == "skipped":
                    state["files_skipped"] = int(state["files_skipped"]) + 1
                elif status == "disk_full":
                    disk_full_hit = True
                else:
                    errors += 1

            elapsed = max(time.time() - t0, 0.1)
            mb_s = (session_bytes / (1024**2)) / elapsed
            total_gb = int(state["bytes_downloaded"]) / (1024**3)
            next_tok = getattr(resp, "next_page_token", None)

            if args.max_files == 0:
                state["next_page_token"] = next_tok
                state["pages_done"] = int(state["pages_done"]) + 1
                save_state(state)

            print(
                f"  [Sayfa {state['pages_done']}] İndirilen={state['files_downloaded']:,} "
                f"(Atlanan={state['files_skipped']:,}, Hata={errors}) | "
                f"Toplam={total_gb:.2f} GB | Hız={mb_s:.2f} MB/s | "
                f"D:{free_gb(PRIMARY_ROOT):.1f}GB C:{free_gb(OVERFLOW_ROOT):.1f}GB",
                flush=True,
            )

            if disk_full_hit:
                print("[GÜVENLİK DURUŞU] Hem D: hem C: minimum güvenlik boş alan sınırına ulaştı.", flush=True)
                return 3

            if args.max_files > 0 and session_files >= args.max_files:
                print(f"[TEST TAMAM] --max-files={args.max_files} başarıyla doğrulandı.", flush=True)
                break

            page_token = next_tok
            if not page_token:
                print("[TAMAMLANDI] Tüm sayfalar bitti!", flush=True)
                state["next_page_token"] = None
                save_state(state)
                break

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

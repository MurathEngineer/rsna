"""IRIS S02 · Geometry & ROI Sector (Geometri & ROI Ekibi).

Sorumluluklar:
- 1D Anatomik Kesit Sıralama (ImagePositionPatient projeksiyonu -> r=0.862 tutarlılık)
- 5 Kanonik Düzlem/FS Slotu (SAG_FS, SAG_NOFS, COR_FS, COR_NOFS, AX_FS)
- Çoklu kesit örnekleme (eski 3 kesit yerine 16-32 kesit — üst %20 sıçrama sürücüsü #3)
- 112mm Eklem ROI Kutu Kırpma (YOLO11s / 3B ROI kutusu — +0.006..+0.015 LB kazancı)
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

CANONICAL_SLOTS: Tuple[Tuple[str, str, int], ...] = (
    ("SAG_FS", "Sagittal", 1),
    ("SAG_NOFS", "Sagittal", 0),
    ("COR_FS", "Coronal", 1),
    ("COR_NOFS", "Coronal", 0),
    ("AX_FS", "Axial", 1),
)


def order_series_anatomically(series_dir: Path) -> Tuple[List[Path], Optional[str]]:
    """Seri içindeki DICOM/görsel kesitlerini anatomik normal vektör boyunca sıralar."""
    files = sorted([p for p in series_dir.iterdir() if p.is_file()])
    if not files:
        return [], None
    if files[0].suffix.lower() not in {".dcm", ".dicom"}:
        return files, None

    import pydicom

    scored = []
    detected_side: Optional[str] = None
    for idx, f in enumerate(files):
        try:
            ds = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
            if detected_side is None:
                lat = str(getattr(ds, "Laterality", "") or getattr(ds, "ImageLaterality", "")).strip().upper()
                if lat.startswith("L"):
                    detected_side = "left"
                elif lat.startswith("R"):
                    detected_side = "right"
            ipp = getattr(ds, "ImagePositionPatient", None)
            iop = getattr(ds, "ImageOrientationPatient", None)
            if ipp is not None and iop is not None and len(ipp) == 3 and len(iop) == 6:
                r = np.array([float(x) for x in iop[:3]], dtype=np.float64)
                c = np.array([float(x) for x in iop[3:]], dtype=np.float64)
                normal = np.cross(r, c)
                pos = float(np.dot(np.array([float(x) for x in ipp], dtype=np.float64), normal))
            else:
                pos = float(getattr(ds, "InstanceNumber", idx))
        except Exception:
            pos = float(idx)
        scored.append((pos, f))
    scored.sort(key=lambda x: x[0])
    return [f for _, f in scored], detected_side


def sample_series_slices(
    ordered_paths: List[Path],
    num_slices: int = 16,
    trim_edge_frac: float = 0.08,
) -> List[Path]:
    """Merkez 3 kesit yerine seri boyunca dengeli N kesit (16-32) örnekler.

    Periferik lezyonları (MCL, Lateral Menisküs, Baker kisti) kaçırmamak için
    yalnızca uç %8 boş dilimleri atıp tüm anatomik derinliği tarar.
    """
    n = len(ordered_paths)
    if n == 0:
        return []
    lo = int(round(n * trim_edge_frac))
    hi = max(lo + 1, int(round(n * (1.0 - trim_edge_frac))))
    usable = ordered_paths[lo:hi] if hi > lo else ordered_paths
    idxs = np.linspace(0, len(usable) - 1, num=num_slices)
    return [usable[int(round(i))] for i in idxs]


def crop_joint_roi_box(
    arr: np.ndarray,
    box_norm: Tuple[float, float, float, float],
    out_size: int = 320,
    pad_frac: float = 0.06,
) -> np.ndarray:
    """Normalize (x1, y1, x2, y2) eklem ROI kutusunu güvenli payla kırpıp yeniden boyutlar."""
    import cv2

    h, w = arr.shape[:2]
    x1, y1, x2, y2 = box_norm
    bw, bh = max(x2 - x1, 0.1), max(y2 - y1, 0.1)
    px1 = max(0, int(round((x1 - bw * pad_frac) * w)))
    py1 = max(0, int(round((y1 - bh * pad_frac) * h)))
    px2 = min(w, int(round((x2 + bw * pad_frac) * w)))
    py2 = min(h, int(round((y2 + bh * pad_frac) * h)))
    if px2 <= px1 + 8 or py2 <= py1 + 8:
        crop = arr
    else:
        crop = arr[py1:py2, px1:px2]
    return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)

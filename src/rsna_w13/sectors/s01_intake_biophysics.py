"""IRIS S01 · Intake & Biophysics Sector (Veri & Biyofizik Ekibi).

Sorumluluklar:
- Ham DICOM / PNG / JPG okuma (Windows + Kaggle GDCM güvenli)
- Fiziksel FOV normalizasyonu (PixelSpacing -> 140 mm, Team Kangaroo 1. sıra tekniği)
- Yüzdelik pencereleme (0.5 - 99.5%), CLAHE kontrast dengeleme
- Sol diz -> Sağ diz kanonik aynalama (Coronal & Axial; rastgele H-Flip YASAK)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np


def read_dicom_or_image(path: str | Path) -> Tuple[np.ndarray, Optional[Tuple[float, float]]]:
    """2B gri tonlamalı kesiti ve varsa DICOM (row_mm, col_mm) PixelSpacing bilgisini döndürür."""
    import cv2

    p = Path(path)
    spacing: Optional[Tuple[float, float]] = None
    if p.suffix.lower() in {".dcm", ".dicom"}:
        import pydicom

        ds = pydicom.dcmread(str(p), force=True)
        arr = ds.pixel_array.astype(np.float32)
        if arr.ndim == 3:
            arr = arr[arr.shape[0] // 2]
        slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
        intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
        arr = arr * slope + intercept
        ps = getattr(ds, "PixelSpacing", None)
        if ps is not None and len(ps) >= 2:
            spacing = (float(ps[0]), float(ps[1]))
        return arr, spacing

    img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Görüntü okunamadı: {p}")
    return img.astype(np.float32), None


def normalize_fov_mm(
    arr: np.ndarray,
    pixel_spacing_mm: Optional[Tuple[float, float]],
    target_fov_mm: float = 140.0,
    out_px: int = 384,
) -> np.ndarray:
    """1. Sıra (Team Kangaroo) fiziksel ölçek normalizasyonu: 140mm görüş alanına hizalar."""
    import cv2

    if pixel_spacing_mm is None:
        return cv2.resize(arr, (out_px, out_px), interpolation=cv2.INTER_AREA)

    row_mm, col_mm = pixel_spacing_mm
    h, w = arr.shape[:2]
    fov_h = max(h * row_mm, 1e-3)
    fov_w = max(w * col_mm, 1e-3)
    scale_h = target_fov_mm / fov_h
    scale_w = target_fov_mm / fov_w

    crop_h = max(16, min(h, int(round(h * scale_h))))
    crop_w = max(16, min(w, int(round(w * scale_w))))
    y0 = (h - crop_h) // 2
    x0 = (w - crop_w) // 2
    cropped = arr[y0 : y0 + crop_h, x0 : x0 + crop_w]
    return cv2.resize(cropped, (out_px, out_px), interpolation=cv2.INTER_AREA)


def preprocess_slice_biophysical(
    arr: np.ndarray,
    out_size: int = 224,
    low_pct: float = 0.5,
    high_pct: float = 99.5,
    use_clahe: bool = True,
) -> np.ndarray:
    """BMM 517 biyofiziksel pencereleme + CLAHE + [0, 1] float32 normalizasyonu."""
    import cv2

    lo, hi = np.percentile(arr, [low_pct, high_pct])
    if hi <= lo:
        lo, hi = float(arr.min()), float(arr.max()) + 1e-6
    norm = np.clip((arr - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        u8 = clahe.apply(u8)
    if u8.shape[0] != out_size or u8.shape[1] != out_size:
        u8 = cv2.resize(u8, (out_size, out_size), interpolation=cv2.INTER_AREA)
    return u8.astype(np.float32) / 255.0


def canonicalize_laterality(arr: np.ndarray, knee_side: str, plane: str) -> np.ndarray:
    """Sol dizleri Coronal/Axial düzlemde yatay aynalayarak tüm dizleri tek kanonik yöne getirir."""
    side = str(knee_side or "").strip().lower()
    if side == "left" and plane in {"Coronal", "Axial"}:
        return np.ascontiguousarray(arr[:, ::-1])
    return arr

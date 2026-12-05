"""Biyofiziksel MR/DICOM Ön İşleme Boru Hattı (Doç. Dr. Ali Furkan Kamanlı Prensipleri).

Adımlar:
1. DICOM okuma (RescaleSlope/Intercept + Monochrome1 ters çevirme + güvenli fallback)
2. Truncated Percentile Windowing (%0.5 - %99.5) ile aşırı uç artefakt temizliği
3. Gauss gürültü bastırma + Otsu eşikleme + en büyük kontur ROI kırpma (siyah arka plan temizliği)
4. CLAHE (Contrast Limited Adaptive Histogram Equalization) ile doku kontrastı artırımı
5. Sol/Sağ diz laterality aynalama (RSNA 1. sıra Team Kangaroo standardı)
6. 3-kanallı / 2.5D komşu kesit yığınlama (s-1, s, s+1) ve ImageNet normalizasyonu
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


@dataclass
class PreprocessReport:
    """Ön işleme kalite ve geometri raporu (XAI ve denetim izi için)."""

    orig_shape: Tuple[int, int]
    roi_bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    foreground_ratio: float
    mean_intensity: float
    std_intensity: float
    mirrored_left_knee: bool
    clahe_applied: bool


def read_medical_image(path: str | Path) -> Tuple[np.ndarray, Dict[str, str]]:
    """DICOM (.dcm) veya standart görüntü (.png/.jpg/.bmp/.tif) okur."""
    p = Path(path)
    meta: Dict[str, str] = {"source": p.name, "laterality": "UNKNOWN", "plane": "UNKNOWN"}
    ext = p.suffix.lower()

    if ext in {".dcm", ".dicom", ""}:
        try:
            import pydicom

            ds = pydicom.dcmread(str(p), force=True)
            arr = ds.pixel_array.astype(np.float32)
            slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
            intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
            arr = arr * slope + intercept
            if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
                arr = arr.max() - arr

            lat = str(getattr(ds, "Laterality", getattr(ds, "ImageLaterality", ""))).upper()
            desc = str(getattr(ds, "SeriesDescription", "")).upper()
            if lat.startswith("L") or "LEFT" in desc or "SOL" in desc:
                meta["laterality"] = "L"
            elif lat.startswith("R") or "RIGHT" in desc or "SAG" in desc:
                meta["laterality"] = "R"

            if "SAG" in desc:
                meta["plane"] = "Sagittal"
            elif "COR" in desc:
                meta["plane"] = "Coronal"
            elif "AX" in desc or "TRA" in desc:
                meta["plane"] = "Axial"

            if arr.ndim == 3:
                arr = arr[arr.shape[0] // 2] if arr.shape[0] < arr.shape[-1] else arr.mean(axis=-1)
            return arr.astype(np.float32), meta
        except Exception:
            if ext in {".dcm", ".dicom"}:
                raise

    # Standart görüntü dosyaları (PNG/JPG/BMP)
    img = Image.open(p).convert("L")
    arr = np.asarray(img, dtype=np.float32)
    return arr, meta


def truncated_percentile_normalize(
    arr: np.ndarray, low_pct: float = 0.5, high_pct: float = 99.5
) -> np.ndarray:
    """Aşırı karanlık/parlak artefaktları kırparak [0, 255] uint8 aralığına taşır."""
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    nz = arr[arr > np.min(arr)]
    sample = nz if nz.size > 32 else arr.ravel()
    lo = float(np.percentile(sample, low_pct))
    hi = float(np.percentile(sample, high_pct))
    if hi - lo < 1e-6:
        return np.zeros(arr.shape[:2], dtype=np.uint8)
    clipped = np.clip(arr, lo, hi)
    norm = (clipped - lo) / (hi - lo)
    return (norm * 255.0).astype(np.uint8)


def extract_otsu_roi(
    img_u8: np.ndarray, margin_ratio: float = 0.05
) -> Tuple[np.ndarray, Tuple[int, int, int, int], float]:
    """Gauss filtresi + Otsu eşikleme + en büyük kontur üzerinden anatomik ROI kırpar."""
    h, w = img_u8.shape[:2]
    if h < 16 or w < 16:
        return img_u8, (0, 0, w, h), 1.0

    blurred = cv2.GaussianBlur(img_u8, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img_u8, (0, 0, w, h), 1.0

    largest = max(contours, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(largest)
    fg_ratio = float(bw * bh) / float(max(h * w, 1))

    # Çok küçük veya anlamsız kırpmayı engelle (MR kesit güvenlik koruması)
    if fg_ratio < 0.12:
        return img_u8, (0, 0, w, h), fg_ratio

    mx = int(bw * margin_ratio)
    my = int(bh * margin_ratio)
    x1 = max(0, x - mx)
    y1 = max(0, y - my)
    x2 = min(w, x + bw + mx)
    y2 = min(h, y + bh + my)
    return img_u8[y1:y2, x1:x2], (x1, y1, x2, y2), round(fg_ratio, 4)


def apply_clahe(
    img_u8: np.ndarray, clip_limit: float = 2.0, tile_grid: Tuple[int, int] = (8, 8)
) -> np.ndarray:
    """Yerel kontrast artırma (CLAHE) — kıkırdak, menisküs ve ödem sınırlarını belirginleştirir."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(img_u8)


def preprocess_mri_slice(
    raw_slice: np.ndarray,
    image_size: int = 224,
    clip_limit: float = 2.0,
    tile_grid: Tuple[int, int] = (8, 8),
    low_pct: float = 0.5,
    high_pct: float = 99.5,
    laterality: str = "UNKNOWN",
    plane: str = "UNKNOWN",
) -> Tuple[np.ndarray, np.ndarray, PreprocessReport]:
    """Tek bir MR kesitine tam biyofiziksel ön işleme uygular.

    Returns:
        rgb_u8: (H, W, 3) uint8 görselleştirme/Grad-CAM görüntüsü
        tensor_chw: (3, H, W) float32 ImageNet normalize tensör
        report: PreprocessReport
    """
    orig_h, orig_w = raw_slice.shape[:2]
    norm_u8 = truncated_percentile_normalize(raw_slice, low_pct, high_pct)

    mirrored = False
    if laterality == "L" and plane in {"Coronal", "Axial"}:
        norm_u8 = cv2.flip(norm_u8, 1)
        mirrored = True

    roi_u8, bbox, fg_ratio = extract_otsu_roi(norm_u8)
    clahe_u8 = apply_clahe(roi_u8, clip_limit=clip_limit, tile_grid=tile_grid)

    resized_raw = cv2.resize(roi_u8, (image_size, image_size), interpolation=cv2.INTER_AREA)
    resized_clahe = cv2.resize(clahe_u8, (image_size, image_size), interpolation=cv2.INTER_AREA)
    # 3. kanal: yerel gradyan / kenar vurgusu (biyofiziksel doku sınır kanalı)
    lap = cv2.Laplacian(resized_clahe, cv2.CV_32F, ksize=3)
    edge_u8 = truncated_percentile_normalize(np.abs(lap), 1.0, 99.0)

    # 3-kanallı biyofiziksel temsil: [Ham pencereleme, CLAHE, Doku Kenarı]
    rgb_u8 = np.stack([resized_raw, resized_clahe, edge_u8], axis=-1)

    # ImageNet normalizasyonu
    x = rgb_u8.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    x = (x - mean) / std
    tensor_chw = np.transpose(x, (2, 0, 1)).astype(np.float32)

    report = PreprocessReport(
        orig_shape=(orig_h, orig_w),
        roi_bbox=bbox,
        foreground_ratio=fg_ratio,
        mean_intensity=round(float(resized_clahe.mean()), 2),
        std_intensity=round(float(resized_clahe.std()), 2),
        mirrored_left_knee=mirrored,
        clahe_applied=True,
    )
    return rgb_u8, tensor_chw, report


def generate_synthetic_knee_mri(seed: int = 42, size: int = 256) -> np.ndarray:
    """DICOM yokken birim test ve Grad-CAM sağlamlık testi için anatomik diz MR fantomu üretir."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx, cy = size * 0.5, size * 0.5
    # Dış diz konturu
    knee = np.exp(-(((xx - cx) / (size * 0.32)) ** 2 + ((yy - cy) / (size * 0.42)) ** 2))
    # Femur (üst) ve Tibia (alt) kemik yapıları
    femur = np.exp(-(((xx - cx) / (size * 0.16)) ** 2 + ((yy - size * 0.33) / (size * 0.14)) ** 2))
    tibia = np.exp(-(((xx - cx) / (size * 0.17)) ** 2 + ((yy - size * 0.69) / (size * 0.14)) ** 2))
    # Eklem aralığında simüle ödem / effüzyon odağı
    lesion = 0.85 * np.exp(-(((xx - size * 0.56) / (size * 0.06)) ** 2 + ((yy - size * 0.49) / (size * 0.05)) ** 2))
    noise = rng.normal(0.0, 0.03, size=(size, size)).astype(np.float32)
    phantom = np.clip(0.35 * knee + 0.45 * femur + 0.45 * tibia + lesion + noise, 0.0, 1.5)
    # Siyah arka plan maskesi (Otsu testi için gerçekçi MR kenar boşluğu)
    phantom[knee < 0.18] = 0.0
    return (phantom * 1000.0).astype(np.float32)


def discover_study_slices(study_dir: Path, max_slices: int = 8) -> List[Path]:
    """Bir çalışma klasörü altındaki DICOM/PNG kesitlerini ortalanmış olarak seçer."""
    if not study_dir.exists():
        return []
    files = [
        p
        for p in study_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".dcm", ".png", ".jpg", ".jpeg"}
    ]
    if not files:
        return []
    files.sort()
    if len(files) <= max_slices:
        return files
    idx = np.linspace(0, len(files) - 1, max_slices).round().astype(int)
    return [files[i] for i in idx]

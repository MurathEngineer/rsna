# ==============================================================================
# [RSNA_KNEE_W13_CV_AGENT_KAGGLE_MASTER - V61 DEPLOYABLE MASTER ENGINE]
#
# KULLANICININ V52-V60 MATOZ / ADVISOR MIMARISI + BMM 517 (DOC. DR. ALI FURKAN
# KAMANLI) PRENSIPLERI + RSNA 1. SIRA (TEAM KANGAROO) COKLU AJAN ENTEGRASYONU
#
# TEK DOSYA KAGGLE + WINDOWS + DEPLOY UYUMLU MASTER KOD:
#   1. COMPUTER VISION (CV) + XAI:
#      - Biyofiziksel MR/DICOM On Isleme (%0.5-%99.5 Windowing, Gauss + Otsu ROI,
#        CLAHE yerel kontrast artirma, 3-kanal [Ham, CLAHE, Kenar], Sol/Sag Aynalama)
#      - Pretrained EfficientNet-B0 + CBAM (Kanal+Uzamsal Dikkat) + ROI Box Pooling
#      - DualCore Baslik: FP32 Ultra + 1.58-Bit Ternary (BitLinear158)
#      - Gercek Grad-CAM XAI Isi Haritasi + Kisayol Ogrenme (Shortcut) Saglamlik Testi
#   2. SIZINTISIZ 5-KATLI CAPRAZ DOGRULAMA (LEAK-FREE 5-FOLD CV):
#      - Calisma/Hasta Bazli Izolasyon (0 ortak StudyInstanceUID kaniti)
#      - Cok Etiketli Iteratif Tabakali 5-Fold (MultilabelStratifiedStudyKFold)
#      - Sinif Dengesizligi Metrikleri: Macro ROC-AUC, Macro-F1, Recall, Log-Loss
#      - Nested OOF Temperature Scaling: p' = sigmoid(k * logit(p) + b)
#      - V56 Monotonik Danisman Korumasi (w_base >= 0.82, otomatik rollback)
#   3. COKLU AJAN (MULTI-AGENT) KATMANI:
#      - Ajan 1 (RadiologyLabelingAgent): 6 dilli olumsuzlama korumali kanit-oncelikli
#        rapor cikarimi + Gold58 OOF Trained Guide + 1. Sira Ajan etiketi uyumu
#      - Ajan 2 (ClinicalTriageAgent): K1-K4 Cekimserlik + Dekan->Bolum Baskani
#        anatomik denetim + Insan-Dongude ("Kirmizi Dugme") Turkce klinik triyaj
#   4. KAGGLE & DEPLOY CIKTILARI:
#      - submission.csv (Kaggle resmi format, sema & NaN dogrulamali)
#      - w13_deploy_vault.pt (FastAPI / Klinik Panel / ONNX uyumlu model kasasi)
#      - W13_CV_Agent_Report.html (Tek sayfa akademik + klinik danisman raporu)
#      - gradcam_sanity_check.png (Grad-CAM XAI kanit gorseli)
# ==============================================================================

import os
import sys

# 8 GB RAM / Windows & Kaggle thread / dynamo guvenlik korumasi (V52 dersi)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ["TORCHDYNAMO_DISABLE"] = "1"
os.environ["TORCH_COMPILE_DISABLE"] = "1"

import copy
import gc
import json
import math
import platform
import re
import shutil
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

try:
    from IPython.display import display, Markdown
    HAS_IPYTHON = True
except Exception:
    HAS_IPYTHON = False

# ==============================================================================
# 0. YAPILANDIRMA, ORTAM TESPITI (KAGGLE / D: DISKI / W08) & DONANIM KORUMASI
# ==============================================================================
SEED = 42
N_FOLDS = 5
IMAGE_SIZE = 224
SLICES_PER_STUDY = 6  # Kaggle GPU'da 8-12, lokal CPU'da hizli 4-6
GOLD_OVERSAMPLE = 12
ADVISOR_MIN_BASE_W = 0.82
ABSTAIN_LOW, ABSTAIN_HIGH = 0.38, 0.62

TARGET_COLS: List[str] = [
    "ACL", "MCL", "Medial Meniscus", "Lateral Meniscus",
    "Medial OA", "Lateral OA", "PF OA", "Effusion",
    "Synovitis", "Baker's", "Contusion", "Fracture",
]
DEAN_PATHOLOGIES = {"Baker's", "MCL", "Lateral OA", "Effusion", "Medial OA", "Lateral Meniscus"}
DEAN_TO_CHAIR_GRAPH: Dict[str, List[str]] = {
    "ACL": ["Effusion", "MCL", "Lateral Meniscus"],
    "Medial Meniscus": ["Medial OA", "Effusion", "MCL"],
    "PF OA": ["Medial OA", "Lateral OA", "Effusion"],
    "Synovitis": ["Effusion", "Baker's", "Medial OA"],
    "Contusion": ["Effusion", "MCL", "Lateral Meniscus"],
    "Fracture": ["Effusion", "MCL", "Medial OA"],
}

IS_KAGGLE = Path("/kaggle/working").exists()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Lokal CPU'da hizli dogrulama icin 350, Kaggle GPU'da tum 4407 calisma otomatik islenir
MAX_IMAGE_STUDIES = int(os.environ.get("W13_MAX_STUDIES", "4407" if IS_KAGGLE else "350"))


def detect_paths() -> Tuple[Path, Path]:
    """Kaggle (/kaggle/input -> /kaggle/working) veya Windows (D: -> D:\\rsna_w13_artifacts) otomatik bulur."""
    if os.environ.get("RSNA_DATA_DIR") and Path(os.environ["RSNA_DATA_DIR"]).exists():
        data_dir = Path(os.environ["RSNA_DATA_DIR"])
    else:
        candidates = [
            Path("/kaggle/input/rsna-knee-abnormality-detection"),
            Path("/kaggle/input/competitions/rsna-knee-abnormality-detection"),
            Path("/kaggle/input/rsna-knee-abnormality-detection-jpeg-224x224"),
            Path(r"D:\w14\rsna-knee-abnormality-detection"),
            Path(r"D:\rsna-knee-abnormality-detection"),
            Path(r"D:\w14\rsna_raw_dicom"),
            Path(r"D:\rsna_raw_dicom"),
        ]
        data_dir = next((p for p in candidates if p.exists() and (p / "train.csv").exists()), None)
        if data_dir is None and Path("/kaggle/input").exists():
            for p in Path("/kaggle/input").rglob("train.csv"):
                data_dir = p.parent
                break
        if data_dir is None:
            raise FileNotFoundError("train.csv bulunamadi! RSNA_DATA_DIR veya /kaggle/input kontrol edin.")

    if os.environ.get("RSNA_OUT_DIR"):
        out_dir = Path(os.environ["RSNA_OUT_DIR"])
    elif IS_KAGGLE:
        out_dir = Path("/kaggle/working")
    elif Path("D:\\").exists():
        w14_art = Path(r"D:\w14\rsna_w13_artifacts")
        legacy_art = Path(r"D:\rsna_w13_artifacts")
        out_dir = w14_art if (w14_art.exists() or Path(r"D:\w14").exists()) else legacy_art
    else:
        out_dir = Path.cwd() / "w13_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, out_dir


def get_ram_disk_status(out_dir: Path) -> Dict[str, Any]:
    info: Dict[str, Any] = {"os": platform.system(), "device": str(DEVICE), "ram_pct": 0.0, "disk_free_gb": 0.0}
    try:
        if platform.system() == "Windows":
            import ctypes
            class MEMSTAT(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            st = MEMSTAT()
            st.dwLength = ctypes.sizeof(MEMSTAT)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            info["ram_pct"] = float(st.dwMemoryLoad)
        elif Path("/proc/meminfo").exists():
            mt, ma = 0, 0
            for ln in Path("/proc/meminfo").read_text().splitlines():
                if ln.startswith("MemTotal:"):
                    mt = int(ln.split()[1])
                elif ln.startswith("MemAvailable:"):
                    ma = int(ln.split()[1])
            if mt > 0:
                info["ram_pct"] = round(100.0 * (1.0 - ma / mt), 1)
    except Exception:
        pass
    try:
        info["disk_free_gb"] = round(shutil.disk_usage(out_dir).free / (1024**3), 2)
    except Exception:
        pass
    return info


class SingleLineOperationalTree:
    """V56-V60 Tek Satir Operasyon Agaci: [Dunya] -> [Ulke] -> [Baskent]."""

    def __init__(self) -> None:
        self.t0 = time.time()
        self.events: List[Dict[str, Any]] = []

    def emit(
        self, world: str, country: str, capital: str,
        gold_auc: Optional[float] = None, weak_auc: Optional[float] = None,
        cost_s: float = 0.0, status: str = "OK",
    ) -> None:
        sec = time.time() - self.t0
        m, s = divmod(int(sec), 60)
        ts = f"{m:02d}m{s:02d}s" if m else f"{sec:05.2f}s"
        g_s = f"{gold_auc:.4f}" if gold_auc is not None and not math.isnan(gold_auc) else "  --  "
        w_s = f"{weak_auc:.4f}" if weak_auc is not None and not math.isnan(weak_auc) else "  --  "
        print(
            f"[{ts}] [{world}] -> [{country}] -> [{capital}] | "
            f"GoldAUC={g_s} | WeakAUC={w_s} | Cost={cost_s:5.2f}s | {status}",
            flush=True,
        )
        self.events.append({
            "t": ts, "world": world, "country": country, "capital": capital,
            "gold_auc": None if gold_auc is None or math.isnan(gold_auc) else round(float(gold_auc), 4),
            "weak_auc": None if weak_auc is None or math.isnan(weak_auc) else round(float(weak_auc), 4),
            "cost_s": round(float(cost_s), 2), "status": status,
        })


# ==============================================================================
# 1. BIYOFIZIKSEL MR / DICOM ON ISLEME (BMM 517 PRENSIPLERI)
# ==============================================================================
def read_medical_slice(path: Path) -> Tuple[np.ndarray, Dict[str, str]]:
    meta = {"laterality": "UNKNOWN", "plane": "UNKNOWN"}
    if path.suffix.lower() in {".dcm", ".dicom", ""}:
        try:
            import pydicom
            ds = pydicom.dcmread(str(path), force=True)
            arr = ds.pixel_array.astype(np.float32)
            arr = arr * float(getattr(ds, "RescaleSlope", 1.0) or 1.0) + float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
            if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
                arr = arr.max() - arr
            lat = str(getattr(ds, "Laterality", getattr(ds, "ImageLaterality", ""))).upper()
            desc = str(getattr(ds, "SeriesDescription", "")).upper()
            if lat.startswith("L") or "LEFT" in desc:
                meta["laterality"] = "L"
            elif lat.startswith("R") or "RIGHT" in desc:
                meta["laterality"] = "R"
            if "SAG" in desc:
                meta["plane"] = "Sagittal"
            elif "COR" in desc:
                meta["plane"] = "Coronal"
            elif "AX" in desc or "TRA" in desc:
                meta["plane"] = "Axial"
            if arr.ndim == 3:
                arr = arr[arr.shape[0] // 2] if arr.shape[0] < arr.shape[-1] else arr.mean(axis=-1)
            return arr, meta
        except Exception:
            if path.suffix.lower() in {".dcm", ".dicom"}:
                raise
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32), meta


def truncated_percentile_u8(arr: np.ndarray, lo_p: float = 0.5, hi_p: float = 99.5) -> np.ndarray:
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    nz = arr[arr > arr.min()]
    sample = nz if nz.size > 32 else arr.ravel()
    lo, hi = float(np.percentile(sample, lo_p)), float(np.percentile(sample, hi_p))
    if hi - lo < 1e-6:
        return np.zeros(arr.shape[:2], dtype=np.uint8)
    return (np.clip((arr - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)


def preprocess_mri_biophysical(
    raw: np.ndarray, image_size: int = IMAGE_SIZE, laterality: str = "UNKNOWN", plane: str = "UNKNOWN"
) -> Tuple[np.ndarray, np.ndarray]:
    """Windowing (%0.5-%99.5) -> Sol/Sag Aynalama -> Gauss + Otsu ROI -> CLAHE -> 3-Kanal [Ham, CLAHE, Kenar]."""
    u8 = truncated_percentile_u8(raw, 0.5, 99.5)
    if laterality == "L" and plane in {"Coronal", "Axial"}:
        u8 = cv2.flip(u8, 1)

    # Otsu ROI kirpma
    h, w = u8.shape[:2]
    blur = cv2.GaussianBlur(u8, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi = u8
    if cnts:
        x, y, bw, bh = cv2.boundingRect(max(cnts, key=cv2.contourArea))
        if (bw * bh) / max(h * w, 1) >= 0.12:
            mx, my = int(bw * 0.05), int(bh * 0.05)
            roi = u8[max(0, y - my) : min(h, y + bh + my), max(0, x - mx) : min(w, x + bw + mx)]

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(roi)
    r_raw = cv2.resize(roi, (image_size, image_size), interpolation=cv2.INTER_AREA)
    r_clahe = cv2.resize(clahe, (image_size, image_size), interpolation=cv2.INTER_AREA)
    r_edge = truncated_percentile_u8(np.abs(cv2.Laplacian(r_clahe, cv2.CV_32F, ksize=3)), 1.0, 99.0)

    rgb = np.stack([r_raw, r_clahe, r_edge], axis=-1)
    x_norm = (rgb.astype(np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )
    return rgb, np.transpose(x_norm, (2, 0, 1)).astype(np.float32)


def discover_slices(study_dir: Path, max_slices: int = SLICES_PER_STUDY) -> List[Path]:
    if not study_dir.exists():
        return []
    files = [p for p in study_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".dcm", ".jpeg", ".jpg", ".png"}]
    if not files:
        return []
    files.sort()
    if len(files) <= max_slices:
        return files
    idx = np.linspace(0, len(files) - 1, max_slices).round().astype(int)
    return [files[i] for i in idx]


def extract_series_geometry(uids: List[str], series_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    mat = np.zeros((len(uids), 18), dtype=np.float32)
    if series_df.empty:
        return mat, np.full(len(uids), 3.0, dtype=np.float32)
    grouped = series_df.groupby("StudyInstanceUID")
    for i, uid in enumerate(uids):
        if uid not in grouped.groups:
            continue
        sub = grouped.get_group(uid)
        n_s = float(len(sub))
        fl = (pd.to_numeric(sub.get("Fluid_Sensitive", 0), errors="coerce").fillna(0).to_numpy() > 0.5)
        fs = (pd.to_numeric(sub.get("Fat_Suppression", 0), errors="coerce").fillna(0).to_numpy() > 0.5)
        pl = sub.get("Anatomical_Plane", pd.Series([""] * len(sub))).astype(str).str.strip()
        sag, cor, ax = (pl == "Sagittal").to_numpy(), (pl == "Coronal").to_numpy(), (pl == "Axial").to_numpy()
        mat[i] = [
            n_s, float(fl.sum()), float(fs.sum()), float(fl.mean()), float(fs.mean()),
            float(sag.any()), float(cor.any()), float(ax.any()),
            float(sag.sum()), float(cor.sum()), float(ax.sum()),
            float((sag & fl).sum()), float((cor & fl).sum()), float((ax & fl).sum()),
            float((sag & (~fl)).sum()), float((cor & (~fl)).sum()), float((ax & (~fl)).sum()),
            float(sag.any()) + float(cor.any()) + float(ax.any()),
        ]
    return mat, mat[:, -1]


# ==============================================================================
# 2. COMPUTER VISION MIMARISI: EFFICIENTNET-B0 + CBAM + ROI + BITLINEAR158 + GRAD-CAM
# ==============================================================================
class CBAMBlock(nn.Module):
    def __init__(self, ch: int, reduction: int = 16) -> None:
        super().__init__()
        mid = max(ch // reduction, 8)
        self.mlp = nn.Sequential(nn.Linear(ch, mid, bias=False), nn.ReLU(inplace=True), nn.Linear(mid, ch, bias=False))
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        ca = torch.sigmoid(self.mlp(x.mean((2, 3))) + self.mlp(x.amax((2, 3)))).view(b, c, 1, 1)
        x = x * ca
        sa = torch.sigmoid(self.spatial(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], dim=1)))
        return x * sa


class BitLinear158(nn.Module):
    """V31-V52 1.58-Bit Ternary ({-1, 0, +1}) AbsMean + STE Katmani."""

    def __init__(self, in_f: int, out_f: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_f)
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        self.bias = nn.Parameter(torch.zeros(out_f))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.norm(x)
        sc = self.weight.abs().mean().clamp(min=1e-5)
        wq = torch.clamp(torch.round(self.weight / sc), -1.0, 1.0) * sc
        return F.linear(xn, self.weight + (wq - self.weight).detach(), self.bias)


class DualCoreHead(nn.Module):
    """FP32 Ultra + 1.58-Bit Ternary Hibrit Siniflandirma Basligi."""

    def __init__(self, in_dim: int, n_cls: int = 12, hidden: int = 128, dropout: float = 0.25) -> None:
        super().__init__()
        self.fp32 = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Dropout(dropout), nn.Linear(in_dim, hidden),
            nn.GELU(), nn.Dropout(dropout * 0.5), nn.Linear(hidden, n_cls),
        )
        self.tern = nn.Sequential(
            BitLinear158(in_dim, hidden), nn.GELU(), nn.Dropout(dropout * 0.5), BitLinear158(hidden, n_cls),
        )
        self.alpha = nn.Parameter(torch.zeros(n_cls))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        z_f, z_t = self.fp32(x), self.tern(x)
        g = torch.sigmoid(self.alpha).unsqueeze(0)
        return {"logits": g * z_f + (1.0 - g) * z_t, "fp32": z_f, "tern": z_t}


class KneeCVMasterNet(nn.Module):
    """EfficientNet-B0 + CBAM + ROI In-Box Attention + DualCore (FP32 & 1.58-Bit Ternary)."""

    def __init__(self, pretrained: bool = True, n_cls: int = 12) -> None:
        super().__init__()
        try:
            weights = tvm.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            base = tvm.efficientnet_b0(weights=weights)
        except Exception:
            base = tvm.efficientnet_b0(weights=None)
        self.features = base.features
        self.cbam = CBAMBlock(1280)
        self.roi_attn = nn.Conv2d(1280, n_cls, kernel_size=1)
        nn.init.zeros_(self.roi_attn.weight)
        nn.init.zeros_(self.roi_attn.bias)
        self.roi_proj = nn.Parameter(torch.randn(n_cls, 1280) * 0.02)
        self.head = DualCoreHead(1280, n_cls=n_cls, hidden=256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fmap = self.cbam(self.features(x))
        b, c, _, _ = fmap.shape
        w = torch.softmax(self.roi_attn(fmap).view(b, len(TARGET_COLS), -1), dim=-1)
        roi_f = torch.einsum("bkn,bcn->bkc", w, fmap.view(b, c, -1))
        out = self.head(fmap.mean((2, 3)))
        return out["logits"] + 0.25 * (roi_f * self.roi_proj.unsqueeze(0)).sum(-1)

    @torch.no_grad()
    def extract_backbone_vec(self, x: torch.Tensor) -> np.ndarray:
        fmap_raw = self.features(x)
        v = fmap_raw.mean((2, 3)).cpu().numpy()  # (B, 1280)
        v_blk = v.reshape(v.shape[0], 64, -1)
        return np.concatenate([v_blk.mean(axis=2), v_blk.std(axis=2)], axis=1)  # (B, 128)


def compute_gradcam_overlay(
    model: KneeCVMasterNet, chw: np.ndarray, rgb: np.ndarray, class_idx: int, save_path: Path
) -> Dict[str, Any]:
    """Gercek Grad-CAM isi haritasi + kisayol ogrenme (shortcut learning) odak saglamlik testi."""
    model.eval()
    acts_box: List[torch.Tensor] = []
    grads_box: List[torch.Tensor] = []

    def f_hook(_m, _i, out):
        acts_box.append(out.detach())
        if out.requires_grad:
            out.register_hook(lambda g: grads_box.append(g.detach()))

    handle = model.features[-1].register_forward_hook(f_hook)
    try:
        inp = torch.from_numpy(chw).unsqueeze(0).to(DEVICE).requires_grad_(True)
        model.zero_grad(set_to_none=True)
        logits = model(inp)
        logits[0, class_idx].backward()
    finally:
        handle.remove()

    if acts_box and grads_box:
        a, g = acts_box[0][0], grads_box[0][0]
        cam_t = torch.relu((g.mean((1, 2), keepdim=True) * a).sum(0))
        if float(cam_t.max().item()) <= 1e-8:
            cam_t = (g.mean((1, 2), keepdim=True).abs() * a.abs()).sum(0)
        cam = cam_t.cpu().numpy()
    else:
        cam = np.ones((7, 7), dtype=np.float32)

    cmin, cmax = float(cam.min()), float(cam.max())
    cam_n = (cam - cmin) / (cmax - cmin + 1e-8) if cmax - cmin > 1e-8 else np.zeros_like(cam)
    h, w = rgb.shape[:2]
    cam_r = np.clip(cv2.resize(cam_n.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)
    heat = cv2.cvtColor(cv2.applyColorMap((cam_r * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    gray3 = np.stack([rgb[:, :, 1]] * 3, axis=-1)
    overlay = cv2.addWeighted(gray3, 0.58, heat, 0.42, 0)
    Image.fromarray(overlay).save(save_path)

    py, px = np.unravel_index(int(np.argmax(cam_r)), cam_r.shape)
    center_focus = float(cam_r[int(h * 0.15) : int(h * 0.85), int(w * 0.15) : int(w * 0.85)].sum() / (cam_r.sum() + 1e-6))
    return {
        "target": TARGET_COLS[class_idx],
        "peak_xy": [round(float(px) / max(w, 1), 3), round(float(py) / max(h, 1), 3)],
        "center_focus_score": round(center_focus, 4),
        "sanity_status": "PASS" if center_focus >= 0.45 else "WARNING_EDGE_FOCUS",
        "path": str(save_path),
    }


# ==============================================================================
# 3. AJAN 1 (6-DILLI KANIT-ONCELIKLI ETIKETLEME) & AJAN 2 (KLINIK TRIYAJ)
# ==============================================================================
PATHOLOGY_PATTERNS: Dict[str, List[str]] = {
    "ACL": [r"\bacl\b", r"anterior cruciate", r"ligamento cruzado anterior", r"\blca\b", r"vorderes kreuzband", r"ön çapraz bağ", r"on capraz bag"],
    "MCL": [r"\bmcl\b", r"medial collateral", r"ligamento colateral medial", r"\blcm\b", r"innenband", r"iç yan bağ", r"ic yan bag"],
    "Medial Meniscus": [r"medial menisc", r"menisco interno", r"menisco medial", r"innenmenisk", r"ménisque interne", r"medial menisk"],
    "Lateral Meniscus": [r"lateral menisc", r"menisco externo", r"menisco lateral", r"außenmenisk", r"ménisque externe", r"lateral menisk"],
    "Medial OA": [r"medial.{0,28}(osteoarthr|arthro|chondromalacia|cartilage loss|artrosis|arthrose)", r"(artrosis|arthrose|osteoarthr).{0,28}(medial|interno)"],
    "Lateral OA": [r"lateral.{0,28}(osteoarthr|arthro|chondromalacia|cartilage loss|artrosis|arthrose)", r"(artrosis|arthrose|osteoarthr).{0,28}(lateral|externo)"],
    "PF OA": [r"patellofemoral", r"retropatellar.{0,25}(chondr|arthro)", r"chondromalacia patellae", r"condromalacia rotuliana"],
    "Effusion": [r"effusion", r"derrame", r"gelenkerguss", r"erguss", r"épanchement", r"efüzyon", r"efuzyon", r"sıvı artışı"],
    "Synovitis": [r"synovitis", r"sinovitis", r"synovial thickening", r"synovial hypertrophy", r"sinovit"],
    "Baker's": [r"baker'?s?\s*cyst", r"quiste de baker", r"baker-?zyste", r"kyste poplité", r"popliteal cyst", r"baker kisti"],
    "Contusion": [r"contusion", r"bone bruise", r"marrow edema", r"edema óseo", r"knochenmarködem", r"kemik iliği ödemi", r"kontüzyon"],
    "Fracture": [r"fracture", r"fractura", r"fraktur", r"avulsion", r"kırık", r"kirik", r"fraktür"],
}
POS_RX = re.compile(r"\b(tear|torn|ruptur\w*|rotura|riss|déchirure|yırtık|sprain|lesion|edema|ödem|derrame|effusion|cyst|kist|fractur\w*|kırık|arthro\w*|artrosis|synovitis|degenerat\w*)\b", re.I)
NEG_RX = re.compile(r"\b(no\s+|without\s+|normal|intact|unremarkable|preserved|negative|absent|sin\s+|íntegro|kein\w*|unauffällig|sans\s+|normal sınırlarda|izlenmedi|saptanmadı|yoktur)\b", re.I)
CONTRAST_RX = re.compile(r"\b(but|however|although|except|ancak|fakat|pero|jedoch|mais)\b", re.I)


def run_labeling_agent_oof(
    reports: List[str], y_gold: np.ndarray, gold_mask: np.ndarray, train_uids: List[str], data_dir: Path
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Ajan 1: 6-dilli olumsuzlama korumali kanit-oncelikli parser + Gold58 OOF Trained Guide + 1. Sira Ajan uyumu."""
    clean = [r if isinstance(r, str) else "" for r in reports]
    compiled = {c: [re.compile(p, re.I) for p in pats] for c, pats in PATHOLOGY_PATTERNS.items()}
    rule_p = np.zeros((len(clean), len(TARGET_COLS)), dtype=np.float32)

    for i, txt in enumerate(clean):
        clauses = [c.strip() for c in re.split(r"[\.\n;!?]+", txt) if len(c.strip()) >= 4]
        for j, cname in enumerate(TARGET_COLS):
            pos_n, neg_n = 0, 0
            direct = cname in {"Effusion", "Baker's", "Synovitis", "Contusion", "Fracture", "PF OA"}
            for cl in clauses:
                if any(rx.search(cl) for rx in compiled[cname]):
                    hn, hp, hc = bool(NEG_RX.search(cl)), bool(POS_RX.search(cl)), bool(CONTRAST_RX.search(cl))
                    if hn and not (hc and hp):
                        neg_n += 1
                    elif hp or direct:
                        pos_n += 1
                    else:
                        pos_n += 1
            rule_p[i, j] = min(0.95, 0.78 + 0.06 * pos_n) if (pos_n and not neg_n) else (0.55 if (pos_n and neg_n) else (0.06 if neg_n else 0.12))

    vec = TfidfVectorizer(max_features=3500, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    X_txt = vec.fit_transform(clean)
    g_idx, w_idx = np.where(gold_mask)[0], np.where(~gold_mask)[0]
    oof_g = np.copy(rule_p[g_idx])
    w_pred = np.zeros((len(w_idx), len(TARGET_COLS)), dtype=np.float32)

    g_folds = multilabel_stratified_kfold(y_gold[g_idx].astype(int), n_splits=N_FOLDS, seed=SEED)
    for j in range(len(TARGET_COLS)):
        for f in range(N_FOLDS):
            tr_g, va_g, va_pos = g_idx[g_folds != f], g_idx[g_folds == f], np.where(g_folds == f)[0]
            reg = Ridge(alpha=2.5).fit(X_txt[tr_g], y_gold[tr_g, j])
            oof_g[va_pos, j] = 0.55 * rule_p[va_g, j] + 0.45 * np.clip(reg.predict(X_txt[va_g]), 0.02, 0.98)
            if len(w_idx):
                w_pred[:, j] += np.clip(reg.predict(X_txt[w_idx]), 0.02, 0.98) / N_FOLDS

    soft = np.copy(rule_p)
    soft[g_idx] = oof_g
    if len(w_idx):
        soft[w_idx] = 0.62 * rule_p[w_idx] + 0.38 * w_pred
    soft = np.clip(soft, 0.02, 0.98)

    local_auc = compute_clinical_metrics(y_gold[g_idx], oof_g)["macro_roc_auc"]
    summary: Dict[str, Any] = {"local_agent_oof_gold_auc": local_auc, "external_1st_place_used": False}

    # Kaggle / D: uzerinde RSNA 1. sira ajan etiketleri varsa yalnizca ~gold zayif vakalari guclendir (0 sizinti!)
    astra_candidates = [
        data_dir / "agent_labels_1st_place" / "labels_astra_trained_guide.csv",
        Path("/kaggle/input/rsna-2026-knee-agent-labels/labels_astra_trained_guide.csv"),
    ]
    for ac in astra_candidates:
        if ac.exists():
            adf = pd.read_csv(ac).set_index("StudyInstanceUID").reindex(train_uids)[TARGET_COLS].to_numpy(dtype=np.float32)
            ok = ~np.isnan(adf).any(axis=1)
            bm = (~gold_mask) & ok
            soft[bm] = 0.25 * soft[bm] + 0.75 * np.clip(adf[bm], 0.01, 0.99)
            summary["external_1st_place_used"] = True
            summary["external_1st_place_gold_auc"] = compute_clinical_metrics(y_gold[gold_mask & ok], adf[gold_mask & ok])["macro_roc_auc"]
            break
    return soft, summary


def run_triage_agent(uid: str, probs: np.ndarray, clusters: np.ndarray, cam_sanity: str) -> Dict[str, Any]:
    """Ajan 2: K1-K4 Cekimserlik + Dekan->Bolum Baskani + Insan-Dongude Turkce Klinik Triyaj."""
    pm = {c: float(probs[i]) for i, c in enumerate(TARGET_COLS)}
    acute = [c for c in ("ACL", "Fracture", "MCL") if pm[c] >= 0.55]
    k3 = [TARGET_COLS[i] for i, cl in enumerate(clusters) if int(cl) == 3]
    advisories = []
    for ch, deans in DEAN_TO_CHAIR_GRAPH.items():
        hi_d = [d for d in deans if pm[d] >= 0.60]
        if hi_d and ABSTAIN_LOW <= pm[ch] <= ABSTAIN_HIGH:
            advisories.append(f"Dekan ({', '.join(hi_d)}) yuksek iken '{ch}' sinirda (p={pm[ch]:.2f})")
    hitl = bool(acute or k3 or advisories or cam_sanity == "WARNING_EDGE_FOCUS")
    urgency = "ACIL_RADYOLOG_INCELEMESI" if (acute or cam_sanity == "WARNING_EDGE_FOCUS") else ("RADYOLOG_ONAYI_GEREKLI" if hitl else "RUTIN")
    top3 = sorted(pm.items(), key=lambda x: x[1], reverse=True)[:3]
    return {
        "study_uid": uid, "urgency": urgency, "human_in_the_loop": hitl,
        "top3": [{k: round(v, 4)} for k, v in top3], "acute_alerts": acute, "dean_chair_advisories": advisories,
    }


# ==============================================================================
# 4. SIZINTISIZ 5-KATLI CAPRAZ DOGRULAMA (CV) + V56 DANISMAN HAKEM MOTORU
# ==============================================================================
def multilabel_stratified_kfold(y_bin: np.ndarray, n_splits: int = N_FOLDS, seed: int = SEED) -> np.ndarray:
    """Calisma bazli iteratif cok-etiketli tabakali K-Fold (0 sizinti, nadir sinif dengeli)."""
    n, _ = y_bin.shape
    rng = np.random.default_rng(seed)
    folds = np.full(n, -1, dtype=np.int32)
    des_tot = np.full(n_splits, n / float(n_splits), dtype=np.float64)
    des_lbl = np.outer(np.ones(n_splits) / float(n_splits), y_bin.sum(axis=0).astype(np.float64))
    rem = set(range(n))
    while rem:
        r_idx = np.array(sorted(rem), dtype=np.int64)
        rc = y_bin[r_idx].sum(axis=0)
        pos = np.where(rc > 0)[0]
        if not len(pos):
            rng.shuffle(r_idx)
            for idx in r_idx:
                bf = int(np.argmax(des_tot))
                folds[idx] = bf
                des_tot[bf] -= 1.0
                rem.remove(int(idx))
            break
        rarest = pos[rc[pos] == rc[pos].min()]
        lbl = int(rng.choice(rarest))
        match = r_idx[y_bin[r_idx, lbl] > 0]
        rng.shuffle(match)
        for idx in match:
            col = des_lbl[:, lbl]
            cands = np.where(np.isclose(col, col.max(), atol=1e-9))[0]
            if len(cands) > 1:
                cands = cands[np.isclose(des_tot[cands], des_tot[cands].max(), atol=1e-9)]
            bf = int(rng.choice(cands))
            folds[idx] = bf
            des_tot[bf] -= 1.0
            des_lbl[bf] -= y_bin[idx]
            rem.remove(int(idx))
    return folds


def compute_clinical_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    yt, yp = np.asarray(y_true, dtype=np.int32), np.clip(np.asarray(y_prob, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    yh = (yp >= 0.5).astype(np.int32)
    aucs, f1s, recs, lls, per_c = [], [], [], [], {}
    for j, c in enumerate(TARGET_COLS):
        auc = float(roc_auc_score(yt[:, j], yp[:, j])) if len(np.unique(yt[:, j])) >= 2 else float("nan")
        f1 = float(f1_score(yt[:, j], yh[:, j], zero_division=0))
        rec = float(recall_score(yt[:, j], yh[:, j], zero_division=0))
        ll = float(log_loss(yt[:, j], yp[:, j], labels=[0, 1]))
        if not np.isnan(auc):
            aucs.append(auc)
        f1s.append(f1)
        recs.append(rec)
        lls.append(ll)
        per_c[c] = {"roc_auc": None if np.isnan(auc) else round(auc, 4), "f1": round(f1, 4), "recall": round(rec, 4), "log_loss": round(ll, 4)}
    return {
        "macro_roc_auc": round(float(np.mean(aucs)) if aucs else 0.5, 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "macro_recall": round(float(np.mean(recs)), 4),
        "mean_log_loss": round(float(np.mean(lls)), 4),
        "per_class": per_c,
    }


def fit_temperature(probs: np.ndarray, y_true: np.ndarray) -> Tuple[float, float]:
    z = logit(np.clip(probs, 1e-4, 1.0 - 1e-4)).ravel()
    y = y_true.astype(np.float64).ravel()
    res = minimize(
        lambda ab: float(-np.mean(y * np.log(np.clip(expit(ab[0] * z + ab[1]), 1e-6, 1 - 1e-6)) + (1 - y) * np.log(np.clip(1 - expit(ab[0] * z + ab[1]), 1e-6, 1 - 1e-6)))),
        x0=np.array([0.85, 0.0]), bounds=[(0.25, 2.5), (-1.5, 1.5)], method="L-BFGS-B",
    )
    return (float(res.x[0]), float(res.x[1])) if res.success else (1.0, 0.0)


def train_dualcore_fold(Xtr: np.ndarray, Ytr: np.ndarray, Wtr: np.ndarray, Xva: np.ndarray, Yva: np.ndarray, seed: int) -> Tuple[DualCoreHead, np.ndarray, np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    m = DualCoreHead(Xtr.shape[1], n_cls=Ytr.shape[1], hidden=128)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=2e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=28, eta_min=1e-4)
    xt, yt, wt = torch.from_numpy(Xtr), torch.from_numpy(Ytr), torch.from_numpy(Wtr).unsqueeze(1)
    xv, yv = torch.from_numpy(Xva), torch.from_numpy(Yva)
    best_l, best_st, bad = float("inf"), copy.deepcopy(m.state_dict()), 0
    for _ in range(28):
        m.train()
        perm = torch.randperm(len(xt))
        for s in range(0, len(xt), 128):
            idx = perm[s : s + 128]
            opt.zero_grad(set_to_none=True)
            loss = (F.binary_cross_entropy_with_logits(m(xt[idx])["logits"], yt[idx], reduction="none") * wt[idx]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
            opt.step()
        sch.step()
        m.eval()
        with torch.no_grad():
            vl = float(F.binary_cross_entropy_with_logits(m(xv)["logits"], yv).item())
        if vl < best_l - 1e-4:
            best_l, best_st, bad = vl, copy.deepcopy(m.state_dict()), 0
        else:
            bad += 1
            if bad >= 6:
                break
    m.load_state_dict(best_st)
    m.eval()
    with torch.no_grad():
        o = m(xv)
        return m, torch.sigmoid(o["logits"]).numpy(), torch.sigmoid(o["fp32"]).numpy(), torch.sigmoid(o["tern"]).numpy()


def fit_apply_v56_advisor(
    p_tr: np.ndarray, p_tr_opp: np.ndarray, p_tr_avd: np.ndarray, y_tr: np.ndarray,
    p_va: np.ndarray, p_va_opp: np.ndarray, p_va_avd: np.ndarray, pcov_va: np.ndarray,
    p_te: np.ndarray, p_te_opp: np.ndarray, p_te_avd: np.ndarray, pcov_te: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """V56 Danisman Modu: w_base >= 0.82 + K1-K4 cekimserlik + Dekan->Bolum Baskani transferi."""
    idx_map = {c: i for i, c in enumerate(TARGET_COLS)}

    def _clusters(pb, po, pa, pcov):
        cl = np.zeros_like(pb, dtype=np.int32)
        in_b = (pb >= ABSTAIN_LOW) & (pb <= ABSTAIN_HIGH)
        dis = np.abs(po - pa)
        for i in range(len(pb)):
            for j in range(pb.shape[1]):
                if not in_b[i, j]:
                    cl[i, j] = 0
                elif pcov[i] <= 1.0:
                    cl[i, j] = 4
                elif dis[i, j] >= 0.14:
                    cl[i, j] = 3
                elif pcov[i] < 3.0:
                    cl[i, j] = 2
                else:
                    cl[i, j] = 1
        return cl

    va_cl = _clusters(p_va, p_va_opp, p_va_avd, pcov_va)
    te_cl = _clusters(p_te, p_te_opp, p_te_avd, pcov_te)
    out_va, out_te = np.copy(p_va), np.copy(p_te)

    for j, cname in enumerate(TARGET_COLS):
        if len(np.unique(y_tr[:, j])) < 2:
            continue
        base_auc = float(roc_auc_score(y_tr[:, j], p_tr[:, j]))
        best_auc, best_w = base_auc, (1.0, 0.0, 0.0)
        d_idx = [idx_map[d] for d in DEAN_TO_CHAIR_GRAPH.get(cname, []) if d in idx_map]
        d_tr = p_tr[:, d_idx].mean(1) if d_idx else p_tr[:, j]
        t_tr = 0.55 * p_tr_opp[:, j] + 0.45 * p_tr_avd[:, j]
        for wb in (1.0, 0.94, 0.88, ADVISOR_MIN_BASE_W):
            rem = 1.0 - wb
            for ds in ((0.0, 0.35, 0.65) if d_idx else (0.0,)):
                wd, wt = rem * ds, rem * (1.0 - ds)
                cand = wb * p_tr[:, j] + wt * t_tr + wd * d_tr
                auc = float(roc_auc_score(y_tr[:, j], cand))
                if auc > best_auc + 1e-4:
                    best_auc, best_w = auc, (wb, wt, wd)
        wb, wt, wd = best_w
        for arr_out, pb, po, pa, cl in ((out_va, p_va, p_va_opp, p_va_avd, va_cl), (out_te, p_te, p_te_opp, p_te_avd, te_cl)):
            dsig = pb[:, d_idx].mean(1) if d_idx else pb[:, j]
            tsig = 0.55 * po[:, j] + 0.45 * pa[:, j]
            in_a = (cl[:, j] > 0).astype(np.float32)
            adj = wb * pb[:, j] + wt * tsig + wd * dsig
            arr_out[:, j] = in_a * adj + (1.0 - in_a) * (0.95 * pb[:, j] + 0.05 * adj)
    return np.clip(out_va, 1e-4, 1 - 1e-4), va_cl, np.clip(out_te, 1e-4, 1 - 1e-4), te_cl


# ==============================================================================
# 5. ANA CALISTIRICI (KAGGLE & LOKAL TEK TUS MASTER BORU HATTI)
# ==============================================================================
def run_w13_kaggle_master() -> Dict[str, Any]:
    t0 = time.time()
    tree = SingleLineOperationalTree()
    data_dir, out_dir = detect_paths()
    hw = get_ram_disk_status(out_dir)
    tree.emit("W1_MASTER", "BOOT", f"ENV={'KAGGLE' if IS_KAGGLE else 'WINDOWS'}_{DEVICE}", cost_s=0.01, status=f"RAM={hw['ram_pct']}% | DiskFree={hw['disk_free_gb']}GB")

    train_df = pd.read_csv(data_dir / "train.csv")
    train_series = pd.read_csv(data_dir / "train_series.csv") if (data_dir / "train_series.csv").exists() else pd.DataFrame()
    test_df = pd.read_csv(data_dir / "test.csv") if (data_dir / "test.csv").exists() else pd.read_csv(data_dir / "sample_submission.csv")
    test_series = pd.read_csv(data_dir / "test_series.csv") if (data_dir / "test_series.csv").exists() else pd.DataFrame()

    gold_mask = train_df[TARGET_COLS].notna().all(axis=1).to_numpy()
    train_uids = train_df["StudyInstanceUID"].astype(str).tolist()
    test_uids = test_df["StudyInstanceUID"].astype(str).tolist()
    Y_gold = np.nan_to_num(train_df[TARGET_COLS].to_numpy(dtype=np.float32), nan=0.0)

    # Ajan 1: 6-dilli kanit-oncelikli rapor etiketleme + Trained Guide OOF
    t_a1 = time.time()
    reports = train_df["Report"].fillna("").astype(str).tolist() if "Report" in train_df.columns else [""] * len(train_df)
    Y_weak_soft, agent_sum = run_labeling_agent_oof(reports, Y_gold, gold_mask, train_uids, data_dir)
    tree.emit("W3_AGENT", "LABELING_AGENT", "TRAINED_GUIDE_OOF", gold_auc=agent_sum["local_agent_oof_gold_auc"], cost_s=time.time() - t_a1, status=f"1stPlaceAgentAUC={agent_sum.get('external_1st_place_gold_auc', '--')}")

    # Diz yonu haritasi (sol/sag aynalama icin)
    knee_side_map: Dict[str, str] = {}
    for ksc in (data_dir / "agent_labels_1st_place" / "knee_side.csv", Path("/kaggle/input/rsna-2026-knee-agent-labels/knee_side.csv")):
        if ksc.exists():
            kdf = pd.read_csv(ksc)
            knee_side_map = dict(zip(kdf["StudyInstanceUID"].astype(str), kdf["knee_side"].astype(str)))
            break

    # Seri geometrisi + Pretrained EfficientNet-B0 Biyofiziksel MR Embedding (onbellekli)
    t_f = time.time()
    X_geo_tr, pcov_tr = extract_series_geometry(train_uids, train_series)
    X_geo_te, pcov_te = extract_series_geometry(test_uids, test_series)
    cv_net = KneeCVMasterNet(pretrained=True, n_cls=len(TARGET_COLS)).to(DEVICE).eval()

    def _get_or_extract(uids: List[str], root_sub: Path, tag: str, limit: int) -> Tuple[np.ndarray, np.ndarray, int]:
        cpath = out_dir / f"w13_emb_{tag}_efficientnet_b0_{limit}.npz"
        if cpath.exists():
            try:
                z = np.load(cpath, allow_pickle=False)
                if len(z["emb"]) == len(uids) and int(z["extracted"]) > 0:
                    return z["emb"].astype(np.float32), z["has_img"].astype(bool), int(z["extracted"])
            except Exception:
                pass
        emb = np.zeros((len(uids), 128), dtype=np.float32)
        has_img = np.zeros(len(uids), dtype=bool)
        ext = 0
        for idx, uid in enumerate(uids):
            sl = discover_slices(root_sub / uid, max_slices=4 if not IS_KAGGLE else SLICES_PER_STUDY)
            if not sl:
                continue
            lat_h = "L" if knee_side_map.get(uid, "").lower().startswith("l") else "R"
            batch_t = []
            for sp in sl:
                try:
                    raw, meta = read_medical_slice(sp)
                    _, chw = preprocess_mri_biophysical(raw, IMAGE_SIZE, meta["laterality"] if meta["laterality"] != "UNKNOWN" else lat_h, meta["plane"])
                    batch_t.append(chw)
                except Exception:
                    continue
            if batch_t:
                bx = torch.from_numpy(np.stack(batch_t, axis=0)).to(DEVICE)
                vecs = cv_net.extract_backbone_vec(bx)
                emb[idx] = 0.65 * vecs.mean(0) + 0.35 * vecs.max(0)
                has_img[idx] = True
                ext += 1
                if ext % 100 == 0:
                    print(f"  [CV-EMB:{tag}] {ext}/{limit} gercek MR calismasi islendi...", flush=True)
            if ext >= limit:
                break
        if ext > 0:
            np.savez_compressed(cpath, emb=emb, has_img=has_img, extracted=np.array(ext))
        return emb, has_img, ext

    gold_first = list(np.where(gold_mask)[0]) + list(np.where(~gold_mask)[0])
    ord_uids = [train_uids[i] for i in gold_first]
    X_img_ord, has_ord, n_img_tr = _get_or_extract(ord_uids, data_dir / "train_series", "train", MAX_IMAGE_STUDIES)
    X_img_tr = np.zeros_like(X_img_ord)
    has_img_tr = np.zeros(len(train_uids), dtype=bool)
    for pos, oi in enumerate(gold_first):
        X_img_tr[oi], has_img_tr[oi] = X_img_ord[pos], has_ord[pos]
    X_img_te, _, n_img_te = _get_or_extract(test_uids, data_dir / "test_series", "test", len(test_uids))

    if n_img_tr > 0:
        act = np.where(has_img_tr)[0]
        cv_uids = [train_uids[i] for i in act]
        X_tr, X_te = np.hstack([X_geo_tr[act], X_img_tr[act]]), np.hstack([X_geo_te, X_img_te])
        Yg_cv, Yw_cv, gm_cv, pc_cv = Y_gold[act], Y_weak_soft[act], gold_mask[act], pcov_tr[act]
        mode_txt = f"MULTIMODAL_REAL_MRI+GEOMETRY ({n_img_tr} tr / {n_img_te} te)"
    else:
        cv_uids, X_tr, X_te = train_uids, X_geo_tr, X_geo_te
        Yg_cv, Yw_cv, gm_cv, pc_cv = Y_gold, Y_weak_soft, gold_mask, pcov_tr
        mode_txt = "GEOMETRY_ONLY"
    tree.emit("W2_CV", "FEATURE_LAYER", f"DIM={X_tr.shape[1]}", cost_s=time.time() - t_f, status=mode_txt)

    # SIZINTISIZ 5-KATLI CAPRAZ DOGRULAMA (MULTILABEL STRATIFIED STUDY K-FOLD)
    folds = np.full(len(cv_uids), -1, dtype=np.int32)
    gi, wi = np.where(gm_cv)[0], np.where(~gm_cv)[0]
    folds[gi] = multilabel_stratified_kfold(Yg_cv[gi].astype(int), N_FOLDS, SEED)
    folds[wi] = multilabel_stratified_kfold((Yw_cv[wi] >= 0.5).astype(int), N_FOLDS, SEED + 7)
    overlaps = sum(len(set(np.array(cv_uids)[folds == f]) & set(np.array(cv_uids)[folds != f])) for f in range(N_FOLDS))
    assert overlaps == 0, "VERI SIZINTISI TESPIT EDILDI!"
    tree.emit("W2_CV", "LEAKAGE_GUARD", "STRATIFIED_5FOLD", cost_s=0.02, status=f"LEAK_FREE=TRUE | overlaps={overlaps}")

    Y_sup = np.copy(Yw_cv)
    Y_sup[gm_cv] = Yg_cv[gm_cv]
    oof_base = np.zeros((len(cv_uids), len(TARGET_COLS)), dtype=np.float32)
    oof_adv = np.zeros_like(oof_base)
    te_base_f = np.zeros((N_FOLDS, len(test_uids), len(TARGET_COLS)), dtype=np.float32)
    te_adv_f = np.zeros_like(te_base_f)
    te_clusters_last = np.zeros((len(test_uids), len(TARGET_COLS)), dtype=np.int32)
    fold_states = []

    for f in range(N_FOLDS):
        ft0 = time.time()
        vm, tm = folds == f, folds != f
        sc = StandardScaler()
        Xtr_s, Xva_s, Xte_s = sc.fit_transform(X_tr[tm]).astype(np.float32), sc.transform(X_tr[vm]).astype(np.float32), sc.transform(X_te).astype(np.float32)
        conf = np.abs(Y_sup[tm] - 0.5).mean(1) * 2.0
        sw = np.where(gm_cv[tm], float(GOLD_OVERSAMPLE), 0.35 + 0.65 * conf).astype(np.float32)

        nn_h, pva_nn, pva_f, pva_t = train_dualcore_fold(Xtr_s, Y_sup[tm], sw, Xva_s, Y_sup[vm], SEED + f * 17)
        with torch.no_grad():
            to = nn_h(torch.from_numpy(Xte_s))
            pte_nn, pte_f, pte_t = torch.sigmoid(to["logits"]).numpy(), torch.sigmoid(to["fp32"]).numpy(), torch.sigmoid(to["tern"]).numpy()
            tro = nn_h(torch.from_numpy(Xtr_s))
            ptr_nn, ptr_f, ptr_t = torch.sigmoid(tro["logits"]).numpy(), torch.sigmoid(tro["fp32"]).numpy(), torch.sigmoid(tro["tern"]).numpy()

        pva_lr, pte_lr = np.zeros_like(pva_nn), np.zeros_like(pte_nn)
        pva_et, pte_et = np.zeros_like(pva_nn), np.zeros_like(pte_nn)
        for j in range(len(TARGET_COLS)):
            yb = (Y_sup[tm, j] >= 0.5).astype(int)
            if len(np.unique(yb)) < 2:
                c = float(Y_sup[tm, j].mean())
                pva_lr[:, j] = pte_lr[:, j] = pva_et[:, j] = pte_et[:, j] = c
                continue
            lr_m = LogisticRegression(C=0.4, max_iter=300, class_weight="balanced").fit(Xtr_s, yb, sample_weight=sw)
            pva_lr[:, j], pte_lr[:, j] = lr_m.predict_proba(Xva_s)[:, 1], lr_m.predict_proba(Xte_s)[:, 1]
            et_m = ExtraTreesClassifier(n_estimators=60, max_depth=6, min_samples_leaf=3, class_weight="balanced", random_state=SEED + f, n_jobs=1).fit(Xtr_s, yb, sample_weight=sw)
            pva_et[:, j], pte_et[:, j] = et_m.predict_proba(Xva_s)[:, 1], et_m.predict_proba(Xte_s)[:, 1]

        pva_b = 0.45 * pva_nn + 0.30 * pva_et + 0.25 * pva_lr
        pte_b = 0.45 * pte_nn + 0.30 * pte_et + 0.25 * pte_lr
        pva_adv, _, pte_adv, te_clusters_last = fit_apply_v56_advisor(
            ptr_nn, ptr_f, ptr_t, (Y_sup[tm] >= 0.5).astype(int),
            pva_b, np.maximum.reduce([pva_f, pva_lr, pva_b]), np.minimum.reduce([pva_t, pva_et, pva_b]), pc_cv[vm],
            pte_b, np.maximum.reduce([pte_f, pte_lr, pte_b]), np.minimum.reduce([pte_t, pte_et, pte_b]), pcov_te,
        )
        oof_base[vm], oof_adv[vm] = pva_b, pva_adv
        te_base_f[f], te_adv_f[f] = pte_b, pte_adv
        vg = vm & gm_cv
        fg = compute_clinical_metrics(Yg_cv[vg], oof_adv[vg])["macro_roc_auc"] if vg.sum() >= 4 else float("nan")
        fw = compute_clinical_metrics((Yw_cv[vm] >= 0.5).astype(int), oof_adv[vm])["macro_roc_auc"]
        tree.emit("W2_CV", f"FOLD_{f+1}_OF_{N_FOLDS}", "DUALCORE_ET_LR_V56", gold_auc=fg, weak_auc=fw, cost_s=time.time() - ft0, status="OOF_LOCKED")
        fold_states.append({"fold": f, "nn_state": {k: v.cpu() for k, v in nn_h.state_dict().items()}})

    # Nested OOF Temperature Scaling + V56 Monotonik Geri-Alma Korumasi
    oof_cal, ks, bs = np.copy(oof_adv), [], []
    for f in range(N_FOLDS):
        trg = (folds != f) & gm_cv
        if trg.sum() >= 10:
            k_f, b_f = fit_temperature(oof_adv[trg], Yg_cv[trg])
            oof_cal[folds == f] = expit(k_f * logit(np.clip(oof_adv[folds == f], 1e-4, 1 - 1e-4)) + b_f)
            ks.append(k_f)
            bs.append(b_f)
    mk, mb = (float(np.mean(ks)), float(np.mean(bs))) if ks else (1.0, 0.0)
    m_base = compute_clinical_metrics(Yg_cv[gm_cv], oof_base[gm_cv])
    m_adv = compute_clinical_metrics(Yg_cv[gm_cv], oof_cal[gm_cv])
    m_weak = compute_clinical_metrics((Yw_cv[~gm_cv] >= 0.5).astype(int), oof_cal[~gm_cv])

    if m_adv["macro_roc_auc"] < m_base["macro_roc_auc"] - 1e-4:
        final_te = te_base_f.mean(0)
        final_gold_m, guard = m_base, "ROLLBACK_TO_BASE"
    else:
        final_te = expit(mk * logit(np.clip(te_adv_f.mean(0), 1e-4, 1 - 1e-4)) + mb)
        final_gold_m, guard = m_adv, "ADVISOR_CONFIRMED"
    tree.emit("W2_CV", "FINAL_VERDICT", guard, gold_auc=final_gold_m["macro_roc_auc"], weak_auc=m_weak["macro_roc_auc"], cost_s=time.time() - t0, status=f"MacroF1={final_gold_m['macro_f1']} | Temp=({mk:.2f},{mb:.2f})")

    # Gercek MR uzerinde Grad-CAM XAI + Ajan 2 Klinik Triyaj
    sample_sl = discover_slices(data_dir / "test_series" / test_uids[0], max_slices=3) if test_uids else []
    if sample_sl:
        sraw, smeta = read_medical_slice(sample_sl[len(sample_sl) // 2])
        srgb, schw = preprocess_mri_biophysical(sraw, IMAGE_SIZE, smeta["laterality"], smeta["plane"])
    else:
        srgb = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
        schw = np.zeros((3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    cam_info = compute_gradcam_overlay(cv_net, schw, srgb, class_idx=7, save_path=out_dir / "gradcam_sanity_check.png")
    triage_list = [run_triage_agent(u, final_te[i], te_clusters_last[i], cam_info["sanity_status"]) for i, u in enumerate(test_uids)]
    (out_dir / "w13_clinical_triage_reports.json").write_text(json.dumps(triage_list, ensure_ascii=False, indent=2), encoding="utf-8")
    tree.emit("W3_AGENT", "XAI_AND_TRIAGE", cam_info["sanity_status"], cost_s=0.3, status=f"Focus={cam_info['center_focus_score']} | HITL={sum(t['human_in_the_loop'] for t in triage_list)}/{len(triage_list)}")

    # Kaggle submission.csv + Deploy Vault + Tek Sayfa HTML Raporu
    sub = pd.DataFrame(np.clip(final_te, 1e-5, 1 - 1e-5), columns=TARGET_COLS)
    sub.insert(0, "StudyInstanceUID", test_uids)
    sub_path = out_dir / "submission.csv"
    sub.to_csv(sub_path, index=False)
    if IS_KAGGLE:
        sub.to_csv("submission.csv", index=False)
    sub_ok = (list(sub.columns) == ["StudyInstanceUID"] + TARGET_COLS) and (not sub[TARGET_COLS].isna().any().any())

    torch.save({"version": "W13-Master", "cv_backbone_state": cv_net.state_dict(), "fold_states": fold_states, "temperature": (mk, mb)}, out_dir / "w13_deploy_vault.pt")

    rows_html = "".join(
        f"<tr><td><b>{c}</b></td><td>{final_gold_m['per_class'][c]['roc_auc']}</td><td>{final_gold_m['per_class'][c]['f1']}</td><td>{final_gold_m['per_class'][c]['recall']}</td><td>{final_gold_m['per_class'][c]['log_loss']}</td></tr>"
        for c in TARGET_COLS
    )
    html = f"""<!doctype html><html lang="tr"><head><meta charset="utf-8"><title>W13 RSNA CV + Ajan Raporu</title>
<style>body{{font-family:Segoe UI,sans-serif;background:#0f172a;color:#e2e8f0;padding:24px;max-width:960px;margin:auto}}
table{{width:100%;border-collapse:collapse;margin-top:14px}}th,td{{padding:8px;border-bottom:1px solid #334155;text-align:left}}
.kpi{{display:inline-block;background:#1e293b;padding:12px 18px;border-radius:8px;margin:6px}}</style></head>
<body><h1>RSNA Knee W13 — Sızıntısız 5-Fold CV + Grad-CAM + Çoklu Ajan Raporu</h1>
<p>Mod: <b>{mode_txt}</b> | Sızıntı: <b>0 (LEAK-FREE)</b> | Submission Geçerli: <b>{sub_ok}</b></p>
<div class="kpi">5-Fold Gold-AUC: <b>{final_gold_m['macro_roc_auc']}</b></div>
<div class="kpi">Weak-AUC: <b>{m_weak['macro_roc_auc']}</b></div>
<div class="kpi">Macro-F1: <b>{final_gold_m['macro_f1']}</b></div>
<div class="kpi">Rapor Ajanı OOF AUC: <b>{agent_sum['local_agent_oof_gold_auc']}</b></div>
<div class="kpi">Grad-CAM: <b>{cam_info['sanity_status']} ({cam_info['center_focus_score']})</b></div>
<table><thead><tr><th>Patoloji</th><th>Gold ROC-AUC</th><th>F1</th><th>Recall</th><th>Log-Loss</th></tr></thead><tbody>{rows_html}</tbody></table>
</body></html>"""
    (out_dir / "W13_CV_Agent_Report.html").write_text(html, encoding="utf-8")

    tree.emit("W4_DEPLOY", "MASTER_COMPLETE", "SUBMISSION_VAULT_HTML", gold_auc=final_gold_m["macro_roc_auc"], weak_auc=m_weak["macro_roc_auc"], cost_s=time.time() - t0, status=f"SUB_OK={sub_ok} | Path={sub_path}")
    if HAS_IPYTHON:
        display(Markdown(f"### W13 Master Tamamlandi — 5-Fold Gold-AUC: **{final_gold_m['macro_roc_auc']}** | Sızıntı: **0** | `submission.csv`: **{sub_ok}**"))
    return {"gold_auc": final_gold_m["macro_roc_auc"], "weak_auc": m_weak["macro_roc_auc"], "sub_ok": sub_ok, "sub_path": str(sub_path)}


if __name__ == "__main__":
    run_w13_kaggle_master()

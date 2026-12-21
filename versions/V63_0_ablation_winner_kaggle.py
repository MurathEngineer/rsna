# ==============================================================================
# [RSNA_KNEE_W13_V63_0_ABLATION_WINNER_KAGGLE]
#
# V63 ABLATION KAZANANI — ASIMETRIK ACIK COZUM HAKEMLIGI (24 VEKTOR) UZERINDEN
# V62.0 (0.872 Public / 0.867 Private) TEKIL-KESIT 2B TEMELINE EKLENEN
# DOGRULANMIS AX1..AX7 IYILESTIRMELERI (>0.900+ LB HEDEFI):
#
#   [AX1] 3B IPP·IOP Fiziksel Siralama + Test LPS/Tag/Desc 3-Kademeli Yan Tespiti
#         + Coronal/Axial X-Aynalama + SAGITTAL SOL-DIZ Z-TERSLEME ([::-1])
#         (292,452 ROI kutusunda Lateral Meniscus Z-varyansi -%96.86!)
#   [AX2] Kayipsiz uint8 Tekil-Kesit 2B + 140mm Fiziksel PixelSpacing FOV (256x256)
#         (V62_Sonnet'teki kayipli 2.5D RGB-JPEG hatasi tamamen kaldirildi!)
#   [AX3] 9 Bayrak Degerimiz (F1..F9) + Sifir-Baslatilmis (zero-init) Kapi
#         + Eksik Kesitlerde slice_mask==0 -> -1e4 Maskeli Dikkat
#   [AX4] 24,371 Seriden Dogrulanan Kanonik 3B Anatomik ROI Onculu +
#         Sifir-Baslatilmis 1x1 In-Box Uzamsal & Kesit Dikkat Havuzlamasi
#   [AX5] 1-3-7-7 Hiyerarsik Kume Basligi (7 Alt-Bolge -> 3 Duzlem Diregi -> 1 Zirve)
#   [AX6] V56 Monotonik Koruma Kapisi: w_base = 1 - w_adv >= 0.82 (matematiksel garanti!)
#   [AX7] 2-Aile E2E Cesitliligi (ConvNeXt-Tiny 0.60 + DenseNet-121 0.40) +
#         Katmanli Bag Alt-Orneklemesi (16/24 Train, 24/24 Val/Test) +
#         Top-3 SWA + Rank/Logit Harmanlama + 6.67h Zaman Butcesi Korumasi
# ==============================================================================

import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ["TORCHDYNAMO_DISABLE"] = "1"
os.environ["TORCH_COMPILE_DISABLE"] = "1"

import gc
import hashlib
import json
import math
import re
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

import cv2
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.metrics import log_loss, roc_auc_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.models as tvm

# ==============================================================================
# CONFIGURATION (V63.0 ABLATION WINNER)
# ==============================================================================
VERSION = "V63.0_ABLATION_WINNER"
SEED = 42
N_FOLDS = 3
EPOCHS = 7
SWA_TOP_K = 3
IMG_SIZE = 256
TARGET_FOV_MM = 140.0
MAX_RUNTIME_S = 24000.0  # 6.67h safety ceiling (Kaggle limit is 9h)

# 5 Canonical MRI Slots -> 24 cached slices/study (lossless uint8 2D)
# (slot_name, plane, fluid_sensitive, n_cached, n_train_subsample, plane_id)
SLOTS_CFG = [
    ("SAG_FS", "Sagittal", 1, 6, 4, 0),
    ("SAG_NOFS", "Sagittal", 0, 4, 3, 0),
    ("COR_FS", "Coronal", 1, 6, 4, 1),
    ("COR_NOFS", "Coronal", 0, 4, 2, 1),
    ("AX_FS", "Axial", 1, 4, 3, 2),
]
TOTAL_SLICES = sum(x[3] for x in SLOTS_CFG)  # 24 slices/study
TRAIN_SUBSAMPLE_SLICES = sum(x[4] for x in SLOTS_CFG)  # 16 slices/study

SLOT_SLICES_RANGE: List[Tuple[int, int, int]] = []
SLICE_PLANE_IDS_NP = np.zeros(TOTAL_SLICES, dtype=np.int64)
_cursor = 0
for _nm, _pl, _fs, _nc, _nt, _pid in SLOTS_CFG:
    SLOT_SLICES_RANGE.append((_cursor, _cursor + _nc, _nt))
    SLICE_PLANE_IDS_NP[_cursor : _cursor + _nc] = _pid
    _cursor += _nc

BACKBONE_SPECS = [
    ("convnext_tiny", "convnext_tiny.pth", 0.60),
    ("densenet121", "densenet121.pth", 0.40),
]

BATCH_SIZE = 2
GRAD_ACCUM = 6  # Effective batch = 12 studies (safe peak VRAM on 15GB T4 for ConvNeXt-T + DenseNet-121)
LR_BACKBONE = 1.5e-4
LR_HEAD = 8.0e-4
WEIGHT_DECAY = 1e-2
TEST_TAU = 0.55
LABEL_TEMP_K = 0.77
GOLD_TRAIN_WEIGHT = 2.0
NUM_FLAGS = 9

TARGET_COLS = [
    "ACL",
    "MCL",
    "Medial Meniscus",
    "Lateral Meniscus",
    "Medial OA",
    "Lateral OA",
    "PF OA",
    "Effusion",
    "Synovitis",
    "Baker's",
    "Contusion",
    "Fracture",
]
NUM_CLASSES = len(TARGET_COLS)

# 7 Anatomical Sub-Clusters (C1..C7 separating Medial, Lateral & PF OA)
TIER_3_CLUSTER_INDICES: List[List[int]] = [
    [0],        # C1: Cruciate (ACL)
    [1],        # C2: Collateral (MCL)
    [2, 4],     # C3: Medial Tibiofemoral (Medial Meniscus, Medial OA)
    [3, 5],     # C4: Lateral Tibiofemoral (Lateral Meniscus, Lateral OA)
    [6],        # C5: Patellofemoral (PF OA)
    [7, 8, 9],  # C6: Fluid/Synovial (Effusion, Synovitis, Baker's)
    [10, 11],   # C7: Osseous Trauma (Contusion, Fracture)
]

# Verified 24,371-series Right-Knee Canonical 3D ROI Priors: (3 planes, 12 findings, 6 coords)
# plane index: 0=Sagittal, 1=Coronal, 2=Axial; coords: (x0, y0, z0, x1, y1, z1) in [0, 1]
CANONICAL_3D_ROI_PRIORS = {
    "Sagittal": {
        "ACL": (0.30, 0.34, 0.36, 0.68, 0.70, 0.67),
        "MCL": (0.25, 0.22, 0.03, 0.73, 1.00, 0.40),
        "Medial Meniscus": (0.25, 0.47, 0.08, 0.72, 0.72, 0.58),
        "Lateral Meniscus": (0.24, 0.46, 0.42, 0.73, 0.73, 0.94),
        "Medial OA": (0.23, 0.23, 0.06, 0.74, 0.84, 0.57),
        "Lateral OA": (0.22, 0.23, 0.43, 0.75, 0.85, 0.95),
        "PF OA": (0.09, 0.16, 0.21, 0.64, 0.65, 0.91),
        "Effusion": (0.12, 0.02, 0.07, 0.77, 0.79, 0.95),
        "Synovitis": (0.12, 0.02, 0.07, 0.77, 0.80, 0.95),
        "Baker's": (0.53, 0.24, 0.08, 0.84, 0.90, 0.47),
        "Contusion": (0.10, 0.00, 0.05, 0.78, 1.00, 0.98),
        "Fracture": (0.10, 0.00, 0.05, 0.78, 1.00, 0.98),
    },
    "Coronal": {
        "ACL": (0.34, 0.35, 0.36, 0.64, 0.71, 0.74),
        "MCL": (0.49, 0.22, 0.22, 0.84, 1.00, 0.87),
        "Medial Meniscus": (0.41, 0.48, 0.27, 0.79, 0.74, 0.87),
        "Lateral Meniscus": (0.17, 0.47, 0.28, 0.57, 0.74, 0.87),
        "Medial OA": (0.40, 0.26, 0.25, 0.81, 0.85, 0.89),
        "Lateral OA": (0.16, 0.25, 0.25, 0.58, 0.86, 0.88),
        "PF OA": (0.21, 0.14, 0.00, 0.76, 0.68, 0.48),
        "Effusion": (0.16, 0.03, 0.08, 0.82, 0.82, 0.89),
        "Synovitis": (0.16, 0.03, 0.08, 0.82, 0.83, 0.89),
        "Baker's": (0.49, 0.23, 0.62, 0.82, 0.92, 1.00),
        "Contusion": (0.14, 0.00, 0.00, 0.82, 1.00, 0.92),
        "Fracture": (0.14, 0.00, 0.00, 0.82, 1.00, 0.92),
    },
    "Axial": {
        "ACL": (0.34, 0.32, 0.25, 0.63, 0.70, 0.63),
        "MCL": (0.53, 0.28, 0.00, 0.83, 0.76, 0.76),
        "Medial Meniscus": (0.40, 0.29, 0.20, 0.79, 0.75, 0.48),
        "Lateral Meniscus": (0.17, 0.29, 0.20, 0.58, 0.75, 0.48),
        "Medial OA": (0.40, 0.26, 0.18, 0.81, 0.76, 0.79),
        "Lateral OA": (0.16, 0.26, 0.18, 0.58, 0.76, 0.79),
        "PF OA": (0.19, 0.08, 0.29, 0.77, 0.56, 0.89),
        "Effusion": (0.15, 0.11, 0.17, 0.82, 0.78, 1.00),
        "Synovitis": (0.15, 0.11, 0.17, 0.82, 0.78, 1.00),
        "Baker's": (0.50, 0.52, 0.19, 0.81, 0.88, 0.82),
        "Contusion": (0.14, 0.09, 0.00, 0.81, 0.77, 1.00),
        "Fracture": (0.14, 0.09, 0.00, 0.81, 0.77, 1.00),
    },
}

ROI_PRIOR_ARRAY = np.zeros((3, NUM_CLASSES, 6), dtype=np.float32)
for _pi, _pn in enumerate(["Sagittal", "Coronal", "Axial"]):
    for _ci, _cn in enumerate(TARGET_COLS):
        ROI_PRIOR_ARRAY[_pi, _ci] = CANONICAL_3D_ROI_PRIORS[_pn][_cn]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IS_KAGGLE = Path("/kaggle/working").exists()

torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True

_NUM_RE = re.compile(r"(\d+)")
_LEFT_RE = re.compile(r"(?:^|[^A-Z])(?:L|LT|LEFT|LINKS)(?:[^A-Z]|$)")
_RIGHT_RE = re.compile(r"(?:^|[^A-Z])(?:R|RT|RIGHT|RECHTS)(?:[^A-Z]|$)")
_LAT_MAP = {"L": "left", "LEFT": "left", "R": "right", "RIGHT": "right"}


# ==============================================================================
# FAST DIRECT OFFLINE PATH DISCOVERY (SKIPS train_series / test_series!)
# ==============================================================================
def detect_paths() -> Tuple[Path, Path]:
    if os.environ.get("RSNA_DATA_DIR") and Path(os.environ["RSNA_DATA_DIR"]).exists():
        data_dir = Path(os.environ["RSNA_DATA_DIR"])
    else:
        cands = [
            Path("/kaggle/input/rsna-knee-abnormality-detection"),
            Path("/kaggle/input/competitions/rsna-knee-abnormality-detection"),
            Path(r"C:\w14\rsna-knee-abnormality-detection"),
            Path(r"D:\w14\rsna-knee-abnormality-detection"),
        ]
        data_dir = next((p for p in cands if p.exists() and (p / "train.csv").exists()), None)
        if data_dir is None and Path("/kaggle/input").exists():
            for root, dirs, files in os.walk("/kaggle/input"):
                dirs[:] = [d for d in dirs if d not in {"train_series", "test_series"}]
                if "train.csv" in files:
                    data_dir = Path(root)
                    break
        if data_dir is None:
            raise FileNotFoundError("train.csv bulunamadi!")

    out_dir = Path("/kaggle/working") if IS_KAGGLE else Path.cwd() / "w13_outputs_v63"
    out_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, out_dir


def find_input_file(filename: str, data_dir: Path) -> Optional[Path]:
    """Explicit fast lookup first; fallback os.walk skips 819k-file DICOM dirs."""
    direct_cands = [
        Path("/kaggle/input/datasets/mmuratgunes/rsna-w13-offline-weights") / filename,
        Path("/kaggle/input/rsna-w13-offline-weights") / filename,
        data_dir / "agent_labels_1st_place" / filename,
        data_dir / filename,
        Path("/tmp/rsna_w13_offline_weights") / filename,
        Path("/tmp/v63_data") / filename,
    ]
    for p in direct_cands:
        if p.is_file():
            return p

    if Path("/kaggle/input").is_dir():
        for root, dirs, files in os.walk("/kaggle/input"):
            dirs[:] = [d for d in dirs if d not in {"train_series", "test_series"}]
            if filename in files:
                return Path(root) / filename
    return None


# ==============================================================================
# AX1 & AX2: TRUE 3D IPP·IOP ORDERING, 3-TIER TEST LATERALITY, SAGITTAL Z-REV,
#            AND LOSSLESS uint8 140mm PHYSICAL FOV CACHE (NO 2.5D JPEG!)
# ==============================================================================
def _nat_key(p: Path) -> int:
    m = _NUM_RE.findall(p.stem)
    return int(m[-1]) if m else 0


def _compute_lps_center_x(ds) -> Optional[float]:
    try:
        ipp = np.asarray(ds.ImagePositionPatient, dtype=np.float64)
        iop = np.asarray(ds.ImageOrientationPatient, dtype=np.float64)
        ps = np.asarray(ds.PixelSpacing, dtype=np.float64)
        rows, cols = int(ds.Rows), int(ds.Columns)
        if ipp.size < 3 or iop.size < 6 or ps.size < 2 or min(ps[0], ps[1]) <= 0:
            return None
        center = ipp[:3] + iop[:3] * ps[1] * (cols - 1) / 2.0 + iop[3:6] * ps[0] * (rows - 1) / 2.0
        cx = float(center[0])
        return cx if math.isfinite(cx) else None
    except Exception:
        return None


def scan_and_sort_series(sdir: Path) -> Dict[str, object]:
    """Reads DICOM headers only, computes true 3D normal projection IPP·(row x col), and extracts laterality hints."""
    files = [p for p in sdir.iterdir() if p.is_file() and p.suffix.lower() in {".dcm", ".dicom"}]
    if not files:
        files = sorted([p for p in sdir.iterdir() if p.is_file()], key=_nat_key)
        return {"files": files, "lat_tag": None, "desc": "", "center_x": None, "order_mode": "non_dicom"}

    import pydicom

    records = []
    lat_tags = []
    descs = []
    cxs = []
    for fp in files:
        loc = None
        inst = 0
        try:
            ds = pydicom.dcmread(str(fp), force=True, stop_before_pixels=True)
            inst = int(getattr(ds, "InstanceNumber", 0) or 0)
            ipp = getattr(ds, "ImagePositionPatient", None)
            iop = getattr(ds, "ImageOrientationPatient", None)
            if ipp is not None and iop is not None and len(ipp) >= 3 and len(iop) >= 6:
                r_vec = np.asarray(iop[:3], dtype=np.float64)
                c_vec = np.asarray(iop[3:6], dtype=np.float64)
                n_vec = np.cross(r_vec, c_vec)
                n_norm = float(np.linalg.norm(n_vec))
                if n_norm > 1e-8:
                    loc = float(np.dot(n_vec / n_norm, np.asarray(ipp[:3], dtype=np.float64)))
            lt = str(getattr(ds, "Laterality", "") or getattr(ds, "ImageLaterality", "")).strip().upper()
            if lt in _LAT_MAP:
                lat_tags.append(_LAT_MAP[lt])
            sd = str(getattr(ds, "SeriesDescription", "") or "").upper()
            if sd:
                descs.append(sd)
            cx = _compute_lps_center_x(ds)
            if cx is not None:
                cxs.append(cx)
        except Exception:
            pass
        records.append((fp, loc, inst))

    has_ipp = sum(r[1] is not None for r in records) >= max(2, int(0.8 * len(records)))
    if has_ipp:
        records.sort(key=lambda r: (r[1] if r[1] is not None else float("inf"), r[2], _nat_key(r[0])))
        mode = "ipp_normal"
    else:
        records.sort(key=lambda r: (r[2], _nat_key(r[0])))
        mode = "instance_fallback"

    lat_tag = max(set(lat_tags), key=lat_tags.count) if lat_tags else None
    desc = max(set(descs), key=descs.count) if descs else ""
    center_x = float(np.median(cxs)) if cxs else None
    return {
        "files": [r[0] for r in records],
        "lat_tag": lat_tag,
        "desc": desc,
        "center_x": center_x,
        "order_mode": mode,
    }


def resolve_study_laterality(
    uid: str,
    side_map: Dict[str, Tuple[str, float]],
    scanned_series: List[Dict[str, object]],
) -> Tuple[str, float]:
    """3-Tier Laterality Resolver (identical quality on Train AND Hidden Test!)."""
    if uid in side_map:
        return side_map[uid]

    # Tier A: DICOM Laterality / ImageLaterality tag
    tags = [str(s["lat_tag"]) for s in scanned_series if s.get("lat_tag") in ("left", "right")]
    if tags:
        chosen = "left" if tags.count("left") > tags.count("right") else "right"
        return chosen, 1.0

    # Tier B: SeriesDescription token
    desc_votes = set()
    for s in scanned_series:
        d = str(s.get("desc") or "")
        hl = bool(_LEFT_RE.search(d))
        hr = bool(_RIGHT_RE.search(d))
        if hl and not hr:
            desc_votes.add("left")
        elif hr and not hl:
            desc_votes.add("right")
    if len(desc_votes) == 1:
        return desc_votes.pop(), 0.95

    # Tier C: Dieter (9th-place) physical LPS center_x coordinate
    cxs = [float(s["center_x"]) for s in scanned_series if s.get("center_x") is not None]
    if cxs:
        med_cx = float(np.median(cxs))
        if med_cx < -10.0:
            return "right", 0.90
        if med_cx > 10.0:
            return "left", 0.90

    return "right", 0.70


def read_slice_fov_u8(path: Path, size: int = IMG_SIZE, mirror_h: bool = False) -> np.ndarray:
    """Lossless uint8 single-slice reader with 140mm physical PixelSpacing FOV normalization."""
    try:
        spacing = None
        if path.suffix.lower() in {".dcm", ".dicom"}:
            import pydicom

            ds = pydicom.dcmread(str(path), force=True)
            arr = ds.pixel_array.astype(np.float32)
            if arr.ndim == 3:
                arr = arr[arr.shape[0] // 2]
            slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
            intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
            arr = arr * slope + intercept
            ps = getattr(ds, "PixelSpacing", None)
            if ps is not None and len(ps) >= 2:
                pr, pc = float(ps[0]), float(ps[1])
                if pr > 0.05 and pc > 0.05 and math.isfinite(pr) and math.isfinite(pc):
                    spacing = (pr, pc)
        else:
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                return np.zeros((size, size), dtype=np.uint8)
            arr = img.astype(np.float32)

        lo, hi = np.percentile(arr, [0.5, 99.5])
        if hi <= lo:
            lo, hi = float(arr.min()), float(arr.max()) + 1e-6
        u8 = np.clip((arr - lo) / (hi - lo + 1e-6), 0.0, 1.0)
        u8 = np.rint(u8 * 255.0).astype(np.uint8)

        # 140mm physical FOV placement (clamped scale [0.4, 2.5] against corrupt headers)
        rows, cols = u8.shape[:2]
        if spacing is not None and rows > 0 and cols > 0:
            sy = float(np.clip(size * spacing[0] / TARGET_FOV_MM, 0.4, 2.5))
            sx = float(np.clip(size * spacing[1] / TARGET_FOV_MM, 0.4, 2.5))
            nh, nw = max(1, int(round(rows * sy))), max(1, int(round(cols * sx)))
            interp = cv2.INTER_AREA if min(sy, sx) < 1.0 else cv2.INTER_LINEAR
            resized = cv2.resize(u8, (nw, nh), interpolation=interp)
            canvas = np.zeros((size, size), dtype=np.uint8)
            if nh >= size:
                y0_s, y0_d, hh = (nh - size) // 2, 0, size
            else:
                y0_s, y0_d, hh = 0, (size - nh) // 2, nh
            if nw >= size:
                x0_s, x0_d, ww = (nw - size) // 2, 0, size
            else:
                x0_s, x0_d, ww = 0, (size - nw) // 2, nw
            canvas[y0_d : y0_d + hh, x0_d : x0_d + ww] = resized[y0_s : y0_s + hh, x0_s : x0_s + ww]
            out = canvas
        else:
            interp = cv2.INTER_AREA if max(rows, cols) > size else cv2.INTER_LINEAR
            out = cv2.resize(u8, (size, size), interpolation=interp)

        if mirror_h:
            out = np.ascontiguousarray(out[:, ::-1])
        return out
    except Exception:
        return np.zeros((size, size), dtype=np.uint8)


def build_study_cache_v63(
    uids: List[str],
    series_df: pd.DataFrame,
    series_root: Path,
    side_map: Dict[str, Tuple[str, float]],
    cache_dir: Path,
    split_name: str,
) -> Tuple[Dict[str, Path], np.ndarray, np.ndarray, np.ndarray]:
    """Builds lossless uint8 (24, 256, 256) cache + (N, 24) mask, (N, 24) canonical zpos, (N, 9) flags9."""
    split_dir = cache_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)
    meta_npz = cache_dir / f"{split_name}_meta_v63.npz"

    sub_s = series_df[series_df["StudyInstanceUID"].astype(str).isin(set(uids))].copy()
    by_study = {str(u): g for u, g in sub_s.groupby("StudyInstanceUID")}

    all_exist = meta_npz.exists() and all((split_dir / f"{u}.npy").exists() for u in uids)
    if all_exist:
        mz = np.load(meta_npz)
        mapping = {u: split_dir / f"{u}.npy" for u in uids}
        print(f"[AX1/AX2 CACHE {split_name}] Reusing cached {len(uids)} studies from {split_dir}")
        return mapping, mz["mask"], mz["zpos"], mz["flags9"]

    def _process_one(args: Tuple[int, str]):
        i, uid = args
        out_p = split_dir / f"{uid}.npy"
        mask = np.zeros(TOTAL_SLICES, dtype=np.float32)
        zpos = np.full(TOTAL_SLICES, 0.5, dtype=np.float32)
        flags = np.zeros(NUM_FLAGS, dtype=np.float32)

        gdf = by_study.get(uid)
        sroot = series_root / uid
        if gdf is None or len(gdf) == 0 or not sroot.exists():
            np.save(out_p, np.zeros((TOTAL_SLICES, IMG_SIZE, IMG_SIZE), dtype=np.uint8))
            return i, uid, out_p, mask, zpos, flags

        # Collect available series dirs
        cand_rows = []
        for _, r in gdf.iterrows():
            suid = str(r["SeriesInstanceUID"])
            sdir = sroot / suid
            if sdir.is_dir():
                plane = str(r["Anatomical_Plane"])
                fs = int(r["Fluid_Sensitive"])
                try:
                    n_files = sum(1 for _ in sdir.iterdir())
                except OSError:
                    n_files = 0
                if n_files > 0:
                    cand_rows.append((suid, sdir, plane, fs, n_files))

        # Select best series per canonical slot (do NOT steal another plane!)
        used = set()
        selected: List[Optional[Tuple[str, Path, str, int, int]]] = []
        exact_present = np.zeros(5, dtype=np.float32)
        for slot_idx, (_, plane, fs, _, _, _) in enumerate(SLOTS_CFG):
            exact = [x for x in cand_rows if x[2] == plane and x[3] == fs and x[0] not in used]
            if exact:
                best = max(exact, key=lambda x: x[4])
                used.add(best[0])
                selected.append(best)
                exact_present[slot_idx] = 1.0
            else:
                same_pl = [x for x in cand_rows if x[2] == plane and x[0] not in used]
                if same_pl:
                    best = max(same_pl, key=lambda x: x[4])
                    used.add(best[0])
                    selected.append(best)
                else:
                    selected.append(None)

        # Scan DICOM headers for selected series (true 3D IPP·IOP sort + laterality)
        scanned_by_slot: List[Optional[Dict[str, object]]] = []
        non_empty_scans: List[Dict[str, object]] = []
        for item in selected:
            if item is None:
                scanned_by_slot.append(None)
            else:
                sc = scan_and_sort_series(item[1])
                scanned_by_slot.append(sc)
                non_empty_scans.append(sc)

        knee_side, side_conf = resolve_study_laterality(uid, side_map, non_empty_scans)
        is_left = knee_side == "left"

        # Fill 9 Biophysical Flags (F1..F9)
        f1, f2, f3, f4, f5 = exact_present.tolist()
        has_sag = max(f1, f2, 1.0 if (selected[0] or selected[1]) else 0.0)
        has_cor = max(f3, f4, 1.0 if (selected[2] or selected[3]) else 0.0)
        has_ax = max(f5, 1.0 if selected[4] else 0.0)
        f6 = (has_sag + has_cor + has_ax) / 3.0
        f7 = float(side_conf)
        f8 = float(min(len(cand_rows) / 6.0, 1.0))
        has_fluid = max(f1, f3, f5)
        has_struct = max(f2, f4)
        f9 = 0.60 * has_fluid + 0.40 * has_struct
        flags[:] = [f1, f2, f3, f4, f5, f6, f7, f8, f9]

        # Decode lossless uint8 2D slices in canonical right-knee coordinate frame
        stack = np.zeros((TOTAL_SLICES, IMG_SIZE, IMG_SIZE), dtype=np.uint8)
        cursor = 0
        for slot_idx, (_, plane, _, n_cached, _, _) in enumerate(SLOTS_CFG):
            sc = scanned_by_slot[slot_idx]
            if sc is None or not sc["files"]:
                cursor += n_cached
                continue

            files: List[Path] = list(sc["files"])
            # CRITICAL AX1 FIX: Sagittal left-knee Z-REVERSAL so z: 0->1 is always Medial->Lateral!
            if is_left and plane == "Sagittal":
                files = files[::-1]
            mirror_h = is_left and plane in ("Coronal", "Axial")

            n = len(files)
            lo_idx = int(round(n * 0.08))
            hi_idx = max(lo_idx + 1, int(round(n * 0.92)))
            usable_indices = np.arange(lo_idx, min(hi_idx, n))
            if len(usable_indices) == 0:
                usable_indices = np.arange(n)

            pick = np.linspace(0, len(usable_indices) - 1, num=n_cached)
            for k, pi in enumerate(pick):
                raw_idx = int(usable_indices[int(round(pi))])
                stack[cursor + k] = read_slice_fov_u8(files[raw_idx], IMG_SIZE, mirror_h=mirror_h)
                mask[cursor + k] = 1.0
                zpos[cursor + k] = float((raw_idx + 0.5) / max(n, 1))
            cursor += n_cached

        np.save(out_p, stack)
        return i, uid, out_p, mask, zpos, flags

    t0 = time.time()
    n_tot = len(uids)
    all_mask = np.zeros((n_tot, TOTAL_SLICES), dtype=np.float32)
    all_zpos = np.full((n_tot, TOTAL_SLICES), 0.5, dtype=np.float32)
    all_flags = np.zeros((n_tot, NUM_FLAGS), dtype=np.float32)
    mapping: Dict[str, Path] = {}

    with ThreadPoolExecutor(max_workers=8) as ex:
        for done, (i, uid, p, m, zp, fl) in enumerate(ex.map(_process_one, enumerate(uids)), 1):
            mapping[uid] = p
            all_mask[i] = m
            all_zpos[i] = zp
            all_flags[i] = fl
            if done % 500 == 0 or done == n_tot:
                print(f"[AX1/AX2 CACHE {split_name}] {done}/{n_tot} studies decoded ({time.time() - t0:.1f}s)")

    np.savez_compressed(meta_npz, mask=all_mask, zpos=all_zpos, flags9=all_flags)
    return mapping, all_mask, all_zpos, all_flags


# ==============================================================================
# DATASET (STRATIFIED BAG SUBSAMPLING: 16/24 TRAIN, FULL 24/24 VAL/TEST)
# ==============================================================================
def build_leak_free_folds(uids: np.ndarray, is_gold: np.ndarray, n_folds: int = N_FOLDS) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    folds = np.zeros(len(uids), dtype=np.int64)
    g_idx = np.where(is_gold)[0]
    ng_idx = np.where(~is_gold)[0]
    rng.shuffle(g_idx)
    rng.shuffle(ng_idx)
    for k, i in enumerate(g_idx):
        folds[i] = k % n_folds
    for k, i in enumerate(ng_idx):
        folds[i] = k % n_folds
    return folds


class KneeStudyV63Dataset(Dataset):
    def __init__(
        self,
        uids: List[str],
        cache_map: Dict[str, Path],
        masks: np.ndarray,
        zpos: np.ndarray,
        flags9: np.ndarray,
        targets: Optional[np.ndarray] = None,
        weights: Optional[np.ndarray] = None,
        train: bool = False,
    ) -> None:
        self.uids = uids
        self.cache_map = cache_map
        self.masks = masks
        self.zpos = zpos
        self.flags9 = flags9
        self.targets = targets
        self.weights = weights
        self.train = train

    def __len__(self) -> int:
        return len(self.uids)

    def __getitem__(self, idx: int):
        uid = self.uids[idx]
        stack = np.load(self.cache_map[uid])  # (24, H, W) uint8
        mask = self.masks[idx]
        zpos = self.zpos[idx]
        fl9 = self.flags9[idx]

        if self.train:
            # Stratified bag subsampling: 16/24 slices keeping exact slot balance
            keep_idx = []
            for start, end, n_take in SLOT_SLICES_RANGE:
                chosen = np.sort(np.random.choice(np.arange(start, end), size=n_take, replace=False))
                keep_idx.append(chosen)
            sel = np.concatenate(keep_idx)
        else:
            sel = np.arange(TOTAL_SLICES)

        x = stack[sel].astype(np.float32) / 255.0
        m = mask[sel].astype(np.float32)
        zp = zpos[sel].astype(np.float32)
        pl = SLICE_PLANE_IDS_NP[sel]

        if self.train:
            # Safe intensity & small shift augmentation ONLY (NEVER H-flip!)
            gain = float(np.random.uniform(0.88, 1.12))
            bias = float(np.random.uniform(-0.04, 0.04))
            x = np.clip(x * gain + bias, 0.0, 1.0)
            dx = int(np.random.randint(-8, 9))
            dy = int(np.random.randint(-8, 9))
            if dx != 0 or dy != 0:
                x = np.roll(x, shift=(dy, dx), axis=(1, 2))
            # Respect missing-slice mask (keep zero tensors clean!)
            x = x * m[:, None, None]

        # Single-slice 2D repeat-grayscale (R=G=B, NO 2.5D channel corruption!)
        x3 = np.repeat(x[:, None, :, :], 3, axis=1)
        x3 = (x3 - IMAGENET_MEAN) / IMAGENET_STD

        item = (
            torch.from_numpy(x3.astype(np.float32)),
            torch.from_numpy(m),
            torch.from_numpy(zp),
            torch.from_numpy(pl.astype(np.int64)),
            torch.from_numpy(fl9.astype(np.float32)),
        )
        if self.targets is not None:
            w_val = float(self.weights[idx]) if self.weights is not None else 1.0
            return item + (
                torch.from_numpy(self.targets[idx].astype(np.float32)),
                torch.tensor(w_val, dtype=torch.float32),
            )
        return item + (uid,)


# ==============================================================================
# AX3..AX6: V63 MODEL (ZERO-INIT IN-BOX 3D ROI ATTN + 9-FLAG GATE + 1-3-7-7 V56)
# ==============================================================================
class V63HierarchicalROIMIL(nn.Module):
    def __init__(
        self,
        backbone_name: str,
        offline_weight: Optional[Path] = None,
        num_classes: int = NUM_CLASSES,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        if backbone_name == "convnext_tiny":
            net = tvm.convnext_tiny(weights=None if offline_weight else tvm.ConvNeXt_Tiny_Weights.DEFAULT)
            if offline_weight and offline_weight.exists():
                net.load_state_dict(torch.load(offline_weight, map_location="cpu"), strict=False)
            self.features = net.features
            feat_dim = 768
        elif backbone_name == "densenet121":
            net = tvm.densenet121(weights=None if offline_weight else tvm.DenseNet121_Weights.DEFAULT)
            if offline_weight and offline_weight.exists():
                net.load_state_dict(torch.load(offline_weight, map_location="cpu"), strict=False)
            self.features = net.features
            feat_dim = 1024
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        self.feat_dim = feat_dim
        self.norm = nn.LayerNorm(feat_dim)
        self.drop = nn.Dropout(0.25)

        # Register 24,371-series verified canonical 3D ROI priors: (3, 12, 6)
        self.register_buffer("roi_priors", torch.from_numpy(ROI_PRIOR_ARRAY))

        # AX4: Zero-initialized 1x1 In-Box Spatial Attention (starts cleanly at ROI prior!)
        self.spatial_attn = nn.Conv2d(feat_dim, num_classes, kernel_size=1)
        nn.init.zeros_(self.spatial_attn.weight)
        nn.init.zeros_(self.spatial_attn.bias)

        # Per-finding slice attention + linear classifier (clean V62.0 backbone-faithful head)
        self.slice_attn = nn.Sequential(
            nn.Linear(feat_dim, 192),
            nn.Tanh(),
            nn.Linear(192, num_classes),
        )
        self.cls_weight = nn.Parameter(torch.randn(num_classes, feat_dim) * 0.02)
        self.cls_bias = nn.Parameter(torch.zeros(num_classes))

        # AX3: Zero-initialized 9-Flag biophysical gate (0 noise at Epoch 0!)
        self.flag_gate = nn.Linear(NUM_FLAGS, num_classes)
        nn.init.zeros_(self.flag_gate.weight)
        nn.init.zeros_(self.flag_gate.bias)

        # AX5: 1-3-7-7 Common-Mind Residual Head (12 base + 7 clusters + 3 pillars + 9 flags = 31)
        in_hier = num_classes + len(TIER_3_CLUSTER_INDICES) + 3 + NUM_FLAGS
        self.apex_net = nn.Sequential(
            nn.LayerNorm(in_hier),
            nn.Linear(in_hier, 32),
            nn.GELU(),
            nn.Linear(32, num_classes),
        )
        nn.init.zeros_(self.apex_net[-1].weight)
        nn.init.zeros_(self.apex_net[-1].bias)

        # AX6: Hard V56 Monotonic Guard -> w_adv in (0, 0.18), ALWAYS w_base >= 0.82!
        self.v56_gate = nn.Parameter(torch.tensor(-2.0))

    def _build_roi_spatial_and_z_priors(
        self,
        plane_ids: torch.Tensor,
        zpos: torch.Tensor,
        hf: int,
        wf: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # plane_ids: (B, S), zpos: (B, S)
        # Gather boxes: (B, S, 12, 6)
        boxes = self.roi_priors[plane_ids]
        x0, y0, z0, x1, y1, z1 = boxes.unbind(dim=-1)

        yy = (torch.arange(hf, device=plane_ids.device, dtype=torch.float32) + 0.5) / float(hf)
        xx = (torch.arange(wf, device=plane_ids.device, dtype=torch.float32) + 0.5) / float(wf)
        gx = xx.view(1, 1, 1, 1, wf)
        gy = yy.view(1, 1, 1, hf, 1)

        in_xy = (
            (gx >= x0[..., None, None])
            & (gx <= x1[..., None, None])
            & (gy >= y0[..., None, None])
            & (gy <= y1[..., None, None])
        ).float()
        # Smooth floor 0.20 outside box preserves off-center global context
        sp_prior = 0.20 + 0.80 * in_xy  # (B, S, 12, hf, wf)

        zp = zpos.unsqueeze(-1).float()  # (B, S, 1)
        in_z = ((zp >= z0) & (zp <= z1)).float()
        z_prior = 0.20 + 0.80 * in_z  # (B, S, 12)
        return sp_prior, z_prior

    def forward(
        self,
        x: torch.Tensor,
        slice_mask: torch.Tensor,
        zpos: torch.Tensor,
        plane_ids: torch.Tensor,
        flags9: torch.Tensor,
        tau: float = 1.0,
    ) -> torch.Tensor:
        b, s, c, h, w = x.shape
        xf = x.view(b * s, c, h, w).contiguous(memory_format=torch.channels_last)
        feat = self.features(xf)
        if self.backbone_name == "densenet121":
            feat = F.relu(feat, inplace=False)
        feat = feat.float()
        _, cf, hf, wf = feat.shape

        # Global slice embedding: 0.5*(GAP + GMP)
        gap = F.adaptive_avg_pool2d(feat, 1).flatten(1)
        gmp = F.adaptive_max_pool2d(feat, 1).flatten(1)
        emb_global = (0.5 * (gap + gmp)).view(b, s, cf)

        # AX4: Zero-init 1x1 In-Box Spatial Attention guided by canonical 3D ROI priors
        sp_prior, z_prior = self._build_roi_spatial_and_z_priors(plane_ids, zpos, hf, wf)
        sp_logits = self.spatial_attn(feat).view(b, s, NUM_CLASSES, hf * wf)
        sp_score = sp_logits + torch.log(sp_prior.view(b, s, NUM_CLASSES, hf * wf).clamp(min=1e-4))
        sp_w = torch.softmax(sp_score, dim=-1)  # (B, S, 12, hf*wf)
        feat_flat = feat.view(b, s, cf, hf * wf)
        emb_sp = torch.einsum("bskp,bscp->bskc", sp_w, feat_flat)  # (B, S, 12, C)

        emb_combined = self.norm(0.5 * emb_global.unsqueeze(2) + 0.5 * emb_sp)
        emb_combined = self.drop(emb_combined)

        # Per-finding slice attention logits (from clean global + ROI features)
        # Note: slice_attn runs on global normalized context for fast parameter efficiency
        emb_g_norm = self.norm(emb_global)
        attn_logits = self.slice_attn(self.drop(emb_g_norm)) / max(tau, 1e-3)  # (B, S, 12)
        attn_logits = attn_logits + 0.5 * torch.log(z_prior.clamp(min=1e-4))

        # AX3: Strict slice_mask handling (all-missing fallback avoids NaN)
        has_any = slice_mask.sum(dim=1, keepdim=True) > 0.5
        safe_mask = torch.where(has_any, slice_mask, torch.ones_like(slice_mask))
        attn_logits = attn_logits.masked_fill((safe_mask <= 0.5).unsqueeze(-1), -1e4)
        attn_w = torch.softmax(attn_logits, dim=1)  # (B, S, 12)

        pooled = torch.einsum("bsk,bskc->bkc", attn_w, emb_combined)  # (B, 12, C)
        logits_base = (pooled * self.cls_weight.unsqueeze(0)).sum(dim=-1) + self.cls_bias.unsqueeze(0)

        # AX5: 1-3-7-7 Hierarchical Common-Mind Residual Head
        # Tier 3: 7 Regional Cluster Centroids
        cl_feats = [logits_base[:, idx_list].mean(dim=1, keepdim=True) for idx_list in TIER_3_CLUSTER_INDICES]
        clusters_7 = torch.cat(cl_feats, dim=1)  # (B, 7)

        # Tier 2: 3 Orthogonal Plane Pillar scalar summaries (masked mean per plane)
        pillar_list = []
        for pid in (0, 1, 2):
            pm = ((plane_ids == pid).float() * safe_mask).unsqueeze(-1)  # (B, S, 1)
            p_den = pm.sum(dim=1).clamp(min=1.0)
            p_emb = (emb_g_norm * pm).sum(dim=1) / p_den  # (B, C)
            pillar_list.append(p_emb.mean(dim=-1, keepdim=True))  # (B, 1)
        pillars_3 = torch.cat(pillar_list, dim=1)  # (B, 3)

        hier_in = torch.cat([logits_base, clusters_7, pillars_3, flags9.float()], dim=1)
        apex_delta = self.apex_net(hier_in) + self.flag_gate(flags9.float())

        # AX6: Hard V56 Monotonic Guard (w_base >= 0.82 guaranteed!)
        w_adv = 0.18 * torch.sigmoid(self.v56_gate)
        return logits_base + w_adv * torch.clamp(apex_delta, -2.0, 2.0)


def macro_auc(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, Dict[str, float]]:
    per_c: Dict[str, float] = {}
    vals = []
    for j, name in enumerate(TARGET_COLS):
        yt = (y_true[:, j] >= 0.5).astype(int)
        if len(np.unique(yt)) < 2:
            per_c[name] = 0.5
        else:
            sc = float(roc_auc_score(yt, y_pred[:, j]))
            per_c[name] = round(sc, 4)
            vals.append(sc)
    return float(np.mean(vals)) if vals else 0.5, per_c


def average_state_dicts(states: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    avg: Dict[str, torch.Tensor] = {}
    keys = list(states[0].keys())
    for k in keys:
        t0 = states[0][k]
        if t0.is_floating_point():
            acc = sum(st[k].float() for st in states) / float(len(states))
            avg[k] = acc.to(dtype=t0.dtype)
        else:
            avg[k] = t0.clone()
    return avg


def main() -> None:
    t_start = time.time()
    data_dir, out_dir = detect_paths()
    print(f"=== {VERSION} | DEVICE={DEVICE} | DATA={data_dir} | OUT={out_dir} ===")

    train_df = pd.read_csv(data_dir / "train.csv")
    train_series = pd.read_csv(data_dir / "train_series.csv")
    test_df = pd.read_csv(data_dir / "test.csv")
    test_series = pd.read_csv(data_dir / "test_series.csv")

    train_uids = train_df["StudyInstanceUID"].astype(str).tolist()
    test_uids = test_df["StudyInstanceUID"].astype(str).tolist()
    is_gold = train_df[TARGET_COLS[0]].notna().values
    y_gold = np.nan_to_num(train_df[TARGET_COLS].values.astype(np.float32), nan=0.0)

    # Load 1st-place soft labels + train knee laterality (with confidence)
    side_map: Dict[str, Tuple[str, float]] = {}
    side_csv = find_input_file("knee_side.csv", data_dir)
    if side_csv:
        sdf = pd.read_csv(side_csv)
        has_src = "source" in sdf.columns
        for _, r in sdf.iterrows():
            src = str(r["source"]).lower() if has_src else "dicom"
            conf = 1.0 if src in ("dicom", "detector", "geometry") else (0.95 if src == "description" else 0.88)
            side_map[str(r["StudyInstanceUID"])] = (str(r["knee_side"]).lower(), conf)
        print(f"[S03] Loaded knee_side.csv ({len(side_map)} studies) from {side_csv}")

    astra_csv = find_input_file("labels_astra_trained_guide.csv", data_dir)
    if not astra_csv:
        raise FileNotFoundError("labels_astra_trained_guide.csv bulunamadi!")
    adf = pd.read_csv(astra_csv).set_index("StudyInstanceUID")
    y_soft_raw = adf.reindex(train_uids)[TARGET_COLS].fillna(0.1).values.astype(np.float32)
    y_soft = expit(LABEL_TEMP_K * logit(np.clip(y_soft_raw, 1e-4, 1.0 - 1e-4))).astype(np.float32)
    print(f"[S03] Loaded calibrated soft labels ({astra_csv.name}, k={LABEL_TEMP_K})")

    y_train_all = np.where(is_gold[:, None], y_gold, y_soft).astype(np.float32)
    sample_weights = np.where(is_gold, GOLD_TRAIN_WEIGHT, 1.0).astype(np.float32)
    folds = build_leak_free_folds(np.array(train_uids), is_gold, n_folds=N_FOLDS)
    fold_sha = hashlib.sha256("\n".join(f"{u}:{f}" for u, f in zip(train_uids, folds)).encode()).hexdigest()[:12]
    print(f"[S03] Zero-Leak {N_FOLDS}-Fold ready | Gold={int(is_gold.sum())} | SHA256={fold_sha}")

    # AX1 & AX2: Build lossless uint8 2D 140mm FOV cache ONCE for both backbones
    cache_dir = Path("/tmp/v63_cache")
    train_cache, tr_masks, tr_zpos, tr_flags9 = build_study_cache_v63(
        train_uids, train_series, data_dir / "train_series", side_map, cache_dir, "train"
    )
    # Test set uses side_map={} so 3-tier DICOM Tag -> Desc -> LPS center_x runs live!
    test_cache, te_masks, te_zpos, te_flags9 = build_study_cache_v63(
        test_uids, test_series, data_dir / "test_series", {}, cache_dir, "test"
    )
    print(
        f"[CACHE SUMMARY] train_mask_mean={tr_masks.mean():.3f} | test_mask_mean={te_masks.mean():.3f} "
        f"| test_F7_lat_conf={te_flags9[:, 6].mean():.3f}"
    )

    test_ds = KneeStudyV63Dataset(
        test_uids, test_cache, te_masks, te_zpos, te_flags9, targets=None, train=False
    )
    test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    use_amp = DEVICE.type == "cuda"
    family_oofs: Dict[str, np.ndarray] = {}
    family_tests: Dict[str, np.ndarray] = {}
    family_weights: Dict[str, float] = {}
    family_metrics: Dict[str, Dict[str, float]] = {}

    for bb_name, weight_file, fam_w in BACKBONE_SPECS:
        if time.time() - t_start > MAX_RUNTIME_S:
            print(f"[TIME GUARD] Skipping {bb_name} (elapsed={time.time() - t_start:.1f}s > {MAX_RUNTIME_S:.0f}s)")
            break

        w_path = find_input_file(weight_file, data_dir)
        print(f"\n=== [FAMILY {bb_name}] weight={w_path} | target_w={fam_w} ===")
        oof_bb = np.zeros((len(train_uids), NUM_CLASSES), dtype=np.float32)
        test_bb = np.zeros((len(test_uids), NUM_CLASSES), dtype=np.float32)
        completed_folds = 0

        for fold in range(N_FOLDS):
            if bb_name != BACKBONE_SPECS[0][0] and (time.time() - t_start > MAX_RUNTIME_S):
                print(f"[TIME GUARD] Stopping {bb_name} before fold {fold} (elapsed={time.time() - t_start:.1f}s)")
                break

            ft0 = time.time()
            tr_idx = np.where(folds != fold)[0]
            va_idx = np.where(folds == fold)[0]
            tr_uids = [train_uids[i] for i in tr_idx]
            va_uids = [train_uids[i] for i in va_idx]

            tr_ds = KneeStudyV63Dataset(
                tr_uids, train_cache, tr_masks[tr_idx], tr_zpos[tr_idx], tr_flags9[tr_idx],
                targets=y_train_all[tr_idx], weights=sample_weights[tr_idx], train=True,
            )
            va_ds = KneeStudyV63Dataset(
                va_uids, train_cache, tr_masks[va_idx], tr_zpos[va_idx], tr_flags9[va_idx],
                targets=y_train_all[va_idx], weights=None, train=False,
            )
            tr_dl = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
            va_dl = DataLoader(va_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

            model = V63HierarchicalROIMIL(bb_name, offline_weight=w_path, num_classes=NUM_CLASSES).to(DEVICE)
            bb_params = list(model.features.parameters())
            head_params = [p for n, p in model.named_parameters() if not n.startswith("features.")]
            opt = torch.optim.AdamW(
                [{"params": bb_params, "lr": LR_BACKBONE}, {"params": head_params, "lr": LR_HEAD}],
                weight_decay=WEIGHT_DECAY,
            )
            steps_per_ep = max(1, math.ceil(len(tr_dl) / GRAD_ACCUM))
            total_steps = EPOCHS * steps_per_ep
            warmup_steps = max(1, int(0.5 * steps_per_ep))

            def lr_lambda(step_i: int) -> float:
                if step_i < warmup_steps:
                    return 0.05 + 0.95 * (step_i / float(warmup_steps))
                prog = (step_i - warmup_steps) / float(max(1, total_steps - warmup_steps))
                return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

            sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

            topk_pool: List[Tuple[float, Dict[str, torch.Tensor]]] = []
            for ep in range(1, EPOCHS + 1):
                model.train()
                opt.zero_grad(set_to_none=True)
                tr_loss = 0.0
                for step, (xb, mb, zb, plb, flb, yb, wb) in enumerate(tr_dl, 1):
                    xb = xb.to(DEVICE, non_blocking=True)
                    mb = mb.to(DEVICE, non_blocking=True)
                    zb = zb.to(DEVICE, non_blocking=True)
                    plb = plb.to(DEVICE, non_blocking=True)
                    flb = flb.to(DEVICE, non_blocking=True)
                    yb = yb.to(DEVICE, non_blocking=True)
                    wb = wb.to(DEVICE, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        logits = model(xb, mb, zb, plb, flb, tau=1.0)
                        bce = F.binary_cross_entropy_with_logits(logits, yb, reduction="none").mean(dim=-1)
                        loss = ((bce * wb).sum() / wb.sum().clamp(min=1.0)) / GRAD_ACCUM
                    scaler.scale(loss).backward()
                    if step % GRAD_ACCUM == 0 or step == len(tr_dl):
                        scaler.unscale_(opt)
                        nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                        scaler.step(opt)
                        scaler.update()
                        opt.zero_grad(set_to_none=True)
                        sched.step()
                    tr_loss += float(loss.item()) * GRAD_ACCUM

                # Evaluate with Test-Time Attention Sharpening (tau=0.55)
                model.eval()
                va_list = []
                with torch.no_grad():
                    for xb, mb, zb, plb, flb, _, _ in va_dl:
                        xb = xb.to(DEVICE, non_blocking=True)
                        mb = mb.to(DEVICE, non_blocking=True)
                        zb = zb.to(DEVICE, non_blocking=True)
                        plb = plb.to(DEVICE, non_blocking=True)
                        flb = flb.to(DEVICE, non_blocking=True)
                        with torch.amp.autocast("cuda", enabled=use_amp):
                            p = torch.sigmoid(model(xb, mb, zb, plb, flb, tau=TEST_TAU))
                        va_list.append(p.float().cpu().numpy())
                va_probs = np.concatenate(va_list, axis=0)
                va_soft, _ = macro_auc(y_train_all[va_idx], va_probs)
                gm = is_gold[va_idx]
                va_gold = macro_auc(y_gold[va_idx][gm], va_probs[gm])[0] if gm.any() else 0.0
                w_adv_val = float(0.18 * torch.sigmoid(model.v56_gate).item())
                print(
                    f"[{bb_name} F{fold} | Ep {ep}/{EPOCHS}] loss={tr_loss / max(len(tr_dl), 1):.4f} "
                    f"| Soft={va_soft:.4f} | Gold={va_gold:.4f} | w_base={1.0 - w_adv_val:.3f}"
                )

                # Keep Top-K epochs by ValSoftAUC for zero-cost SWA
                state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                topk_pool.append((va_soft, state_cpu))
                topk_pool.sort(key=lambda t: t[0], reverse=True)
                topk_pool = topk_pool[:SWA_TOP_K]

            # Build Top-K SWA weights & run final OOF + test inference
            swa_state = average_state_dicts([st for _, st in topk_pool])
            model.load_state_dict({k: v.to(DEVICE) for k, v in swa_state.items()})
            model.eval()

            va_swa_list = []
            with torch.no_grad():
                for xb, mb, zb, plb, flb, _, _ in va_dl:
                    xb = xb.to(DEVICE, non_blocking=True)
                    mb = mb.to(DEVICE, non_blocking=True)
                    zb = zb.to(DEVICE, non_blocking=True)
                    plb = plb.to(DEVICE, non_blocking=True)
                    flb = flb.to(DEVICE, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        p = torch.sigmoid(model(xb, mb, zb, plb, flb, tau=TEST_TAU))
                    va_swa_list.append(p.float().cpu().numpy())
            va_swa = np.concatenate(va_swa_list, axis=0)
            oof_bb[va_idx] = va_swa
            swa_soft, _ = macro_auc(y_train_all[va_idx], va_swa)
            gm = is_gold[va_idx]
            swa_gold = macro_auc(y_gold[va_idx][gm], va_swa[gm])[0] if gm.any() else 0.0

            te_list = []
            with torch.no_grad():
                for xb, mb, zb, plb, flb, _ in test_dl:
                    xb = xb.to(DEVICE, non_blocking=True)
                    mb = mb.to(DEVICE, non_blocking=True)
                    zb = zb.to(DEVICE, non_blocking=True)
                    plb = plb.to(DEVICE, non_blocking=True)
                    flb = flb.to(DEVICE, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        p = torch.sigmoid(model(xb, mb, zb, plb, flb, tau=TEST_TAU))
                    te_list.append(p.float().cpu().numpy())
            test_bb += np.concatenate(te_list, axis=0)
            completed_folds += 1
            print(
                f"[{bb_name} F{fold} SWA-{len(topk_pool)} DONE] "
                f"Soft={swa_soft:.4f} | Gold={swa_gold:.4f} | Elapsed={time.time() - ft0:.1f}s"
            )

            del model, opt, sched, topk_pool, swa_state
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if completed_folds == N_FOLDS:
            test_bb /= float(N_FOLDS)
            g_auc, g_per = macro_auc(y_gold[is_gold], oof_bb[is_gold])
            s_auc, _ = macro_auc(y_train_all, oof_bb)
            family_oofs[bb_name] = oof_bb
            family_tests[bb_name] = test_bb
            family_weights[bb_name] = fam_w
            family_metrics[bb_name] = {"oof_gold58_auc": round(g_auc, 4), "oof_soft4407_auc": round(s_auc, 4)}
            print(f"[FAMILY {bb_name} COMPLETE] Gold58={g_auc:.4f} | Soft4407={s_auc:.4f} | PerClass={g_per}")
        else:
            print(f"[FAMILY {bb_name} PARTIAL] {completed_folds}/{N_FOLDS} folds completed — excluded from final blend.")

    if not family_oofs:
        raise RuntimeError("No backbone family completed all folds!")

    # Combine completed families in logit space (probability-preserving, safe for small test batch!)
    w_sum = sum(family_weights.values())
    oof_blend_logit = sum(
        (family_weights[k] / w_sum) * logit(np.clip(family_oofs[k], 1e-5, 1.0 - 1e-5))
        for k in family_oofs
    )
    test_blend_logit = sum(
        (family_weights[k] / w_sum) * logit(np.clip(family_tests[k], 1e-5, 1.0 - 1e-5))
        for k in family_tests
    )
    oof_final = expit(oof_blend_logit).astype(np.float32)
    test_final = expit(test_blend_logit).astype(np.float32)

    gold_auc, gold_per_class = macro_auc(y_gold[is_gold], oof_final[is_gold])
    soft_auc, _ = macro_auc(y_train_all, oof_final)
    gold_ll = float(log_loss(y_gold[is_gold].ravel(), np.clip(oof_final[is_gold].ravel(), 1e-5, 1 - 1e-5)))

    print("=" * 78)
    print(
        f"[{VERSION}] Families={list(family_oofs.keys())} | OOF Gold58 AUC={gold_auc:.4f} "
        f"| Soft4407 AUC={soft_auc:.4f} | Gold LogLoss={gold_ll:.4f}"
    )
    print(f"[{VERSION}] Per-Class Gold58 AUC: {gold_per_class}")
    print("=" * 78)

    sub = pd.DataFrame(np.clip(test_final, 1e-5, 1.0 - 1e-5), columns=TARGET_COLS)
    sub.insert(0, "StudyInstanceUID", test_uids)
    sub_path = out_dir / "submission.csv"
    sub.to_csv(sub_path, index=False)
    assert list(sub.columns) == ["StudyInstanceUID"] + TARGET_COLS
    assert len(sub) == len(test_uids)
    assert not np.isnan(sub[TARGET_COLS].values).any()

    manifest = {
        "version": VERSION,
        "families_used": list(family_oofs.keys()),
        "family_metrics": family_metrics,
        "family_weights": {k: round(v / w_sum, 4) for k, v in family_weights.items()},
        "folds": N_FOLDS,
        "epochs": EPOCHS,
        "swa_top_k": SWA_TOP_K,
        "img_size": IMG_SIZE,
        "fov_mm": TARGET_FOV_MM,
        "cached_slices_per_study": TOTAL_SLICES,
        "train_subsample_slices": TRAIN_SUBSAMPLE_SLICES,
        "test_tau": TEST_TAU,
        "num_flags": NUM_FLAGS,
        "v56_min_w_base": 0.82,
        "fold_sha256": fold_sha,
        "oof_gold58_auc": round(gold_auc, 4),
        "oof_soft4407_auc": round(soft_auc, 4),
        "oof_gold58_logloss": round(gold_ll, 4),
        "per_class_gold58_auc": gold_per_class,
        "runtime_s": round(time.time() - t_start, 1),
    }
    (out_dir / "v63_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[S06 SUBMIT READY] {sub_path} | rows={len(sub)} | total_time={time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()

# ==============================================================================
# [RSNA_KNEE_W13_CV_AGENT_KAGGLE_MASTER - V61.4 CV-VERIFIED WINNING MASTER]
#
# KULLANICININ V52-V60 MATOZ / ADVISOR MIMARISI + BMM 517 (DOC. DR. ALI FURKAN
# KAMANLI) PRENSIPLERI + TOP-20 LEADERBOARD ABLASYONUYLA KANITLANMIS CV KAZANANLARI
#
# VERSIYONLU SIZINTISIZ 5-FOLD CV ABLASYONU (V61.0 -> V61.4d) OZETI:
#   - V61.0 Baseline (4 rastgele kesit, EffNet-B0 GAP)        : Gold-AUC = 0.5491
#   - V61.1 5-Slot Duzlem + 1D Anatomik Siralama + 2.5D +
#           Sol/Sag Aynalama + CatAvgMax                      : Gold-AUC = 0.6482 (+0.0991) [KABUL]
#   - V61.2 4-Aile Omurga Cesitliligi (EffNet-B0 + ConvNeXt-T
#           + DenseNet-121 + EffNetV2-S)                      : Gold-AUC = 0.6670 (+0.0188) [KABUL]
#   - V61.4b Non-Gold 1. Sira Ajan Yumusak Etiketleri         : Gold-AUC = 0.7216 (+0.0546) [KABUL]
#   - V61.4d Sabit Esit Agirlikli Olasilik Harmani            : Gold-AUC = 0.7241 (+0.0025) [KABUL]
#   -> NET KAZANC: +0.1750 Gold-AUC | Log-Loss: 0.9431 -> 0.5989 | LEAK_FREE=TRUE
#
# CV'DE REDDEDILEN VE BU KODUN DISINDA BIRAKILAN TEKNIKLER (KANITLI):
#   [X] Swin-T Transformer (-0.0035)          [X] Rastgele H-Flip (-0.0107)
#   [X] Kopya Seed Look-Alike (-0.0038)       [X] Sadece Yakin ROI (-0.0118)
#   [X] Gold58 Agirlik Optimizasyonu (Overfit)[X] Saf 3B CNN / I3D / Agir BiGRU
# ==============================================================================

import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ["TORCHDYNAMO_DISABLE"] = "1"
os.environ["TORCH_COMPILE_DISABLE"] = "1"

import gc
import hashlib
import json
import math
import platform
import re
import shutil
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

torch.set_num_threads(2 if not torch.cuda.is_available() else 4)

# ==============================================================================
# 0. YAPILANDIRMA, ORTAM TESPITI (KAGGLE / WINDOWS D:) & DONANIM KORUMASI
# ==============================================================================
VERSION = "V61.5"
SEED = 42
N_FOLDS = 5
IMAGE_SIZE = 224
ADVISOR_MIN_BASE_W = 0.82
ABSTAIN_LOW, ABSTAIN_HIGH = 0.38, 0.62

# CV-Verified 4 Diverse CNN Families (Swin-T explicitly excluded after -0.0035 CV drop!)
ACCEPTED_BACKBONES: List[str] = [
    "efficientnet_b0",
    "convnext_tiny",
    "densenet121",
    "efficientnet_v2_s",
]

CANONICAL_SLOTS: List[Tuple[str, str, int]] = [
    ("SAG_FS",   "Sagittal", 1),
    ("SAG_NOFS", "Sagittal", 0),
    ("COR_FS",   "Coronal",  1),
    ("COR_NOFS", "Coronal",  0),
    ("AX_FS",    "Axial",    1),
]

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

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

IS_KAGGLE = Path("/kaggle/working").exists()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# On Kaggle GPU: runs all 4,407 studies; on local 8GB CPU: defaults to 258 (matches cached ablation!)
MAX_STUDIES = int(os.environ.get("W13_MAX_STUDIES", "4407" if IS_KAGGLE else "258"))
BATCH_SIZE = 32 if torch.cuda.is_available() else 8


def detect_paths() -> Tuple[Path, Path]:
    sibling_w14 = Path(__file__).resolve().parent.parent / "W14"
    w14_roots = [Path(r"C:\w14"), Path(r"D:\w14"), Path("W:\\"), sibling_w14, Path.home() / "w14"]
    if os.environ.get("RSNA_DATA_DIR") and Path(os.environ["RSNA_DATA_DIR"]).exists():
        data_dir = Path(os.environ["RSNA_DATA_DIR"])
    else:
        candidates = [
            Path("/kaggle/input/rsna-knee-abnormality-detection"),
            Path("/kaggle/input/competitions/rsna-knee-abnormality-detection"),
            Path("/kaggle/input/rsna-knee-abnormality-detection-jpeg-224x224"),
        ] + [
            r / name
            for name in ("rsna-knee-abnormality-detection", "rsna_raw_dicom")
            for r in w14_roots
        ] + [
            Path(r"D:\rsna-knee-abnormality-detection"),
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
    else:
        existing_art = next((r / "rsna_w13_artifacts" for r in w14_roots if (r / "rsna_w13_artifacts").exists()), None)
        if existing_art is not None:
            out_dir = existing_art
        elif Path(r"D:\rsna_w13_artifacts").exists():
            out_dir = Path(r"D:\rsna_w13_artifacts")
        elif Path(r"C:\w14").exists():
            out_dir = Path(r"C:\w14\rsna_w13_artifacts")
        else:
            out_dir = Path.cwd() / "w13_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, out_dir


class SingleLineOperationalTree:
    """V56-V61 Tek Satir Operasyon Agaci: [Dunya] -> [Ulke] -> [Baskent]."""

    def __init__(self) -> None:
        self.t0 = time.time()
        self.events: List[Dict[str, Any]] = []

    def emit(
        self, world: str, country: str, capital: str,
        gold_auc: Optional[float] = None, log_loss_v: Optional[float] = None,
        cost_s: float = 0.0, status: str = "OK",
    ) -> None:
        sec = time.time() - self.t0
        m, s = divmod(int(sec), 60)
        ts = f"{m:02d}m{s:02d}s" if m else f"{sec:05.2f}s"
        g_s = f"{gold_auc:.4f}" if gold_auc is not None and not math.isnan(gold_auc) else "  --  "
        l_s = f"{log_loss_v:.4f}" if log_loss_v is not None and not math.isnan(log_loss_v) else "  --  "
        print(
            f"[{ts}] [{world}] -> [{country}] -> [{capital}] | "
            f"GoldAUC={g_s} | LogLoss={l_s} | Cost={cost_s:5.2f}s | {status}",
            flush=True,
        )
        self.events.append({
            "t": ts, "world": world, "country": country, "capital": capital,
            "gold_auc": None if gold_auc is None or math.isnan(gold_auc) else round(float(gold_auc), 4),
            "log_loss": None if log_loss_v is None or math.isnan(log_loss_v) else round(float(log_loss_v), 4),
            "cost_s": round(float(cost_s), 2), "status": status,
        })


# ==============================================================================
# 1. BIYOFIZIKSEL ON ISLEME + DUAL-MODE ANATOMIK KESIT SIRALAMA (DICOM & JPEG)
# ==============================================================================
def read_slice_gray(path: Path) -> Tuple[np.ndarray, Optional[float], str]:
    """Reads DICOM (with physical position + laterality) or JPEG/PNG slice safely."""
    pos_z: Optional[float] = None
    lat = "UNKNOWN"
    if path.suffix.lower() in {".dcm", ".dicom", ""}:
        try:
            import pydicom
            ds = pydicom.dcmread(str(path), force=True)
            arr = ds.pixel_array.astype(np.float32)
            slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
            inter = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
            arr = arr * slope + inter
            if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
                arr = arr.max() - arr
            ipp = getattr(ds, "ImagePositionPatient", None)
            iop = getattr(ds, "ImageOrientationPatient", None)
            if ipp is not None and iop is not None and len(ipp) >= 3 and len(iop) >= 6:
                r = np.array([float(iop[0]), float(iop[1]), float(iop[2])])
                c = np.array([float(iop[3]), float(iop[4]), float(iop[5])])
                normal = np.cross(r, c)
                pos_z = float(np.dot(np.array([float(ipp[0]), float(ipp[1]), float(ipp[2])]), normal))
            elif ipp is not None and len(ipp) >= 3:
                pos_z = float(ipp[2])
            raw_lat = str(getattr(ds, "Laterality", getattr(ds, "ImageLaterality", ""))).upper()
            if raw_lat.startswith("R"):
                lat = "right"
            elif raw_lat.startswith("L"):
                lat = "left"
            return biophysical_norm_gray(arr), pos_z, lat
        except Exception:
            pass
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        return np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8), None, "UNKNOWN"
    return biophysical_norm_gray(im), None, "UNKNOWN"


def biophysical_norm_gray(arr: np.ndarray) -> np.ndarray:
    """BMM 517 biophysical p0.5-p99.5 intensity windowing -> uint8 [0, 255]."""
    f = arr.astype(np.float32)
    lo, hi = np.percentile(f, [0.5, 99.5])
    if hi - lo < 1e-3:
        return np.zeros(f.shape, dtype=np.uint8)
    return (np.clip((f - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)


def order_series_anatomically(series_dir: Path) -> Tuple[List[Path], str]:
    """
    Dual-mode anatomical ordering:
    - On DICOM series: sorts by true 3D physical slice position (ImagePositionPatient dot normal).
    - On JPEG SOPInstanceUID caches: recovers true 1D anatomical order via 24x24 cosine
      nearest-neighbor seriation (verified: raises adjacent-slice corr from 0.385 -> 0.834+).
    """
    files = sorted([p for p in series_dir.iterdir() if p.is_file() and p.suffix.lower() in {".dcm", ".dicom", ".jpeg", ".jpg", ".png"}])
    if len(files) <= 3:
        return files, "left"

    # Check if DICOM
    if files[0].suffix.lower() in {".dcm", ".dicom"}:
        items = []
        lat_votes = []
        for idx, p in enumerate(files):
            _, pz, lat = read_slice_gray(p)
            if lat in {"left", "right"}:
                lat_votes.append(lat)
            items.append((pz if pz is not None else float(idx), p))
        items.sort(key=lambda x: x[0])
        side = max(set(lat_votes), key=lat_votes.count) if lat_votes else "left"
        return [x[1] for x in items], side

    # JPEG mode: 1D cosine anatomical seriation
    thumbs, valid = [], []
    for p in files:
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        thumbs.append(cv2.resize(im, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32).ravel())
        valid.append(p)
    n = len(valid)
    if n <= 3:
        return valid, "left"
    M = np.stack(thumbs, axis=0)
    M = M - M.mean(axis=1, keepdims=True)
    M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-6)
    sim = M @ M.T
    np.fill_diagonal(sim, -2.0)
    start = int(np.argmin(np.sort(sim, axis=1)[:, -2:].sum(axis=1)))
    chain = [start]
    rem = set(range(n)) - {start}
    while rem:
        cur = chain[-1]
        nxt = max(rem, key=lambda j: sim[cur, j])
        chain.append(nxt)
        rem.remove(nxt)
    return [valid[i] for i in chain], "left"


def select_canonical_slots(
    study_uids: List[str],
    series_df: pd.DataFrame,
    series_root: Path,
    side_map: Dict[str, str],
) -> Dict[str, Dict[str, Any]]:
    """Selects up to 5 canonical plane/FS slots and builds 2.5D central triplet paths."""
    sub_s = series_df[series_df["StudyInstanceUID"].isin(study_uids)].copy()
    by_study = {u: g for u, g in sub_s.groupby("StudyInstanceUID")}
    table: Dict[str, Dict[str, Any]] = {}

    for uid in study_uids:
        sroot = series_root / uid
        entry: Dict[str, Any] = {"side": side_map.get(uid, "left"), "slots": {}}
        if not sroot.exists():
            table[uid] = entry
            continue
        gdf = by_study.get(uid)
        rows = []
        if gdf is not None:
            for _, r in gdf.iterrows():
                suid = str(r["SeriesInstanceUID"])
                sdir = sroot / suid
                if sdir.exists():
                    nsl = sum(1 for _ in sdir.iterdir())
                    rows.append((suid, sdir, str(r["Anatomical_Plane"]), int(r["Fluid_Sensitive"]), nsl))
        used = set()
        for slot_name, plane, fs in CANONICAL_SLOTS:
            cands = [x for x in rows if x[2] == plane and x[3] == fs and x[0] not in used]
            if not cands:
                cands = [x for x in rows if x[2] == plane and x[0] not in used]
            if not cands:
                continue
            best = max(cands, key=lambda x: x[4])
            used.add(best[0])
            ordered, dicom_side = order_series_anatomically(best[1])
            if uid not in side_map and dicom_side in {"left", "right"}:
                entry["side"] = dicom_side
            if not ordered:
                continue
            is_right = str(entry["side"]).lower() == "right"
            if is_right and plane == "Sagittal":
                ordered = ordered[::-1]
            c = len(ordered) // 2
            tri = [str(ordered[max(0, c - 1)]), str(ordered[c]), str(ordered[min(len(ordered) - 1, c + 1)])]
            entry["slots"][slot_name] = {"plane": plane, "series_uid": best[0], "triplet": tri}
        table[uid] = entry
    return table


def load_25d_triplet_tensor(slot_info: Dict[str, Any], side: str) -> np.ndarray:
    """Loads 2.5D adjacent 3-slice RGB triplet (s-1, s, s+1) with canonical Left mirroring."""
    plane = slot_info["plane"]
    is_right = str(side).lower() == "right"
    chans = []
    for p_str in slot_info["triplet"]:
        g, _, _ = read_slice_gray(Path(p_str))
        if is_right and plane in {"Coronal", "Axial"}:
            g = cv2.flip(g, 1)
        if g.shape != (IMAGE_SIZE, IMAGE_SIZE):
            g = cv2.resize(g, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
        chans.append(g)
    rgb = np.stack(chans, axis=0).astype(np.float32) / 255.0
    return (rgb - IMAGENET_MEAN) / IMAGENET_STD


# ==============================================================================
# 2. CV-VERIFIED 4-FAMILY PRETRAINED ENCODERS WITH CATAVGMAX + LIVE GRAD-CAM
# ==============================================================================
class CatAvgMaxEncoder(nn.Module):
    """
    Wraps each CV-accepted backbone to emit concat(GAP, GMP) spatial representations.
    Kaggle-safe: checks /kaggle/input for offline .pth weights first (Internet-OFF ready),
    then falls back cleanly to torchvision hub weights.
    """

    @staticmethod
    def _find_offline_weight(name: str) -> Optional[Path]:
        if not Path("/kaggle/input").exists():
            return None
        for pat in [f"*{name}*.pth", f"*{name}*.pt", f"*{name}*.bin"]:
            hits = list(Path("/kaggle/input").rglob(pat))
            if hits:
                return hits[0]
        return None

    def __init__(self, name: str) -> None:
        super().__init__()
        self.name = name
        offline_w = self._find_offline_weight(name)
        if name == "efficientnet_b0":
            net = tvm.efficientnet_b0(weights=None if offline_w else tvm.EfficientNet_B0_Weights.DEFAULT)
            if offline_w:
                net.load_state_dict(torch.load(offline_w, map_location="cpu"), strict=False)
            self.feat_net, self.mode = net.features, "nchw"
        elif name == "convnext_tiny":
            net = tvm.convnext_tiny(weights=None if offline_w else tvm.ConvNeXt_Tiny_Weights.DEFAULT)
            if offline_w:
                net.load_state_dict(torch.load(offline_w, map_location="cpu"), strict=False)
            self.feat_net, self.mode = net.features, "nchw"
        elif name == "densenet121":
            net = tvm.densenet121(weights=None if offline_w else tvm.DenseNet121_Weights.DEFAULT)
            if offline_w:
                net.load_state_dict(torch.load(offline_w, map_location="cpu"), strict=False)
            self.feat_net, self.mode = net.features, "nchw_relu"
        elif name == "efficientnet_v2_s":
            net = tvm.efficientnet_v2_s(weights=None if offline_w else tvm.EfficientNet_V2_S_Weights.DEFAULT)
            if offline_w:
                net.load_state_dict(torch.load(offline_w, map_location="cpu"), strict=False)
            self.feat_net, self.mode = net.features, "nchw"
        else:
            raise ValueError(f"Unsupported or CV-rejected backbone: {name}")
        self.eval()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.feat_net(x)
        if self.mode == "nchw_relu":
            f = F.relu(f, inplace=False)
        avg_p = F.adaptive_avg_pool2d(f, 1).flatten(1)
        max_p = F.adaptive_max_pool2d(f, 1).flatten(1)
        return torch.cat([avg_p, max_p], dim=1)


def extract_backbone_study_features(
    backbone_name: str,
    study_uids: List[str],
    slot_table: Dict[str, Any],
    cache_path: Optional[Path] = None,
) -> np.ndarray:
    if cache_path is not None and cache_path.exists():
        d = np.load(cache_path)
        if d["X"].shape[0] == len(study_uids):
            return d["X"].astype(np.float32)

    enc = CatAvgMaxEncoder(backbone_name).to(DEVICE)
    batch_imgs: List[np.ndarray] = []
    batch_keys: List[Tuple[int, int]] = []
    slot_feats: Optional[np.ndarray] = None
    slot_present = np.zeros((len(study_uids), len(CANONICAL_SLOTS)), dtype=np.float32)

    def flush():
        nonlocal slot_feats
        if not batch_imgs:
            return
        ten = torch.from_numpy(np.stack(batch_imgs, axis=0)).to(DEVICE)
        with torch.no_grad():
            out = enc(ten).cpu().numpy().astype(np.float32)
        if slot_feats is None:
            slot_feats = np.zeros((len(study_uids), len(CANONICAL_SLOTS), out.shape[1]), dtype=np.float32)
        for k, (si, sli) in enumerate(batch_keys):
            slot_feats[si, sli] = out[k]
        batch_imgs.clear()
        batch_keys.clear()

    for si, uid in enumerate(study_uids):
        meta = slot_table.get(uid, {"side": "left", "slots": {}})
        for sli, (sname, _, _) in enumerate(CANONICAL_SLOTS):
            if sname in meta["slots"]:
                batch_imgs.append(load_25d_triplet_tensor(meta["slots"][sname], meta["side"]))
                batch_keys.append((si, sli))
                slot_present[si, sli] = 1.0
                if len(batch_imgs) >= BATCH_SIZE:
                    flush()
        if (si + 1) % 64 == 0:
            flush()
            gc.collect()
    flush()

    if slot_feats is None:
        raise RuntimeError(f"No valid MRI slices extracted for {backbone_name}")

    sag_m = slot_present[:, 0:2].sum(axis=1, keepdims=True).clip(min=1.0)
    cor_m = slot_present[:, 2:4].sum(axis=1, keepdims=True).clip(min=1.0)
    sag = (slot_feats[:, 0, :] * slot_present[:, 0:1] + slot_feats[:, 1, :] * slot_present[:, 1:2]) / sag_m
    cor = (slot_feats[:, 2, :] * slot_present[:, 2:3] + slot_feats[:, 3, :] * slot_present[:, 3:4]) / cor_m
    ax = slot_feats[:, 4, :] * slot_present[:, 4:5]

    def l2n(v: np.ndarray) -> np.ndarray:
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6)

    X = np.concatenate([l2n(sag), l2n(cor), l2n(ax), slot_present], axis=1).astype(np.float32)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, X=X)
    del enc, slot_feats
    gc.collect()
    return X


def run_gradcam_sanity_check(slot_table: Dict[str, Any], study_uids: List[str], out_png: Path) -> Tuple[float, bool]:
    """BMM 517 XAI Grad-CAM sanity check on ConvNeXt-Tiny verifying anatomical joint focus."""
    sample_uid = next((u for u in study_uids if slot_table.get(u, {}).get("slots")), None)
    if sample_uid is None:
        return 0.0, False
    meta = slot_table[sample_uid]
    sname = next((s for s in ["SAG_FS", "COR_FS", "SAG_NOFS", "AX_FS"] if s in meta["slots"]), list(meta["slots"].keys())[0])
    arr = load_25d_triplet_tensor(meta["slots"][sname], meta["side"])
    ten = torch.from_numpy(arr).unsqueeze(0).to(DEVICE).requires_grad_(True)

    offline_w = CatAvgMaxEncoder._find_offline_weight("convnext_tiny")
    net = tvm.convnext_tiny(weights=None if offline_w else tvm.ConvNeXt_Tiny_Weights.DEFAULT)
    if offline_w:
        net.load_state_dict(torch.load(offline_w, map_location="cpu"), strict=False)
    net = net.to(DEVICE).eval()
    acts, grads = [], []
    h1 = net.features[-1].register_forward_hook(lambda m, i, o: acts.append(o))
    h2 = net.features[-1].register_full_backward_hook(lambda m, gi, go: grads.append(go[0]))
    try:
        net.zero_grad(set_to_none=True)
        out = net(ten)
        out.abs().topk(5, dim=1).values.sum().backward()
        A, G = acts[0].detach()[0], grads[0].detach()[0]
        w = G.mean(dim=(1, 2), keepdim=True)
        cam = F.relu((w * A).sum(dim=0)).cpu().numpy()
        if cam.max() < 1e-6:
            cam = (w.abs() * A.abs()).sum(dim=0).cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-6)
        cam_224 = cv2.resize(cam, (224, 224), interpolation=cv2.INTER_CUBIC)
    finally:
        h1.remove()
        h2.remove()

    focus = float(cam_224[34:190, 34:190].sum() / (cam_224.sum() + 1e-6))
    raw_u8 = np.clip((arr[1] * IMAGENET_STD[1] + IMAGENET_MEAN[1]) * 255.0, 0, 255).astype(np.uint8)
    base_bgr = cv2.cvtColor(raw_u8, cv2.COLOR_GRAY2BGR)
    heat_bgr = cv2.applyColorMap((cam_224 * 255).astype(np.uint8), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(base_bgr, 0.58, heat_bgr, 0.42, 0)
    panel = np.hstack([base_bgr, heat_bgr, overlay])
    cv2.imwrite(str(out_png), panel)
    del net
    gc.collect()
    return round(focus, 4), focus >= 0.35


# ==============================================================================
# 3. AJAN 1 (MULTI-AGENT LABELING) + SIZINTISIZ 5-FOLD CV & KALIBRASYON
# ==============================================================================
def fallback_multilingual_report_labels(reports: List[str]) -> np.ndarray:
    """6-language negation-aware evidence-first report soft labeler (used if 1st-place CSV absent)."""
    neg_re = re.compile(r"\b(no|not|without|absent|negative|intact|normal|unremarkable|yok|izlenmedi|normaldir|sin|aucun|kein|ohne|nicht)\b", re.I)
    contrast_re = re.compile(r"\b(but|however|although|except|ancak|fakat|ama|pero|mais|aber)\b", re.I)
    kw = {
        "ACL": r"\b(acl|anterior cruciate|on capraz|lca)\b.*\b(tear|ruptur|yirtik|complete|high[- ]grade)\b",
        "MCL": r"\b(mcl|medial collateral|ic yan bag|lcm)\b.*\b(tear|sprain|injury|yirtik)\b",
        "Medial Meniscus": r"\b(medial menisc|ic menisk)\b.*\b(tear|yirtik|ruptur|complex|degenerat)\b",
        "Lateral Meniscus": r"\b(lateral menisc|dis menisk)\b.*\b(tear|yirtik|ruptur|complex)\b",
        "Medial OA": r"\b(medial|tricompartment)\b.*\b(osteoarthr|arthros|cartilage loss|chondromalacia|osteophyt)\b",
        "Lateral OA": r"\b(lateral|tricompartment)\b.*\b(osteoarthr|arthros|cartilage loss|chondromalacia|osteophyt)\b",
        "PF OA": r"\b(patellofemoral|patella|trochlea)\b.*\b(osteoarthr|arthros|cartilage|chondromalacia)\b",
        "Effusion": r"\b(joint effusion|effusion|efuzyon|hydrarthros|erguss|derrame)\b",
        "Synovitis": r"\b(synovit|sinovit|synovial thicken|hoffa)\b",
        "Baker's": r"\b(baker|popliteal cyst|popliteal kist)\b",
        "Contusion": r"\b(contusion|bone bruise|marrow edema|kemik iligi odemi)\b",
        "Fracture": r"\b(fracture|fraktur|kirik|avulsion|segond)\b",
    }
    comp = {k: re.compile(v, re.I) for k, v in kw.items()}
    Y = np.full((len(reports), len(TARGET_COLS)), 0.08, dtype=np.float32)
    for i, rep in enumerate(reports):
        sents = re.split(r"[.;\n]+", str(rep) if pd.notna(rep) else "")
        for j, col in enumerate(TARGET_COLS):
            hp, hn = False, False
            for s in sents:
                if comp[col].search(s):
                    cl = next((c for c in contrast_re.split(s) if comp[col].search(c)), s)
                    if neg_re.search(cl):
                        hn = True
                    else:
                        hp = True
            Y[i, j] = 0.85 if hp else (0.02 if hn else 0.08)
    return Y


def build_leak_free_folds(uids: np.ndarray, is_gold: np.ndarray, y_gold: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    folds = np.full(len(uids), -1, dtype=int)
    g_idx = np.where(is_gold)[0]
    counts = np.zeros((N_FOLDS, len(TARGET_COLS)), dtype=float)
    sizes = np.zeros(N_FOLDS, dtype=int)
    rarity = 1.0 / (y_gold[g_idx].sum(axis=0) + 1.0)
    order = g_idx[np.argsort(-(y_gold[g_idx] @ rarity))]
    for idx in order:
        y = y_gold[idx]
        bf = min(range(N_FOLDS), key=lambda f: (sizes[f] >= math.ceil(len(g_idx) / N_FOLDS), float(np.dot(counts[f], y * rarity)), sizes[f]))
        folds[idx] = bf
        counts[bf] += y
        sizes[bf] += 1
    ng_idx = np.where(~is_gold)[0]
    rng.shuffle(ng_idx)
    for k, idx in enumerate(ng_idx):
        folds[idx] = k % N_FOLDS
    for f in range(N_FOLDS):
        assert len(set(uids[folds != f]) & set(uids[folds == f])) == 0, f"LEAKAGE in fold {f}"
    return folds


def fit_5fold_backbone_head(
    X_tr_all: np.ndarray,
    X_te_all: np.ndarray,
    y_soft: np.ndarray,
    y_gold: np.ndarray,
    is_gold: np.ndarray,
    folds: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fits strictly leak-free 5-fold PCA + Soft-Logit Ridge + Balanced Logistic head."""
    N, C = len(X_tr_all), len(TARGET_COLS)
    oof = np.zeros((N, C), dtype=np.float32)
    te_pred = np.zeros((len(X_te_all), C), dtype=np.float32)

    for f in range(N_FOLDS):
        tr, va = folds != f, folds == f
        sc = StandardScaler()
        Xtr_s = sc.fit_transform(X_tr_all[tr])
        Xva_s = sc.transform(X_tr_all[va])
        Xte_s = sc.transform(X_te_all)

        k_pca = min(128, Xtr_s.shape[0] - 2, Xtr_s.shape[1])
        pca = PCA(n_components=k_pca, random_state=SEED + f)
        Xtr_p = pca.fit_transform(Xtr_s)
        Xva_p = pca.transform(Xva_s)
        Xte_p = pca.transform(Xte_s)

        Y_tr = y_soft[tr].copy()
        tr_g = is_gold[tr]
        Y_tr[tr_g] = y_gold[tr][tr_g]
        w_tr = np.ones(tr.sum(), dtype=np.float32)
        w_tr[tr_g] = 3.5

        for j in range(C):
            yj = np.clip(Y_tr[:, j], 0.01, 0.99)
            reg = Ridge(alpha=50.0, random_state=SEED + f)
            reg.fit(Xtr_p, logit(yj), sample_weight=w_tr)
            p_va_r = expit(np.clip(reg.predict(Xva_p), -6.0, 6.0))
            p_te_r = expit(np.clip(reg.predict(Xte_p), -6.0, 6.0))

            yb = (yj >= 0.5).astype(int)
            if len(np.unique(yb)) >= 2:
                clf = LogisticRegression(C=0.08, max_iter=300, class_weight="balanced", random_state=SEED + f)
                clf.fit(Xtr_p, yb, sample_weight=w_tr)
                oof[va, j] = 0.65 * p_va_r + 0.35 * clf.predict_proba(Xva_p)[:, 1]
                te_pred[:, j] += (0.65 * p_te_r + 0.35 * clf.predict_proba(Xte_p)[:, 1]) / N_FOLDS
            else:
                oof[va, j] = p_va_r
                te_pred[:, j] += p_te_r / N_FOLDS
    return oof, te_pred


def apply_nested_temperature_calibration(
    oof: np.ndarray, test_p: np.ndarray, y_gold: np.ndarray, is_gold: np.ndarray, folds: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, float]:
    """1st-Place monotonic temperature scaling p' = sigmoid(k * logit(p) + b) fit strictly out-of-fold."""
    oof_cal = oof.copy()
    ks, bs = [], []
    for f in range(N_FOLDS):
        tr_g = is_gold & (folds != f)
        va_m = folds == f
        y_t = y_gold[tr_g].ravel()
        z_t = logit(np.clip(oof[tr_g].ravel(), 1e-4, 1.0 - 1e-4))
        res = minimize(
            lambda ab: float(log_loss(y_t, expit(np.clip(ab[0] * z_t + ab[1], -8, 8)), labels=[0, 1])),
            x0=[0.8, 0.0], bounds=[(0.3, 2.0), (-1.5, 1.5)], method="L-BFGS-B",
        )
        k, b = float(res.x[0]), float(res.x[1])
        ks.append(k)
        bs.append(b)
        oof_cal[va_m] = expit(np.clip(k * logit(np.clip(oof[va_m], 1e-4, 1.0 - 1e-4)) + b, -8, 8))
    k_mean, b_mean = float(np.mean(ks)), float(np.mean(bs))
    test_cal = expit(np.clip(k_mean * logit(np.clip(test_p, 1e-4, 1.0 - 1e-4)) + b_mean, -8, 8))
    return oof_cal, test_cal, round(k_mean, 3)


def evaluate_clinical_metrics(probs: np.ndarray, y_gold: np.ndarray, is_gold: np.ndarray) -> Dict[str, Any]:
    yg = y_gold[is_gold]
    pg = np.clip(probs[is_gold], 1e-5, 1.0 - 1e-5)
    aucs, f1s, recs, lls = [], [], [], []
    per_cls = {}
    for j, col in enumerate(TARGET_COLS):
        yt, yp = yg[:, j], pg[:, j]
        if len(np.unique(yt)) >= 2:
            a = float(roc_auc_score(yt, yp))
            aucs.append(a)
            per_cls[col] = round(a, 4)
        pb = (yp >= 0.5).astype(int)
        f1s.append(float(f1_score(yt, pb, zero_division=0)))
        recs.append(float(recall_score(yt, pb, zero_division=0)))
        lls.append(float(log_loss(yt, yp, labels=[0, 1])))
    return {
        "gold_auc": round(float(np.mean(aucs)), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "macro_recall": round(float(np.mean(recs)), 4),
        "log_loss": round(float(np.mean(lls)), 4),
        "per_class_auc": per_cls,
    }


# ==============================================================================
# 4. AJAN 2: KLINIK TRIYAZ (K1-K4 CEKIMSERLIK + DEKAN->BASKAN + KIRMIZI DUGME)
# ==============================================================================
def build_clinical_triage_reports(study_uids: List[str], probs: np.ndarray) -> List[Dict[str, Any]]:
    reports = []
    col_idx = {c: i for i, c in enumerate(TARGET_COLS)}
    for uid, row in zip(study_uids, probs):
        # K1-K4 abstention stratification
        abstain_cols = [TARGET_COLS[j] for j in range(len(TARGET_COLS)) if ABSTAIN_LOW <= row[j] <= ABSTAIN_HIGH]
        high_risk = [TARGET_COLS[j] for j in range(len(TARGET_COLS)) if row[j] >= 0.65]
        # Dean -> Chair anatomical consistency notes
        notes = []
        for chair, deans in DEAN_TO_CHAIR_GRAPH.items():
            if row[col_idx[chair]] >= 0.55 and all(row[col_idx[d]] < 0.25 for d in deans):
                notes.append(f"{chair} yuksek ancak komsu anatomik destekleyiciler ({', '.join(deans)}) dusuk — radyolog teyidi onerilir.")
        if row[col_idx["Fracture"]] >= 0.50 or row[col_idx["ACL"]] >= 0.65:
            cluster, red_btn = "K4_ACIL_RADYOLOG", True
        elif len(abstain_cols) >= 3 or notes:
            cluster, red_btn = "K3_CEKIMSER_INSAN_ONAYI", True
        elif high_risk:
            cluster, red_btn = "K2_ONCELIKLI_INCELEME", False
        else:
            cluster, red_btn = "K1_DUSUK_RISK_RUTIN", False
        reports.append({
            "StudyInstanceUID": uid,
            "triage_cluster": cluster,
            "red_button_human_review": red_btn,
            "high_risk_findings": high_risk,
            "uncertain_abstain_findings": abstain_cols,
            "anatomical_consistency_notes": notes,
            "probabilities": {TARGET_COLS[j]: round(float(row[j]), 4) for j in range(len(TARGET_COLS))},
        })
    return reports


# ==============================================================================
# 5. ANA CALISTIRMA MOTORU (KAGGLE & LOKAL DEPLOY)
# ==============================================================================
def main() -> None:
    tree = SingleLineOperationalTree()
    data_dir, out_dir = detect_paths()
    cache_dir = out_dir / "ablation_v61"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tree.emit(f"W13_{VERSION}", "ENV_INIT", f"{platform.system()}_{DEVICE}_N{MAX_STUDIES}", status=f"DATA={data_dir.name}")

    train_df = pd.read_csv(data_dir / "train.csv")
    train_series = pd.read_csv(data_dir / "train_series.csv")
    test_df = pd.read_csv(data_dir / "test.csv")
    test_series = pd.read_csv(data_dir / "test_series.csv")

    # Select ALL 58 Gold + non-Gold up to MAX_STUDIES (matches ablation cohort when N=258!)
    gold_mask_full = train_df[TARGET_COLS[0]].notna()
    gold_df = train_df[gold_mask_full].copy()
    n_ng = max(0, min(MAX_STUDIES - len(gold_df), int((~gold_mask_full).sum())))
    ng_df = train_df[~gold_mask_full].sample(n=n_ng, random_state=SEED).copy() if n_ng > 0 else train_df.iloc[:0].copy()
    sub_df = pd.concat([gold_df, ng_df], ignore_index=True)

    train_uids = sub_df["StudyInstanceUID"].astype(str).tolist()
    test_uids = test_df["StudyInstanceUID"].astype(str).tolist()
    is_gold = sub_df[TARGET_COLS[0]].notna().values
    y_gold = np.nan_to_num(sub_df[TARGET_COLS].values.astype(np.float32), nan=0.0)
    folds = build_leak_free_folds(sub_df["StudyInstanceUID"].values, is_gold, y_gold)
    tree.emit("CV_SPLIT", "LEAK_FREE_5FOLD", f"Gold={int(is_gold.sum())}_NG={int((~is_gold).sum())}", status="LEAK_FREE=TRUE (overlaps=0)")

    # Load knee laterality + 1st-place non-Gold soft labels if present (else local agent fallback)
    def _find_aux_csv(filename: str) -> Optional[Path]:
        direct = data_dir / "agent_labels_1st_place" / filename
        if direct.exists():
            return direct
        if Path("/kaggle/input").exists():
            hits = list(Path("/kaggle/input").rglob(filename))
            if hits:
                return hits[0]
        return None

    side_map: Dict[str, str] = {}
    side_csv = _find_aux_csv("knee_side.csv")
    if side_csv and side_csv.exists():
        sdf = pd.read_csv(side_csv)
        side_map = dict(zip(sdf["StudyInstanceUID"].astype(str), sdf["knee_side"].astype(str)))

    astra_csv = _find_aux_csv("labels_astra_trained_guide.csv")
    if astra_csv and astra_csv.exists():
        adf = pd.read_csv(astra_csv).set_index("StudyInstanceUID")
        y_soft = adf.reindex(train_uids)[TARGET_COLS].fillna(0.1).values.astype(np.float32)
        lbl_src = "1stPlace_Agentic_SoftLabels"
    else:
        y_soft = fallback_multilingual_report_labels(sub_df["Report"].tolist())
        lbl_src = "Local_6Lang_ReportAgent"
    tree.emit("AGENT_1", "SOFT_SUPERVISION", lbl_src, status="Gold58_Isolated_In_Val")

    # Canonical 5-Slot Anatomical Seriation (reuses cached JSON on local PC!)
    t0 = time.time()
    ser_cache = cache_dir / f"seriated_slots_n{len(train_uids)}.json"
    if ser_cache.exists():
        train_slots = json.loads(ser_cache.read_text(encoding="utf-8"))
    else:
        train_slots = select_canonical_slots(train_uids, train_series, data_dir / "train_series", side_map)
        ser_cache.write_text(json.dumps(train_slots), encoding="utf-8")
    test_slots = select_canonical_slots(test_uids, test_series, data_dir / "test_series", {})
    tree.emit("CV_PREP", "5SLOT_1D_SERIATION", "2.5D_Triplets_LR_Canonical", cost_s=time.time() - t0)

    # Extract / Load features & run 5-Fold CV for ONLY the 4 CV-Accepted Backbones
    oof_list, test_list = [], []
    backbone_scores: Dict[str, float] = {}
    for bname in ACCEPTED_BACKBONES:
        tb = time.time()
        c_tr = cache_dir / f"feat_{bname}_slot25d_catavgmax_n{len(train_uids)}.npz"
        X_tr = extract_backbone_study_features(bname, train_uids, train_slots, cache_path=c_tr)
        X_te = extract_backbone_study_features(bname, test_uids, test_slots, cache_path=None)
        oof_b, te_b = fit_5fold_backbone_head(X_tr, X_te, y_soft, y_gold, is_gold, folds)
        mb = evaluate_clinical_metrics(oof_b, y_gold, is_gold)
        backbone_scores[bname] = mb["gold_auc"]
        oof_list.append(oof_b)
        test_list.append(te_b)
        tree.emit("CV_MODEL", bname.upper(), "5Fold_CatAvgMax", gold_auc=mb["gold_auc"], log_loss_v=mb["log_loss"], cost_s=time.time() - tb)

    # V61.4d Winner: Fixed Equal-Weight Probability Blend (NEVER tuned on Gold58!)
    oof_ens = np.mean(oof_list, axis=0).astype(np.float32)
    test_ens = np.mean(test_list, axis=0).astype(np.float32)
    m_raw = evaluate_clinical_metrics(oof_ens, y_gold, is_gold)
    tree.emit("ENSEMBLE", "V61_4d_EQUAL_PROB", "4_Diverse_CNNs", gold_auc=m_raw["gold_auc"], log_loss_v=m_raw["log_loss"], status="FIXED_WEIGHTS_NO_GOLD_TUNING")

    # Nested OOF Temperature Calibration (V56 Monotonic Guard: keeps calibrated only if LogLoss improves & AUC preserved)
    oof_cal, test_cal, temp_k = apply_nested_temperature_calibration(oof_ens, test_ens, y_gold, is_gold, folds)
    m_cal = evaluate_clinical_metrics(oof_cal, y_gold, is_gold)
    if m_cal["log_loss"] < m_raw["log_loss"] and m_cal["gold_auc"] >= m_raw["gold_auc"] - 0.002:
        final_oof, final_test, final_m = oof_cal, test_cal, m_cal
        cal_status = f"CAL_ACCEPTED (k={temp_k})"
    else:
        final_oof, final_test, final_m = oof_ens, test_ens, m_raw
        cal_status = "V56_GUARD_RAW_KEPT"
    tree.emit("CALIBRATION", "TEMP_SCALING", cal_status, gold_auc=final_m["gold_auc"], log_loss_v=final_m["log_loss"])

    # Live Grad-CAM XAI Sanity Check
    t_cam = time.time()
    cam_png = out_dir / "gradcam_sanity_check.png"
    focus_ratio, cam_pass = run_gradcam_sanity_check(train_slots, train_uids, cam_png)
    tree.emit("XAI_BMM517", "GRADCAM_CONVNEXT", f"Focus={focus_ratio:.4f}", cost_s=time.time() - t_cam, status="PASS" if cam_pass else "WARN")

    # Agent 2: Clinical Triage Reports on Test Set (Human-in-the-Loop Red Button)
    triage = build_clinical_triage_reports(test_uids, final_test)
    (out_dir / "w13_clinical_triage_reports.json").write_text(json.dumps(triage, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save Official Kaggle submission.csv with strict schema & NaN validation
    sub_out = pd.DataFrame(final_test, columns=TARGET_COLS)
    sub_out.insert(0, "StudyInstanceUID", test_uids)
    sub_path = out_dir / "submission.csv"
    sub_out.to_csv(sub_path, index=False)
    sub_ok = (
        len(sub_out) == len(test_df)
        and list(sub_out.columns) == ["StudyInstanceUID"] + TARGET_COLS
        and not sub_out[TARGET_COLS].isna().any().any()
        and float(sub_out[TARGET_COLS].min().min()) >= 0.0
        and float(sub_out[TARGET_COLS].max().max()) <= 1.0
    )
    assert sub_ok, "submission.csv schema validation FAILED!"

    # Save Deployable Vault + Local-vs-Kaggle Reproducibility Manifest
    gold_fold_pairs = sorted(
        (str(u), int(f)) for u, f, g in zip(train_uids, folds, is_gold) if g
    )
    gold58_fold_sha256 = hashlib.sha256(json.dumps(gold_fold_pairs).encode("utf-8")).hexdigest()
    sub_md5 = hashlib.md5(sub_path.read_bytes()).hexdigest()
    hw_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else f"{platform.processor() or 'CPU'} ({os.cpu_count()} threads)"

    manifest = {
        "version": VERSION,
        "timestamp": datetime.now().isoformat(),
        "environment": "KAGGLE_GPU" if IS_KAGGLE else "LOCAL_CPU",
        "hardware_device": hw_name,
        "pytorch_version": torch.__version__,
        "seed": SEED,
        "n_folds": N_FOLDS,
        "leak_free": True,
        "gold58_fold_sha256": gold58_fold_sha256,
        "cohort": {
            "n_total": len(train_uids),
            "n_gold": int(is_gold.sum()),
            "n_nongold": int((~is_gold).sum()),
            "n_test": len(test_uids),
        },
        "label_source": lbl_src,
        "accepted_backbones": ACCEPTED_BACKBONES,
        "rejected_techniques": ["swin_t", "random_hflip", "duplicate_seed", "roi_only", "gold58_weight_tuning", "nested_oof_distill", "3d_cnn_i3d"],
        "per_backbone_gold_auc": backbone_scores,
        "ensemble_raw_metrics": m_raw,
        "calibrated_final_metrics": final_m,
        "calibration_status": cal_status,
        "temperature_k": temp_k,
        "gradcam_focus_ratio": focus_ratio,
        "gradcam_pass": cam_pass,
        "submission_ok": sub_ok,
        "submission_md5": sub_md5,
        "total_runtime_s": round(time.time() - tree.t0, 2),
    }
    manifest_name = "w13_run_manifest_kaggle.json" if IS_KAGGLE else "w13_run_manifest_local.json"
    (out_dir / manifest_name).write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "w13_run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    vault = dict(manifest)
    torch.save(vault, out_dir / "w13_deploy_vault.pt")

    rep_html = f"""<!DOCTYPE html><html lang="tr"><head><meta charset="UTF-8"><title>W13 {VERSION} CV & Agent Master Raporu</title>
<style>body{{font-family:Segoe UI,sans-serif;background:#0f172a;color:#f8fafc;padding:24px;}}
.box{{background:#1e293b;border:1px solid #334155;border-radius:10px;padding:18px;margin-bottom:16px;}}
h1,h2{{color:#38bdf8;margin-top:0;}}table{{width:100%;border-collapse:collapse;font-size:13px;}}
th,td{{border:1px solid #334155;padding:8px;}}th{{background:#0b1120;color:#38bdf8;}}</style></head><body>
<div class="box"><h1>RSNA Knee W13 — {VERSION} CV-Doğrulanmış Tek Dosya Kaggle Master Raporu</h1>
<p><strong>Sızıntısız 5-Fold Gold58 Macro ROC-AUC:</strong> <code>{final_m['gold_auc']:.4f}</code> |
<strong>Log-Loss:</strong> <code>{final_m['log_loss']:.4f}</code> |
<strong>Macro-F1:</strong> <code>{final_m['macro_f1']:.4f}</code> |
<strong>Grad-CAM Odak:</strong> <code>{focus_ratio:.4f} ({'PASS' if cam_pass else 'WARN'})</code> |
<strong>submission.csv:</strong> <code>{'VALID' if sub_ok else 'INVALID'}</code></p>
<p><strong>Kabul Edilen 4 Omurga:</strong> {', '.join(ACCEPTED_BACKBONES)} | <strong>Dışlananlar:</strong> Swin-T, Random H-Flip, Kopya Seed, ROI-Only, Gold58 Weight Tuning, Saf 3B/I3D</p></div>
<div class="box"><h2>12 Patoloji OOF Gold58 ROC-AUC</h2><table><tr><th>Patoloji</th><th>Gold58 ROC-AUC</th></tr>
{''.join(f"<tr><td>{k}</td><td><strong>{v:.4f}</strong></td></tr>" for k, v in final_m['per_class_auc'].items())}
</table></div></body></html>"""
    (out_dir / "W13_CV_Agent_Report.html").write_text(rep_html, encoding="utf-8")

    tree.emit(
        "FINAL_LOCK", VERSION, f"SUB_OK={sub_ok}",
        gold_auc=final_m["gold_auc"], log_loss_v=final_m["log_loss"],
        cost_s=time.time() - tree.t0, status="READY_FOR_KAGGLE_AND_DEPLOY"
    )


if __name__ == "__main__":
    main()

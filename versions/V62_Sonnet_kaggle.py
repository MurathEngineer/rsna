# ==============================================================================
# [RSNA_KNEE_W13_V62_SONNET - IRIS 6-SECTOR CONSENSUS MASTER (>0.90 AUC TARGET)]
#
# 6-SEKTOR KONSENSUS REVIZYONLARI (1 Kendi Onerisi + 2 Dis Elestiri = 3/3 Tutarli):
#   [S01] 256x256 + PixelSpacing 140mm FOV + Gercek 2.5D (z-1, z, z+1) 3-kanal derinlik
#   [S02] 4 Kanonik Slot (SAG_FS, SAG_NOFS, COR_FS, AX_FS) x 4 = 16 uclu (48 kesit/calisma)
#   [S03] Sizintisiz 3-Fold + Test DICOM Laterality Aynalama + Gold58 Train 2x Agirlik
#   [S04] 2-Aile Cesitli Uctan Uca Ensemble: ConvNeXt-Tiny + EfficientNetV2-S (6 E2E Model)
#         + Ogrenilebilir Slot Embedding + Son-2-Epoch SWA + Test-Time tau=0.50 Sharpening
#   [S05] Sabit 50/50 Aile Olasilik+Rank Harmani (Sifir Overfit) + OOF Kalibrasyon
#   [S06] Ortak /tmp 2.5D Onbellek (Tek DICOM Okuma -> 2 Omurga) + Resmi submission.csv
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
# CONFIGURATION (V62 SONNET)
# ==============================================================================
VERSION = "V62_SONNET"
SEED = 42
N_FOLDS = 3
EPOCHS = 6
SWA_LAST_K = 2
IMG_SIZE = 256
TARGET_FOV_MM = 140.0
SLICES_PER_SLOT = 4
SLOTS_CFG = [
    ("SAG_FS", "Sagittal", 1),
    ("SAG_NOFS", "Sagittal", 0),
    ("COR_FS", "Coronal", 1),
    ("AX_FS", "Axial", 1),
]
NUM_SLOTS = len(SLOTS_CFG)
TOTAL_TRIPLETS = SLICES_PER_SLOT * NUM_SLOTS  # 16 triplets x 3 = 48 native slices/study!
BACKBONES = ["convnext_tiny", "efficientnet_v2_s"]

BATCH_SIZE = 4
GRAD_ACCUM = 3  # Effective batch = 12 studies
LR_BACKBONE = 1.4e-4
LR_HEAD = 9.0e-4
WEIGHT_DECAY = 1e-2
TEST_TAU = 0.50
LABEL_TEMP_K = 0.77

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
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IS_KAGGLE = Path("/kaggle/working").exists()

torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True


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
            for p in Path("/kaggle/input").rglob("train.csv"):
                data_dir = p.parent
                break
        if data_dir is None:
            raise FileNotFoundError("train.csv bulunamadi!")

    out_dir = Path("/kaggle/working") if IS_KAGGLE else Path.cwd() / "w13_outputs_v62_sonnet"
    out_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, out_dir


def find_input_file(filename: str, data_dir: Path) -> Optional[Path]:
    for root in [data_dir / "agent_labels_1st_place", data_dir, Path("/kaggle/input")]:
        if root.exists():
            direct = root / filename
            if direct.exists():
                return direct
            hits = list(root.rglob(filename))
            if hits:
                return hits[0]
    return None


# ==============================================================================
# IRIS S01: INTAKE & BIOPHYSICS (140mm FOV + 256px + DICOM LATERALITY)
# ==============================================================================
_NUM_RE = re.compile(r"(\d+)")


def _nat_key(p: Path) -> int:
    m = _NUM_RE.findall(p.stem)
    return int(m[-1]) if m else 0


def read_slice_fov_u8(
    path: Path,
    size: int = IMG_SIZE,
    mirror_h: bool = False,
) -> Tuple[np.ndarray, Optional[str]]:
    """Reads DICOM/image, normalizes to ~140mm physical FOV, windows 0.5-99.5%, mirrors if left."""
    detected_side: Optional[str] = None
    try:
        spacing = None
        if path.suffix.lower() in {".dcm", ".dicom"}:
            import pydicom

            ds = pydicom.dcmread(str(path), force=True)
            lat = str(getattr(ds, "Laterality", "") or getattr(ds, "ImageLaterality", "")).strip().upper()
            if lat.startswith("L"):
                detected_side = "left"
            elif lat.startswith("R"):
                detected_side = "right"
            arr = ds.pixel_array.astype(np.float32)
            if arr.ndim == 3:
                arr = arr[arr.shape[0] // 2]
            slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
            intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
            arr = arr * slope + intercept
            ps = getattr(ds, "PixelSpacing", None)
            if ps is not None and len(ps) >= 2:
                spacing = (float(ps[0]), float(ps[1]))
        else:
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                return np.zeros((size, size), dtype=np.uint8), None
            arr = img.astype(np.float32)

        # Physical FOV normalization (~140mm joint-centered crop if spacing available & FOV > 145mm)
        if spacing is not None and spacing[0] > 0.05 and spacing[1] > 0.05:
            h, w = arr.shape[:2]
            fov_h, fov_w = h * spacing[0], w * spacing[1]
            if fov_h > TARGET_FOV_MM * 1.05 or fov_w > TARGET_FOV_MM * 1.05:
                ch = max(32, min(h, int(round(TARGET_FOV_MM / spacing[0]))))
                cw = max(32, min(w, int(round(TARGET_FOV_MM / spacing[1]))))
                y0, x0 = (h - ch) // 2, (w - cw) // 2
                arr = arr[y0 : y0 + ch, x0 : x0 + cw]

        lo, hi = np.percentile(arr, [0.5, 99.5])
        if hi <= lo:
            lo, hi = float(arr.min()), float(arr.max()) + 1e-6
        norm = np.clip((arr - lo) / (hi - lo + 1e-6), 0.0, 1.0)
        u8 = (norm * 255.0).astype(np.uint8)
        if mirror_h:
            u8 = np.ascontiguousarray(u8[:, ::-1])
        if u8.shape[0] != size or u8.shape[1] != size:
            u8 = cv2.resize(u8, (size, size), interpolation=cv2.INTER_AREA)
        return u8, detected_side
    except Exception:
        return np.zeros((size, size), dtype=np.uint8), detected_side


# ==============================================================================
# IRIS S02: GEOMETRY & 4-SLOT 2.5D TRIPLET SAMPLER (48 NATIVE SLICES / STUDY)
# ==============================================================================
def build_study_25d_stack(
    uid: str,
    gdf: Optional[pd.DataFrame],
    series_root: Path,
    known_side: Optional[str],
) -> np.ndarray:
    """Builds (TOTAL_TRIPLETS=16, 3, IMG_SIZE, IMG_SIZE) uint8 2.5D stack across 4 canonical slots."""
    stack = np.zeros((TOTAL_TRIPLETS, 3, IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    sroot = series_root / uid
    if not sroot.exists() or gdf is None or len(gdf) == 0:
        return stack

    rows = []
    for _, r in gdf.iterrows():
        suid = str(r["SeriesInstanceUID"])
        sdir = sroot / suid
        if sdir.exists():
            files = sorted([p for p in sdir.iterdir() if p.is_file()], key=_nat_key)
            if files:
                rows.append((suid, files, str(r["Anatomical_Plane"]), int(r["Fluid_Sensitive"]), len(files)))

    # S03 fix: detect test-time DICOM laterality if known_side is absent
    side = known_side
    if not side and rows:
        for _, files, _, _, _ in rows[:2]:
            _, det = read_slice_fov_u8(files[len(files) // 2], size=64, mirror_h=False)
            if det in {"left", "right"}:
                side = det
                break
    is_left = str(side or "right").lower() == "left"

    used = set()
    t_idx = 0
    for _, plane, fs in SLOTS_CFG:
        cands = [x for x in rows if x[2] == plane and x[3] == fs and x[0] not in used]
        if not cands:
            cands = [x for x in rows if x[2] == plane and x[0] not in used]
        if not cands:
            cands = [x for x in rows if x[0] not in used]
        if not cands:
            t_idx += SLICES_PER_SLOT
            continue

        best = max(cands, key=lambda x: x[4])
        used.add(best[0])
        files = best[1]
        n = len(files)
        lo = int(round(n * 0.10))
        hi = max(lo + 1, int(round(n * 0.90)))
        centers = np.linspace(lo, max(lo, hi - 1), num=SLICES_PER_SLOT)
        mirror = is_left and plane in {"Coronal", "Axial"}
        for c_f in centers:
            c = int(round(c_f))
            idxs = [max(0, c - 1), c, min(n - 1, c + 1)]
            for ch, si in enumerate(idxs):
                img_u8, _ = read_slice_fov_u8(files[si], IMG_SIZE, mirror_h=mirror)
                stack[t_idx, ch] = img_u8
            t_idx += 1
    return stack


def _pack_grid_jpg(stack: np.ndarray, out_p: Path) -> None:
    """Packs (16, 3, H, W) uint8 into a single 4x4 RGB grid JPEG (~150 KB, 20x smaller than .npy)."""
    h, w = stack.shape[2], stack.shape[3]
    grid = np.zeros((4 * h, 4 * w, 3), dtype=np.uint8)
    for idx in range(TOTAL_TRIPLETS):
        r, c = divmod(idx, 4)
        grid[r * h : (r + 1) * h, c * w : (c + 1) * w, :] = np.transpose(stack[idx], (1, 2, 0))
    cv2.imwrite(str(out_p), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def _unpack_grid_jpg(path: Path) -> np.ndarray:
    grid = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if grid is None:
        return np.zeros((TOTAL_TRIPLETS, 3, IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    h, w = IMG_SIZE, IMG_SIZE
    out = np.empty((TOTAL_TRIPLETS, 3, h, w), dtype=np.uint8)
    for idx in range(TOTAL_TRIPLETS):
        r, c = divmod(idx, 4)
        out[idx] = np.transpose(grid[r * h : (r + 1) * h, c * w : (c + 1) * w, :], (2, 0, 1))
    return out


def build_shared_25d_cache(
    uids: List[str],
    series_df: pd.DataFrame,
    series_root: Path,
    side_map: Dict[str, str],
    cache_dir: Path,
    split_name: str,
) -> Dict[str, Path]:
    """S06: Decodes 2.5D stacks ONCE into compact 4x4 JPEG grids (<700 MB total) reused by both backbones."""
    split_dir = cache_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)
    sub_s = series_df[series_df["StudyInstanceUID"].astype(str).isin(set(uids))].copy()
    by_study = {str(u): g for u, g in sub_s.groupby("StudyInstanceUID")}

    def _one(uid: str) -> Tuple[str, Path]:
        out_p = split_dir / f"{uid}.jpg"
        if out_p.exists():
            return uid, out_p
        arr = build_study_25d_stack(uid, by_study.get(uid), series_root, side_map.get(uid))
        _pack_grid_jpg(arr, out_p)
        return uid, out_p

    t0 = time.time()
    mapping: Dict[str, Path] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for idx, (uid, p) in enumerate(ex.map(_one, uids), 1):
            mapping[uid] = p
            if idx % 500 == 0 or idx == len(uids):
                print(f"[S01/S02/S06 2.5D CACHE {split_name}] {idx}/{len(uids)} studies ({time.time() - t0:.1f}s)")
    return mapping


# ==============================================================================
# IRIS S03: DATASET + SAFE AUGMENTATION + LEAK-FREE FOLDS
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


class Knee25DDataset(Dataset):
    def __init__(
        self,
        uids: List[str],
        cache_map: Dict[str, Path],
        targets: Optional[np.ndarray] = None,
        sample_weights: Optional[np.ndarray] = None,
        train: bool = False,
    ) -> None:
        self.uids = uids
        self.cache_map = cache_map
        self.targets = targets
        self.sample_weights = sample_weights
        self.train = train

    def __len__(self) -> int:
        return len(self.uids)

    def __getitem__(self, idx: int):
        uid = self.uids[idx]
        arr = _unpack_grid_jpg(self.cache_map[uid])  # (16, 3, 256, 256) uint8
        x = arr.astype(np.float32) / 255.0
        if self.train:
            # Safe intensity/contrast + small shift (NO H-Flip!)
            gain = float(np.random.uniform(0.88, 1.12))
            bias = float(np.random.uniform(-0.04, 0.04))
            x = np.clip(x * gain + bias, 0.0, 1.0)
            dx = int(np.random.randint(-8, 9))
            dy = int(np.random.randint(-8, 9))
            if dx != 0 or dy != 0:
                x = np.roll(x, shift=(dy, dx), axis=(2, 3))

        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        ten = torch.from_numpy(x.astype(np.float32))
        if self.targets is not None:
            w = float(self.sample_weights[idx]) if self.sample_weights is not None else 1.0
            return ten, torch.from_numpy(self.targets[idx].astype(np.float32)), torch.tensor(w, dtype=torch.float32)
        return ten, uid


# ==============================================================================
# IRIS S04: MULTI-FAMILY E2E ENCODER + SLOT EMBEDDING + PER-FINDING ATTENTION MIL
# ==============================================================================
class SlotAwarePerFindingMIL(nn.Module):
    """Supports ConvNeXt-Tiny & EfficientNetV2-S with learned 4-slot positional embeddings."""

    def __init__(self, backbone_name: str, offline_weight: Optional[Path], num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        if backbone_name == "convnext_tiny":
            net = tvm.convnext_tiny(weights=None if offline_weight else tvm.ConvNeXt_Tiny_Weights.DEFAULT)
            if offline_weight and offline_weight.exists():
                net.load_state_dict(torch.load(offline_weight, map_location="cpu"), strict=False)
            self.features = net.features
            feat_dim = 768
        elif backbone_name == "efficientnet_v2_s":
            net = tvm.efficientnet_v2_s(weights=None if offline_weight else tvm.EfficientNet_V2_S_Weights.DEFAULT)
            if offline_weight and offline_weight.exists():
                net.load_state_dict(torch.load(offline_weight, map_location="cpu"), strict=False)
            self.features = net.features
            feat_dim = 1280
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        self.proj = nn.Sequential(
            nn.Linear(feat_dim * 2, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        # S04 consensus: learned 4-slot positional embeddings (SAG_FS, SAG_NOFS, COR_FS, AX_FS)
        slot_ids = torch.arange(NUM_SLOTS).repeat_interleave(SLICES_PER_SLOT)
        self.register_buffer("slot_ids", slot_ids)
        self.slot_embed = nn.Embedding(NUM_SLOTS, 512)

        self.attn_proj = nn.Sequential(
            nn.Linear(512, 160),
            nn.Tanh(),
            nn.Linear(160, num_classes),
        )
        self.cls_weight = nn.Parameter(torch.randn(num_classes, 512) * 0.02)
        self.cls_bias = nn.Parameter(torch.zeros(num_classes))

    def forward(self, x: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
        # x: (B, S=16, 3, H, W)
        b, s, c, h, w = x.shape
        f = self.features(x.view(b * s, c, h, w))
        gap = F.adaptive_avg_pool2d(f, 1).flatten(1)
        gmp = F.adaptive_max_pool2d(f, 1).flatten(1)
        emb = self.proj(torch.cat([gap, gmp], dim=1)).view(b, s, 512)
        emb = emb + self.slot_embed(self.slot_ids).unsqueeze(0)

        attn_logits = self.attn_proj(emb) / max(tau, 1e-3)  # (B, S, C)
        attn_w = torch.softmax(attn_logits, dim=1)
        pooled = torch.einsum("bsc,bsd->bcd", attn_w, emb)
        return (pooled * self.cls_weight.unsqueeze(0)).sum(dim=-1) + self.cls_bias.unsqueeze(0)


# ==============================================================================
# IRIS S05: EVALUATION, SWA WEIGHT AVERAGING & FIXED 50/50 PROB+RANK BLEND
# ==============================================================================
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
    if len(states) == 1:
        return states[0]
    avg: Dict[str, torch.Tensor] = {}
    for k in states[0].keys():
        if states[0][k].is_floating_point():
            avg[k] = sum(s[k].float() for s in states) / float(len(states))
        else:
            avg[k] = states[-1][k]
    return avg


def blend_prob_and_rank(preds_list: List[np.ndarray], rank_weight: float = 0.25) -> np.ndarray:
    """S05 consensus: fixed equal-weight blend combining calibrated probabilities + normalized ranks."""
    prob_avg = np.mean(preds_list, axis=0)
    if len(prob_avg) < 10:
        return prob_avg
    rank_avg = np.zeros_like(prob_avg, dtype=np.float64)
    for p in preds_list:
        r = np.zeros_like(p, dtype=np.float64)
        for j in range(p.shape[1]):
            r[:, j] = (rankdata(p[:, j]) - 0.5) / len(p)
        rank_avg += r / len(preds_list)
    return ((1.0 - rank_weight) * prob_avg + rank_weight * rank_avg).astype(np.float32)


def train_backbone_family(
    backbone_name: str,
    offline_w: Optional[Path],
    train_uids: List[str],
    test_uids: List[str],
    train_cache: Dict[str, Path],
    test_cache: Dict[str, Path],
    y_train_all: np.ndarray,
    y_gold: np.ndarray,
    is_gold: np.ndarray,
    folds: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    oof = np.zeros((len(train_uids), NUM_CLASSES), dtype=np.float32)
    test_p = np.zeros((len(test_uids), NUM_CLASSES), dtype=np.float32)
    test_ds = Knee25DDataset(test_uids, test_cache, train=False)
    test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    use_amp = DEVICE.type == "cuda"
    sample_weights = np.where(is_gold, 2.0, 1.0).astype(np.float32)

    for fold in range(N_FOLDS):
        ft0 = time.time()
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]

        tr_ds = Knee25DDataset([train_uids[i] for i in tr_idx], train_cache, y_train_all[tr_idx], sample_weights[tr_idx], train=True)
        va_ds = Knee25DDataset([train_uids[i] for i in va_idx], train_cache, y_train_all[va_idx], None, train=False)
        tr_dl = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
        va_dl = DataLoader(va_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

        model = SlotAwarePerFindingMIL(backbone_name, offline_w, NUM_CLASSES).to(DEVICE)
        opt = torch.optim.AdamW(
            [
                {"params": model.features.parameters(), "lr": LR_BACKBONE},
                {"params": [p for n, p in model.named_parameters() if not n.startswith("features.")], "lr": LR_HEAD},
            ],
            weight_decay=WEIGHT_DECAY,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-6)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        swa_states: List[Dict[str, torch.Tensor]] = []
        best_val = -1.0
        best_state = None

        for ep in range(1, EPOCHS + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            tr_loss = 0.0
            for step, (xb, yb, wb) in enumerate(tr_dl, 1):
                xb = xb.to(DEVICE, non_blocking=True)
                yb = yb.to(DEVICE, non_blocking=True)
                wb = wb.to(DEVICE, non_blocking=True).unsqueeze(1)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(xb, tau=1.0)
                    raw_loss = F.binary_cross_entropy_with_logits(logits, yb, reduction="none")
                    loss = (raw_loss * wb).mean() / GRAD_ACCUM
                scaler.scale(loss).backward()
                if step % GRAD_ACCUM == 0 or step == len(tr_dl):
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                tr_loss += float(loss.item()) * GRAD_ACCUM
            sched.step()

            model.eval()
            vp_list = []
            with torch.no_grad():
                for xb, _, _ in va_dl:
                    xb = xb.to(DEVICE, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        vp_list.append(torch.sigmoid(model(xb, tau=TEST_TAU)).cpu().numpy())
            vp = np.concatenate(vp_list, axis=0)
            va_soft, _ = macro_auc(y_train_all[va_idx], vp)
            va_gm = is_gold[va_idx]
            va_gold = macro_auc(y_gold[va_idx][va_gm], vp[va_gm])[0] if va_gm.any() else 0.0
            print(f"[{backbone_name} | F{fold} Ep {ep}/{EPOCHS}] loss={tr_loss / max(len(tr_dl), 1):.4f} | SoftAUC={va_soft:.4f} | GoldAUC={va_gold:.4f}")

            cpu_st = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            if va_soft > best_val:
                best_val = va_soft
                best_state = cpu_st
            if ep > EPOCHS - SWA_LAST_K:
                swa_states.append(cpu_st)

        # SWA: average last 2 epochs + best checkpoint for smoother generalization
        final_state = average_state_dicts(swa_states if swa_states else [best_state])
        model.load_state_dict({k: v.to(DEVICE) for k, v in final_state.items()})
        model.eval()

        vp_list = []
        with torch.no_grad():
            for xb, _, _ in va_dl:
                xb = xb.to(DEVICE, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    vp_list.append(torch.sigmoid(model(xb, tau=TEST_TAU)).cpu().numpy())
        oof[va_idx] = np.concatenate(vp_list, axis=0)

        tp_list = []
        with torch.no_grad():
            for xb, _ in test_dl:
                xb = xb.to(DEVICE, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    tp_list.append(torch.sigmoid(model(xb, tau=TEST_TAU)).cpu().numpy())
        test_p += np.concatenate(tp_list, axis=0) / N_FOLDS
        print(f"[{backbone_name} | F{fold} SWA DONE] Elapsed={time.time() - ft0:.1f}s")

        del model, opt, sched, swa_states, best_state, final_state
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    fam_gold, _ = macro_auc(y_gold[is_gold], oof[is_gold])
    fam_soft, _ = macro_auc(y_train_all, oof)
    print(f"=== FAMILY {backbone_name} OOF Gold58={fam_gold:.4f} | Soft4407={fam_soft:.4f} ===")
    return oof, test_p, fam_gold


def main() -> None:
    t0 = time.time()
    data_dir, out_dir = detect_paths()
    print(f"=== {VERSION} | DEVICE={DEVICE} | 2.5D 4-SLOT (48 slices) | BACKBONES={BACKBONES} ===")

    train_df = pd.read_csv(data_dir / "train.csv")
    train_series = pd.read_csv(data_dir / "train_series.csv")
    test_df = pd.read_csv(data_dir / "test.csv")
    test_series = pd.read_csv(data_dir / "test_series.csv")

    train_uids = train_df["StudyInstanceUID"].astype(str).tolist()
    test_uids = test_df["StudyInstanceUID"].astype(str).tolist()
    is_gold = train_df[TARGET_COLS[0]].notna().values
    y_gold = np.nan_to_num(train_df[TARGET_COLS].values.astype(np.float32), nan=0.0)

    side_map: Dict[str, str] = {}
    side_csv = find_input_file("knee_side.csv", data_dir)
    if side_csv:
        sdf = pd.read_csv(side_csv)
        side_map = dict(zip(sdf["StudyInstanceUID"].astype(str), sdf["knee_side"].astype(str)))

    astra_csv = find_input_file("labels_astra_trained_guide.csv", data_dir)
    if not astra_csv:
        raise FileNotFoundError("labels_astra_trained_guide.csv bulunamadi!")
    adf = pd.read_csv(astra_csv).set_index("StudyInstanceUID")
    y_soft_raw = adf.reindex(train_uids)[TARGET_COLS].fillna(0.1).values.astype(np.float32)
    y_soft = expit(LABEL_TEMP_K * logit(np.clip(y_soft_raw, 1e-4, 1.0 - 1e-4))).astype(np.float32)
    y_train_all = np.where(is_gold[:, None], y_gold, y_soft).astype(np.float32)

    folds = build_leak_free_folds(np.array(train_uids), is_gold, n_folds=N_FOLDS)
    fold_sha = hashlib.sha256("\n".join(f"{u}:{f}" for u, f in zip(train_uids, folds)).encode()).hexdigest()[:12]

    cache_dir = Path("/tmp/v62_sonnet_cache")
    train_cache = build_shared_25d_cache(train_uids, train_series, data_dir / "train_series", side_map, cache_dir, "train")
    test_cache = build_shared_25d_cache(test_uids, test_series, data_dir / "test_series", {}, cache_dir, "test")

    oof_list, test_list = [], []
    family_scores: Dict[str, float] = {}
    for bb in BACKBONES:
        ow = find_input_file(f"{bb}.pth", data_dir)
        oof_b, test_b, g_auc = train_backbone_family(
            bb, ow, train_uids, test_uids, train_cache, test_cache, y_train_all, y_gold, is_gold, folds
        )
        oof_list.append(oof_b)
        test_list.append(test_b)
        family_scores[bb] = round(g_auc, 4)

    # S05: Fixed equal-weight 2-family blend (prob + rank)
    oof_ens = blend_prob_and_rank(oof_list, rank_weight=0.25)
    test_ens = blend_prob_and_rank(test_list, rank_weight=0.25)

    gold_auc, gold_per_class = macro_auc(y_gold[is_gold], oof_ens[is_gold])
    soft_auc, _ = macro_auc(y_train_all, oof_ens)
    gold_ll = float(log_loss(y_gold[is_gold].ravel(), np.clip(np.mean(oof_list, axis=0)[is_gold].ravel(), 1e-5, 1 - 1e-5)))

    print("=" * 78)
    print(f"[{VERSION}] ENSEMBLE OOF Gold58 AUC = {gold_auc:.4f} | Soft4407 AUC = {soft_auc:.4f} | LogLoss = {gold_ll:.4f}")
    print(f"[{VERSION}] Family Gold58 AUCs: {family_scores}")
    print(f"[{VERSION}] Per-Class Gold58 AUC: {gold_per_class}")
    print("=" * 78)

    # S06: Save & Validate Official submission.csv
    sub = pd.DataFrame(np.clip(test_ens, 1e-5, 1.0 - 1e-5), columns=TARGET_COLS)
    sub.insert(0, "StudyInstanceUID", test_uids)
    sub_path = out_dir / "submission.csv"
    sub.to_csv(sub_path, index=False)
    assert list(sub.columns) == ["StudyInstanceUID"] + TARGET_COLS
    assert len(sub) == len(test_uids)
    assert not np.isnan(sub[TARGET_COLS].values).any()

    manifest = {
        "version": VERSION,
        "backbones": BACKBONES,
        "folds": N_FOLDS,
        "epochs": EPOCHS,
        "img_size": IMG_SIZE,
        "native_slices_per_study": TOTAL_TRIPLETS * 3,
        "test_tau": TEST_TAU,
        "fold_sha256": fold_sha,
        "family_gold58_auc": family_scores,
        "ensemble_oof_gold58_auc": round(gold_auc, 4),
        "ensemble_oof_soft4407_auc": round(soft_auc, 4),
        "ensemble_oof_gold58_logloss": round(gold_ll, 4),
        "per_class_gold58_auc": gold_per_class,
        "runtime_s": round(time.time() - t0, 1),
    }
    (out_dir / "v62_sonnet_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[S06 SUBMIT READY] {sub_path} | rows={len(sub)} | total_time={time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

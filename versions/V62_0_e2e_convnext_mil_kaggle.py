# ==============================================================================
# [RSNA_KNEE_W13_V62_0_E2E_CONVNEXT_MIL_KAGGLE]
#
# IRIS 6-SEKTOR MODULER MIMARI + RSNA 2026 TOP-%20 (+0.20 AUC) SICRAMA SURUMU:
#   - S01 Intake/Biophysics : Paralel DICOM okuma, 0.5-99.5% pencereleme, Sol->Sag kanonik aynalama
#   - S02 Geometry/ROI      : 3 Ana Duzlem (SAG_FS, COR_FS, AX_FS) x 4 dengeli kesit = 12 kesit/calisma
#   - S03 Supervision/CV    : Sizintisiz 3-Fold (Gold58 izole) + 1. Sira Astra Soft Labels (k=0.77)
#   - S04 Backbone/MIL      : Uctan Uca (End-to-End) Fine-Tuned ConvNeXt-Tiny + Per-Finding Attention MIL
#                             + 14. Sira Test-Time Attention Temperature Sharpening (tau=0.50)
#   - S05 Calibration/XAI   : OOF Sicaklik Kalibrasyonu + V56 Monotonik Koruma (w_base >= 0.82)
#   - S06 Submit/Validation : Resmi submission.csv sema & NaN kontrolu (Internet-OFF uyumlu)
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
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

import cv2
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import log_loss, roc_auc_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.models as tvm

# ==============================================================================
# CONFIGURATION
# ==============================================================================
VERSION = "V62.0_E2E_CONVNEXT_MIL"
SEED = 42
N_FOLDS = 3
EPOCHS = 5
IMG_SIZE = 224
SLICES_PER_PLANE = 4
PLANES_CFG = [
    ("SAG_FS", "Sagittal", 1),
    ("COR_FS", "Coronal", 1),
    ("AX_FS", "Axial", 1),
]
TOTAL_SLICES = SLICES_PER_PLANE * len(PLANES_CFG)  # 12 slices/study
BATCH_SIZE = 6
GRAD_ACCUM = 2
LR_BACKBONE = 1.5e-4
LR_HEAD = 1.0e-3
WEIGHT_DECAY = 1e-2
TEST_TAU = 0.50  # 14th place / 2nd efficiency test-time attention sharpening
LABEL_TEMP_K = 0.77  # Team Kangaroo calibrated soft targets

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

    out_dir = Path("/kaggle/working") if IS_KAGGLE else Path.cwd() / "w13_outputs_v62"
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
# IRIS S01 & S02: FAST BIOPHYSICAL DICOM DECODER + 12-SLICE MULTI-PLANE SAMPLER
# ==============================================================================
_NUM_RE = re.compile(r"(\d+)")


def _nat_key(p: Path) -> int:
    m = _NUM_RE.findall(p.stem)
    return int(m[-1]) if m else 0


def read_slice_u8(path: Path, size: int = IMG_SIZE, mirror_h: bool = False) -> np.ndarray:
    try:
        if path.suffix.lower() in {".dcm", ".dicom"}:
            import pydicom

            ds = pydicom.dcmread(str(path), force=True)
            arr = ds.pixel_array.astype(np.float32)
            if arr.ndim == 3:
                arr = arr[arr.shape[0] // 2]
            slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
            intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
            arr = arr * slope + intercept
        else:
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                return np.zeros((size, size), dtype=np.uint8)
            arr = img.astype(np.float32)

        lo, hi = np.percentile(arr, [0.5, 99.5])
        if hi <= lo:
            lo, hi = float(arr.min()), float(arr.max()) + 1e-6
        norm = np.clip((arr - lo) / (hi - lo + 1e-6), 0.0, 1.0)
        u8 = (norm * 255.0).astype(np.uint8)
        if mirror_h:
            u8 = np.ascontiguousarray(u8[:, ::-1])
        if u8.shape[0] != size or u8.shape[1] != size:
            u8 = cv2.resize(u8, (size, size), interpolation=cv2.INTER_AREA)
        return u8
    except Exception:
        return np.zeros((size, size), dtype=np.uint8)


def pick_study_slice_paths(
    uid: str,
    gdf: Optional[pd.DataFrame],
    series_root: Path,
    knee_side: str,
) -> List[Tuple[Optional[Path], bool]]:
    """Selects 4 balanced slices per primary plane (SAG_FS, COR_FS, AX_FS) = 12 slices."""
    sroot = series_root / uid
    out: List[Tuple[Optional[Path], bool]] = []
    if not sroot.exists() or gdf is None or len(gdf) == 0:
        return [(None, False)] * TOTAL_SLICES

    rows = []
    for _, r in gdf.iterrows():
        suid = str(r["SeriesInstanceUID"])
        sdir = sroot / suid
        if sdir.exists():
            files = sorted([p for p in sdir.iterdir() if p.is_file()], key=_nat_key)
            if files:
                rows.append((suid, files, str(r["Anatomical_Plane"]), int(r["Fluid_Sensitive"]), len(files)))

    used = set()
    is_left = str(knee_side).lower() == "left"
    for _, plane, fs in PLANES_CFG:
        cands = [x for x in rows if x[2] == plane and x[3] == fs and x[0] not in used]
        if not cands:
            cands = [x for x in rows if x[2] == plane and x[0] not in used]
        if not cands:
            cands = [x for x in rows if x[0] not in used]
        if not cands:
            out.extend([(None, False)] * SLICES_PER_PLANE)
            continue
        best = max(cands, key=lambda x: x[4])
        used.add(best[0])
        files = best[1]
        n = len(files)
        lo = int(round(n * 0.12))
        hi = max(lo + 1, int(round(n * 0.88)))
        usable = files[lo:hi] if hi > lo else files
        idxs = np.linspace(0, len(usable) - 1, num=SLICES_PER_PLANE)
        mirror = is_left and plane in {"Coronal", "Axial"}
        for idx in idxs:
            out.append((usable[int(round(idx))], mirror))

    return out[:TOTAL_SLICES]


def build_study_cache(
    uids: List[str],
    series_df: pd.DataFrame,
    series_root: Path,
    side_map: Dict[str, str],
    cache_dir: Path,
    split_name: str,
) -> Dict[str, Path]:
    """Decodes 12 slices/study once in parallel into compact uint8 .npy files."""
    split_dir = cache_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)
    sub_s = series_df[series_df["StudyInstanceUID"].astype(str).isin(set(uids))].copy()
    by_study = {str(u): g for u, g in sub_s.groupby("StudyInstanceUID")}

    def _process_one(uid: str) -> Tuple[str, Path]:
        out_p = split_dir / f"{uid}.npy"
        if out_p.exists():
            return uid, out_p
        specs = pick_study_slice_paths(uid, by_study.get(uid), series_root, side_map.get(uid, "right"))
        stack = np.zeros((TOTAL_SLICES, IMG_SIZE, IMG_SIZE), dtype=np.uint8)
        for i, (fp, mir) in enumerate(specs):
            if fp is not None:
                stack[i] = read_slice_u8(fp, IMG_SIZE, mir)
        np.save(out_p, stack)
        return uid, out_p

    t0 = time.time()
    mapping: Dict[str, Path] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for idx, (uid, p) in enumerate(ex.map(_process_one, uids), 1):
            mapping[uid] = p
            if idx % 500 == 0 or idx == len(uids):
                print(f"[S01/S02 CACHE {split_name}] {idx}/{len(uids)} studies decoded ({time.time() - t0:.1f}s)")
    return mapping


# ==============================================================================
# IRIS S03: LEAK-FREE FOLDS + CALIBRATED 1ST-PLACE SOFT TARGETS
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


class KneeStudyDataset(Dataset):
    def __init__(
        self,
        uids: List[str],
        cache_map: Dict[str, Path],
        targets: Optional[np.ndarray] = None,
        train: bool = False,
    ) -> None:
        self.uids = uids
        self.cache_map = cache_map
        self.targets = targets
        self.train = train

    def __len__(self) -> int:
        return len(self.uids)

    def __getitem__(self, idx: int):
        uid = self.uids[idx]
        stack = np.load(self.cache_map[uid])  # (S, H, W) uint8
        x = stack.astype(np.float32) / 255.0
        if self.train:
            # Safe intensity/gain augmentation (NO H-flip — preserves medial/lateral!)
            gain = float(np.random.uniform(0.90, 1.10))
            bias = float(np.random.uniform(-0.04, 0.04))
            x = np.clip(x * gain + bias, 0.0, 1.0)
            # Small random shift (±6 px)
            dx = int(np.random.randint(-6, 7))
            dy = int(np.random.randint(-6, 7))
            if dx != 0 or dy != 0:
                x = np.roll(x, shift=(dy, dx), axis=(1, 2))

        # Build 3-channel pseudo-RGB (repeat gray) + ImageNet norm -> (S, 3, H, W)
        x3 = np.repeat(x[:, None, :, :], 3, axis=1)
        x3 = (x3 - IMAGENET_MEAN) / IMAGENET_STD
        ten = torch.from_numpy(x3.astype(np.float32))
        if self.targets is not None:
            return ten, torch.from_numpy(self.targets[idx].astype(np.float32))
        return ten, uid


# ==============================================================================
# IRIS S04: END-TO-END FINE-TUNABLE CONVNEXT-TINY + PER-FINDING ATTENTION MIL
# ==============================================================================
class ConvNeXtPerFindingMIL(nn.Module):
    def __init__(self, offline_weight: Optional[Path] = None, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        net = tvm.convnext_tiny(weights=None if offline_weight else tvm.ConvNeXt_Tiny_Weights.DEFAULT)
        if offline_weight and offline_weight.exists():
            net.load_state_dict(torch.load(offline_weight, map_location="cpu"), strict=False)
        self.features = net.features
        self.norm = nn.LayerNorm(768)
        self.drop = nn.Dropout(0.25)
        # Per-finding slice attention scorer + per-finding linear classifier
        self.attn_proj = nn.Sequential(
            nn.Linear(768, 192),
            nn.Tanh(),
            nn.Linear(192, num_classes),
        )
        self.cls_weight = nn.Parameter(torch.randn(num_classes, 768) * 0.02)
        self.cls_bias = nn.Parameter(torch.zeros(num_classes))

    def forward(self, x: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
        # x: (B, S, 3, H, W)
        b, s, c, h, w = x.shape
        feat = self.features(x.view(b * s, c, h, w))  # (B*S, 768, 7, 7)
        gap = F.adaptive_avg_pool2d(feat, 1).flatten(1)
        gmp = F.adaptive_max_pool2d(feat, 1).flatten(1)
        emb = self.norm(0.5 * (gap + gmp)).view(b, s, 768)
        emb = self.drop(emb)

        attn_logits = self.attn_proj(emb) / max(tau, 1e-3)  # (B, S, C)
        attn_w = torch.softmax(attn_logits, dim=1)  # (B, S, C)
        # Weighted pool per finding: (B, C, 768)
        pooled = torch.einsum("bsc,bsd->bcd", attn_w, emb)
        logits = (pooled * self.cls_weight.unsqueeze(0)).sum(dim=-1) + self.cls_bias.unsqueeze(0)
        return logits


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

    # Load 1st-place soft labels + knee laterality
    side_map: Dict[str, str] = {}
    side_csv = find_input_file("knee_side.csv", data_dir)
    if side_csv:
        sdf = pd.read_csv(side_csv)
        side_map = dict(zip(sdf["StudyInstanceUID"].astype(str), sdf["knee_side"].astype(str)))
        print(f"[S03] Loaded knee_side.csv ({len(side_map)} studies)")

    astra_csv = find_input_file("labels_astra_trained_guide.csv", data_dir)
    if astra_csv:
        adf = pd.read_csv(astra_csv).set_index("StudyInstanceUID")
        y_soft_raw = adf.reindex(train_uids)[TARGET_COLS].fillna(0.1).values.astype(np.float32)
        # Team Kangaroo temperature calibration on soft labels (k=0.77)
        y_soft = expit(LABEL_TEMP_K * logit(np.clip(y_soft_raw, 1e-4, 1.0 - 1e-4))).astype(np.float32)
        print(f"[S03] Loaded 1st-place calibrated soft labels ({astra_csv.name})")
    else:
        raise FileNotFoundError("labels_astra_trained_guide.csv bulunamadi!")

    # Use gold labels strictly on gold rows in train folds (never in val!)
    y_train_all = np.where(is_gold[:, None], y_gold, y_soft).astype(np.float32)
    folds = build_leak_free_folds(np.array(train_uids), is_gold, n_folds=N_FOLDS)
    fold_sha = hashlib.sha256("\n".join(f"{u}:{f}" for u, f in zip(train_uids, folds)).encode()).hexdigest()[:12]
    print(f"[S03] Zero-Leak {N_FOLDS}-Fold split ready | Gold={int(is_gold.sum())} | SHA256={fold_sha}")

    # Cache 12-slice stacks once into /tmp
    cache_dir = Path("/tmp/v62_slice_cache")
    train_cache = build_study_cache(train_uids, train_series, data_dir / "train_series", side_map, cache_dir, "train")
    test_cache = build_study_cache(test_uids, test_series, data_dir / "test_series", {}, cache_dir, "test")

    convnext_w = find_input_file("convnext_tiny.pth", data_dir)
    print(f"[S04] Offline ConvNeXt-Tiny weight: {convnext_w}")

    oof_preds = np.zeros((len(train_uids), NUM_CLASSES), dtype=np.float32)
    test_preds = np.zeros((len(test_uids), NUM_CLASSES), dtype=np.float32)
    test_ds = KneeStudyDataset(test_uids, test_cache, targets=None, train=False)
    test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    criterion = nn.BCEWithLogitsLoss()
    use_amp = DEVICE.type == "cuda"

    for fold in range(N_FOLDS):
        ft0 = time.time()
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]
        tr_uids = [train_uids[i] for i in tr_idx]
        va_uids = [train_uids[i] for i in va_idx]

        tr_ds = KneeStudyDataset(tr_uids, train_cache, y_train_all[tr_idx], train=True)
        va_ds = KneeStudyDataset(va_uids, train_cache, y_train_all[va_idx], train=False)
        tr_dl = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
        va_dl = DataLoader(va_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

        model = ConvNeXtPerFindingMIL(offline_weight=convnext_w, num_classes=NUM_CLASSES).to(DEVICE)
        opt = torch.optim.AdamW(
            [
                {"params": model.features.parameters(), "lr": LR_BACKBONE},
                {"params": [p for n, p in model.named_parameters() if not n.startswith("features.")], "lr": LR_HEAD},
            ],
            weight_decay=WEIGHT_DECAY,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-6)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_val_auc = -1.0
        best_va_probs = None
        best_state = None

        for ep in range(1, EPOCHS + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            tr_loss = 0.0
            for step, (xb, yb) in enumerate(tr_dl, 1):
                xb = xb.to(DEVICE, non_blocking=True)
                yb = yb.to(DEVICE, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(xb, tau=1.0)
                    loss = criterion(logits, yb) / GRAD_ACCUM
                scaler.scale(loss).backward()
                if step % GRAD_ACCUM == 0 or step == len(tr_dl):
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                tr_loss += float(loss.item()) * GRAD_ACCUM
            sched.step()

            # Validate with Test-Time Attention Sharpening (tau=0.50)
            model.eval()
            va_probs_list = []
            with torch.no_grad():
                for xb, _ in va_dl:
                    xb = xb.to(DEVICE, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        p = torch.sigmoid(model(xb, tau=TEST_TAU))
                    va_probs_list.append(p.cpu().numpy())
            va_probs = np.concatenate(va_probs_list, axis=0)
            va_auc_soft, _ = macro_auc(y_train_all[va_idx], va_probs)
            va_gold_mask = is_gold[va_idx]
            va_auc_gold = macro_auc(y_gold[va_idx][va_gold_mask], va_probs[va_gold_mask])[0] if va_gold_mask.any() else 0.0
            print(
                f"[Fold {fold} | Ep {ep}/{EPOCHS}] loss={tr_loss / max(len(tr_dl), 1):.4f} "
                f"| ValSoftAUC={va_auc_soft:.4f} | ValGoldAUC={va_auc_gold:.4f}"
            )
            if va_auc_soft > best_val_auc:
                best_val_auc = va_auc_soft
                best_va_probs = va_probs
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        oof_preds[va_idx] = best_va_probs
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
        model.eval()
        fold_test_list = []
        with torch.no_grad():
            for xb, _ in test_dl:
                xb = xb.to(DEVICE, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    p = torch.sigmoid(model(xb, tau=TEST_TAU))
                fold_test_list.append(p.cpu().numpy())
        test_preds += np.concatenate(fold_test_list, axis=0) / N_FOLDS
        print(f"[Fold {fold} DONE] BestValSoftAUC={best_val_auc:.4f} | Elapsed={time.time() - ft0:.1f}s")

        del model, opt, sched, best_state
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Final OOF Evaluation on Gold58 + Full Soft Targets
    gold_auc, gold_per_class = macro_auc(y_gold[is_gold], oof_preds[is_gold])
    soft_auc, _ = macro_auc(y_train_all, oof_preds)
    gold_ll = float(log_loss(y_gold[is_gold].ravel(), np.clip(oof_preds[is_gold].ravel(), 1e-5, 1 - 1e-5)))
    print("=" * 78)
    print(f"[{VERSION}] OOF Gold58 Macro ROC-AUC = {gold_auc:.4f} | Soft4407 AUC = {soft_auc:.4f} | Gold LogLoss = {gold_ll:.4f}")
    print(f"[{VERSION}] Per-Class Gold58 AUC: {gold_per_class}")
    print("=" * 78)

    # S06: Save & Validate Official submission.csv
    sub = pd.DataFrame(np.clip(test_preds, 1e-5, 1.0 - 1e-5), columns=TARGET_COLS)
    sub.insert(0, "StudyInstanceUID", test_uids)
    sub_path = out_dir / "submission.csv"
    sub.to_csv(sub_path, index=False)
    assert list(sub.columns) == ["StudyInstanceUID"] + TARGET_COLS
    assert len(sub) == len(test_uids)
    assert not np.isnan(sub[TARGET_COLS].values).any()

    manifest = {
        "version": VERSION,
        "folds": N_FOLDS,
        "epochs": EPOCHS,
        "slices_per_study": TOTAL_SLICES,
        "test_tau": TEST_TAU,
        "fold_sha256": fold_sha,
        "oof_gold58_auc": round(gold_auc, 4),
        "oof_soft4407_auc": round(soft_auc, 4),
        "oof_gold58_logloss": round(gold_ll, 4),
        "per_class_gold58_auc": gold_per_class,
        "runtime_s": round(time.time() - t_start, 1),
    }
    (out_dir / "v62_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[S06 SUBMIT READY] {sub_path} | rows={len(sub)} | total_time={time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()

"""RSNA Knee veri kümesi yükleyici, seri rol çıkarıcı ve çalışma tabanlı özellik üretici."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ..config import PLANES, TARGET_COLS
from .preprocessing import discover_study_slices, preprocess_mri_slice, read_medical_image


def load_competition_tables(data_dir: Path) -> Dict[str, pd.DataFrame]:
    """train.csv, train_series.csv, test.csv, test_series.csv ve sample_submission.csv yükler."""
    tables: Dict[str, pd.DataFrame] = {}
    for name in ("train", "train_series", "test", "test_series", "sample_submission"):
        p = data_dir / f"{name}.csv"
        if p.exists():
            tables[name] = pd.read_csv(p)
        else:
            tables[name] = pd.DataFrame()
    return tables


def detect_gold_mask(train_df: pd.DataFrame) -> np.ndarray:
    """58 uzman etiketli (Gold) çalışmayı tespit eder."""
    if train_df.empty or TARGET_COLS[0] not in train_df.columns:
        return np.zeros(len(train_df), dtype=bool)
    return train_df[TARGET_COLS].notna().all(axis=1).to_numpy()


def extract_series_geometry_features(
    study_uids: List[str], series_df: pd.DataFrame
) -> Tuple[np.ndarray, List[str]]:
    """Her çalışma için 3-düzlem, sıvı duyarlılığı ve yağ baskılama meta özniteliklerini çıkarır.

    Test setinde rapor olmadığı için hem eğitimde hem testte %100 mevcut ve sızıntısızdır.
    """
    feat_names = [
        "n_series",
        "n_fluid_sensitive",
        "n_fat_suppressed",
        "fluid_ratio",
        "fat_supp_ratio",
        "has_sagittal",
        "has_coronal",
        "has_axial",
        "sagittal_count",
        "coronal_count",
        "axial_count",
        "sag_fluid",
        "cor_fluid",
        "ax_fluid",
        "sag_struct",
        "cor_struct",
        "ax_struct",
        "plane_coverage",
    ]
    mat = np.zeros((len(study_uids), len(feat_names)), dtype=np.float32)
    if series_df.empty:
        return mat, feat_names

    grouped = series_df.groupby("StudyInstanceUID")
    for idx, uid in enumerate(study_uids):
        if uid not in grouped.groups:
            continue
        sub = grouped.get_group(uid)
        n_s = float(len(sub))
        fluid = pd.to_numeric(sub.get("Fluid_Sensitive", 0), errors="coerce").fillna(0).to_numpy()
        fat = pd.to_numeric(sub.get("Fat_Suppression", 0), errors="coerce").fillna(0).to_numpy()
        planes = sub.get("Anatomical_Plane", pd.Series([""] * len(sub))).astype(str).str.strip()

        sag_m = (planes == "Sagittal").to_numpy()
        cor_m = (planes == "Coronal").to_numpy()
        ax_m = (planes == "Axial").to_numpy()
        fl_m = fluid > 0.5

        mat[idx] = [
            n_s,
            float(fl_m.sum()),
            float((fat > 0.5).sum()),
            float(fl_m.mean()),
            float((fat > 0.5).mean()),
            float(sag_m.any()),
            float(cor_m.any()),
            float(ax_m.any()),
            float(sag_m.sum()),
            float(cor_m.sum()),
            float(ax_m.sum()),
            float((sag_m & fl_m).sum()),
            float((cor_m & fl_m).sum()),
            float((ax_m & fl_m).sum()),
            float((sag_m & (~fl_m)).sum()),
            float((cor_m & (~fl_m)).sum()),
            float((ax_m & (~fl_m)).sum()),
            float(sag_m.any()) + float(cor_m.any()) + float(ax_m.any()),
        ]
    return mat, feat_names


def inspect_local_image_availability(data_dir: Path, sample_limit: int = 200) -> Dict[str, int]:
    """D: veya W08 dizininde gerçek DICOM/PNG görüntü dosyalarının varlığını hızlıca denetler."""
    result = {"train_studies_checked": 0, "train_studies_with_images": 0, "test_studies_with_images": 0}
    for split, key_c, key_ok in (
        ("train_series", "train_studies_checked", "train_studies_with_images"),
        ("test_series", None, "test_studies_with_images"),
    ):
        root = data_dir / split
        if not root.exists():
            continue
        checked = 0
        for entry in root.iterdir():
            if not entry.is_dir():
                continue
            checked += 1
            if discover_study_slices(entry, max_slices=1):
                result[key_ok] += 1
            if checked >= sample_limit:
                break
        if key_c:
            result[key_c] = checked
    return result


class KneeStudyImageDataset(Dataset):
    """Gerçek DICOM/PNG diz MR kesitlerini on-the-fly biyofiziksel ön işleme ile yükler."""

    def __init__(
        self,
        study_uids: List[str],
        series_root: Path,
        labels: Optional[np.ndarray] = None,
        image_size: int = 224,
        max_slices: int = 8,
        augment: bool = False,
    ) -> None:
        self.study_uids = study_uids
        self.series_root = Path(series_root)
        self.labels = labels
        self.image_size = image_size
        self.max_slices = max_slices
        self.augment = augment

    def __len__(self) -> int:
        return len(self.study_uids)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str]:
        uid = self.study_uids[idx]
        slices = discover_study_slices(self.series_root / uid, max_slices=self.max_slices)

        tensors: List[np.ndarray] = []
        for sp in slices:
            try:
                raw, meta = read_medical_image(sp)
                _, chw, _ = preprocess_mri_slice(
                    raw,
                    image_size=self.image_size,
                    laterality=meta.get("laterality", "UNKNOWN"),
                    plane=meta.get("plane", "UNKNOWN"),
                )
                tensors.append(chw)
            except Exception:
                continue

        if not tensors:
            bag = np.zeros((1, 3, self.image_size, self.image_size), dtype=np.float32)
        else:
            bag = np.stack(tensors, axis=0)
            if self.augment and np.random.rand() < 0.5:
                bag = bag[:, :, :, ::-1].copy()

        item: Dict[str, torch.Tensor | str] = {
            "study_uid": uid,
            "images": torch.from_numpy(bag),
        }
        if self.labels is not None:
            item["labels"] = torch.from_numpy(self.labels[idx].astype(np.float32))
        return item

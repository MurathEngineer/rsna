"""IRIS S03 · Supervision & Leakage Guard Sector (Etiket & Doğrulama Ekibi).

Sorumluluklar:
- Sıfır Veri Sızıntısı (Zero Leakage): Aynı StudyInstanceUID asla train & val'de bulunmaz
- Kriptografik Fold SHA-256 imzası (lokal & Kaggle 1:1 tekrarlanabilirlik)
- Rapor + Görüntü Öğretmeni Hibrit Yumuşak Etiket Harmanı (arXiv:2610.40708 + 1. sıra bulgusu):
  * Raporun güçlü olduğu sınıflar (ACL, MCL, PF OA) -> rapor ağırlığı yüksek
  * Raporun sessiz kaldığı sınıflar (Effusion, Synovitis, Contusion, Baker's) -> öğretmen ağırlığı yüksek
"""

from __future__ import annotations

import hashlib
from typing import Dict, List

import numpy as np

# arXiv:2610.40708 & RSNA 2026 EDA bulgusu: raporun sessiz kaldığı patolojiler
SILENT_REPORT_PATHOLOGIES = {"Effusion", "Synovitis", "Contusion", "Baker's"}
EXPLICIT_REPORT_PATHOLOGIES = {"ACL", "MCL", "PF OA"}


def build_leak_free_folds(
    study_uids: np.ndarray,
    is_gold: np.ndarray,
    n_folds: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """StudyInstanceUID bazlı sızıntısız 5-Fold bölünmesi (Gold58 dengeli dağılımlı)."""
    rng = np.random.default_rng(seed)
    uids = np.asarray(study_uids, dtype=str)
    unique_uids, inv = np.unique(uids, return_inverse=True)
    gold_per_uid = np.zeros(len(unique_uids), dtype=bool)
    for i, g in enumerate(is_gold):
        if g:
            gold_per_uid[inv[i]] = True

    uid_folds = np.zeros(len(unique_uids), dtype=np.int64)
    gold_idx = np.where(gold_per_uid)[0]
    ng_idx = np.where(~gold_per_uid)[0]
    rng.shuffle(gold_idx)
    rng.shuffle(ng_idx)
    for k, idx in enumerate(gold_idx):
        uid_folds[idx] = k % n_folds
    for k, idx in enumerate(ng_idx):
        uid_folds[idx] = k % n_folds
    return uid_folds[inv]


def fold_signature_sha256(study_uids: np.ndarray, folds: np.ndarray) -> str:
    """Fold atamalarının değiştirilemez SHA-256 kriptografik parmak izini üretir."""
    pairs = sorted(zip(map(str, study_uids), map(int, folds)))
    payload = "\n".join(f"{u}:{f}" for u, f in pairs).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def blend_report_and_teacher_targets(
    y_report: np.ndarray,
    y_teacher: np.ndarray,
    target_names: List[str],
    silent_teacher_weight: float = 0.65,
    explicit_teacher_weight: float = 0.25,
    default_teacher_weight: float = 0.50,
    temp_k: float = 0.77,
) -> np.ndarray:
    """Rapor ve Görüntü Öğretmeni yumuşak etiketlerini patolojiye özgü güven ağırlığıyla harmanlar."""
    y_r = np.clip(np.asarray(y_report, dtype=np.float32), 1e-4, 1.0 - 1e-4)
    y_t = np.clip(np.asarray(y_teacher, dtype=np.float32), 1e-4, 1.0 - 1e-4)
    out = np.zeros_like(y_r, dtype=np.float32)

    for j, name in enumerate(target_names):
        if name in SILENT_REPORT_PATHOLOGIES:
            wt = silent_teacher_weight
        elif name in EXPLICIT_REPORT_PATHOLOGIES:
            wt = explicit_teacher_weight
        else:
            wt = default_teacher_weight
        mixed = (1.0 - wt) * y_r[:, j] + wt * y_t[:, j]
        # Team Kangaroo 1. sıra kalibrasyonu: p' = sigmoid(k * logit(p))
        logits = np.log(np.clip(mixed, 1e-5, 1.0 - 1e-5) / np.clip(1.0 - mixed, 1e-5, 1.0 - 1e-5))
        out[:, j] = 1.0 / (1.0 + np.exp(-np.clip(temp_k * logits, -20.0, 20.0)))
    return out

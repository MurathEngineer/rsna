"""IRIS S06 · Orchestrator, Team Routing & Submission Sector (MLOps & Deploy Ekibi).

Her ekip arkadaşının hangi IRIS sektöründen sorumlu olduğunu ve
submission.csv şema / NaN doğrulamasını tek merkezde toplar.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from ..config import TARGET_COLS

IRIS_SECTOR_MAP: Dict[str, Dict[str, str]] = {
    "S01_INTAKE_BIOPHYSICS": {
        "module": "rsna_w13.sectors.s01_intake_biophysics",
        "owner": "Veri & Biyofizik Ekibi",
        "scope": "DICOM decode, 140mm PixelSpacing FOV, 0.5-99.5% pencereleme, CLAHE, sol->sağ kanonik aynalama",
    },
    "S02_GEOMETRY_ROI": {
        "module": "rsna_w13.sectors.s02_geometry_roi",
        "owner": "Geometri & ROI Ekibi",
        "scope": "1D anatomik kesit sıralama, 5-slot düzlem/FS, 16-32 kesit örnekleme, 112mm 3B eklem ROI kırpma",
    },
    "S03_SUPERVISION_CV": {
        "module": "rsna_w13.sectors.s03_supervision_cv",
        "owner": "Etiket & Doğrulama Ekibi",
        "scope": "Sızıntısız 5-Fold (SHA-256), 6-dil Negation Guard + 1. sıra öğretmen yumuşak etiket harmanı",
    },
    "S04_BACKBONE_MIL": {
        "module": "rsna_w13.sectors.s04_backbone_mil",
        "owner": "Derin Öğrenme Ekibi",
        "scope": "End-to-end 2D/2.5D CNN fine-tuning, In-Box Attention Pooling, Test-Time tau=0.50 keskinleştirme",
    },
    "S05_CALIBRATION_XAI": {
        "module": "rsna_w13.sectors.s05_calibration_xai",
        "owner": "XAI & Klinik Güvenlik Ekibi",
        "scope": "OOF sıcaklık kalibrasyonu, V56 Monotonik MATOZ (w_base>=0.82), Grad-CAM denetimi, Kırmızı Düğme",
    },
    "S06_PIPELINE_SUBMIT": {
        "module": "rsna_w13.sectors.s06_pipeline_submit",
        "owner": "MLOps & Deploy Ekibi",
        "scope": "submission.csv şema doğrulama, Kaggle GPU push/submit, Railway 7/24 API & Web Portal köprüsü",
    },
    "S07_V63_ABLATION": {
        "module": "rsna_w13.sectors.s07_v63_ablation",
        "owner": "Ortak Akıl & Ablasyon Hakem Ekibi",
        "scope": "Asimetrik açık-çözüm eleştiri ağırlıkları, 9 Bayrak, 1-3-7-7 kümelenmiş merkeziyet ve %100 33-CV Ortak Akıl",
    },
}


def validate_submission_df(
    sub_df: pd.DataFrame,
    expected_uids: List[str],
) -> Tuple[bool, List[str]]:
    """Resmi Kaggle RSNA submission.csv şema, NaN, aralık [0, 1] ve StudyInstanceUID sırası kontrolü."""
    errors: List[str] = []
    expected_cols = ["StudyInstanceUID"] + list(TARGET_COLS)
    if list(sub_df.columns) != expected_cols:
        errors.append(f"Sütun uyuşmazlığı: beklenen {expected_cols}, gelen {list(sub_df.columns)}")
    if len(sub_df) != len(expected_uids):
        errors.append(f"Satır sayısı uyuşmazlığı: beklenen {len(expected_uids)}, gelen {len(sub_df)}")
    elif list(sub_df["StudyInstanceUID"].astype(str)) != list(map(str, expected_uids)):
        errors.append("StudyInstanceUID sırası test.csv ile eşleşmiyor.")

    vals = sub_df[TARGET_COLS].values
    if np.isnan(vals).any() or np.isinf(vals).any():
        errors.append("NaN veya Inf değer tespit edildi!")
    if (vals < 0.0).any() or (vals > 1.0).any():
        errors.append("Olasılıklar [0, 1] aralığı dışında!")
    return len(errors) == 0, errors

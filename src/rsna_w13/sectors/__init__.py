"""IRIS Topology Sector Registry — SUBÜ BMM 517 (Doç. Dr. Ali Furkan Kamanlı).

Monolitik RSNA W13 boru hattını 6 bağımsız, bakım yapılabilir ve ekip arkadaşlarına
doğrudan atanabilir IRIS sektörüne ayırır:

  S01_INTAKE_BIOPHYSICS : DICOM/Görüntü okuma, 140mm FOV, 0.5-99.5% pencereleme, CLAHE, sol->sağ aynalama
  S02_GEOMETRY_ROI      : 1D anatomik kesit sıralama, 5-slot düzlem/FS seçimi, 112mm 3B ROI kutu kırpma
  S03_SUPERVISION_CV    : Sızıntısız 5-Fold (SHA-256 imzalı), 6-dil Negation Guard + 1. sıra soft etiket harmanı
  S04_BACKBONE_MIL      : 4-aile CNN + CatAvgMax + Dilim/Kutu Dikkat Havuzlaması (In-Box Attention, tau sharpening)
  S05_CALIBRATION_XAI   : OOF sıcaklık kalibrasyonu, V56 Monotonik MATOZ (w_base>=0.82), Grad-CAM & Kırmızı Düğme
  S06_PIPELINE_SUBMIT   : Tek satır operasyon ağacı, submission.csv doğrulama ve Railway/Kaggle köprüsü
"""

from .s01_intake_biophysics import (
    canonicalize_laterality,
    normalize_fov_mm,
    preprocess_slice_biophysical,
    read_dicom_or_image,
)
from .s02_geometry_roi import (
    CANONICAL_SLOTS,
    crop_joint_roi_box,
    order_series_anatomically,
    sample_series_slices,
)
from .s03_supervision_cv import (
    blend_report_and_teacher_targets,
    build_leak_free_folds,
    fold_signature_sha256,
)
from .s04_backbone_mil import (
    InBoxAttentionPool,
    SliceAttentionMILHead,
    sharpen_attention_logits,
)
from .s05_calibration_xai import (
    apply_v56_monotonic_advisor,
    calibrate_temperature_oof,
    clinical_red_button_triage,
)
from .s06_pipeline_submit import IRIS_SECTOR_MAP, validate_submission_df
from .s07_v63_ablation import (
    CANONICAL_3D_ROI_PRIORS,
    PEER_OPEN_SOLUTIONS,
    TIER_2_PILLARS_3,
    TIER_3_CLUSTERS_7,
    V63_NINE_FLAGS,
    V63_TOPOLOGY_SPEC,
    compute_peer_critique_weights,
    extract_nine_study_flags,
    fuse_1_3_7_7_common_mind_fold,
    validate_asymmetric_peer_protocol,
)

__all__ = [
    "IRIS_SECTOR_MAP",
    "CANONICAL_SLOTS",
    "read_dicom_or_image",
    "normalize_fov_mm",
    "preprocess_slice_biophysical",
    "canonicalize_laterality",
    "order_series_anatomically",
    "sample_series_slices",
    "crop_joint_roi_box",
    "build_leak_free_folds",
    "fold_signature_sha256",
    "blend_report_and_teacher_targets",
    "SliceAttentionMILHead",
    "InBoxAttentionPool",
    "sharpen_attention_logits",
    "calibrate_temperature_oof",
    "apply_v56_monotonic_advisor",
    "clinical_red_button_triage",
    "validate_submission_df",
    "V63_NINE_FLAGS",
    "V63_TOPOLOGY_SPEC",
    "TIER_2_PILLARS_3",
    "TIER_3_CLUSTERS_7",
    "CANONICAL_3D_ROI_PRIORS",
    "PEER_OPEN_SOLUTIONS",
    "validate_asymmetric_peer_protocol",
    "compute_peer_critique_weights",
    "extract_nine_study_flags",
    "fuse_1_3_7_7_common_mind_fold",
]

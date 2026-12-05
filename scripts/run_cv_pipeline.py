"""W13 Uçtan Uca 5-Fold Sızıntısız CV + Çoklu Ajan + Grad-CAM + Kaggle Submission Çalıştırıcı."""

from __future__ import annotations

import os
# 8 GB RAM makinelerde OpenBLAS bellek taşmasını önle
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rsna_w13.agents.orchestrator import RSNAWorkflowAgent
from rsna_w13.config import W13Config


def main() -> int:
    parser = argparse.ArgumentParser(description="RSNA W13 Sızıntısız 5-Fold CV + Çoklu Ajan Motoru")
    parser.add_argument("--data-dir", type=Path, default=None, help="Veri klasörü (varsayılan: D:\\rsna-knee-abnormality-detection)")
    parser.add_argument("--output-dir", type=Path, default=None, help="Çıktı klasörü (varsayılan: D:\\rsna_w13_artifacts)")
    parser.add_argument("--backbone", type=str, default="efficientnet_b0", choices=["efficientnet_b0", "resnet18", "convnext_tiny"])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max-image-studies", type=int, default=350, help="Gerçek MR embedding çıkarılacak maksimum çalışma sayısı (tümü için 4407)")
    parser.add_argument("--pretrained", action="store_true", help="ImageNet önceden eğitilmiş ağırlıkları indir/kullan")
    args = parser.parse_args()

    cfg = W13Config(backbone_name=args.backbone, n_folds=args.folds)
    if args.data_dir is not None:
        cfg.data_dir = args.data_dir
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
        cfg.output_dir.mkdir(parents=True, exist_ok=True)

    agent = RSNAWorkflowAgent(cfg)
    report = agent.run_full_pipeline(
        pretrained_backbone=args.pretrained,
        max_image_studies=args.max_image_studies,
    )

    print("\n================ W13 OZET ================")
    print(f"Mod                       : {report['modality_mode']}")
    print(f"Sızıntı Denetimi          : {report['leakage_audit']}")
    print(f"Rapor Ajanı OOF Gold-AUC  : {report['labeling_agent_summary'].get('trained_guide_oof_gold_auc')}")
    print(f"5-Fold CV Gold-AUC (Baz)  : {report['cv_gold_metrics_base'].get('macro_roc_auc')}")
    print(f"5-Fold CV Gold-AUC (V56)  : {report['cv_gold_metrics_advisor'].get('macro_roc_auc')}")
    print(f"5-Fold CV Weak-AUC (V56)  : {report['cv_weak_metrics_advisor'].get('macro_roc_auc')}")
    print(f"Grad-CAM XAI Sağlamlık    : {report['gradcam_sanity']['status']} (Odak={report['gradcam_sanity']['center_focus_score']})")
    print(f"Kaggle Submission         : {report['submission']['path']} (Geçerli={report['submission']['schema_valid']})")
    print(f"Deploy Vault              : {report['vault_path']}")
    print(f"Toplam Süre               : {report['total_elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

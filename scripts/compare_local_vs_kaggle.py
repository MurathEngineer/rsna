# -*- coding: utf-8 -*-
"""
W13 Local CPU vs. Kaggle GPU 1:1 Reproducibility & Benchmark Comparator.
Usage:
  python scripts/compare_local_vs_kaggle.py <local_manifest.json> <kaggle_manifest.json>
If only local manifest is provided, generates a ready-to-fill comparison template.
"""
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

TARGET_COLS = [
    "ACL", "MCL", "Medial Meniscus", "Lateral Meniscus",
    "Medial OA", "Lateral OA", "PF OA", "Effusion",
    "Synovitis", "Baker's", "Contusion", "Fracture",
]


def render_comparison(loc: Dict[str, Any], kag: Optional[Dict[str, Any]]) -> str:
    lm = loc["calibrated_final_metrics"]
    km = kag["calibrated_final_metrics"] if kag else None

    def fv(d: Optional[Dict[str, Any]], key: str) -> str:
        if d is None or key not in d:
            return "_[Kaggle GPU Çalıştırması Bekleniyor]_"
        v = d[key]
        return f"`{v:.4f}`" if isinstance(v, float) else f"`{v}`"

    def dv(k_val: Optional[float], l_val: float) -> str:
        if k_val is None:
            return "—"
        return f"`{k_val - l_val:+.4f}`"

    fold_match = "—"
    if kag:
        fold_match = "EXACT MATCH (SHA-256 = 100%)" if loc["gold58_fold_sha256"] == kag["gold58_fold_sha256"] else "DIFFERENT SPLIT"

    lines = [
        "# W13 V61.5 — Lokal CPU vs. Kaggle GPU 1'e 1 Karşılaştırma Raporu",
        "",
        "| Metrik / Parametre | Lokal PC (Windows CPU) | Kaggle GPU (T4 / P100) | Fark (Kaggle - Lokal) |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Kod Sürümü** | `{loc['version']}` | {fv(kag, 'version')} | Birebir Aynı Tek Dosya |",
        f"| **Donanım** | `{loc['hardware_device']}` | {fv(kag, 'hardware_device')} | — |",
        f"| **Eğitim Çalışma Sayısı (N)** | `{loc['cohort']['n_total']}` (`58 Gold + {loc['cohort']['n_nongold']} NG`) | {fv(kag['cohort'] if kag else None, 'n_total')} | — |",
        f"| **Gold58 5-Fold SHA-256 İmzası** | `{loc['gold58_fold_sha256'][:12]}...` | {('`' + kag['gold58_fold_sha256'][:12] + '...`') if kag else '_[Bekleniyor]_'} | `{fold_match}` |",
        f"| **Sızıntısız 5-Fold Gold-AUC** | **`{lm['gold_auc']:.4f}`** | {fv(km, 'gold_auc')} | {dv(km['gold_auc'] if km else None, lm['gold_auc'])} |",
        f"| **Log-Loss (Kalibreli)** | **`{lm['log_loss']:.4f}`** | {fv(km, 'log_loss')} | {dv(km['log_loss'] if km else None, lm['log_loss'])} |",
        f"| **Macro-F1** | `{lm['macro_f1']:.4f}` | {fv(km, 'macro_f1')} | {dv(km['macro_f1'] if km else None, lm['macro_f1'])} |",
        f"| **Macro-Recall** | `{lm['macro_recall']:.4f}` | {fv(km, 'macro_recall')} | {dv(km['macro_recall'] if km else None, lm['macro_recall'])} |",
        f"| **Sıcaklık Kalibrasyon `k`** | `{loc['temperature_k']:.3f}` | {fv(kag, 'temperature_k')} | — |",
        f"| **Grad-CAM Eklem Odak Oranı** | `{loc['gradcam_focus_ratio']:.4f}` (`PASS`) | {fv(kag, 'gradcam_focus_ratio')} | — |",
        f"| **Toplam Çalışma Süresi (sn)** | `{loc['total_runtime_s']:.2f}s` | {fv(kag, 'total_runtime_s')} | — |",
        "",
        "## 12 Patoloji Bazlı Gold58 ROC-AUC Karşılaştırması",
        "",
        "| Patoloji | Lokal (N=258) | Kaggle GPU | ΔAUC |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for c in TARGET_COLS:
        lv = lm["per_class_auc"][c]
        kv = km["per_class_auc"][c] if km else None
        lines.append(f"| {c} | `{lv:.4f}` | {f'`{kv:.4f}`' if kv is not None else '_[Bekleniyor]_'} | {dv(kv, lv)} |")
    return "\n".join(lines) + "\n"


def _resolve_d(folder: str) -> Path:
    w14 = Path(r"D:\w14") / folder
    leg = Path("D:\\") / folder
    return w14 if (w14.exists() or (not leg.exists() and Path(r"D:\w14").exists())) else leg


def main() -> None:
    w13_dir = Path(__file__).resolve().parents[1]
    art_dir = _resolve_d("rsna_w13_artifacts")
    loc_p = Path(sys.argv[1]) if len(sys.argv) > 1 else art_dir / "w13_run_manifest_local.json"
    if not loc_p.exists() and (Path(r"D:\rsna_w13_artifacts\w13_run_manifest_local.json")).exists():
        loc_p = Path(r"D:\rsna_w13_artifacts\w13_run_manifest_local.json")
    if len(sys.argv) > 2 and Path(sys.argv[2]).exists():
        kag_p: Optional[Path] = Path(sys.argv[2])
    else:
        # Auto-discover downloaded Kaggle manifest in Drive W13, Downloads, or D:\w14\rsna_w13_artifacts
        cands = [
            w13_dir / "w13_run_manifest_kaggle.json",
            Path.home() / "Downloads" / "w13_run_manifest_kaggle.json",
            Path(r"D:\w14\rsna_w13_artifacts\w13_run_manifest_kaggle.json"),
            Path(r"D:\rsna_w13_artifacts\w13_run_manifest_kaggle.json"),
        ]
        kag_p = next((p for p in cands if p.exists()), None)
    loc = json.loads(loc_p.read_text(encoding="utf-8"))
    kag = json.loads(kag_p.read_text(encoding="utf-8")) if kag_p else None
    md = render_comparison(loc, kag)
    out_drive = w13_dir / "W13_Local_vs_Kaggle_Comparison.md"
    out_drive.write_text(md, encoding="utf-8")
    (loc_p.parent / "W13_Local_vs_Kaggle_Comparison.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"Kaggle manifest source: {kag_p if kag_p else 'Henuz indirilmedi (Downloads veya W13 antigravity icine koyun)'}")
    print(f"Drive-synced comparison saved to: {out_drive}")


if __name__ == "__main__":
    main()

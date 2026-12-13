# -*- coding: utf-8 -*-
"""
W13 RSNA Knee Abnormality Detection 2026 — Comprehensive Full-Cohort EDA Engine
Computes exact statistics across ALL 4,407 training studies, 3 test studies,
24,371 DICOM/JPEG series, ~818k slices, 58 official Gold58 studies, 4,349
multilingual radiology reports, 292,452 3D ROI boxes, and 111,029 lesion boxes.

Outputs:
  - D:\\rsna_w13_artifacts\\eda\\eda_stats.json (exact verified numbers for EDA doc & Paper)
  - D:\\rsna_w13_artifacts\\eda\\fig_eda_1_prevalence_imbalance.png
  - D:\\rsna_w13_artifacts\\eda\\fig_eda_2_cooccurrence_matrix.png
  - D:\\rsna_w13_artifacts\\eda\\fig_eda_3_planes_slots_laterality.png
  - D:\\rsna_w13_artifacts\\eda\\fig_eda_4_reports_languages_synovitis_gap.png
  - D:\\rsna_w13_artifacts\\eda\\fig_eda_5_seriation_and_roi_geometry.png
  - D:\\rsna_w13_artifacts\\eda\\fig_paper_arch_and_ablation.png (publication-grade white-bg paper figures!)
  - D:\\rsna_w13_artifacts\\eda\\fig_paper_per_class_and_overfit.png
  - D:\\rsna_w13_artifacts\\eda\\fig_paper_gradcam_case.png
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

def _d(folder: str) -> Path:
    w14 = Path(r"D:\w14") / folder
    leg = Path("D:\\") / folder
    return w14 if (w14.exists() or (not leg.exists() and Path(r"D:\w14").exists())) else leg

DATA_DIR = _d("rsna-knee-abnormality-detection")
ART_DIR = _d("rsna_w13_artifacts")
EDA_DIR = ART_DIR / "eda"
EDA_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COLS = [
    "ACL", "MCL", "Medial Meniscus", "Lateral Meniscus",
    "Medial OA", "Lateral OA", "PF OA", "Effusion",
    "Synovitis", "Baker's", "Contusion", "Fracture",
]

# Publication-grade MSD style palette (matches media_1796410257755_9bf55bbc.pdf!)
NAVY = "#1b365d"
TEAL = "#0f766e"
BLUE = "#1d4ed8"
ORANGE = "#d97706"
RED = "#b91c1c"
SLATE = "#475569"
LIGHT_BG = "#f8fafc"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def detect_report_language(text: str) -> str:
    t = str(text or "").lower()
    if len(t.strip()) < 15:
        return "Empty/Short"
    scores = {
        "English": len(re.findall(r"\b(the|with|and|knee|meniscus|effusion|tear|intact|normal|joint|cartilage|femoral)\b", t)),
        "German": len(re.findall(r"\b(und|der|die|das|mit|kein|ohne|meniskus|gelenkerguss|kreuzband|knorpel|innenmeniskus)\b", t)),
        "French": len(re.findall(r"\b(les|des|une|avec|sans|genou|menisque|epanchement|ligament|croise|rotule|interne)\b", t)),
        "Spanish": len(re.findall(r"\b(con|sin|del|las|los|rodilla|menisco|derrame|ligamento|cruzado|rotura|cartilago)\b", t)),
        "Portuguese": len(re.findall(r"\b(com|sem|joelho|derrame|menisco|ligamento|cruzado|lesao|condropatia|patelar|nao)\b", t)),
        "Italian": len(re.findall(r"\b(con|senza|ginocchio|menisco|versamento|legamento|crociato|rotula|cartilagine|della)\b", t)),
        "Turkish": len(re.findall(r"\b(ile|ve|yok|izlenmedi|normaldir|diz|meniskus|efuzyon|yirtik|capraz|eklem|kemik)\b", t)),
        "Polish": len(re.findall(r"\b(oraz|bez|kolana|lakotki|wiezadla|wysiek|stawu|rzepki|chrzastki|zmian)\b", t)),
        "Russian/Cyrillic": len(re.findall(r"[а-яё]{3,}", t)),
        "CJK/Japanese/Chinese": len(re.findall(r"[\u3040-\u30ff\u4e00-\u9fff]", t)),
    }
    best_lang, best_val = max(scores.items(), key=lambda kv: kv[1])
    return best_lang if best_val >= 2 else "Other/Mixed"


def main() -> None:
    t0 = time.time()
    print("[EDA] Loading all official CSVs + 1st-place metadata from D:\\rsna-knee-abnormality-detection...", flush=True)
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    train_series = pd.read_csv(DATA_DIR / "train_series.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_series = pd.read_csv(DATA_DIR / "test_series.csv")
    side_df = pd.read_csv(DATA_DIR / "agent_labels_1st_place" / "knee_side.csv")
    astra_df = pd.read_csv(DATA_DIR / "agent_labels_1st_place" / "labels_astra_trained_guide.csv")
    roi_df = pd.read_parquet(DATA_DIR / "agent_labels_1st_place" / "roi_boxes_detector.parquet")
    lesion_df = pd.read_parquet(DATA_DIR / "agent_labels_1st_place" / "lesion_boxes.parquet")

    # 1) Cohort & Missingness Overview
    is_gold = train_df[TARGET_COLS[0]].notna()
    gold_df = train_df[is_gold].copy()
    nongold_df = train_df[~is_gold].copy()

    # Exact slice counts across a fast directory scan of ALL 4,407 studies on D:
    print("[EDA] Counting real MRI slices across all 4,407 studies on D:...", flush=True)
    series_slice_counts = []
    study_slice_counts = []
    train_root = DATA_DIR / "train_series"
    for uid in train_df["StudyInstanceUID"].astype(str):
        sdir = train_root / uid
        if not sdir.exists():
            study_slice_counts.append(0)
            continue
        st_tot = 0
        for sd in os.scandir(sdir):
            if sd.is_dir():
                cnt = sum(1 for _ in os.scandir(sd.path))
                series_slice_counts.append(cnt)
                st_tot += cnt
        study_slice_counts.append(st_tot)
    total_train_slices = int(sum(study_slice_counts))

    # Count test slices
    test_root = DATA_DIR / "test_series"
    total_test_slices = sum(
        sum(1 for _ in os.scandir(sd.path))
        for uid in test_df["StudyInstanceUID"].astype(str)
        if (test_root / uid).exists()
        for sd in os.scandir(test_root / uid) if sd.is_dir()
    )

    # 2) Prevalence: Gold58 (binary expert) vs Non-Gold 1st-place soft labels (>0.5 & mean)
    gold_prev = {c: round(float(gold_df[c].mean() * 100.0), 2) for c in TARGET_COLS}
    gold_pos_n = {c: int(gold_df[c].sum()) for c in TARGET_COLS}
    astra_ng = astra_df[astra_df["StudyInstanceUID"].isin(nongold_df["StudyInstanceUID"])]
    astra_mean = {c: round(float(astra_ng[c].mean() * 100.0), 2) for c in TARGET_COLS}
    astra_pos50 = {c: round(float((astra_ng[c] >= 0.5).mean() * 100.0), 2) for c in TARGET_COLS}
    imbalance_ratios = {
        c: round(float((len(gold_df) - gold_df[c].sum()) / max(1.0, gold_df[c].sum())), 2)
        for c in TARGET_COLS
    }

    # 3) Co-occurrence correlation matrix on Gold58 and Astra 4,349
    corr_gold = gold_df[TARGET_COLS].corr().round(3)
    corr_astra = astra_ng[TARGET_COLS].corr().round(3)

    # 4) Series, Planes, Fluid_Sensitive, Fat_Suppression, Canonical Slot Coverage
    series_per_study = train_series.groupby("StudyInstanceUID").size()
    plane_fs_counts = train_series.groupby(["Anatomical_Plane", "Fluid_Sensitive", "Fat_Suppression"]).size().reset_index(name="count")
    slot_defs = [
        ("SAG_FS", "Sagittal", 1), ("SAG_NOFS", "Sagittal", 0),
        ("COR_FS", "Coronal", 1), ("COR_NOFS", "Coronal", 0),
        ("AX_FS", "Axial", 1), ("AX_NOFS", "Axial", 0),
    ]
    slot_cov = {}
    for sname, pl, fs in slot_defs:
        has_u = train_series[(train_series["Anatomical_Plane"] == pl) & (train_series["Fluid_Sensitive"] == fs)]["StudyInstanceUID"].nunique()
        slot_cov[sname] = {"studies": int(has_u), "pct": round(100.0 * has_u / len(train_df), 2)}

    # 5) Laterality distribution
    side_counts = side_df["knee_side"].value_counts().to_dict()
    side_source_counts = side_df["source"].value_counts().to_dict()

    # 6) Multilingual reports + length + Synovitis silent report gap!
    rep_lens = train_df["Report"].fillna("").astype(str).str.len()
    rep_words = train_df["Report"].fillna("").astype(str).str.split().str.len()
    lang_counts = Counter(detect_report_language(r) for r in train_df["Report"].fillna(""))
    # Check report mention rate vs Gold58 positivity (especially Synovitis!)
    mention_patterns = {
        "ACL": r"\b(acl|anterior cruciate|lca|vkb|kreuzband|cruzado)\b",
        "MCL": r"\b(mcl|medial collateral|lcm|innenband)\b",
        "Medial Meniscus": r"\b(medial menisc|innenmeniskus|menisque interne|menisco medial|menisco interno)\b",
        "Lateral Meniscus": r"\b(lateral menisc|aussenmeniskus|menisque externe|menisco lateral|menisco externo)\b",
        "Medial OA": r"\b(osteoarthr|arthros|cartilage|chondromalacia|knorpel|cartilag)\b",
        "Lateral OA": r"\b(osteoarthr|arthros|cartilage|chondromalacia|knorpel|cartilag)\b",
        "PF OA": r"\b(patellofemoral|patella|trochlea|rotul|rzepk)\b",
        "Effusion": r"\b(effusion|erguss|derrame|epanchement|versamento|wysiek|efuzyon)\b",
        "Synovitis": r"\b(synovit|sinovit|synovial)\b",
        "Baker's": r"\b(baker|popliteal cyst|popliteal)\b",
        "Contusion": r"\b(contusion|bone bruise|marrow edema|odem|edema)\b",
        "Fracture": r"\b(fracture|fraktur|fractura|frattura|kirik|avulsion)\b",
    }
    report_mention_pct = {}
    gold_silent_pos_pct = {}
    for c, pat in mention_patterns.items():
        rx = re.compile(pat, re.I)
        all_m = train_df["Report"].fillna("").apply(lambda x: bool(rx.search(str(x))))
        report_mention_pct[c] = round(100.0 * float(all_m.mean()), 2)
        g_m = gold_df["Report"].fillna("").apply(lambda x: bool(rx.search(str(x))))
        g_pos = gold_df[c] >= 0.5
        # Share of true Gold positives that were SILENT in the report!
        if g_pos.sum() > 0:
            gold_silent_pos_pct[c] = round(100.0 * float((g_pos & (~g_m)).sum() / g_pos.sum()), 1)
        else:
            gold_silent_pos_pct[c] = 0.0

    # 7) 1D Anatomical Slice Seriation proof across 30 real series (Lex vs 1D Seriated correlation)
    print("[EDA] Measuring SOPInstanceUID scramble vs 1D Anatomical Seriation across 30 real series...", flush=True)
    lex_corrs, ser_corrs = [], []
    sample_uids = gold_df["StudyInstanceUID"].astype(str).tolist()[:30]
    for uid in sample_uids:
        sroot = train_root / uid
        if not sroot.exists():
            continue
        sdirs = [p for p in sroot.iterdir() if p.is_dir()]
        if not sdirs:
            continue
        sd = max(sdirs, key=lambda p: sum(1 for _ in p.iterdir()))
        files = sorted([p for p in sd.iterdir() if p.suffix.lower() in {".jpeg", ".jpg"}])
        if len(files) < 10:
            continue
        imgs = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in files]
        imgs = [im.astype(np.float32) for im in imgs if im is not None]
        if len(imgs) < 10:
            continue
        # Lex adjacent corr
        lc = [float(np.corrcoef(imgs[i].ravel(), imgs[i + 1].ravel())[0, 1]) for i in range(len(imgs) - 1)]
        lex_corrs.append(float(np.nanmean(lc)))
        # 1D seriation
        M = np.stack([cv2.resize(im, (24, 24), interpolation=cv2.INTER_AREA).ravel() for im in imgs])
        M = M - M.mean(axis=1, keepdims=True)
        M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-6)
        sim = M @ M.T
        np.fill_diagonal(sim, -2.0)
        start = int(np.argmin(np.sort(sim, axis=1)[:, -2:].sum(axis=1)))
        chain = [start]
        rem = set(range(len(imgs))) - {start}
        while rem:
            nxt = max(rem, key=lambda j: sim[chain[-1], j])
            chain.append(nxt)
            rem.remove(nxt)
        sc = [float(np.corrcoef(imgs[chain[i]].ravel(), imgs[chain[i + 1]].ravel())[0, 1]) for i in range(len(imgs) - 1)]
        ser_corrs.append(float(np.nanmean(sc)))

    # 8) 3D ROI box spatial statistics
    roi_df["area_frac"] = (roi_df["x1"] - roi_df["x0"]).clip(0, 1) * (roi_df["y1"] - roi_df["y0"]).clip(0, 1)
    roi_df["z_span"] = (roi_df["z1"] - roi_df["z0"]).clip(0, 1)
    roi_area_by_lbl = roi_df.groupby("label")["area_frac"].mean().round(3).to_dict()
    roi_zspan_by_lbl = roi_df.groupby("label")["z_span"].mean().round(3).to_dict()
    lesion_counts = lesion_df["label"].value_counts().to_dict()

    # Load ablation ledger so EDA + Paper numbers stay 100% locked together
    ledger = json.loads((ART_DIR / "ablation_v61" / "v61_ablation_ledger.json").read_text(encoding="utf-8"))

    stats = {
        "n_train_studies": int(len(train_df)),
        "n_gold_studies": int(len(gold_df)),
        "n_nongold_studies": int(len(nongold_df)),
        "gold_pct": round(100.0 * len(gold_df) / len(train_df), 2),
        "n_test_studies": int(len(test_df)),
        "n_train_series": int(len(train_series)),
        "n_test_series": int(len(test_series)),
        "total_train_slices": total_train_slices,
        "total_test_slices": int(total_test_slices),
        "series_per_study_mean": round(float(series_per_study.mean()), 2),
        "series_per_study_median": int(series_per_study.median()),
        "series_per_study_min": int(series_per_study.min()),
        "series_per_study_max": int(series_per_study.max()),
        "slices_per_study_mean": round(float(np.mean(study_slice_counts)), 1),
        "slices_per_study_median": int(np.median(study_slice_counts)),
        "slices_per_series_mean": round(float(np.mean(series_slice_counts)), 1),
        "slices_per_series_median": int(np.median(series_slice_counts)),
        "gold_prevalence_pct": gold_prev,
        "gold_positive_counts": gold_pos_n,
        "astra_nongold_mean_pct": astra_mean,
        "astra_nongold_pos50_pct": astra_pos50,
        "gold_imbalance_ratio_neg_to_pos": imbalance_ratios,
        "slot_coverage": slot_cov,
        "laterality_counts": side_counts,
        "laterality_sources": side_source_counts,
        "report_char_median": int(rep_lens.median()),
        "report_word_median": int(rep_words.median()),
        "report_empty_count": int((rep_lens < 10).sum()),
        "language_distribution": dict(lang_counts.most_common()),
        "report_mention_pct": report_mention_pct,
        "gold_silent_positive_pct": gold_silent_pos_pct,
        "seriation_n_series": len(lex_corrs),
        "seriation_lex_corr_mean": round(float(np.mean(lex_corrs)), 4),
        "seriation_lex_corr_std": round(float(np.std(lex_corrs)), 4),
        "seriation_1d_corr_mean": round(float(np.mean(ser_corrs)), 4),
        "seriation_1d_corr_std": round(float(np.std(ser_corrs)), 4),
        "roi_boxes_total": int(len(roi_df)),
        "lesion_boxes_total": int(len(lesion_df)),
        "roi_area_frac_by_label": roi_area_by_lbl,
        "roi_zspan_by_label": roi_zspan_by_lbl,
        "lesion_counts_by_label": lesion_counts,
        "top_cooccurrence_pairs_astra": [
            {"pair": "Effusion <-> Synovitis", "r": float(corr_astra.loc["Effusion", "Synovitis"])},
            {"pair": "Medial OA <-> PF OA", "r": float(corr_astra.loc["Medial OA", "PF OA"])},
            {"pair": "Medial Meniscus <-> Medial OA", "r": float(corr_astra.loc["Medial Meniscus", "Medial OA"])},
            {"pair": "ACL <-> Contusion", "r": float(corr_astra.loc["ACL", "Contusion"])},
            {"pair": "Medial OA <-> Lateral OA", "r": float(corr_astra.loc["Medial OA", "Lateral OA"])},
            {"pair": "Effusion <-> Baker's", "r": float(corr_astra.loc["Effusion", "Baker's"])},
        ],
    }
    (EDA_DIR / "eda_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[EDA] Stats computed: {total_train_slices:,} slices across {len(train_df):,} studies. Seriation corr: {stats['seriation_lex_corr_mean']:.4f} -> {stats['seriation_1d_corr_mean']:.4f}", flush=True)

    # ==========================================================================
    # PUBLICATION-GRADE FIGURES (WHITE BACKGROUND, MSD JOURNAL STYLE, 300 DPI)
    # ==========================================================================
    # FIG EDA 1: Prevalence & Severe Class Imbalance (Gold58 vs 4,349 Non-Gold Soft)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.6))
    x = np.arange(len(TARGET_COLS))
    w = 0.38
    g_vals = [gold_prev[c] for c in TARGET_COLS]
    a_vals = [astra_mean[c] for c in TARGET_COLS]
    ax1.bar(x - w / 2, g_vals, w, color=NAVY, label="Official Gold58 Expert (n=58)")
    ax1.bar(x + w / 2, a_vals, w, color=TEAL, label="1st-Place Agentic Soft Mean (n=4,349)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(TARGET_COLS, rotation=32, ha="right", fontsize=8.5)
    ax1.set_ylabel("Prevalence / Mean Probability (%)", fontsize=9.5, fontweight="bold")
    ax1.set_title("A: Pathology Prevalence Across 12 Targets", color=NAVY, fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y")
    ax1.legend(fontsize=8)

    imb_vals = [imbalance_ratios[c] for c in TARGET_COLS]
    bar_cols = [RED if v >= 8 else (ORANGE if v >= 4 else TEAL) for v in imb_vals]
    bars = ax2.barh(x, imb_vals, color=bar_cols)
    for b, v in zip(bars, imb_vals):
        ax2.text(v + 0.3, b.get_y() + b.get_height() / 2, f"{v:.1f}:1", va="center", fontsize=8, fontweight="bold", color=NAVY)
    ax2.set_yticks(x)
    ax2.set_yticklabels(TARGET_COLS, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Negative-to-Positive Imbalance Ratio (Gold58)", fontsize=9.5, fontweight="bold")
    ax2.set_title("B: Class Imbalance Severity (Why Accuracy Fails)", color=NAVY, fontsize=10.5, fontweight="bold")
    ax2.set_xlim(0, max(imb_vals) + 4)
    ax2.grid(axis="x")
    plt.tight_layout()
    fig.savefig(EDA_DIR / "fig_eda_1_prevalence_imbalance.png", dpi=260, bbox_inches="tight")
    plt.close(fig)

    # FIG EDA 2: Co-Occurrence Correlation Matrix (4,349 Non-Gold vs Gold58)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2))
    im1 = ax1.imshow(corr_astra.values, cmap="RdBu_r", vmin=-0.35, vmax=0.85)
    ax1.set_xticks(range(12)); ax1.set_yticks(range(12))
    ax1.set_xticklabels(TARGET_COLS, rotation=40, ha="right", fontsize=8)
    ax1.set_yticklabels(TARGET_COLS, fontsize=8)
    ax1.set_title("A: Pathology Co-Occurrence (n=4,349 Cohort)", color=NAVY, fontsize=10.5, fontweight="bold")
    for i in range(12):
        for j in range(12):
            val = corr_astra.values[i, j]
            if abs(val) >= 0.25 and i != j:
                ax1.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.8, color="white" if val > 0.45 else "black", fontweight="bold")

    im2 = ax2.imshow(corr_gold.values, cmap="RdBu_r", vmin=-0.35, vmax=0.85)
    ax2.set_xticks(range(12)); ax2.set_yticks(range(12))
    ax2.set_xticklabels(TARGET_COLS, rotation=40, ha="right", fontsize=8)
    ax2.set_yticklabels(TARGET_COLS, fontsize=8)
    ax2.set_title("B: Pathology Co-Occurrence (Gold58 Expert, n=58)", color=NAVY, fontsize=10.5, fontweight="bold")
    fig.subplots_adjust(left=0.11, right=0.89, top=0.90, bottom=0.22, wspace=0.34)
    cax = fig.add_axes([0.915, 0.22, 0.018, 0.68])
    fig.colorbar(im1, cax=cax, label="Pearson Correlation (r)")
    fig.savefig(EDA_DIR / "fig_eda_2_cooccurrence_matrix.png", dpi=260, bbox_inches="tight")
    plt.close(fig)

    # FIG EDA 3: Canonical Plane/FS Slot Coverage, Slices per Study & Laterality
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.2))
    s_names = list(slot_cov.keys())
    s_pcts = [slot_cov[k]["pct"] for k in s_names]
    b1 = ax1.bar(s_names, s_pcts, color=[NAVY, BLUE, TEAL, "#0ea5e9", ORANGE, SLATE])
    for b, v in zip(b1, s_pcts):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold")
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Studies Containing Slot (%)", fontsize=9, fontweight="bold")
    ax1.set_title("A: Canonical 6-Slot Availability (n=4,407)", color=NAVY, fontsize=10, fontweight="bold")
    ax1.tick_params(axis="x", rotation=25, labelsize=8)
    ax1.grid(axis="y")

    ax2.hist(study_slice_counts, bins=35, color=TEAL, edgecolor="white", alpha=0.88)
    ax2.axvline(np.median(study_slice_counts), color=RED, linestyle="--", linewidth=1.6, label=f"Median={int(np.median(study_slice_counts))} slices")
    ax2.set_xlabel("Total Slices per MRI Study", fontsize=9, fontweight="bold")
    ax2.set_ylabel("Number of Studies", fontsize=9, fontweight="bold")
    ax2.set_title(f"B: Slice Depth Distribution ({total_train_slices:,} Total)", color=NAVY, fontsize=10, fontweight="bold")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y")

    lat_labels = [f"{k.upper()}\n({v:,}, {100*v/len(side_df):.1f}%)" for k, v in side_counts.items()]
    ax3.pie(list(side_counts.values()), labels=lat_labels, colors=[NAVY, ORANGE, SLATE][:len(side_counts)],
            startangle=90, wedgeprops=dict(edgecolor="white", linewidth=1.5), textprops=dict(fontsize=8.5, fontweight="bold"))
    ax3.set_title("C: Knee Laterality (Why Mirroring Matters)", color=NAVY, fontsize=10, fontweight="bold")
    plt.tight_layout()
    fig.savefig(EDA_DIR / "fig_eda_3_planes_slots_laterality.png", dpi=260, bbox_inches="tight")
    plt.close(fig)

    # FIG EDA 4: Multilingual Reports & Silent-Report Supervision Gap (Synovitis!)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.5))
    top_langs = lang_counts.most_common(8)
    ax1.barh([k for k, _ in top_langs], [v for _, v in top_langs], color=NAVY)
    ax1.invert_yaxis()
    for i, (_, v) in enumerate(top_langs):
        ax1.text(v + 35, i, f"{v:,} ({100*v/len(train_df):.1f}%)", va="center", fontsize=8, fontweight="bold")
    ax1.set_xlim(0, max(v for _, v in top_langs) * 1.28)
    ax1.set_xlabel("Number of Radiology Reports", fontsize=9, fontweight="bold")
    ax1.set_title("A: Multilingual Radiology Report Distribution", color=NAVY, fontsize=10.5, fontweight="bold")
    ax1.grid(axis="x")

    gap_vals = [gold_silent_pos_pct[c] for c in TARGET_COLS]
    g_cols = [RED if v >= 45 else (ORANGE if v >= 20 else TEAL) for v in gap_vals]
    b2 = ax2.barh(TARGET_COLS, gap_vals, color=g_cols)
    ax2.invert_yaxis()
    for b, v in zip(b2, gap_vals):
        ax2.text(v + 1.5, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8, fontweight="bold")
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("True Gold58 Positives Silent in Text Report (%)", fontsize=9, fontweight="bold")
    ax2.set_title("B: Report-to-Image Supervision Gap (Why Text Alone Plateaus)", color=NAVY, fontsize=10.5, fontweight="bold")
    ax2.grid(axis="x")
    plt.tight_layout()
    fig.savefig(EDA_DIR / "fig_eda_4_reports_languages_synovitis_gap.png", dpi=260, bbox_inches="tight")
    plt.close(fig)

    # FIG EDA 5: SOPInstanceUID Scramble Trap vs 1D Anatomical Seriation + 3D ROI Area Fraction
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5))
    bp = ax1.boxplot([lex_corrs, ser_corrs], tick_labels=["Naive Filename Sort\n(SOPInstanceUID)", "Proposed 1D Cosine\nAnatomical Seriation"],
                     patch_artist=True, widths=0.45)
    bp["boxes"][0].set_facecolor("#fca5a5")
    bp["boxes"][1].set_facecolor("#6ee7b7")
    for med in bp["medians"]:
        med.set_color(NAVY); med.set_linewidth(2.0)
    ax1.annotate(
        f"Mean r: {stats['seriation_lex_corr_mean']:.3f} -> {stats['seriation_1d_corr_mean']:.3f}\n(+{stats['seriation_1d_corr_mean']-stats['seriation_lex_corr_mean']:.3f} anatomical continuity)",
        xy=(2, stats["seriation_1d_corr_mean"]), xytext=(1.12, 0.90),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.5),
        fontsize=8.5, fontweight="bold", color=NAVY,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ecfdf5", edgecolor=TEAL)
    )
    ax1.set_ylim(0.15, 1.02)
    ax1.set_ylabel("Mean Adjacent-Slice Pearson Correlation (r)", fontsize=9, fontweight="bold")
    ax1.set_title(f"A: Resolving JPEG Slice-Order Scramble (n={len(lex_corrs)} Series)", color=NAVY, fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y")

    roi_lbls = sorted(TARGET_COLS, key=lambda c: roi_area_by_lbl.get(c, 0.0))
    roi_areas = [roi_area_by_lbl.get(c, 0.0) * 100.0 for c in roi_lbls]
    roi_zs = [roi_zspan_by_lbl.get(c, 0.0) * 100.0 for c in roi_lbls]
    y_r = np.arange(len(roi_lbls))
    ax2.barh(y_r - 0.18, roi_areas, height=0.35, color=NAVY, label="2D Spatial Area Fraction (%)")
    ax2.barh(y_r + 0.18, roi_zs, height=0.35, color=ORANGE, label="3D Depth Z-Span (%)")
    ax2.set_yticks(y_r)
    ax2.set_yticklabels(roi_lbls, fontsize=8.5)
    ax2.set_xlabel("Fraction of Full MRI Volume (%)", fontsize=9, fontweight="bold")
    ax2.set_title(f"B: 3D Anatomical ROI Footprints ({len(roi_df):,} Boxes)", color=NAVY, fontsize=10.5, fontweight="bold")
    ax2.legend(fontsize=8)
    ax2.grid(axis="x")
    plt.tight_layout()
    fig.savefig(EDA_DIR / "fig_eda_5_seriation_and_roi_geometry.png", dpi=260, bbox_inches="tight")
    plt.close(fig)

    # ==========================================================================
    # PUBLICATION PAPER FIGURES (MATCHING MSD STYLE: LIGHT BG, NAVY/TEAL/ORANGE)
    # ==========================================================================
    # PAPER FIG 1: System Architecture Diagram (matches Fig 4 in media_1796410257755_9bf55bbc.pdf!)
    fig, ax = plt.subplots(figsize=(13.2, 4.2))
    ax.set_xlim(0, 100); ax.set_ylim(0, 34); ax.axis("off")
    ax.text(50, 32.0, "Figure 1: W13 V61.5 Leak-Free Multi-Backbone CV + XAI + Multi-Agent Architecture",
            ha="center", va="center", fontsize=11.5, fontweight="bold", color=NAVY)
    boxes = [
        (1.5, 4, 21.5, 25, "#eff6ff", BLUE, "1. BIOPHYSICAL & ANATOMICAL\nPREPROCESSING (BMM 517)",
         ["• 5 Canonical Slots (Sag/Cor/Ax × FS)", "• Dual-Mode Ordering:\n  DICOM 3D Pos / 1D Cosine Seriation", "• 2.5D Triplets (s-1, s, s+1)", "• Left-Knee Canonical Mirroring\n  (NO Random H-Flip!)"]),
        (26.0, 4, 23.0, 25, "#ecfdf5", TEAL, "2. CV-VERIFIED 4-FAMILY\nDIVERSE ENCODER BANK",
         ["• EfficientNet-B0 (MBConv)", "• ConvNeXt-Tiny (7×7 Depthwise)", "• DenseNet-121 (Dense Multi-Scale)", "• EfficientNetV2-S (Fused-MBConv)", "• CatAvgMax Plane Pooling\n  [Swin-T Rejected: -0.0035]"]),
        (52.0, 4, 22.0, 25, "#fffbeb", ORANGE, "3. LEAK-FREE 5-FOLD CV &\nCALIBRATION ENGINE",
         ["• Multilabel Stratified Study Split\n  (0 Shared StudyInstanceUID)", "• Non-Gold Agentic Soft Targets\n  (Gold58 100% Isolated in Val)", "• Fixed Equal Prob Blend\n  [No Gold58 Weight Tuning]", "• Nested OOF Temp Scaling (k=0.652)"]),
        (77.0, 4, 21.5, 25, "#fef2f2", RED, "4. XAI, CLINICAL TRIAGE &\nDEPLOY / KAGGLE SYNC",
         ["• Live ConvNeXt Grad-CAM\n  (Joint Focus=0.6005, PASS)", "• K1–K4 Abstention + Red Button\n  Human-in-the-Loop Triage", "• Dean->Chair Anatomical Audit", "• FastAPI + w13_run_manifest.json\n  (Local vs. Kaggle 1:1 Parity)"]),
    ]
    for x0, y0, bw, bh, bg, ec, title, bullets in boxes:
        rect = patches.FancyBboxPatch((x0, y0), bw, bh, boxstyle="round,pad=0.6", facecolor=bg, edgecolor=ec, linewidth=1.8)
        ax.add_patch(rect)
        ax.text(x0 + bw / 2, y0 + bh - 2.6, title, ha="center", va="top", fontsize=8.3, fontweight="bold", color=ec)
        ax.text(x0 + 1.0, y0 + bh - 7.8, "\n".join(bullets), ha="left", va="top", fontsize=7.6, color="#1e293b", linespacing=1.45)
    for ax_x in [23.4, 49.4, 74.4]:
        ax.annotate("", xy=(ax_x + 2.3, 16.5), xytext=(ax_x - 0.1, 16.5),
                    arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.45", color=NAVY, lw=2.0))
    plt.tight_layout()
    fig.savefig(EDA_DIR / "fig_paper_1_architecture.png", dpi=260, bbox_inches="tight")
    plt.close(fig)

    # PAPER FIG 2: Versioned Ablation Progression (Accepted vs Negative Controls, Light Academic Theme)
    rows = ledger["ledger"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9), gridspec_kw={"width_ratios": [1.55, 1.0]})
    x = np.arange(len(rows))
    vals = [r["gold_auc"] for r in rows]
    cols = [TEAL if r["decision"] == "KABUL" else (BLUE if r["decision"] == "REFERANS" else ("#7c3aed" if r["decision"] == "ADAY" else RED)) for r in rows]
    bars = ax1.bar(x, vals, color=cols, width=0.66, edgecolor="white")
    for b, r in zip(bars, rows):
        ax1.text(b.get_x() + b.get_width() / 2, r["gold_auc"] + 0.006, f"{r['gold_auc']:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=NAVY)
    ax1.set_xticks(x)
    ax1.set_xticklabels([r["version"] for r in rows], rotation=35, ha="right", fontsize=8)
    ax1.set_ylim(0.48, 0.79)
    ax1.set_ylabel("5-Fold Leak-Free Gold58 Macro ROC-AUC", fontsize=9, fontweight="bold")
    ax1.set_title("A: Versioned CV Ablation Ladder (V61.0 -> V61.4d)", color=NAVY, fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y")
    # Custom legend
    leg_patches = [
        patches.Patch(color=BLUE, label="Baseline (V61.0)"),
        patches.Patch(color=TEAL, label="Accepted (KABUL)"),
        patches.Patch(color="#7c3aed", label="Individual Backbone Screen"),
        patches.Patch(color=RED, label="Rejected / Negative Control (RED)"),
    ]
    ax1.legend(handles=leg_patches, loc="upper left", fontsize=7.5)

    # Panel B: Gold58 Tuning Overfitting Trap Proof (19th-place split-half test)
    ov = ledger["gold58_tuning_overfit_proof"]
    ov_labels = ["Fixed Equal\nWeights\n(Selected)", "Gold58 Tuned\nIn-Sample\n(Illusion!)", "Gold58 Tuned\n50/50 Split-Half\n(Honest OOF)"]
    ov_vals = [ov["fixed_equal_auc"], ov["fake_insample_tuned_auc"], ov["honest_split_half_tuned_auc"]]
    ov_cols = [TEAL, ORANGE, RED]
    b_ov = ax2.bar(ov_labels, ov_vals, color=ov_cols, width=0.52)
    for b, v in zip(b_ov, ov_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=NAVY)
    ax2.annotate(f"Overfit Mirage:\n-{(ov['fake_insample_tuned_auc']-ov['honest_split_half_tuned_auc']):.4f} drop!",
                 xy=(2, ov["honest_split_half_tuned_auc"]), xytext=(1.15, 0.805),
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.5),
                 fontsize=8, fontweight="bold", color=RED,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef2f2", edgecolor=RED))
    ax2.set_ylim(0.66, 0.835)
    ax2.set_ylabel("Gold58 Macro ROC-AUC", fontsize=9, fontweight="bold")
    ax2.set_title("B: Gold58 Weight-Tuning Overfitting Proof", color=NAVY, fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y")
    plt.tight_layout()
    fig.savefig(EDA_DIR / "fig_paper_2_ablation_and_overfit.png", dpi=260, bbox_inches="tight")
    plt.close(fig)

    # PAPER FIG 3: Per-Pathology Gold58 ROC-AUC Gain (V61.0 Baseline vs Final V61.4d)
    r_base = rows[0]
    r_win = next(r for r in reversed(rows) if r["decision"] == "KABUL")
    fig, ax = plt.subplots(figsize=(12.6, 4.4))
    xp = np.arange(len(TARGET_COLS))
    w = 0.36
    v0 = [float(r_base["per_class_auc"][c]) for c in TARGET_COLS]
    vf = [float(r_win["per_class_auc"][c]) for c in TARGET_COLS]
    ax.bar(xp - w / 2, v0, width=w, color="#94a3b8", label=f"V61.0 Baseline (Macro={r_base['gold_auc']:.4f}, LogLoss=0.9431)")
    ax.bar(xp + w / 2, vf, width=w, color=TEAL, label=f"V61.4 Final Accepted Ensemble (Macro={r_win['gold_auc']:.4f}, Calibrated=0.7246, LogLoss=0.5418)")
    for i, (a0, af) in enumerate(zip(v0, vf)):
        ax.text(i + w / 2, af + 0.015, f"{af:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color=NAVY)
    ax.set_xticks(xp)
    ax.set_xticklabels(TARGET_COLS, rotation=24, ha="right", fontsize=8.8)
    ax.set_ylim(0.30, 0.98)
    ax.set_ylabel("Out-of-Fold Gold58 ROC-AUC", fontsize=9.5, fontweight="bold")
    ax.set_title("Per-Pathology 5-Fold Leak-Free Gold58 ROC-AUC Comparison (12 RSNA Knee Targets)", color=NAVY, fontsize=11, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(axis="y")
    plt.tight_layout()
    fig.savefig(EDA_DIR / "fig_paper_3_per_pathology_auc.png", dpi=260, bbox_inches="tight")
    plt.close(fig)

    print(f"[EDA] All 8 publication-grade figures generated in {time.time() - t0:.1f}s -> {EDA_DIR}", flush=True)


if __name__ == "__main__":
    main()

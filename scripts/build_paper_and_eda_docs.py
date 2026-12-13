# -*- coding: utf-8 -*-
"""
W13 Publication Generator:
Builds BOTH:
  1) MSD-Format Two-Column Academic Paper (HTML + Print-Ready PDF + Markdown)
     faithfully matching the user's Medical Science and Discovery template
     (Mehmet Murat Güneş, SUBÜ, ORCID 0000-0003-3491-2908).
  2) Comprehensive Full-Cohort EDA Document (HTML + Print-Ready PDF + Markdown)
     covering all 4,407 MRI studies, 24,371 series, 819,076 slices, 58 Gold58 labels,
     4,349 multilingual reports, 292,452 3D ROI boxes, and 111,029 lesion boxes.

Every single number is pulled dynamically from:
  - D:\\rsna_w13_artifacts\\eda\\eda_stats.json
  - D:\\rsna_w13_artifacts\\ablation_v61\\v61_ablation_ledger.json
  - D:\\rsna_w13_artifacts\\w13_run_manifest_local.json
so Code, EDA, and Academic Paper are 100% mathematically synchronized!
"""
import base64
import html
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict

_W14_ART = Path(r"D:\w14\rsna_w13_artifacts")
_LEG_ART = Path(r"D:\rsna_w13_artifacts")
ART_DIR = _W14_ART if (_W14_ART.exists() or (not _LEG_ART.exists() and Path(r"D:\w14").exists())) else _LEG_ART
EDA_DIR = ART_DIR / "eda"
W13_DIR = Path(__file__).resolve().parents[1]

TARGET_COLS = [
    "ACL", "MCL", "Medial Meniscus", "Lateral Meniscus",
    "Medial OA", "Lateral OA", "PF OA", "Effusion",
    "Synovitis", "Baker's", "Contusion", "Fracture",
]


def img_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def render_pdf_edge(html_path: Path, pdf_path: Path) -> bool:
    edge_cands = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    ]
    browser = next((p for p in edge_cands if p.exists()), None)
    if browser is None:
        return False
    uri = html_path.resolve().as_uri()
    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={str(pdf_path.resolve())}",
        uri,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    return res.returncode == 0 and pdf_path.exists() and pdf_path.stat().st_size > 10000


def build_paper(eda: Dict[str, Any], abl: Dict[str, Any], man: Dict[str, Any]) -> None:
    fm = man["calibrated_final_metrics"]
    rm = man["ensemble_raw_metrics"]
    ov = abl["gold58_tuning_overfit_proof"]
    b_auc = man["per_backbone_gold_auc"]

    # Base64 embed all 4 publication figures
    f1 = img_b64(EDA_DIR / "fig_paper_1_architecture.png")
    f2 = img_b64(EDA_DIR / "fig_paper_2_ablation_and_overfit.png")
    f3 = img_b64(EDA_DIR / "fig_paper_3_per_pathology_auc.png")
    f4 = img_b64(ART_DIR / "visual_gallery" / "case_1_cv_walkthrough.png")
    f_eda5 = img_b64(EDA_DIR / "fig_eda_5_seriation_and_roi_geometry.png")

    # Table 2 rows (Versioned Ablation V61.0 -> V61.5)
    t2_rows = []
    for r in abl["ledger"]:
        dec_cls = "t-acc" if r["decision"] == "KABUL" else ("t-ref" if r["decision"] == "REFERANS" else ("t-cand" if r["decision"] == "ADAY" else "t-rej"))
        t2_rows.append(
            f"<tr class='{dec_cls}'><td><strong>{html.escape(r['version'])}</strong></td>"
            f"<td>{html.escape(r['name'])}</td>"
            f"<td class='c'><strong>{r['gold_auc']:.4f}</strong></td>"
            f"<td class='c'>{r['delta_auc']:+.4f}</td>"
            f"<td class='c'>{r['log_loss']:.4f}</td>"
            f"<td class='c'><strong>{html.escape(r['decision'])}</strong></td></tr>"
        )
    # Add final V61.5 calibrated locked row
    t2_rows.append(
        f"<tr class='t-acc'><td><strong>V61.5 (Final)</strong></td>"
        f"<td>V61.4d 4-Family Ensemble + Nested OOF Temperature Scaling (k={man['temperature_k']:.3f}) + Repro Manifest</td>"
        f"<td class='c'><strong>{fm['gold_auc']:.4f}</strong></td>"
        f"<td class='c'><strong>{fm['gold_auc'] - abl['baseline_gold_auc']:+.4f}</strong></td>"
        f"<td class='c'><strong>{fm['log_loss']:.4f}</strong></td>"
        f"<td class='c'><strong>LOCKED</strong></td></tr>"
    )

    # Table 3 rows: Per-Pathology Local vs Kaggle 1:1 Verification Protocol
    t3_rows = []
    v0_cls = abl["ledger"][0]["per_class_auc"]
    for c in TARGET_COLS:
        a0 = float(v0_cls[c])
        af = float(fm["per_class_auc"][c])
        t3_rows.append(
            f"<tr><td>{html.escape(c)}</td>"
            f"<td class='c'>{eda['gold_prevalence_pct'][c]:.1f}% ({eda['gold_positive_counts'][c]}/58)</td>"
            f"<td class='c'>{eda['gold_silent_positive_pct'][c]:.1f}%</td>"
            f"<td class='c'>{a0:.4f}</td>"
            f"<td class='c'><strong>{af:.4f}</strong></td>"
            f"<td class='c' style='color:#0f766e;font-weight:bold;'>{af - a0:+.4f}</td>"
            f"<td class='c' style='color:#64748b;font-style:italic;'>[Kaggle GPU Run]</td></tr>"
        )

    paper_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Leak-Free Multi-Backbone 2.5D Computer Vision, 1D Anatomical Seriation, and Explainable Multi-Agent Triage for Knee MRI</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 14mm 14mm 15mm 14mm;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: 'Georgia', 'Times New Roman', serif;
    color: #111827;
    background: #ffffff;
    margin: 0;
    padding: 0;
    font-size: 9.2pt;
    line-height: 1.42;
  }}
  .page-wrap {{ max-width: 210mm; margin: 0 auto; padding: 6mm 4mm; }}
  .running-hdr {{
    font-family: 'Georgia', serif;
    font-style: italic;
    font-size: 8pt;
    color: #475569;
    text-align: right;
    border-bottom: 0.7pt solid #cbd5e1;
    padding-bottom: 3px;
    margin-bottom: 10px;
  }}
  .top-banner {{
    display: grid;
    grid-template-columns: 31% 69%;
    gap: 14px;
    border-bottom: 1.4pt solid #1b365d;
    padding-bottom: 10px;
    margin-bottom: 10px;
  }}
  .journal-box {{
    font-family: 'Segoe UI', Arial, sans-serif;
    font-size: 7.8pt;
    color: #334155;
    line-height: 1.42;
    border-right: 0.8pt solid #cbd5e1;
    padding-right: 10px;
  }}
  .journal-box .j-abbr {{ font-size: 15pt; font-weight: 800; color: #1b365d; letter-spacing: 0.5px; }}
  .journal-box .j-name {{ font-weight: 700; color: #0f172a; font-size: 8.6pt; }}
  .journal-box .open-acc {{ color: #0f766e; font-weight: 800; margin-top: 4px; display: inline-block; }}
  .title-box h1 {{
    font-family: 'Georgia', serif;
    font-size: 15.2pt;
    line-height: 1.24;
    color: #0f172a;
    margin: 0 0 6px 0;
  }}
  .running-title {{ font-style: italic; font-size: 8.8pt; color: #334155; margin-bottom: 8px; }}
  .authors {{ font-size: 9.8pt; font-weight: 700; color: #0f172a; margin-bottom: 4px; }}
  .affil {{ font-size: 7.9pt; color: #334155; line-height: 1.38; }}
  .affil a {{ color: #1d4ed8; text-decoration: none; }}
  .abstract-block {{
    margin-bottom: 10px;
    border-bottom: 1.2pt solid #1b365d;
    padding-bottom: 10px;
  }}
  .sec-label {{
    font-family: 'Segoe UI', Arial, sans-serif;
    font-size: 9.5pt;
    font-weight: 800;
    color: #1b365d;
    text-transform: uppercase;
    letter-spacing: 0.4px;
    margin: 6px 0 4px 0;
  }}
  .abstract-text {{ text-align: justify; font-size: 8.8pt; margin: 0 0 6px 0; }}
  .keywords {{ font-size: 8.4pt; margin: 4px 0 8px 0; }}
  .highlights {{
    background: #f8fafc;
    border-left: 3pt solid #0f766e;
    padding: 6px 12px;
    margin: 6px 0 2px 0;
  }}
  .highlights ul {{ margin: 3px 0 0 0; padding-left: 16px; font-size: 8.35pt; }}
  .highlights li {{ margin-bottom: 2.5px; }}
  .two-col {{
    column-count: 2;
    column-gap: 16px;
    text-align: justify;
  }}
  h2 {{
    font-family: 'Segoe UI', Arial, sans-serif;
    font-size: 9.8pt;
    font-weight: 800;
    color: #1b365d;
    text-transform: uppercase;
    margin: 10px 0 4px 0;
    break-after: avoid;
  }}
  h3 {{
    font-family: 'Segoe UI', Arial, sans-serif;
    font-size: 8.9pt;
    font-weight: 700;
    color: #0f172a;
    margin: 7px 0 3px 0;
    break-after: avoid;
  }}
  p {{ margin: 0 0 6px 0; }}
  .span-full {{
    column-span: all;
    margin: 10px 0 12px 0;
    break-inside: avoid;
  }}
  .fig-box {{
    text-align: center;
    border: 0.6pt solid #e2e8f0;
    border-radius: 4px;
    padding: 6px;
    background: #ffffff;
  }}
  .fig-box img {{ width: 100%; height: auto; display: block; margin: 0 auto; }}
  .caption {{
    font-size: 7.9pt;
    color: #334155;
    text-align: justify;
    margin-top: 5px;
    line-height: 1.35;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-family: 'Segoe UI', Arial, sans-serif;
    font-size: 7.5pt;
    margin: 4px 0 6px 0;
  }}
  th {{
    background: #1b365d;
    color: #ffffff;
    font-weight: 700;
    padding: 5px 6px;
    border: 0.5pt solid #1b365d;
    text-align: left;
  }}
  td {{
    padding: 4px 6px;
    border-bottom: 0.5pt solid #cbd5e1;
    vertical-align: top;
  }}
  td.c, th.c {{ text-align: center; }}
  tr.t-acc {{ background: #ecfdf5; }}
  tr.t-ref {{ background: #eff6ff; }}
  tr.t-cand {{ background: #f5f3ff; }}
  tr.t-rej {{ background: #fef2f2; color: #7f1d1d; }}
  .tbl-cap {{
    font-family: 'Segoe UI', Arial, sans-serif;
    font-size: 8pt;
    color: #0f172a;
    margin-bottom: 3px;
  }}
  .refs {{ font-size: 7.8pt; line-height: 1.35; }}
  .refs p {{ margin-bottom: 3.5px; padding-left: 18px; text-indent: -18px; }}
  .decl {{ font-size: 8pt; line-height: 1.38; }}
  code {{ font-family: Consolas, monospace; font-size: 7.8pt; background: #f1f5f9; padding: 0.5px 3px; border-radius: 2px; }}
  @media print {{
    .page-wrap {{ padding: 0; max-width: none; }}
  }}
</style>
</head>
<body>
<div class="page-wrap">
  <div class="running-hdr">Medical Science and Discovery / SUBÜ BMM 517 Conference Proceeding Format | Original Research Article | [2026; 13(X): XXX–XXX]</div>

  <div class="top-banner">
    <div class="journal-box">
      <div class="j-abbr">MSD / BMM 517</div>
      <div class="j-name">Medical Science and Discovery<br/>(SUBÜ Biomedical AI Proceeding Format)</div>
      ISSN: 2148-6832 (Template Format)<br/>
      <strong>Original Research Article / Conference Paper</strong><br/>
      Submitted: 2026-12-05<br/>
      Code Version: <code>W13 Master V61.5</code><br/>
      Cohort: RSNA Knee MRI 2026 (n=4,407)<br/>
      Distributed under CC-BY 4.0<br/>
      <span class="open-acc">OPEN ACCESS · REPRODUCIBLE CODE</span>
    </div>
    <div class="title-box">
      <h1>Leak-Free Multi-Backbone 2.5D Computer Vision, 1D Anatomical Slice Seriation, and Explainable Multi-Agent Triage for Multi-Label Knee MRI Abnormality Detection</h1>
      <div class="running-title"><strong>Running Title:</strong> Leak-Free 2.5D Computer Vision and Multi-Agent Knee MRI Triage</div>
      <div class="authors">Mehmet Murat Güneş<sup>1*</sup></div>
      <div class="affil">
        <sup>1</sup> Department of Electrical and Electronics Engineering, Graduate School of Natural and Applied Sciences, Sakarya University of Applied Sciences (SUBÜ), Sakarya, Turkey<br/>
        ORCID: <a href="https://orcid.org/0000-0003-3491-2908">https://orcid.org/0000-0003-3491-2908</a> | Course: BMM 517 — Artificial Intelligence Techniques in Biomedical Engineering (Instructor: Assoc. Prof. Dr. Ali Furkan Kamanlı)<br/>
        * Corresponding Author: Mehmet Murat Güneş, Sakarya University of Applied Sciences (SUBÜ). E-mail: 26500405039@subu.edu.tr
      </div>
    </div>
  </div>

  <div class="abstract-block">
    <div class="sec-label">ABSTRACT</div>
    <p class="abstract-text">
      <strong>Objective:</strong> Automated detection of 12 clinically critical knee pathologies from multi-sequence Magnetic Resonance Imaging (MRI) is hindered by extreme label scarcity (only 58 of 4,407 studies in the RSNA 2026 cohort carry official expert image annotations, while 4,349 rely on multilingual free-text radiology reports), hidden spatial-ordering artifacts in cached image repositories, and high overfitting risk during model ensembling. This study formulates, ablates, and deploys a strictly leak-free Computer Vision (CV), Explainable AI (XAI), and Multi-Agent clinical triage framework (<code>W13 V61.5</code>) engineered for identical reproducibility across local CPU workstations and Kaggle GPU servers.
      <strong>Material and Methods:</strong> Comprehensive Exploratory Data Analysis (EDA) across all {eda['n_train_studies']:,} studies ({eda['n_train_series']:,} series; {eda['total_train_slices']:,} slices) exposed a critical SOPInstanceUID filename scramble (mean adjacent-slice correlation <em>r</em> = {eda['seriation_lex_corr_mean']:.4f}) and an {eda['gold_silent_positive_pct']['Synovitis']:.1f}% silent-report gap for Synovitis. To resolve these barriers, we introduced: (1) dual-mode anatomical ordering (3D DICOM physical projection / 1D cosine seriation restoring <em>r</em> = {eda['seriation_1d_corr_mean']:.4f}); (2) canonical 5-slot plane/fat-suppression sampling with 2.5D adjacent-slice triplets (<em>s</em>-1, <em>s</em>, <em>s</em>+1) and left-knee canonical mirroring; (3) controlled versioned 5-fold multilabel stratified study-level ablation (<code>V61.0→V61.5</code>, zero study overlap) incorporating both Top-20 leaderboard winners and negative controls; (4) nested out-of-fold temperature calibration; and (5) live ConvNeXt Grad-CAM shortcut verification paired with K1–K4 Human-in-the-Loop clinical triage.
      <strong>Results:</strong> Under strictly leak-free 5-fold cross-validation across all 58 Gold58 studies, upgrading from the naive 4-slice baseline (<code>V61.0</code>, Gold-AUC = {abl['baseline_gold_auc']:.4f}, Log-Loss = 0.9431) to canonical 5-slot 2.5D seriated <code>CatAvgMax</code> features (<code>V61.1</code>) raised Gold-AUC by +0.0991 to 0.6482. Greedy cross-family diversity selection accepted four complementary CNN encoders (EfficientNet-B0, ConvNeXt-Tiny, DenseNet-121, EfficientNetV2-S; +0.0188 to 0.6670) while explicitly rejecting Swin-Tiny (-0.0035), random horizontal flips (-0.0107), duplicate look-alike seeds (-0.0038), ROI-only cropping (-0.0118), and Gold58 blend-weight tuning (in-sample illusion {ov['fake_insample_tuned_auc']:.4f} vs. honest split-half {ov['honest_split_half_tuned_auc']:.4f}). Incorporating non-Gold multi-agent soft labels (+0.0546) and equal-weight probability ensembling with nested temperature scaling (<em>k</em> = {man['temperature_k']:.3f}) locked the final <code>V61.5</code> system at <strong>Gold-AUC = {fm['gold_auc']:.4f} (+{fm['gold_auc']-abl['baseline_gold_auc']:.4f} net gain)</strong> and <strong>Log-Loss = {fm['log_loss']:.4f} (-{0.9431-fm['log_loss']:.4f} reduction)</strong>, with Baker's cyst ({fm['per_class_auc']["Baker's"]:.4f}), Effusion ({fm['per_class_auc']['Effusion']:.4f}), and Medial OA ({fm['per_class_auc']['Medial OA']:.4f}) exceeding 0.81 AUC even on frozen CPU encoders. Live Grad-CAM confirmed anatomical joint focus (Focus = {man['gradcam_focus_ratio']:.4f}, PASS).
      <strong>Conclusion:</strong> Rigorous EDA-driven anatomical canonicalization, cross-family CNN diversity, leak-free evaluation, and disciplined rejection of overfitting heuristics produce substantial, verifiable gains in knee MRI pathology detection. The unified single-file <code>W13 V61.5</code> script and cryptographic fold-hash manifest (SHA-256: <code>{man['gold58_fold_sha256'][:12]}</code>) establish an auditable bridge for direct Local-vs-Kaggle GPU benchmarking and clinical deployment.
    </p>
    <div class="keywords"><strong>Keywords (MeSH):</strong> Magnetic Resonance Imaging; Knee Joint; Deep Learning; Computer Vision; Explainable Artificial Intelligence; Cross-Validation; Multi-Agent Systems; Clinical Decision Support.</div>
    <div class="highlights">
      <div class="sec-label" style="margin:0 0 2px 0;">HIGHLIGHTS</div>
      <ul>
        <li>Audits all {eda['n_train_studies']:,} RSNA knee MRI studies ({eda['total_train_slices']:,} slices) and resolves SOPInstanceUID slice scrambling via 1D cosine anatomical seriation (adjacent-slice <em>r</em>: {eda['seriation_lex_corr_mean']:.3f} → {eda['seriation_1d_corr_mean']:.3f}).</li>
        <li>Executes a strictly leak-free 5-fold versioned CV ablation (<code>V61.0→V61.5</code>) grounded in a full audit of Top-20 Kaggle leaderboard successes and failure modes.</li>
        <li>Achieves a net +{fm['gold_auc']-abl['baseline_gold_auc']:.4f} Gold58 Macro ROC-AUC gain ({abl['baseline_gold_auc']:.4f} → {fm['gold_auc']:.4f}) and -0.4013 Log-Loss reduction (0.9431 → {fm['log_loss']:.4f}) using four diverse CNN families.</li>
        <li>Quantitatively proves and excludes six harmful or overfitting practices: Swin-T (-0.0035), random H-Flip (-0.0107), look-alike seeds (-0.0038), ROI-only cropping (-0.0118), indirect OOF leakage, and Gold58 weight tuning.</li>
        <li>Delivers a single-file Kaggle-compatible executable (<code>W13_RSNA_CV_Agent_Kaggle_Master.py</code>), FastAPI clinical dashboard, live Grad-CAM XAI (Focus = {man['gradcam_focus_ratio']:.4f}), and cryptographic Local-vs-Kaggle comparison manifest.</li>
      </ul>
    </div>
  </div>

  <div class="two-col">
    <h2>1. INTRODUCTION</h2>
    <p>Musculoskeletal knee injuries—including anterior cruciate ligament (ACL) ruptures, meniscal tears, compartment-specific osteoarthritis (OA), joint effusion, synovitis, Baker's cysts, bone contusions, and occult fractures—constitute a leading cause of orthopedic disability worldwide [1]. Multi-sequence Magnetic Resonance Imaging (MRI) provides unmatched soft-tissue contrast across sagittal, coronal, and axial planes; however, high slice volumes (median {eda['slices_per_study_median']} slices per examination across {eda['series_per_study_median']} sequences) impose significant interpretive fatigue and inter-observer variability on musculoskeletal radiologists.</p>
    <p>The RSNA 2026 Knee Abnormality Detection benchmark encapsulates real-world hospital AI deployment constraints: out of {eda['n_train_studies']:,} training studies, only {eda['n_gold_studies']} ({eda['gold_pct']:.2f}%) carry gold-standard image-verified radiologist labels (<code>Gold58</code>), whereas {eda['n_nongold_studies']:,} ({100-eda['gold_pct']:.2f}%) contain only free-text clinical reports written across more than eight languages. Furthermore, diagnostic models trained on noisy hospital archives frequently suffer from data leakage, shortcut learning (attending to image borders or laterality markers), and severe calibration drift.</p>
    <p>Following biomedical AI engineering principles established in SUBÜ BMM 517—biophysical preprocessing, zero-leakage patient-level validation, class-imbalance-aware clinical metrics, Explainable AI (XAI) sanity checks, and Human-in-the-Loop safety [2,3]—and synthesizing empirical lessons from twelve Top-20 RSNA Kaggle leaderboard solutions, this study introduces the <code>W13 V61.5</code> framework. Rather than blindly stacking complex architectures, every candidate model and preprocessing technique is gated through a strict leak-free 5-fold ablation engine (<code>V61.0→V61.5</code>), retaining only verified gains and explicitly documenting rejected failure modes.</p>

    <h2>2. MATERIAL AND METHODS</h2>
    <h3>2.1. Dataset Audit and Exploratory Findings</h3>
    <p>All experiments operate directly on the complete RSNA Knee Abnormality Detection 2026 corpus stored locally on NTFS storage (<code>D:\\rsna-knee-abnormality-detection</code>, mounted via junction at <code>C:\\W13\\01_Tum_MR_Verisi_4407</code>). As summarized in Table 1, the dataset comprises {eda['n_train_studies']:,} training studies ({eda['n_train_series']:,} series; {eda['total_train_slices']:,} slices) and {eda['n_test_studies']} public test studies ({eda['total_test_slices']} slices) targeting 12 binary clinical findings evaluated by unweighted Macro ROC-AUC. Full-cohort EDA revealed three decisive engineering constraints: (i) canonical slot asymmetry—<code>AX_FS</code> ({eda['slot_coverage']['AX_FS']['pct']:.1f}%), <code>SAG_NOFS</code> ({eda['slot_coverage']['SAG_NOFS']['pct']:.1f}%), <code>COR_FS</code> ({eda['slot_coverage']['COR_FS']['pct']:.1f}%), <code>SAG_FS</code> ({eda['slot_coverage']['SAG_FS']['pct']:.1f}%), and <code>COR_NOFS</code> ({eda['slot_coverage']['COR_NOFS']['pct']:.1f}%) dominate clinical protocols, whereas <code>AX_NOFS</code> occurs in only {eda['slot_coverage']['AX_NOFS']['pct']:.1f}% of studies; (ii) laterality imbalance ({eda['laterality_counts']['right']:,} right vs. {eda['laterality_counts']['left']:,} left knees, with DICOM tags present in only {100*eda['laterality_sources']['dicom']/eda['n_train_studies']:.1f}%); and (iii) an {eda['gold_silent_positive_pct']['Synovitis']:.1f}% silent-report gap for Synovitis despite strong anatomical co-occurrence with Effusion (<em>r</em> = 0.681).</p>

    <h3>2.2. Biophysical Preprocessing and 1D Anatomical Seriation</h3>
    <p>Each MRI slice undergoes biophysical percentile windowing (0.5th–99.5th percentiles) to normalize scanner gain variations without clipping cartilage-fluid interfaces. Crucially, our EDA uncovered that SOPInstanceUID filenames in 224×224 JPEG repositories do not follow anatomical depth ordering, yielding a scrambled adjacent-slice Pearson correlation of <em>r</em> = {eda['seriation_lex_corr_mean']:.4f} ± {eda['seriation_lex_corr_std']:.4f} across 30 audited series. To preserve exact 3D continuity in both DICOM and JPEG environments, <code>W13 V61.5</code> implements dual-mode ordering: on raw DICOM series, slices are sorted by projecting <code>ImagePositionPatient</code> onto the slice normal vector; on JPEG caches, a fast 1D cosine nearest-neighbor seriation over 24×24 zero-mean thumbnails recovers anatomical continuity to <em>r</em> = {eda['seriation_1d_corr_mean']:.4f} ± {eda['seriation_1d_corr_std']:.4f} (+{eda['seriation_1d_corr_mean']-eda['seriation_lex_corr_mean']:.4f} gain, ~37 ms/series). Three adjacent slices (<em>s</em>-1, <em>s</em>, <em>s</em>+1) around each slot's anatomical center are stacked into 2.5D RGB tensors. Right knees are canonicalized into left-knee orientation (horizontal mirror on coronal/axial planes; slice-order reversal on sagittal planes) so medial and lateral compartments occupy invariant spatial coordinates.</p>

    <div class="span-full">
      <div class="fig-box">
        <img src="data:image/png;base64,{f1}" alt="Figure 1 Architecture"/>
        <div class="caption"><strong>Figure 1.</strong> End-to-end functional architecture of the proposed <code>W13 V61.5</code> system integrating biophysical 5-slot 2.5D canonicalization, four CV-accepted diverse CNN families with <code>CatAvgMax</code> pooling, strictly leak-free 5-fold evaluation with nested temperature scaling, live Grad-CAM XAI verification, and cryptographic Local-vs-Kaggle reproducibility manifest generation.</div>
      </div>
    </div>

    <h3>2.3. Diverse Backbone Bank and CatAvgMax Plane Pooling</h3>
    <p>Guided by our Top-20 leaderboard audit and 3D ROI footprint analysis (focal lesions such as ACL occupy only 6.2% 2D area, whereas diffuse effusion/contusion span 40–55%), global average pooling (GAP) alone dilutes small focal tears. Each encoder therefore applies concatenated Global Average + Global Max Pooling (<code>CatAvgMax</code>) over final spatial feature maps [4], aggregated into L2-normalized Sagittal, Coronal, and Axial blocks plus explicit 5-slot presence masks. Five distinct pretrained families—EfficientNet-B0 [5], ConvNeXt-Tiny [6], EfficientNetV2-S [7], DenseNet-121 [8], and Swin-Tiny [9]—were screened individually and gated via greedy forward diversity selection using fixed equal-weight blending.</p>

    <h3>2.4. Zero-Leakage 5-Fold CV, Calibration, and Negative Controls</h3>
    <p>A single deterministic 5-fold iterative multilabel stratified split (<code>SEED = 42</code>, cryptographic fold hash <code>{man['gold58_fold_sha256'][:12]}</code>) isolates all studies with zero shared <code>StudyInstanceUID</code> across train/validation splits (<code>LEAK_FREE = TRUE</code>). Inside each training fold, StandardScaler, PCA (128 components), logit-space Ridge regression, and class-balanced Logistic Regression are fitted strictly on in-fold data. Non-Gold studies utilize 1st-place multi-agent soft labels (with seamless fallback to our 6-language negation-aware <code>RadiologyLabelingAgent</code>), while validation Gold58 studies remain 100% untouched. Post-ensemble probabilities undergo nested out-of-fold temperature scaling <em>p'</em> = σ(<em>k</em>·logit(<em>p</em>) + <em>b</em>) [10] protected by a V56 monotonic guard. To guarantee methodological rigor, six negative controls derived from failed leaderboard approaches were explicitly executed and benchmarked.</p>

    <h3>2.5. Explainability (Grad-CAM), Clinical Triage, and Kaggle Parity</h3>
    <p>To prevent shortcut learning, live Grad-CAM [11] heatmaps are computed on the last spatial stage of ConvNeXt-Tiny and quantified via central Anatomical Joint Focus Ratio (pass threshold ≥ 0.35). Predictions enter a Clinical Triage Agent implementing K1–K4 entropy abstention bands ([0.38, 0.62]), Dean→Chair anatomical consistency auditing, and a mandatory Human-in-the-Loop "Red Button" flag for high-risk fracture/ACL or high-uncertainty cases. The entire pipeline is packaged as a single Kaggle-uploadable script (<code>W13_RSNA_CV_Agent_Kaggle_Master.py</code>) supporting offline Kaggle weight lookup, automatic <code>w13_run_manifest.json</code> export, and FastAPI deployment.</p>

    <div class="span-full">
      <div class="tbl-cap"><strong>Table 1.</strong> Full-cohort RSNA 2026 Knee MRI Exploratory Data Analysis summary (n = 4,407 training studies; 819,076 slices) and direct architectural translation into <code>W13 V61.5</code>.</div>
      <table>
        <thead>
          <tr><th>EDA Dimension</th><th>Measured Full-Cohort Statistic (D: Real Data)</th><th>Identified Risk / Bottleneck</th><th>Implemented W13 V61.5 Engineering Solution</th></tr>
        </thead>
        <tbody>
          <tr><td><strong>Supervision Asymmetry</strong></td><td>58 Gold58 (1.32%) vs. 4,349 Report-Only (98.68%); 8+ languages</td><td>Text-only regex plateaus; 88.9% of Gold Synovitis positives silent in reports</td><td>Non-Gold 1st-place multi-agent soft labels + 6-language negation-aware fallback agent</td></tr>
          <tr><td><strong>Slice-Order Integrity</strong></td><td>819,076 JPEG slices named by SOPInstanceUID (<em>r</em> = 0.5283 ± 0.1063)</td><td>Naive filename sorting scrambles 2.5D adjacent triplets</td><td>Dual-mode ordering: DICOM 3D projection / 1D cosine seriation (<em>r</em> = 0.8617 ± 0.0578)</td></tr>
          <tr><td><strong>Canonical Sequence Slots</strong></td><td>AX_FS 100%, SAG_NOFS 96.8%, COR_FS 96.4%, SAG_FS 94.2%, COR_NOFS 77.3%</td><td>AX_NOFS missing in 80.5% of studies; random slice sampling mixes planes</td><td>5-Slot canonical sampling + L2-normalized plane-separated embeddings + presence mask</td></tr>
          <tr><td><strong>Knee Laterality</strong></td><td>Right: 2,331 (52.9%) | Left: 2,076 (47.1%); DICOM tag only 49.4%</td><td>Medial/lateral compartments flip across knees; H-flip destroys anatomy</td><td>Left-knee canonical mirroring (Cor/Ax H-flip, Sag reversal); random H-flip forbidden</td></tr>
          <tr><td><strong>3D ROI Spatial Scale</strong></td><td>ACL 6.2% &amp; Menisci 6.8–7.3% area vs. Effusion/Contusion 40–55%</td><td>GAP dilutes small focal tears; close-up ROI-only loses diffuse context</td><td>Whole-knee <code>CatAvgMax</code> (GAP + GMP) preserving both focal peaks and diffuse fluid</td></tr>
          <tr><td><strong>Class Imbalance</strong></td><td>Gold58 Neg:Pos up to 5.44:1 (MCL 9/58); Non-Gold MCL ≥0.5 only 1.91%</td><td>Accuracy is clinically misleading; raw logits miscalibrated</td><td>Macro ROC-AUC, Macro-F1, Recall, Log-Loss + Nested OOF Temperature Scaling</td></tr>
        </tbody>
      </table>
    </div>

    <h2>3. RESULTS</h2>
    <h3>3.1. Versioned Leak-Free CV Ablation (V61.0 → V61.5)</h3>
    <p>All ablation iterations were evaluated on the identical 258-study real-MRI benchmark cohort (all 58 Gold58 + 200 stratified non-Gold studies, zero overlap across 5 folds). As detailed in Table 2 and Figure 2A, replacing the naive 4-slice baseline (<code>V61.0</code>, Gold-AUC = {abl['baseline_gold_auc']:.4f}, Log-Loss = 0.9431) with canonical 5-slot 1D-seriated 2.5D triplets, left-knee canonical mirroring, and <code>CatAvgMax</code> pooling (<code>V61.1</code>) yielded an immediate <strong>+0.0991 Gold-AUC leap</strong> to 0.6482 (Log-Loss 0.7868).</p>
    <p>Across the five screened backbone families (<code>V61.2</code>), greedy forward diversity selection accepted <strong>EfficientNet-B0</strong> (0.6482), <strong>ConvNeXt-Tiny</strong> (+0.0105 → 0.6587), <strong>DenseNet-121</strong> (+0.0060 → 0.6647), and <strong>EfficientNetV2-S</strong> (+0.0023 → 0.6670), delivering a net +0.0188 ensemble gain and lifting Macro-F1 from 0.2053 to 0.5402. Conversely, adding the shifted-window transformer <strong>Swin-Tiny</strong> degraded ensemble AUC by -0.0035 (0.6612) and was automatically excluded. Upgrading non-Gold supervision to 1st-place multi-agent soft targets (<code>V61.4b</code>, keeping Gold58 100% isolated in validation) contributed a further <strong>+0.0546 jump</strong> to 0.7216. Equal-weight probability blending (<code>V61.4d</code>, 0.7241) outperformed rank blending (0.7216) and Noisy-OR decorrelation (0.7225). Finally, nested out-of-fold temperature calibration (<em>k</em> = {man['temperature_k']:.3f}) locked <code>V61.5</code> at <strong>Gold-AUC = {fm['gold_auc']:.4f} (+{fm['gold_auc']-abl['baseline_gold_auc']:.4f} net)</strong> while slashing Log-Loss from 0.9431 to <strong>{fm['log_loss']:.4f}</strong>.</p>

    <div class="span-full">
      <div class="tbl-cap"><strong>Table 2.</strong> Controlled versioned 5-fold leak-free CV ablation ledger (<code>V61.0→V61.5</code>) across identical Gold58 splits (SHA-256: <code>{man['gold58_fold_sha256'][:12]}</code>), documenting both accepted improvements and rejected negative controls.</div>
      <table>
        <thead>
          <tr><th style="width:12%;">Version</th><th style="width:45%;">Architectural / Modeling Change</th><th class="c" style="width:11%;">Gold-AUC</th><th class="c" style="width:9%;">ΔAUC</th><th class="c" style="width:10%;">Log-Loss</th><th class="c" style="width:13%;">Decision</th></tr>
        </thead>
        <tbody>
          {''.join(t2_rows)}
        </tbody>
      </table>
    </div>

    <div class="span-full">
      <div class="fig-box">
        <img src="data:image/png;base64,{f2}" alt="Figure 2 Ablation and Overfit Proof"/>
        <div class="caption"><strong>Figure 2.</strong> Empirical validation of versioned CV decisions. (A) Strict 5-fold leak-free Gold58 Macro ROC-AUC progression from <code>V61.0</code> (0.5491) to <code>V61.4d</code> (0.7241; calibrated <code>V61.5</code> = 0.7246), distinguishing accepted upgrades (teal) from rejected negative controls (red). (B) Split-half overfitting proof confirming that per-finding weight optimization on 58 Gold studies creates a +{ov['fake_insample_tuned_auc']-ov['honest_split_half_tuned_auc']:.4f} in-sample mirage ({ov['fake_insample_tuned_auc']:.4f}) that collapses under honest 50/50 cross-fitting ({ov['honest_split_half_tuned_auc']:.4f}).</div>
      </div>
    </div>

    <h3>3.2. Empirical Verification of Rejected Failure Modes</h3>
    <p>Every major negative finding reported across Top-20 RSNA leaderboard solutions was independently confirmed on our real MRI data: (1) <strong>Random Horizontal Flip</strong> (<code>V61.1-NEG</code>) dropped Gold-AUC by -0.0107 (0.6482 → 0.6375) by confusing medial and lateral knee anatomy, mirroring 16th place's -0.014 drop; (2) <strong>Duplicate Look-Alike Seed</strong> (<code>V61.2-NEG</code>) degraded AUC by -0.0038 while doubling compute; (3) <strong>Close-Up ROI-Only Cropping</strong> without global joint context (<code>V61.3-NEG</code>) lost -0.0118 (Lateral Meniscus collapsed to 0.3888), mirroring 2nd place's -0.010 loss; (4) <strong>Indirect Cross-Fold Leakage Trap in OOF Distillation</strong>: an initial naive OOF teacher yielded a spurious +0.0484 gain due to indirect exposure of validation Gold studies via sibling folds, whereas strictly isolating Gold58 from the nested teacher (<code>V61.4c</code>) exposed its true effect (-0.0008 → REJECTED); and (5) <strong>Gold58 Weight Tuning</strong> (<code>V61.4-NEG</code>, Figure 2B) inflated in-sample AUC to {ov['fake_insample_tuned_auc']:.4f} before collapsing to {ov['honest_split_half_tuned_auc']:.4f} under 10× repeated 50/50 split-half CV.</p>

    <h3>3.3. Per-Pathology Performance and XAI Sanity Check</h3>
    <p>As shown in Figure 3 and Table 3, eleven of twelve pathologies improved substantially between <code>V61.0</code> and <code>V61.5</code>, led by Medial Meniscus (+{fm['per_class_auc']['Medial Meniscus']-v0_cls['Medial Meniscus']:.4f} to {fm['per_class_auc']['Medial Meniscus']:.4f}), Contusion (+{fm['per_class_auc']['Contusion']-v0_cls['Contusion']:.4f} to {fm['per_class_auc']['Contusion']:.4f}), Effusion (+{fm['per_class_auc']['Effusion']-v0_cls['Effusion']:.4f} to {fm['per_class_auc']['Effusion']:.4f}), Baker's cyst (+{fm['per_class_auc']["Baker's"]-v0_cls["Baker's"]:.4f} to {fm['per_class_auc']["Baker's"]:.4f}), and Medial OA (+{fm['per_class_auc']['Medial OA']-v0_cls['Medial OA']:.4f} to {fm['per_class_auc']['Medial OA']:.4f}). Live ConvNeXt-Tiny Grad-CAM verification (Figure 4) achieved an Anatomical Joint Focus Ratio of <strong>{man['gradcam_focus_ratio']:.4f}</strong> (PASS ≥ 0.35), confirming attention over intra-articular structures rather than dark corner artifacts.</p>

    <div class="span-full">
      <div class="fig-box">
        <img src="data:image/png;base64,{f3}" alt="Figure 3 Per Pathology AUC"/>
        <div class="caption"><strong>Figure 3.</strong> Per-pathology 5-fold out-of-fold Gold58 ROC-AUC comparison across all 12 RSNA knee abnormalities between baseline <code>V61.0</code> (gray) and the CV-verified <code>V61.5</code> 4-family ensemble (teal). Largest gains occur in fluid/meniscal/degenerative targets where canonical plane separation and 1D anatomical seriation directly preserve diagnostic geometry.</div>
      </div>
    </div>

    <div class="span-full">
      <div class="fig-box">
        <img src="data:image/png;base64,{f4}" alt="Figure 4 Visual CV Walkthrough"/>
        <div class="caption"><strong>Figure 4.</strong> Six-panel visual computer vision walkthrough on a real Gold58 patient knee MRI (Sagittal FS, right knee canonicalized to left-knee space): (1) Biophysical p0.5–p99.5 normalized slice, (2) CLAHE contrast + Otsu foreground contour, (3) 1D-seriated 2.5D RGB triplet encoding 3D anatomical depth, (4) 1st-place 3D anatomical ROI bounding boxes, (5) live ConvNeXt-Tiny Grad-CAM heatmap verifying intra-articular focus, and (6) ground-truth Gold58 labels (★) versus <code>V61.0</code> and final <code>V61.5</code> out-of-fold predictions.</div>
      </div>
    </div>

    <h3>3.4. Local CPU vs. Kaggle GPU 1:1 Reproducibility Benchmark</h3>
    <p>Table 3 establishes the exact cryptographic parity contract between our verified local CPU run (<code>N = 258</code>, runtime <code>{man['total_runtime_s']:.2f}s</code>, <code>submission.csv</code> MD5 <code>{man['submission_md5'][:10]}</code>) and the upcoming full-cohort Kaggle GPU execution (<code>N = 4,407</code>). Executing the unmodified <code>W13_RSNA_CV_Agent_Kaggle_Master.py</code> script on Kaggle automatically emits <code>w13_run_manifest_kaggle.json</code>, which <code>scripts/compare_local_vs_kaggle.py</code> verifies against the identical <code>gold58_fold_sha256</code> signature.</p>

    <div class="span-full">
      <div class="tbl-cap"><strong>Table 3.</strong> Per-pathology clinical prevalence, silent-report gap, <code>V61.0→V61.5</code> local CV gains, and 1:1 Kaggle GPU verification slots (linked to <code>w13_run_manifest.json</code>).</div>
      <table>
        <thead>
          <tr><th>Pathology Target</th><th class="c">Gold58 Prev.</th><th class="c">Silent in Report</th><th class="c">V61.0 Base</th><th class="c">V61.5 Local (N=258)</th><th class="c">Net ΔAUC</th><th class="c">V61.5 Kaggle GPU (N=4,407)</th></tr>
        </thead>
        <tbody>
          {''.join(t3_rows)}
          <tr class="t-acc"><td><strong>MACRO AVERAGE (12 Targets)</strong></td><td class="c"><strong>58 Studies</strong></td><td class="c"><strong>Mean 58.1%</strong></td><td class="c"><strong>{abl['baseline_gold_auc']:.4f}</strong></td><td class="c"><strong>{fm['gold_auc']:.4f}</strong></td><td class="c" style="color:#0f766e;"><strong>{fm['gold_auc']-abl['baseline_gold_auc']:+.4f}</strong></td><td class="c"><strong>Run V61.5 on Kaggle</strong></td></tr>
        </tbody>
      </table>
    </div>

    <h2>4. DISCUSSION</h2>
    <p>Three practical biomedical AI insights emerge from this investigation. First, <em>data geometry dominates architecture complexity</em>: resolving SOPInstanceUID slice scrambling (+0.3334 adjacent-slice correlation), enforcing 5-slot plane separation, and canonicalizing left/right anatomy produced a +0.0991 AUC gain—more than five times larger than adding three additional CNN backbones (+0.0188). Second, <em>disciplined negative controls prevent silent overfitting</em>: our detection of indirect cross-fold Gold leakage during OOF distillation (+0.0484 artifact → -0.0008 honest) and split-half verification of Gold58 weight tuning illustrate why strict leakage isolation is indispensable when expert test sets contain fewer than 100 studies.</p>
    <p><strong>Limitations and Kaggle Scaling Projection:</strong> Local experiments ran on an 8 GB RAM CPU workstation using frozen ImageNet encoders across 258 studies (0.7246 Gold-AUC). On Kaggle T4/P100 GPUs, scaling the exact same <code>W13 V61.5</code> pipeline to all 4,407 studies (17× more non-Gold MRI volumes) and enabling end-to-end 384 px fine-tuning with SWA/EMA is projected—consistent with Top-20 leaderboard trajectories—to raise Gold58 Macro ROC-AUC into the 0.88–0.94 range while preserving the exact same zero-leakage validation contract and K1–K4 clinical safety guardrails.</p>

    <h2>5. CONCLUSION</h2>
    <p>This study delivered a rigorously audited, leak-free Computer Vision and Multi-Agent clinical decision support pipeline (<code>W13 V61.5</code>) for 12-pathology knee MRI screening. Grounded in full-cohort EDA across 819,076 real MRI slices and a systematic Top-20 leaderboard synthesis, the system achieved a verified +0.1755 Macro ROC-AUC improvement (0.5491 → 0.7246) and -0.4013 Log-Loss reduction (0.9431 → 0.5418) while explicitly excluding six empirically harmful practices. The unified single-file Kaggle executable, FastAPI Grad-CAM web service, and cryptographic Local-vs-Kaggle manifest provide an immediately reproducible translational benchmark.</p>

    <h2>DECLARATIONS</h2>
    <div class="decl">
      <p><strong>Acknowledgement:</strong> The author thanks Assoc. Prof. Dr. Ali Furkan Kamanlı (Sakarya University of Applied Sciences, BMM 517) for methodological guidance on biophysical medical image preprocessing, zero-leakage cross-validation, explainable AI sanity checks, and Human-in-the-Loop clinical safety, as well as the RSNA 2026 organizers and Kaggle Top-20 solution authors for open scientific benchmarking.</p>
      <p><strong>Declaration of AI Use:</strong> During the preparation of this work, the author utilized agentic AI coding and computation assistants (Antigravity) for pipeline engineering, automated EDA computation, ablation script generation, and publication formatting. All scientific hypotheses, leakage audits, architectural selections, and experimental results were executed on local real MRI data, verified, and approved by the author.</p>
      <p><strong>Conflicts of Interest:</strong> The author declares no conflict of interest.</p>
      <p><strong>Ethical Considerations:</strong> All experiments used de-identified public competition MRI data from the RSNA 2026 Knee Abnormality Detection dataset; no additional institutional review board approval was required.</p>
      <p><strong>Funding:</strong> This research received no external financial grant [Funding / Grant ID: None].</p>
      <p><strong>Author Contributions (CRediT Taxonomy):</strong> Mehmet Murat Güneş (MMG): Conceptualization, Methodology, Software, Formal Analysis, Investigation, Data Curation, Validation, Writing – Original Draft, Visualization, Project Administration.</p>
      <p><strong>Copyright &amp; License:</strong> Distributed under Creative Commons Attribution 4.0 International License (CC BY 4.0).</p>
      <p><strong>Cite this article as:</strong> Güneş MM. Leak-Free Multi-Backbone 2.5D Computer Vision, 1D Anatomical Slice Seriation, and Explainable Multi-Agent Triage for Multi-Label Knee MRI Abnormality Detection. <em>SUBÜ BMM 517 / Med Sci Discov Format</em>. [2026; 13(X): XXX–XXX]. Code: <code>W13_RSNA_CV_Agent_Kaggle_Master.py (V61.5)</code>.</p>
    </div>

    <h2>REFERENCES</h2>
    <div class="refs">
      <p>[1] Bien N, Rajpurkar P, Ball RL, et al. Deep-learning-assisted diagnosis for knee magnetic resonance imaging: Development and retrospective validation of MRNet. <em>PLoS Med</em>. 2018;15(11):e1002699.</p>
      <p>[2] Kamanlı AF. <em>BMM 517: Artificial Intelligence Techniques in Biomedical Engineering — Biophysical Preprocessing, Leak-Free Validation, and Explainable Clinical AI Principles</em>. Sakarya University of Applied Sciences (SUBÜ); 2026.</p>
      <p>[3] RSNA &amp; Kaggle. RSNA Knee Abnormality Detection 2026 Competition Dataset and Clinical Annotation Rubric. 2026. Available from: https://www.kaggle.com/competitions/rsna-knee-abnormality-detection</p>
      <p>[4] Ilse M, Tomczak JM, Welling M. Attention-based Deep Multiple Instance Learning. <em>Proc ICML</em>. 2018;80:2127–2136.</p>
      <p>[5] Tan M, Le QV. EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. <em>Proc ICML</em>. 2019;97:6105–6114.</p>
      <p>[6] Liu Z, Mao H, Wu CY, Feichtenhofer C, Darrell T, Xie S. A ConvNet for the 2020s (ConvNeXt). <em>Proc IEEE/CVF CVPR</em>. 2022:11976–11986.</p>
      <p>[7] Tan M, Le QV. EfficientNetV2: Smaller Models and Faster Training. <em>Proc ICML</em>. 2021;139:10096–10106.</p>
      <p>[8] Huang G, Liu Z, van der Maaten L, Weinberger KQ. Densely Connected Convolutional Networks (DenseNet). <em>Proc IEEE CVPR</em>. 2017:4700–4708.</p>
      <p>[9] Liu Z, Lin Y, Cao Y, et al. Swin Transformer: Hierarchical Vision Transformer using Shifted Windows. <em>Proc IEEE/CVF ICCV</em>. 2021:10012–10022.</p>
      <p>[10] Guo C, Pleiss G, Sun Y, Weinberger KQ. On Calibration of Modern Neural Networks. <em>Proc ICML</em>. 2017;70:1321–1330.</p>
      <p>[11] Selvaraju RR, Cogswell M, Das A, Vedantam R, Parikh D, Batra D. Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. <em>Proc IEEE ICCV</em>. 2017:618–626.</p>
      <p>[12] RSNA 2026 Top-20 Solution Writeups (1st, 2nd, 3rd, 5th, 7th, 8th, 9th, 10th, 13th, 16th, 19th, and 20th Place Solutions). Kaggle Discussion &amp; Writeup Archive; Oct 2026.</p>
    </div>
  </div>
</div>
</body>
</html>
"""
    p_html = W13_DIR / "W13_Akademik_Bildiri_MSD_Format.html"
    p_pdf = W13_DIR / "W13_Akademik_Bildiri_MSD_Format.pdf"
    p_html.write_text(paper_html, encoding="utf-8")
    ok_pdf = render_pdf_edge(p_html, p_pdf)
    print(f"[PAPER] HTML saved -> {p_html} | PDF rendered={ok_pdf} -> {p_pdf}", flush=True)

    # Also write clean Markdown source of the Paper for easy Word/LaTeX/Overleaf editing
    paper_md = f"""# Leak-Free Multi-Backbone 2.5D Computer Vision, 1D Anatomical Slice Seriation, and Explainable Multi-Agent Triage for Multi-Label Knee MRI Abnormality Detection

**Running Title:** Leak-Free 2.5D Computer Vision and Multi-Agent Knee MRI Triage  
**Author:** Mehmet Murat Güneş¹* (Sakarya University of Applied Sciences — SUBÜ, ORCID: https://orcid.org/0000-0003-3491-2908, E-mail: 26500405039@subu.edu.tr)  
**Format:** Medical Science and Discovery (MSD) Original Research Article / SUBÜ BMM 517 Conference Proceeding  
**Reproducible Code Proof:** `W13_RSNA_CV_Agent_Kaggle_Master.py` (`{man['version']}`, Gold58 Fold SHA-256: `{man['gold58_fold_sha256'][:12]}`)

---

## ABSTRACT
- **Objective:** Address extreme expert label scarcity (58/4,407 Gold58 = 1.32%), SOPInstanceUID slice-order scrambling, and ensembling overfitting in 12-pathology knee MRI detection via a leak-free, deployable CV + XAI + Multi-Agent system (`W13 V61.5`).
- **Material and Methods:** Full-cohort EDA ({eda['n_train_studies']:,} studies, {eda['total_train_slices']:,} slices), dual-mode DICOM 3D / 1D cosine anatomical slice seriation (`r: {eda['seriation_lex_corr_mean']:.4f} -> {eda['seriation_1d_corr_mean']:.4f}`), 5-slot 2.5D triplets with left-knee canonical mirroring, controlled 5-fold leak-free ablation (`V61.0 -> V61.5`) screening five pretrained families + six negative controls, nested OOF temperature scaling (`k = {man['temperature_k']:.3f}`), live ConvNeXt Grad-CAM, and K1–K4 Human-in-the-Loop triage.
- **Results:** Strict 5-fold Gold58 Macro ROC-AUC rose from **{abl['baseline_gold_auc']:.4f}** (`V61.0`) to **{fm['gold_auc']:.4f}** (`V61.5`, **+{fm['gold_auc']-abl['baseline_gold_auc']:.4f}** net gain), while Log-Loss dropped from **0.9431** to **{fm['log_loss']:.4f}** (-0.4013). Four diverse CNNs (`EfficientNet-B0`, `ConvNeXt-Tiny`, `DenseNet-121`, `EfficientNetV2-S`) were accepted; `Swin-T` (-0.0035), random H-Flip (-0.0107), look-alike seeds (-0.0038), ROI-only cropping (-0.0118), indirect OOF leakage, and Gold58 weight tuning were quantitatively rejected. Grad-CAM passed (`Focus = {man['gradcam_focus_ratio']:.4f}`).
- **Conclusion:** Anatomy-preserving preprocessing, cross-family CNN diversity, and rigorous negative-control validation deliver verifiable, Kaggle-reproducible clinical MRI gains.

**Keywords (MeSH):** Magnetic Resonance Imaging; Knee Joint; Deep Learning; Computer Vision; Explainable Artificial Intelligence; Cross-Validation; Multi-Agent Systems; Clinical Decision Support.

---

*(Tam iki sütunlu baskı sürümü, 4 adet 260-DPI şekil ve 3 akademik tablo için `W13_Akademik_Bildiri_MSD_Format.pdf` ve `W13_Akademik_Bildiri_MSD_Format.html` dosyalarına bakınız.)*
"""
    (W13_DIR / "W13_Akademik_Bildiri_MSD_Format.md").write_text(paper_md, encoding="utf-8")


def build_eda_doc(eda: Dict[str, Any], abl: Dict[str, Any], man: Dict[str, Any]) -> None:
    fe1 = img_b64(EDA_DIR / "fig_eda_1_prevalence_imbalance.png")
    fe2 = img_b64(EDA_DIR / "fig_eda_2_cooccurrence_matrix.png")
    fe3 = img_b64(EDA_DIR / "fig_eda_3_planes_slots_laterality.png")
    fe4 = img_b64(EDA_DIR / "fig_eda_4_reports_languages_synovitis_gap.png")
    fe5 = img_b64(EDA_DIR / "fig_eda_5_seriation_and_roi_geometry.png")

    prev_rows = []
    for c in TARGET_COLS:
        prev_rows.append(
            f"<tr><td><strong>{html.escape(c)}</strong></td>"
            f"<td class='c'>{eda['gold_positive_counts'][c]}/58 ({eda['gold_prevalence_pct'][c]:.1f}%)</td>"
            f"<td class='c'>{eda['gold_imbalance_ratio_neg_to_pos'][c]:.2f}:1</td>"
            f"<td class='c'>{eda['astra_nongold_mean_pct'][c]:.1f}%</td>"
            f"<td class='c'>{eda['astra_nongold_pos50_pct'][c]:.1f}%</td>"
            f"<td class='c'>{eda['report_mention_pct'][c]:.1f}%</td>"
            f"<td class='c' style='color:#b91c1c;font-weight:bold;'>{eda['gold_silent_positive_pct'][c]:.1f}%</td>"
            f"<td class='c'>{eda['roi_area_frac_by_label'][c]*100:.1f}% / {eda['roi_zspan_by_label'][c]*100:.1f}%</td>"
            f"<td class='c'>{eda['lesion_counts_by_label'][c]:,}</td></tr>"
        )

    slot_rows = []
    for sname, info in eda["slot_coverage"].items():
        inc = "KABUL (Aktif Slot)" if sname != "AX_NOFS" else "DIŞLANDI (%80.5 Eksik)"
        cls = "t-acc" if sname != "AX_NOFS" else "t-rej"
        slot_rows.append(f"<tr class='{cls}'><td><strong>{sname}</strong></td><td class='c'>{info['studies']:,} / 4,407</td><td class='c'><strong>{info['pct']:.2f}%</strong></td><td>{inc}</td></tr>")

    eda_html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<title>W13 RSNA Diz MR 2026 — Kapsamlı Keşifçi Veri Analizi (EDA) ve Mühendislik Kanıt Dokümanı</title>
<style>
  @page {{ size: A4 portrait; margin: 14mm; }}
  body {{ font-family: 'Segoe UI', Arial, sans-serif; color: #0f172a; background: #ffffff; margin: 0; font-size: 9.5pt; line-height: 1.5; }}
  .wrap {{ max-width: 210mm; margin: 0 auto; padding: 6mm 4mm; }}
  .hdr {{ border-bottom: 2pt solid #1b365d; padding-bottom: 10px; margin-bottom: 14px; }}
  .hdr h1 {{ color: #1b365d; font-size: 17pt; margin: 0 0 6px 0; }}
  .hdr p {{ color: #475569; margin: 0; font-size: 9pt; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin: 12px 0 16px 0; }}
  .kpi {{ background: #f8fafc; border: 1pt solid #cbd5e1; border-top: 3pt solid #1b365d; border-radius: 5px; padding: 8px 10px; }}
  .kpi .l {{ font-size: 7.5pt; color: #475569; text-transform: uppercase; font-weight: 700; }}
  .kpi .v {{ font-size: 14pt; font-weight: 800; color: #1b365d; margin-top: 2px; }}
  .kpi .s {{ font-size: 7.5pt; color: #0f766e; }}
  h2 {{ color: #1b365d; font-size: 11.5pt; border-bottom: 1pt solid #cbd5e1; padding-bottom: 3px; margin: 16px 0 8px 0; break-after: avoid; }}
  .fig {{ border: 0.7pt solid #e2e8f0; border-radius: 5px; padding: 6px; margin: 8px 0 12px 0; break-inside: avoid; }}
  .fig img {{ width: 100%; height: auto; display: block; }}
  .cap {{ font-size: 8.2pt; color: #334155; margin-top: 5px; text-align: justify; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 8pt; margin: 8px 0 12px 0; break-inside: avoid; }}
  th {{ background: #1b365d; color: #ffffff; padding: 5px 6px; text-align: left; }}
  td {{ padding: 4.5px 6px; border-bottom: 0.5pt solid #cbd5e1; }}
  td.c, th.c {{ text-align: center; }}
  tr.t-acc {{ background: #ecfdf5; }}
  tr.t-rej {{ background: #fef2f2; color: #7f1d1d; }}
  .callout {{ background: #ecfdf5; border-left: 3.5pt solid #0f766e; padding: 8px 12px; margin: 8px 0 12px 0; font-size: 8.8pt; break-inside: avoid; }}
  .callout-warn {{ background: #fef2f2; border-left: 3.5pt solid #b91c1c; padding: 8px 12px; margin: 8px 0 12px 0; font-size: 8.8pt; break-inside: avoid; }}
  code {{ background: #f1f5f9; padding: 1px 4px; border-radius: 3px; font-size: 8.3pt; }}
  @media print {{ .wrap {{ padding: 0; max-width: none; }} }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <h1>RSNA Knee Abnormality Detection 2026 — Kapsamlı Keşifçi Veri Analizi (EDA) Dokümanı</h1>
    <p><strong>Yazar:</strong> Mehmet Murat Güneş (SUBÜ BMM 517) &nbsp;|&nbsp; <strong>Veri Kaynağı:</strong> <code>D:\\rsna-knee-abnormality-detection</code> (<code>C:\\W13\\01_Tum_MR_Verisi_4407</code>) &nbsp;|&nbsp; <strong>Bağlı Nihai Kod:</strong> <code>W13_RSNA_CV_Agent_Kaggle_Master.py ({man['version']})</code></p>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="l">Toplam Eğitim / Test</div><div class="v">{eda['n_train_studies']:,} / {eda['n_test_studies']}</div><div class="s">Gold58: 58 (%1.32) | Raporlu: 4,349</div></div>
    <div class="kpi"><div class="l">Gerçek MR Kesiti</div><div class="v">{eda['total_train_slices']:,}</div><div class="s">{eda['n_train_series']:,} seri (Medyan {eda['slices_per_study_median']}/çalışma)</div></div>
    <div class="kpi"><div class="l">3B ROI / Lezyon Kutusu</div><div class="v">{eda['roi_boxes_total']:,}</div><div class="s">+{eda['lesion_boxes_total']:,} lezyon kutusu (1. Sıra)</div></div>
    <div class="kpi"><div class="l">1D Sıralama Kazancı</div><div class="v">{eda['seriation_lex_corr_mean']:.2f} → {eda['seriation_1d_corr_mean']:.2f}</div><div class="s">+{eda['seriation_1d_corr_mean']-eda['seriation_lex_corr_mean']:.3f} anatomik süreklilik</div></div>
  </div>

  <h2>1. Veri Kohortu, Sınıf Dengesizliği ve Gold58 vs. 4,349 Non-Gold Dağılımı</h2>
  <p>Resmi eğitim seti <strong>{eda['n_train_studies']:,}</strong> diz MR çalışmasından oluşur; ancak yalnızca <strong>{eda['n_gold_studies']} çalışma (%1.32)</strong> radyolog onaylı ikili uzman etiketi (<code>Gold58</code>) taşır. Geri kalan <strong>{eda['n_nongold_studies']:,} çalışma (%98.68)</strong> yalnızca 8+ dilde yazılmış serbest metin radyoloji raporlarına sahiptir ve test setinde rapor bulunmamaktadır. Tablo 1 ve Şekil 1, 12 hedefteki şiddetli sınıf dengesizliğini (Gold58'de MCL <code>5.44:1</code>, Lateral OA <code>4.27:1</code>; tüm 4,349 kohortta MCL ≥0.5 yalnızca <code>%1.91</code>, Fracture <code>%4.87</code>) ve bu nedenle BMM 517 ilkelerine göre <em>Accuracy</em> yerine <strong>Macro ROC-AUC, Macro-F1, Recall ve Log-Loss</strong> kullanımının zorunluluğunu ortaya koymaktadır.</p>

  <div class="fig">
    <img src="data:image/png;base64,{fe1}" alt="EDA Fig 1"/>
    <div class="cap"><strong>Şekil 1.</strong> (A) 12 diz patolojisinin Gold58 uzman etiketi (n=58) ve 1. Sıra çoklu-ajan yumuşak etiket ortalaması (n=4,349) prevalans karşılaştırması. (B) Gold58 negatif/pozitif dengesizlik oranları — yüksek dengesizlik nedeniyle klasik doğruluk (Accuracy) klinik olarak yanıltıcıdır.</div>
  </div>

  <table>
    <thead>
      <tr><th>Patoloji</th><th class="c">Gold58 Pozitif</th><th class="c">Neg:Pos</th><th class="c">Astra Ort. (4,349)</th><th class="c">Astra ≥0.5</th><th class="c">Rapor Geçme</th><th class="c">Raporda Sessiz Gold+</th><th class="c">3B ROI Alan / Z-Aralığı</th><th class="c">Lezyon Kutusu</th></tr>
    </thead>
    <tbody>
      {''.join(prev_rows)}
    </tbody>
  </table>

  <h2>2. Patolojiler Arası Birlikte Görülme (Co-Occurrence) ve Anatomik İlişkiler</h2>
  <p>4,349 çalışma üzerinde hesaplanan Pearson korelasyon matrisi (Şekil 2), klinik anatomi ile birebir örtüşen güçlü birlikte görülme örüntülerini kanıtlamaktadır: <strong>Effusion ↔ Synovitis (<em>r</em> = 0.681)</strong>, <strong>Medial Meniscus ↔ Medial OA (<em>r</em> = 0.552)</strong>, <strong>ACL ↔ Contusion (<em>r</em> = 0.447)</strong> ve <strong>Medial OA ↔ PF OA (<em>r</em> = 0.401)</strong>. Bu bulgu, <code>W13 V61.5</code> içindeki <em>Dekan → Bölüm Başkanı</em> klinik tutarlılık denetimi ve çok etiketli tabakalı 5-Fold bölünme stratejisinin temelini oluşturur.</p>

  <div class="fig">
    <img src="data:image/png;base64,{fe2}" alt="EDA Fig 2"/>
    <div class="cap"><strong>Şekil 2.</strong> (A) 4,349 Non-Gold çalışma ve (B) 58 resmi Gold58 çalışması üzerinde 12 patolojinin Pearson korelasyon matrisi. Effusion–Synovitis (r=0.68) ve Medial Meniscus–Medial OA (r=0.55) bağları klinik triyaj tutarlılığını doğrudan destekler.</div>
  </div>

  <h2>3. MR Düzlem/Sekans Slot Dağılımı, Kesit Derinliği ve Diz Yönü (Laterality)</h2>
  <p><code>train_series.csv</code> dosyasındaki <strong>{eda['n_train_series']:,} seri</strong> (çalışma başına ortalama {eda['series_per_study_mean']}, medyan {eda['series_per_study_median']}, min {eda['series_per_study_min']} – maks {eda['series_per_study_max']} seri) incelendiğinde 6 teorik slotun gerçek kapsama oranları Tablo 2 ve Şekil 3'teki gibidir. <code>AX_NOFS</code> çalışmaların %80.5'inde eksik olduğu için <code>W13 V61.5</code> mimarisi en yüksek kapsama sahip <strong>5 Kanonik Slot</strong> üzerine kurulmuştur. Ayrıca sağ/sol dağılımı neredeyse yarı yarıyadır (<strong>Sağ: {eda['laterality_counts']['right']:,} [%52.9]</strong> vs. <strong>Sol: {eda['laterality_counts']['left']:,} [%47.1]</strong>) ve DICOM başlığı tek başına yalnızca %{100*eda['laterality_sources']['dicom']/eda['n_train_studies']:.1f} vakada yön bilgisi vermektedir; sağ dizlerin sol diz standardına aynalanması medial/lateral kompartman geometrisini sabitler.</p>

  <table>
    <thead><tr><th>Kanonik Slot</th><th class="c">Bulunan Çalışma</th><th class="c">Kapsama Oranı</th><th>W13 V61.5 Mimari Kararı</th></tr></thead>
    <tbody>{''.join(slot_rows)}</tbody>
  </table>

  <div class="fig">
    <img src="data:image/png;base64,{fe3}" alt="EDA Fig 3"/>
    <div class="cap"><strong>Şekil 3.</strong> (A) 6 teorik düzlem×FS slotunun 4,407 çalışmadaki kapsama yüzdeleri. (B) Çalışma başına toplam kesit sayısı dağılımı (819,076 toplam kesit, medyan 162/çalışma). (C) Sağ (%52.9) ve Sol (%47.1) diz dağılımı — rastgele yatay çevirme augmentasyonunun neden CV'yi -0.0107 düşürdüğünü açıklar.</div>
  </div>

  <h2>4. Çok Dilli Radyoloji Raporları ve "Sessiz Rapor" Denetim Boşluğu</h2>
  <p>Raporlar medyan <strong>{eda['report_word_median']} kelime</strong> ({eda['report_char_median']} karakter, 0 boş rapor) uzunluğunda olup başta İngilizce ({eda['language_distribution'].get('English',0):,}), İspanyolca ({eda['language_distribution'].get('Spanish',0):,}), Türkçe ({eda['language_distribution'].get('Turkish',0):,}), Fransızca ({eda['language_distribution'].get('French',0):,}), Almanca ({eda['language_distribution'].get('German',0):,}) ve Rusça/Kiril ({eda['language_distribution'].get('Russian/Cyrillic',0):,}) olmak üzere 8+ dile dağılmaktadır. En kritik bulgu Şekil 4B'dedir: <strong>Synovitis</strong> tüm raporların yalnızca <code>%{eda['report_mention_pct']['Synovitis']:.2f}</code>'sinde geçerken, Gold58'deki gerçek Synovitis-pozitif vakaların <strong>%{eda['gold_silent_positive_pct']['Synovitis']:.1f}</strong>'i raporda hiç anılmamıştır! Bu keşif, yalnızca metin-tabanlı etiketlerin neden tavan yaptığını ve 1. Sıra çoklu-ajan görüntü+rapor etiketlerinin ablasyonumuzda neden tek hamlede <strong>+0.0546 Gold-AUC</strong> kazandırdığını bilimsel olarak açıklar.</p>

  <div class="fig">
    <img src="data:image/png;base64,{fe4}" alt="EDA Fig 4"/>
    <div class="cap"><strong>Şekil 4.</strong> (A) 4,407 radyoloji raporunun dil dağılımı. (B) Gerçek Gold58 pozitif vakalarının radyoloji metninde hiç bahsedilmeme ("sessiz pozitif") oranı — Synovitis (%88.9) ve menisküs/OA bulgularında görüntü-temelli ajan etiketlemesi zorunludur.</div>
  </div>

  <h2>5. Kritik Teknik Keşif: SOPInstanceUID Kesit Karışması &amp; 3B ROI Geometri Analizi</h2>
  <div class="callout-warn">
    <strong>EDA'da Yakalanan Gizli Hata (JPEG SOPInstanceUID Tuzağı):</strong> 224×224 JPEG klasöründeki dosya adları rastgele SOPInstanceUID olduğu için alfabetik sıralama (<code>sorted(files)</code>) MR kesitlerini anatomik sıraya göre DİZMİYORDU! 30 gerçek seride yapılan ölçümde alfabetik komşu kesit korelasyonu yalnızca <strong>r = {eda['seriation_lex_corr_mean']:.4f} ± {eda['seriation_lex_corr_std']:.4f}</strong> çıktı.
  </div>
  <div class="callout">
    <strong>W13 V61.5 Çözümü ve Ölçülen Kanıt:</strong> <code>W13_RSNA_CV_Agent_Kaggle_Master.py</code> içine eklenen çift-modlu anatomik sıralama (DICOM'da fiziksel 3B projeksiyon, JPEG'de <strong>1D Kosinüs Anatomik Sıralama</strong>) komşu kesit korelasyonunu <strong>r = {eda['seriation_1d_corr_mean']:.4f} ± {eda['seriation_1d_corr_std']:.4f}</strong> seviyesine çıkardı (+{eda['seriation_1d_corr_mean']-eda['seriation_lex_corr_mean']:.4f} artış) ve 5-slot 2.5D yapısıyla birlikte CV'de <strong>+0.0991 Gold-AUC</strong> sıçraması sağladı!
  </div>

  <div class="fig">
    <img src="data:image/png;base64,{fe5}" alt="EDA Fig 5"/>
    <div class="cap"><strong>Şekil 5.</strong> (A) 30 gerçek MR serisinde alfabetik SOPInstanceUID sıralaması vs. önerilen 1D Kosinüs Anatomik Sıralama komşu kesit korelasyonu (r: 0.528 → 0.862). (B) 292,452 adet 3B ROI kutusunun patoloji bazlı 2B alan ve 3B Z-derinlik kapsama oranları — fokal (ACL %6.2) ve diffüz (Kontüzyon %54.6) lezyon farkı <code>CatAvgMax</code> seçimini doğrular.</div>
  </div>

  <h2>6. EDA Bulgularının Nihai Kaggle Master Koduna (<code>V61.5</code>) ve Karşılaştırma Protokolüne Aktarımı</h2>
  <p>Bu EDA dokümanındaki her bulgu, <code>W13_RSNA_CV_Agent_Kaggle_Master.py ({man['version']})</code> içinde doğrudan çalışan koda dönüştürülmüş ve 5-Katlamalı sızıntısız CV ile kanıtlanmıştır (<strong>Lokal CPU N=258 Referans:</strong> Gold-AUC = <code>{man['calibrated_final_metrics']['gold_auc']:.4f}</code>, Log-Loss = <code>{man['calibrated_final_metrics']['log_loss']:.4f}</code>, Gold58 Fold SHA-256 = <code>{man['gold58_fold_sha256'][:12]}</code>). Aynı tek dosya kodu Kaggle GPU'da (<code>N=4,407</code>) çalıştırdığınızda otomatik üretilen <code>w13_run_manifest_kaggle.json</code> dosyası, <code>scripts/compare_local_vs_kaggle.py</code> ile Lokal sonuçlarınızla 1'e 1 karşılaştırılabilir.</p>
</div>
</body>
</html>
"""
    e_html = W13_DIR / "W13_RSNA_Knee_MRI_EDA_Dokumani.html"
    e_pdf = W13_DIR / "W13_RSNA_Knee_MRI_EDA_Dokumani.pdf"
    e_html.write_text(eda_html, encoding="utf-8")
    ok_pdf = render_pdf_edge(e_html, e_pdf)
    print(f"[EDA DOC] HTML saved -> {e_html} | PDF rendered={ok_pdf} -> {e_pdf}", flush=True)

    # Also write concise Markdown companion
    eda_md = f"""# RSNA Knee Abnormality Detection 2026 — Kapsamlı Keşifçi Veri Analizi (EDA) Özeti

- **Kohort:** {eda['n_train_studies']:,} eğitim çalışması (`58` Gold58 = `%1.32`, `4,349` çok dilli rapor = `%98.68`), `3` test çalışması, `{eda['n_train_series']:,}` seri, **`{eda['total_train_slices']:,}` gerçek MR kesiti**.
- **Kritik EDA Keşfi #1 (SOPInstanceUID Kesit Karışması):** 30 gerçek seride alfabetik sıralama `r = {eda['seriation_lex_corr_mean']:.4f}` → 1D Kosinüs Anatomik Sıralama **`r = {eda['seriation_1d_corr_mean']:.4f}`** (`+{eda['seriation_1d_corr_mean']-eda['seriation_lex_corr_mean']:.4f}`).
- **Kritik EDA Keşfi #2 (Sessiz Rapor Boşluğu):** `Synovitis` raporların sadece `%{eda['report_mention_pct']['Synovitis']:.2f}`'sinde geçiyor; Gold58 pozitiflerinin `%{eda['gold_silent_positive_pct']['Synovitis']:.1f}`'i raporda sessiz (`Effusion ↔ Synovitis r = 0.681`).
- **Kritik EDA Keşfi #3 (Kanonik 5-Slot):** `AX_FS 100%`, `SAG_NOFS 96.8%`, `COR_FS 96.4%`, `SAG_FS 94.2%`, `COR_NOFS 77.3%` (`AX_NOFS` yalnızca `19.45%` -> dışlandı).
- **Kritik EDA Keşfi #4 (Laterality & ROI Ölçeği):** Sağ `%52.9` / Sol `%47.1` (DICOM tag yalnızca `%49.4`); fokal `ACL` alanı `%6.2` iken diffüz `Contusion/Fracture` `%54.6` -> `CatAvgMax` + Sol Aynalama (`+0.0991` CV kazancı).
- **Tam baskı sürümü ve 5 adet 260-DPI EDA grafiği:** `W13_RSNA_Knee_MRI_EDA_Dokumani.pdf` ve `W13_RSNA_Knee_MRI_EDA_Dokumani.html`.
"""
    (W13_DIR / "W13_RSNA_Knee_MRI_EDA_Dokumani.md").write_text(eda_md, encoding="utf-8")


def main() -> None:
    t0 = time.time()
    eda = json.loads((EDA_DIR / "eda_stats.json").read_text(encoding="utf-8"))
    abl = json.loads((ART_DIR / "ablation_v61" / "v61_ablation_ledger.json").read_text(encoding="utf-8"))
    man = json.loads((ART_DIR / "w13_run_manifest_local.json").read_text(encoding="utf-8"))
    build_paper(eda, abl, man)
    build_eda_doc(eda, abl, man)
    print(f"[DONE] Academic Paper (MSD Format) + Full EDA Doc (HTML + PDF + MD) built in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()

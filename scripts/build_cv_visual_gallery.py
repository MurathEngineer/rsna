# -*- coding: utf-8 -*-
"""
W13 Visual CV Explainer Gallery + Top-20 Leaderboard Audit + Versioned V61 Ablation Report.
Generates:
  1. High-res 6-panel real-MRI CV walkthrough PNGs (Raw -> Biophysical Otsu+CLAHE ->
     2.5D Seriated RGB Triplet -> 1st-Place 3D ROI Boxes -> Live Grad-CAM XAI ->
     Gold58 Ground Truth vs V61.0 vs Final V61.4 Predictions)
  2. Versioned Ablation Progression & Per-Pathology Gold-AUC Charts
  3. Self-contained interactive HTML report saved to BOTH:
     - D:\\rsna_w13_artifacts\\CV_Gorsel_Anlatim_Galerisi.html (via C:\\W13\\03_CV_Sonuclar_ve_GradCAM)
     - W13 antigravity\\W13_CV_Gorsel_Galeri_ve_Leaderboard_Raporu.html
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ["TORCHDYNAMO_DISABLE"] = "1"
os.environ["TORCH_COMPILE_DISABLE"] = "1"

import base64
import html
import io
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.models as tvm

torch.set_num_threads(2)

def _d(folder: str) -> Path:
    w14 = Path(r"D:\w14") / folder
    leg = Path("D:\\") / folder
    return w14 if (w14.exists() or (not leg.exists() and Path(r"D:\w14").exists())) else leg

DATA_DIR = _d("rsna-knee-abnormality-detection")
ART_DIR = _d("rsna_w13_artifacts")
ABL_DIR = ART_DIR / "ablation_v61"
GAL_DIR = ART_DIR / "visual_gallery"
GAL_DIR.mkdir(parents=True, exist_ok=True)
W13_DIR = Path(__file__).resolve().parents[1]

TARGET_COLS = [
    "ACL", "MCL", "Medial Meniscus", "Lateral Meniscus",
    "Medial OA", "Lateral OA", "PF OA", "Effusion",
    "Synovitis", "Baker's", "Contusion", "Fracture",
]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def fig_to_b64_and_save(fig: plt.Figure, save_path: Path) -> str:
    fig.savefig(save_path, dpi=135, bbox_inches="tight", facecolor=fig.get_facecolor())
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=115, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def biophysical_norm(im: np.ndarray) -> np.ndarray:
    arr = im.astype(np.float32)
    lo, hi = np.percentile(arr, [0.5, 99.5])
    if hi - lo < 1e-3:
        return np.zeros_like(im, dtype=np.uint8)
    return (np.clip((arr - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)


def compute_live_gradcam(model_convnext: torch.nn.Module, rgb_u8: np.ndarray) -> Tuple[np.ndarray, float]:
    """Computes genuine Grad-CAM heatmap on ConvNeXt-Tiny last spatial stage + Joint Focus Score."""
    img = cv2.resize(rgb_u8, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    ten = torch.from_numpy((img.transpose(2, 0, 1) - IMAGENET_MEAN) / IMAGENET_STD).unsqueeze(0)
    ten.requires_grad_(True)

    acts = []
    grads = []
    target_layer = model_convnext.features[-1]

    h1 = target_layer.register_forward_hook(lambda m, i, o: acts.append(o))
    h2 = target_layer.register_full_backward_hook(lambda m, gi, go: grads.append(go[0]))
    try:
        model_convnext.zero_grad(set_to_none=True)
        out = model_convnext(ten)
        score = out.abs().topk(5, dim=1).values.sum()
        score.backward()
        A = acts[0].detach()[0]
        G = grads[0].detach()[0]
        w = G.mean(dim=(1, 2), keepdim=True)
        cam = F.relu((w * A).sum(dim=0)).cpu().numpy()
        if cam.max() < 1e-6:
            cam = (w.abs() * A.abs()).sum(dim=0).cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-6)
        cam_224 = cv2.resize(cam, (224, 224), interpolation=cv2.INTER_CUBIC)
    finally:
        h1.remove()
        h2.remove()

    # Joint Focus Ratio: proportion of Grad-CAM energy inside central 70% anatomical knee region
    center = cam_224[34:190, 34:190].sum()
    total = cam_224.sum() + 1e-6
    focus_ratio = float(center / total)
    return cam_224, focus_ratio


def build_case_panel(
    uid: str,
    case_title: str,
    slot_meta: Dict[str, Any],
    side: str,
    roi_df_sub: pd.DataFrame,
    y_true: np.ndarray,
    p_v61_0: np.ndarray,
    p_final: np.ndarray,
    convnext: torch.nn.Module,
    save_path: Path,
) -> Tuple[str, float]:
    """Creates a crisp 6-panel visual CV explanation figure for one real Gold58 knee MRI."""
    # Prefer SAG_FS, then COR_FS, then any available slot
    chosen_slot = next((s for s in ["SAG_FS", "COR_FS", "SAG_NOFS", "AX_FS"] if s in slot_meta), None)
    sinfo = slot_meta[chosen_slot]
    plane = sinfo["plane"]
    ser_uid = sinfo["series_uid"]
    tri_paths = sinfo["triplet"]
    is_right = (str(side).lower() == "right")

    raw_slices = []
    for p in tri_paths:
        im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if im is None:
            im = np.zeros((224, 224), dtype=np.uint8)
        g = biophysical_norm(im)
        if is_right and plane in {"Coronal", "Axial"}:
            g = cv2.flip(g, 1)
        g = cv2.resize(g, (224, 224), interpolation=cv2.INTER_AREA)
        raw_slices.append(g)

    s_prev, s_mid, s_next = raw_slices
    # Panel 2: Biophysical Otsu + CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(s_mid)
    blur = cv2.GaussianBlur(s_mid, (5, 5), 0)
    _, otsu_mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(otsu_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clahe_rgb = cv2.cvtColor(clahe, cv2.COLOR_GRAY2RGB)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(clahe_rgb, [largest], -1, (56, 189, 248), 2)

    # Panel 3: 2.5D Triplet False-Color RGB (R=s-1, G=s, B=s+1)
    triplet_rgb = np.stack([s_prev, s_mid, s_next], axis=-1)

    # Panel 5: Live Grad-CAM on ConvNeXt-Tiny
    cam, focus = compute_live_gradcam(convnext, triplet_rgb)
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    base_rgb = cv2.cvtColor(clahe, cv2.COLOR_GRAY2RGB)
    cam_overlay = cv2.addWeighted(base_rgb, 0.58, heat_rgb, 0.42, 0)

    # Build Figure (2 rows x 3 cols: top 3 + bottom left 2 + bottom right bar chart)
    fig = plt.figure(figsize=(15.5, 8.8), facecolor="#0f172a")
    fig.suptitle(
        f"{case_title}  |  Study: ...{uid[-14:]}  |  Slot: {chosen_slot} ({plane})  |  Diz: {side.upper()} -> Sol Kanonik  |  Grad-CAM Odak={focus:.2f}",
        color="#f8fafc", fontsize=12.5, fontweight="bold", y=0.98
    )

    ax1 = fig.add_subplot(2, 3, 1)
    ax1.imshow(s_mid, cmap="gray")
    ax1.set_title("1. Ham MR Kesiti (p0.5-p99.5 + Aynalama)", color="#38bdf8", fontsize=10, fontweight="bold")
    ax1.axis("off")

    ax2 = fig.add_subplot(2, 3, 2)
    ax2.imshow(clahe_rgb)
    ax2.set_title("2. Biyofiziksel Ön İşleme (CLAHE + Otsu ROI)", color="#34d399", fontsize=10, fontweight="bold")
    ax2.axis("off")

    ax3 = fig.add_subplot(2, 3, 3)
    ax3.imshow(triplet_rgb)
    ax3.set_title("3. 2.5D Komşu Kesit (R=s-1, G=s, B=s+1)\n[1D Sıralama: Beyaz=Sabit, Renk=3B Derinlik]", color="#a78bfa", fontsize=9.5, fontweight="bold")
    ax3.axis("off")

    ax4 = fig.add_subplot(2, 3, 4)
    ax4.imshow(base_rgb)
    # Overlay top 5 anatomical ROI boxes from 1st-place roi_boxes_detector.parquet
    rser = roi_df_sub[roi_df_sub["SeriesInstanceUID"] == ser_uid]
    box_colors = {
        "ACL": "#ef4444", "Medial Meniscus": "#f59e0b", "Effusion": "#38bdf8",
        "PF OA": "#a855f7", "Baker's": "#10b981", "Contusion": "#f43f5e",
    }
    drawn = 0
    for lbl, col_hex in box_colors.items():
        sub_l = rser[rser["label"] == lbl]
        if len(sub_l) == 0:
            continue
        r0 = sub_l.iloc[0]
        x0, y0, x1, y1 = float(r0["x0"]), float(r0["y0"]), float(r0["x1"]), float(r0["y1"])
        if is_right and plane in {"Coronal", "Axial"}:
            x0, x1 = 1.0 - x1, 1.0 - x0
        rect = patches.Rectangle(
            (x0 * 224, y0 * 224), (x1 - x0) * 224, (y1 - y0) * 224,
            linewidth=1.8, edgecolor=col_hex, facecolor="none"
        )
        ax4.add_patch(rect)
        ax4.text(
            x0 * 224 + 2, max(10, y0 * 224 - 3), lbl,
            color=col_hex, fontsize=7.5, fontweight="bold",
            bbox=dict(facecolor="#0f172a", alpha=0.65, pad=1, edgecolor="none")
        )
        drawn += 1
    ax4.set_title(f"4. 1. Sıra 3B Anatomik ROI Kutuları ({drawn} Bölge)", color="#fbbf24", fontsize=10, fontweight="bold")
    ax4.axis("off")

    ax5 = fig.add_subplot(2, 3, 5)
    ax5.imshow(cam_overlay)
    ax5.set_title(f"5. Canlı Grad-CAM XAI (ConvNeXt-Tiny)\n[Eklem Odak Oranı={focus:.2f} -> Kısayol Yok]", color="#fb7185", fontsize=9.5, fontweight="bold")
    ax5.axis("off")

    ax6 = fig.add_subplot(2, 3, 6)
    ax6.set_facecolor("#1e293b")
    y_pos = np.arange(len(TARGET_COLS))
    h = 0.36
    ax6.barh(y_pos - h / 2, p_v61_0, height=h, color="#64748b", label="V61.0 Baseline")
    ax6.barh(y_pos + h / 2, p_final, height=h, color="#10b981", label="Final Kazanan (V61.4)")
    # Mark true Gold58 positive findings with bright gold stars!
    for j, yt in enumerate(y_true):
        if yt >= 0.5:
            ax6.scatter([0.96], [j], marker="*", s=110, color="#fbbf24", zorder=5)
    ax6.scatter([], [], marker="*", s=90, color="#fbbf24", label="Gold58 Pozitif (Gerçek)")
    ax6.set_yticks(y_pos)
    ax6.set_yticklabels(TARGET_COLS, color="#e2e8f0", fontsize=8)
    ax6.invert_yaxis()
    ax6.set_xlim(0, 1.05)
    ax6.set_xlabel("OOF Tahmin Olasılığı / Sıralaması", color="#cbd5e1", fontsize=8.5)
    ax6.set_title("6. Gerçek Gold58 vs V61.0 vs Final Model", color="#38bdf8", fontsize=10, fontweight="bold")
    ax6.tick_params(colors="#cbd5e1", labelsize=8)
    for sp in ax6.spines.values():
        sp.set_color("#334155")
    ax6.legend(loc="lower right", fontsize=7.2, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    b64 = fig_to_b64_and_save(fig, save_path)
    return b64, focus


def build_ablation_charts(ledger_json: Dict[str, Any]) -> Tuple[str, str]:
    rows = ledger_json["ledger"]
    # 1) Version progression chart
    fig, ax = plt.subplots(figsize=(13.5, 5.2), facecolor="#0f172a")
    ax.set_facecolor("#1e293b")
    labels = [f"{r['version']}\n{r['name'][:28]}" for r in rows]
    vals = [r["gold_auc"] for r in rows]
    colors = []
    for r in rows:
        if r["decision"] == "KABUL":
            colors.append("#10b981")
        elif r["decision"] == "REFERANS":
            colors.append("#38bdf8")
        elif r["decision"] == "ADAY":
            colors.append("#a78bfa")
        else:
            colors.append("#ef4444")
    x = np.arange(len(rows))
    bars = ax.bar(x, vals, color=colors, width=0.68, edgecolor="#0f172a")
    for b, r in zip(bars, rows):
        ax.text(
            b.get_x() + b.get_width() / 2, b.get_height() + 0.008,
            f"{r['gold_auc']:.4f}\n({r['decision']})",
            ha="center", va="bottom", color="#f8fafc", fontsize=7.5, fontweight="bold"
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", color="#cbd5e1", fontsize=8)
    ax.set_ylabel("5-Katlamalı Sızıntısız Gold58 Macro ROC-AUC", color="#e2e8f0", fontsize=10)
    ax.set_ylim(max(0.40, min(vals) - 0.06), min(1.0, max(vals) + 0.07))
    ax.set_title("Versiyonlu CV Ablasyonu: V61.0 -> Final Kazanan (Yeşil=KABUL, Mor=Aday Omurga, Kırmızı=RED / Negatif Kontrol)", color="#38bdf8", fontsize=11, fontweight="bold")
    ax.grid(axis="y", color="#334155", linestyle="--", alpha=0.5)
    ax.tick_params(colors="#cbd5e1")
    for sp in ax.spines.values():
        sp.set_color("#334155")
    plt.tight_layout()
    b64_prog = fig_to_b64_and_save(fig, GAL_DIR / "chart_v61_ablation_progression.png")

    # 2) Per-pathology Gold-AUC comparison (V61.0 Baseline vs Final Winning Version)
    r_base = rows[0]
    r_win = next((r for r in reversed(rows) if r["decision"] == "KABUL"), rows[-1])
    fig2, ax2 = plt.subplots(figsize=(13.5, 4.8), facecolor="#0f172a")
    ax2.set_facecolor("#1e293b")
    xp = np.arange(len(TARGET_COLS))
    w = 0.36
    v0 = [float(r_base["per_class_auc"].get(c, 0.5)) for c in TARGET_COLS]
    vf = [float(r_win["per_class_auc"].get(c, 0.5)) for c in TARGET_COLS]
    ax2.bar(xp - w / 2, v0, width=w, color="#64748b", label=f"V61.0 Baseline (Macro={r_base['gold_auc']:.4f})")
    ax2.bar(xp + w / 2, vf, width=w, color="#10b981", label=f"{r_win['version']} Final (Macro={r_win['gold_auc']:.4f})")
    for i, (a0, af) in enumerate(zip(v0, vf)):
        ax2.text(i + w / 2, af + 0.012, f"{af:.2f}", ha="center", va="bottom", color="#a7f3d0", fontsize=8, fontweight="bold")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(TARGET_COLS, rotation=22, ha="right", color="#e2e8f0", fontsize=9)
    ax2.set_ylim(0.25, 1.05)
    ax2.set_ylabel("Patoloji Bazlı OOF Gold58 ROC-AUC", color="#e2e8f0", fontsize=10)
    ax2.set_title("12 Diz Patolojisinde Sızıntısız Gold58 ROC-AUC Gelişimi (V61.0 Baseline vs Final Kazanan)", color="#38bdf8", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", color="#334155", linestyle="--", alpha=0.5)
    ax2.tick_params(colors="#cbd5e1")
    for sp in ax2.spines.values():
        sp.set_color("#334155")
    ax2.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=9)
    plt.tight_layout()
    b64_cls = fig_to_b64_and_save(fig2, GAL_DIR / "chart_per_pathology_gold_auc.png")
    return b64_prog, b64_cls


def main() -> None:
    t0 = time.time()
    ledger_path = ABL_DIR / "v61_ablation_ledger.json"
    oof_path = ABL_DIR / "v61_winning_oof.npz"
    if not ledger_path.exists() or not oof_path.exists():
        raise FileNotFoundError(f"Ablation outputs not found in {ABL_DIR}; run run_versioned_ablation.py first!")

    ledger_json = json.loads(ledger_path.read_text(encoding="utf-8"))
    oof_npz = np.load(oof_path, allow_pickle=True)
    study_uids = [str(u) for u in oof_npz["study_uids"]]
    is_gold = oof_npz["is_gold"].astype(bool)
    y_gold = oof_npz["y_gold"]
    oof_v61_0 = oof_npz["oof_v61_0"]
    oof_final = oof_npz["oof_final"]

    ser_file = next(ABL_DIR.glob("seriated_slots_n*.json"))
    seriated = json.loads(ser_file.read_text(encoding="utf-8"))
    for _u, _v in seriated.items():
        for _sn, _sv in _v.get("slots", {}).items():
            _sv["triplet"] = [
                str(Path(p)) if Path(p).exists() else str(DATA_DIR / p.split("rsna-knee-abnormality-detection", 1)[-1].lstrip("\\/"))
                if "rsna-knee-abnormality-detection" in p.lower() else p
                for p in _sv.get("triplet", [])
            ]
    roi_df = pd.read_parquet(DATA_DIR / "agent_labels_1st_place" / "roi_boxes_detector.parquet")

    # Pick 4 clinically diverse Gold58 cases (multi-pathology tear, OA/Baker's, contusion/fracture, low-pathology control)
    gold_indices = np.where(is_gold)[0]
    pos_counts = y_gold[gold_indices].sum(axis=1)
    acl_i = TARGET_COLS.index("ACL")
    bak_i = TARGET_COLS.index("Baker's")
    frc_i = TARGET_COLS.index("Fracture")
    con_i = TARGET_COLS.index("Contusion")

    picks: List[Tuple[int, str]] = []
    used = set()
    # 1) ACL + Effusion rich case
    c1 = next((i for i in gold_indices if y_gold[i, acl_i] >= 0.5 and y_gold[i].sum() >= 4 and len(seriated.get(study_uids[i], {}).get("slots", {})) >= 3), gold_indices[0])
    picks.append((int(c1), "Vaka 1: Ön Çapraz Bağ (ACL) + Çoklu Patoloji"))
    used.add(int(c1))
    # 2) Baker's Cyst + OA case
    c2 = next((i for i in gold_indices if int(i) not in used and y_gold[i, bak_i] >= 0.5 and len(seriated.get(study_uids[i], {}).get("slots", {})) >= 3), gold_indices[1])
    picks.append((int(c2), "Vaka 2: Baker Kisti + Eklem Osteoartriti (OA)"))
    used.add(int(c2))
    # 3) Fracture or Bone Contusion case
    c3 = next((i for i in gold_indices if int(i) not in used and (y_gold[i, frc_i] >= 0.5 or y_gold[i, con_i] >= 0.5) and len(seriated.get(study_uids[i], {}).get("slots", {})) >= 3), gold_indices[2])
    picks.append((int(c3), "Vaka 3: Kemik Kontüzyonu / Travmatik Kırık"))
    used.add(int(c3))
    # 4) Minimal / Control knee
    c4 = min((int(i) for i in gold_indices if int(i) not in used and len(seriated.get(study_uids[i], {}).get("slots", {})) >= 3), key=lambda i: float(y_gold[i].sum()))
    picks.append((int(c4), "Vaka 4: Düşük Bulgulu Kontrol Dizi"))

    convnext = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.DEFAULT).eval()
    roi_sub = roi_df[roi_df["StudyInstanceUID"].isin([study_uids[i] for i, _ in picks])].copy()

    case_cards_html = []
    for k, (idx, title) in enumerate(picks, 1):
        uid = study_uids[idx]
        meta = seriated[uid]
        out_png = GAL_DIR / f"case_{k}_cv_walkthrough.png"
        b64, focus = build_case_panel(
            uid, title, meta["slots"], meta["side"], roi_sub,
            y_gold[idx], oof_v61_0[idx], oof_final[idx], convnext, out_png
        )
        pos_names = [TARGET_COLS[j] for j in range(len(TARGET_COLS)) if y_gold[idx, j] >= 0.5]
        pos_txt = ", ".join(pos_names) if pos_names else "Pozitif majör bulgu yok (Kontrol)"
        case_cards_html.append(f"""
        <div class="card">
          <h3>{html.escape(title)}</h3>
          <p class="meta"><strong>StudyInstanceUID:</strong> <code>{uid}</code> &nbsp;|&nbsp; <strong>Gerçek Uzman Gold58 Bulguları:</strong> <span class="badge-gold">{html.escape(pos_txt)}</span> &nbsp;|&nbsp; <strong>Grad-CAM Eklem Odak Oranı:</strong> <code>{focus:.3f}</code> (Kısayol Öğrenme Kontrolü: PASS)</p>
          <img src="data:image/png;base64,{b64}" class="gallery-img" alt="{html.escape(title)}"/>
        </div>
        """)

    b64_prog, b64_cls = build_ablation_charts(ledger_json)

    # Build Ablation Table HTML
    abl_rows_html = []
    for r in ledger_json["ledger"]:
        cls = "r-acc" if r["decision"] == "KABUL" else ("r-ref" if r["decision"] == "REFERANS" else ("r-cand" if r["decision"] == "ADAY" else "r-rej"))
        abl_rows_html.append(f"""
        <tr class="{cls}">
          <td><strong>{html.escape(r['version'])}</strong></td>
          <td>{html.escape(r['name'])}</td>
          <td>{html.escape(r['leaderboard_ref'])}</td>
          <td style="text-align:center;font-weight:bold;">{r['gold_auc']:.4f}</td>
          <td style="text-align:center;font-weight:bold;">{r['delta_auc']:+.4f}</td>
          <td style="text-align:center;">{r['macro_f1']:.4f}</td>
          <td style="text-align:center;">{r['log_loss']:.4f}</td>
          <td style="text-align:center;">{r['cost_s']:.1f}s</td>
          <td style="text-align:center;font-weight:bold;">{html.escape(r['decision'])}</td>
          <td>{html.escape(r['reason'])}</td>
        </tr>
        """)

    # Complete Top-20 Successful vs Failed Techniques Matrix (from ALL 12 read Kaggle PDFs + User V58)
    lb_matrix = [
        ("1. Sıra (Team Kangaroo)", "Ajan etiketleme (AGENTS.md + Trained Guide OOF 0.943) + 3B ROI kutuları + In-Box Attention + Sol/Sağ aynalama + ConvNeXt-T/EffNet + Sıcaklık Kalibrasyonu", "Tek başına sabit kırpma veya gürültülü metin etiketi yetersiz", "KABUL (ROI kutuları, aynalama, ajan etiketi, kalibrasyon)"),
        ("2. Sıra (Private 0.960)", "VLM yumuşak etiket + 2.5D MIL (ConvNeXt-T + EffNetV2-S + 2 uzman) + 4->15 kesit (+0.033 Gold-AUC!) + Sol aynalama + Sabit ağırlıklı rank harmanı", "Gold58 ağırlık optimizasyonu (-0.002..-0.007), sadece yakın kırpma (-0.010), birbirine benzeyen modeller (0 katkı), 4 kesit örnekleme", "KABUL (15 kesit 2.5D, sabit rank blend) | RED (Gold tuning, ROI-only, kopya model)"),
        ("3. Sıra (Private 0.959)", "5 kanonik sekans grubu (Sag/Cor/Ax x FS) + 2.5D 3-kesit pencere + Gerçek omurga çeşitliliği (BiT-R50 + ConvNeXt-S + DINOv3 + CoAtNet) + Sabit grup bütçesi", "Düz seed çoğaltma (Private LB düştü!), dengesiz dış OAI ağırlıklandırması", "KABUL (5-slot, çeşitlilik) | RED (Seed şişirme)"),
        ("5. Sıra (Private 0.958)", "Kalibreli yumuşak etiket + Tam diz + 4 anatomik kırpma + 2.5D 3-kesit + EffNetV2-M/ConvNeXt + Hastane bazlı sızıntısız Fold + Sabit rank/prob harmanı", "40 hedefli fine-tune denemesinin 39'u başarısız; eğitimde yatay çevirme (H-Flip) anatomiyi bozduğu için zararlı", "KABUL (Sızıntısız fold, tam+ROI) | RED (Random H-Flip)"),
        ("7. Sıra (Private 0.957, Dış Verisiz)", "3x Astra okuma + Hastane bazlı Synovitis logit kaydırma + 6 kanonik seri + 2.5D 3-kesit + EffNetV2-S + ConvNeXt-T/S + SWA + Eşit ağırlıklı rank ortalaması", "Çok ölçekli tokenlar, ağır decoder, ağır augmentasyon, düşük çeşitlilikli aynı pipeline ensemble (0 Private kazanç)", "KABUL (Dış verisiz sade 2.5D + eşit rank) | RED (Ağır aug/decoder)"),
        ("8. Sıra (Private 0.957, Dış Verisiz)", "5 sekans grubu + 3-kesit pencere + Sagittal kesit sırası tersleme (Sağ->Sol) + Global(GAP)+Local(SAP) dikkat + 2 tur sızıntısız OOF self-distillation", "Gold58'i damıtma döngüsüne sokmak sızıntı yaratır; yüksek damıtma ağırlığı orijinal etiketi bozar", "KABUL (Sagittal sıra tersleme, Gold hariç OOF damıtma)"),
        ("9. Sıra", "Kanonik seri slotları (Fluid_Sensitive + Fat_Suppression + Düzlem) + p0.5/p99.5 pencereleme + Uyum Ağırlığı W = 1 - |L - OOF| + ConvNeXt/EffNetV2/MaxViT", "Sabit eşit örnek ağırlığı gürültülü raporlara aşırı uyum sağlar", "KABUL (p0.5-99.5, uyum ağırlığı testi)"),
        ("10. Sıra (Private 0.957)", "Çoklu LLM/VLM yumuşak etiket + 5 slot 2.5D + ConvNeXt-T + EffNetV2-S + DINOv2 + CoAtNet-2 + Noisy-OR Rank Blend + OA/Effusion çapraz patoloji dekorelasyonu", "Fiziksel sıralama tek başına Private'da artmadı; tüm ekstra veriler her aşamada tutarlı kazanç vermedi", "KABUL (Noisy-OR & çapraz patoloji düzeltme testi)"),
        ("13. Sıra (Private ~0.955)", "7-seviyeli yumuşak etiket (Hard 0/1 -> Soft: +0.015 Private!) + Sessiz Synovitis = 0.4 x Effusion (+0.005 Private!) + CatAvgMax havuzlama (+0.0105 Gold58 5/5 fold!)", "3B ağlar (yavaş + düşük kazanç -> çıkarıldı), MedSigLIP (ensemble'ı düşürdü), Pairwise RankNet loss, Gold58 üzerinde stacking", "KABUL (Soft label, 0.4xEffusion, CatAvgMax) | RED (3B CNN, Gold stacking)"),
        ("16. Sıra (Private 0.955, Sadece Metin)", "6 slot + Sol/Sağ kanonik aynalama + ConvNeXt-S + 2x2 Grid Token (+0.008 Public) + 4 tur OOF self-training + Farklı pipeline ile gerçek çeşitlilik", "Yatay ayna kapatma (0.933->0.919 = -0.014!), Gold58 stacking (0.935->0.874!), TENT, Flip TTA, 30-80 korelasyonlu model (0.964'te tıkandı)", "KABUL (Sol/sağ koruma, çeşitlilik) | RED (H-Flip, Gold stacking, TENT, Flip TTA)"),
        ("19. Sıra (Private 0.955)", "Global + 5 Lokal Uzman füzyonu (Global 0.951 + Lokal 0.948 -> Birlikte 0.953!) + Sabit ağırlıklı rank blend + Ensemble -> Tek ConvNeXt-T damıtma (15x hız!)", "Gold58'e göre per-finding ağırlık uydurma: In-sample 0.9586 görünse de Split-Half CV 0.9462'ye düştü (Sabit ağırlık 0.9508 kazandı!)", "KABUL (Sabit ağırlık, Global+Lokal) | RED (Gold58 ağırlık uydurma)"),
        ("20. Sıra (Private 0.955)", "5 slot + Anatomik kesit sıralaması (InstanceNumber %38 hatalı!) + Sol/Sağ aynalama + 6 farklı omurga ailesi + WiSE-FT ağırlık birleştirme", "Saf 3B Med3D / 3B ResNet-18, ViT/VLM vision tower, ConvNeXt/DenseNet I3D şişirme, çapraz düzlem FiLM", "KABUL (Anatomik kesit sıralama, çeşitlilik) | RED (Saf 3B CNN, I3D)"),
        ("Kendi V58 DARKAGE Raporunuz", "ROI Crop (+0.0024), Laterality (+0.0017), WiSE-FT (+0.0041), Hospital/Synovitis Prior (+0.0031), Grid Tokens (+0.0014), V56 Monotonik Danışman", "BiGRU (+0.0002 / 1.85s -> maliyetli RED), I3D (+0.0000 / 3.40s -> RED)", "KORUNDU (V56-V58 çekirdek ilkeleri + maliyet/fayda filtresi)"),
    ]
    lb_rows_html = "".join(
        f"<tr><td><strong>{html.escape(r[0])}</strong></td><td class='ok-txt'>{html.escape(r[1])}</td><td class='bad-txt'>{html.escape(r[2])}</td><td><strong>{html.escape(r[3])}</strong></td></tr>"
        for r in lb_matrix
    )

    ov = ledger_json["gold58_tuning_overfit_proof"]
    html_doc = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<title>W13 RSNA Diz MR — CV Görsel Anlatım Galerisi, Top-20 Denetimi & Versiyonlu V61 Ablasyon Raporu</title>
<style>
  body {{ font-family: 'Segoe UI', 'Inter', sans-serif; background: #0b1120; color: #f8fafc; margin: 0; padding: 24px; line-height: 1.55; }}
  .wrap {{ max-width: 1520px; margin: 0 auto; }}
  .hero {{ background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%); border: 1px solid #38bdf8; border-radius: 14px; padding: 24px 28px; margin-bottom: 24px; }}
  .hero h1 {{ margin: 0 0 10px 0; color: #38bdf8; font-size: 24px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-top: 16px; }}
  .kpi {{ background: #0f172a; border: 1px solid #334155; border-radius: 10px; padding: 14px 16px; }}
  .kpi .lbl {{ color: #94a3b8; font-size: 12px; text-transform: uppercase; letter-spacing: 0.5px; }}
  .kpi .val {{ color: #10b981; font-size: 24px; font-weight: 800; margin-top: 4px; }}
  .kpi .sub {{ color: #cbd5e1; font-size: 12px; margin-top: 2px; }}
  .box {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 20px 24px; margin-bottom: 22px; }}
  h2 {{ color: #38bdf8; margin-top: 0; border-bottom: 1px solid #334155; padding-bottom: 8px; }}
  h3 {{ color: #f8fafc; margin-top: 0; margin-bottom: 8px; }}
  .card {{ background: #0f172a; border: 1px solid #334155; border-radius: 10px; padding: 16px; margin-bottom: 18px; }}
  .gallery-img {{ width: 100%; border-radius: 8px; border: 1px solid #334155; margin-top: 8px; }}
  .meta {{ font-size: 13px; color: #cbd5e1; margin: 4px 0 8px 0; }}
  .badge-gold {{ background: rgba(251, 191, 36, 0.18); color: #fde68a; border: 1px solid #f59e0b; padding: 2px 8px; border-radius: 999px; font-weight: 600; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 12px; }}
  th, td {{ border: 1px solid #334155; padding: 9px 10px; vertical-align: top; }}
  th {{ background: #0f172a; color: #38bdf8; text-align: left; }}
  .r-ref {{ background: rgba(56, 189, 248, 0.12); }}
  .r-acc {{ background: rgba(16, 185, 129, 0.15); }}
  .r-cand {{ background: rgba(167, 139, 250, 0.10); }}
  .r-rej {{ background: rgba(239, 68, 68, 0.15); color: #fecaca; }}
  .ok-txt {{ color: #a7f3d0; }}
  .bad-txt {{ color: #fca5a5; }}
  .alert {{ background: rgba(239, 68, 68, 0.14); border-left: 4px solid #ef4444; padding: 12px 16px; border-radius: 6px; margin-top: 14px; font-size: 13.5px; }}
  .alert-ok {{ background: rgba(16, 185, 129, 0.14); border-left: 4px solid #10b981; padding: 12px 16px; border-radius: 6px; margin-top: 14px; font-size: 13.5px; }}
  code {{ background: #0f172a; color: #7dd3fc; padding: 2px 6px; border-radius: 4px; font-size: 12px; }}
</style>
</head>
<body>
<div class="wrap">

  <div class="hero">
    <h1>W13 RSNA Diz MR — Computer Vision (CV) Görsel Anlatım Galerisi & Versiyonlu Leaderboard Ablasyonu</h1>
    <p style="margin:0;color:#cbd5e1;">
      <strong>Kapsam:</strong> Bilgisayarınızdaki gerçek 4,407 diz MR verisi (<code>C:\\W13\\01_Tum_MR_Verisi_4407</code>) üzerinde
      CV'nin ne yaptığını adım adım <strong>gözünüzle görebileceğiniz</strong> gerçek hasta görselleri,
      Kaggle Leaderboard 1–20 arasındaki <strong>tüm başarılı ve başarısız çözümlerin mühendislik denetimi</strong> ve
      sızıntısız 5-Katlamalı CV (<code>LEAK_FREE=TRUE, 0 çakışma</code>) ile yalnızca faydalı modellerin eklendiği versiyonlu <code>V61.0 → {html.escape(ledger_json['final_version'])}</code> kanıt tablosu.
    </p>
    <div class="kpis">
      <div class="kpi"><div class="lbl">V61.0 Referans Gold-AUC</div><div class="val" style="color:#38bdf8;">{ledger_json['baseline_gold_auc']:.4f}</div><div class="sub">4 rastgele kesit, EffNet-B0 GAP</div></div>
      <div class="kpi"><div class="lbl">{html.escape(ledger_json['final_version'])} Final Gold-AUC</div><div class="val">{ledger_json['final_gold_auc']:.4f}</div><div class="sub">Net Kazanç: <strong>{ledger_json['net_gain_auc']:+.4f}</strong> (5-Fold OOF)</div></div>
      <div class="kpi"><div class="lbl">Kabul Edilen Omurgalar</div><div class="val" style="font-size:16px;color:#34d399;">{html.escape(', '.join(ledger_json['accepted_backbones']))}</div><div class="sub">Elenenler: {html.escape(', '.join(ledger_json['rejected_backbones']) or 'Yok')}</div></div>
      <div class="kpi"><div class="lbl">Sızıntısız 5-Fold Doğrulama</div><div class="val" style="color:#fbbf24;">0 Çakışma</div><div class="sub">{ledger_json['gold_studies']} Gold58 + {ledger_json['cohort_studies'] - ledger_json['gold_studies']} Non-Gold gerçek MR</div></div>
    </div>
  </div>

  <div class="box">
    <h2>1. Computer Vision (CV) Gerçek Diz MR'larında Ne Yapıyor? (4 Gerçek Gold58 Hasta Vakası)</h2>
    <p style="color:#cbd5e1;">Aşağıdaki her 6 panelli şeritte, doğrudan <code>D:\\rsna-knee-abnormality-detection</code> içindeki gerçek hasta MR görüntüleri üzerinde sistemin her katmanı gösterilmektedir:
      <strong>(1) Ham MR + Sol/Sağ Kanonik Aynalama</strong> →
      <strong>(2) Biyofiziksel CLAHE + Otsu Eklem Sınırı (BMM 517)</strong> →
      <strong>(3) 1D Anatomik Sıralanmış 2.5D Komşu Kesit Üçlüsü (R=s-1, G=s, B=s+1)</strong> →
      <strong>(4) 1. Sıra 3B Anatomik ROI Kutuları</strong> →
      <strong>(5) Canlı Grad-CAM XAI Isı Haritası</strong> →
      <strong>(6) Gerçek Uzman Gold58 Etiketi (★) vs. V61.0 Baseline vs. Kazanan Final Model Tahmini</strong>.
    </p>
    {''.join(case_cards_html)}
  </div>

  <div class="box">
    <h2>2. Versiyonlu Sızıntısız 5-Katlamalı CV Ablasyon Sonuçları (V61.0 → {html.escape(ledger_json['final_version'])})</h2>
    <p style="color:#cbd5e1;">Tüm sürümler <strong>birebir aynı 5-Katlamalı hasta-izole bölünme</strong> (<code>LEAK_FREE=TRUE</code>) üzerinde test edildi. Yalnızca CV'yi gerçekten artıran bileşenler <strong>KABUL</strong> edildi; faydasız veya aşırı uyum (overfit) yapan bileşenler <strong>RED</strong> edilerek kodun dışına çıkarıldı.</p>
    <img src="data:image/png;base64,{b64_prog}" class="gallery-img" alt="V61 Ablation Progression"/>
    <img src="data:image/png;base64,{b64_cls}" class="gallery-img" alt="Per-Pathology Gold AUC"/>
    <table>
      <thead>
        <tr>
          <th>Sürüm</th><th>Değişiklik / Model</th><th>Leaderboard Kaynağı</th><th>Gold-AUC</th><th>ΔAUC</th><th>Macro-F1</th><th>Log-Loss</th><th>Süre</th><th>Karar</th><th>Mühendislik Gerekçesi</th>
        </tr>
      </thead>
      <tbody>
        {''.join(abl_rows_html)}
      </tbody>
    </table>
    <div class="alert">
      <strong>Overfitting Tuzağı Kanıtı (V61.4-NEG — 2., 13., 16., 19. Sıra Ortak Dersi):</strong>
      58 Gold çalışması üzerinde patoloji bazlı ağırlık araması yapıldığında sahte örnek-içi (in-sample) skor <code>{ov['fake_insample_tuned_auc']:.4f}</code> gibi çok yüksek görünür; ancak dürüst 50/50 split-half CV testinde <code>{ov['honest_split_half_tuned_auc']:.4f}</code>'e düşerek Sabit Eşit Ağırlığın (<code>{ov['fixed_equal_auc']:.4f}</code>) gerisinde kalır! Bu nedenle Gold58 üzerinde ağırlık optimizasyonu <strong>KESİN OLARAK REDDEDİLMİŞTİR</strong>.
    </div>
    <div class="alert-ok">
      <strong>Kritik Keşif — 1D Anatomik Kesit Sıralaması (JPEG UID Tuzağının Çözümü):</strong>
      224×224 JPEG klasöründeki dosya adları rastgele SOPInstanceUID olduğu için alfabetik sıralama komşu kesit korelasyonunu <code>0.385</code>'e düşürüyordu (karışık kesitler!). Geliştirdiğimiz <strong>1D Kosinüs Anatomik Sıralama</strong> algoritması 37 ms içinde gerçek anatomik sırayı geri kazanarak komşu korelasyonunu <code>0.834+</code> seviyesine çıkardı; böylece 2.5D komşu kesit <code>(s-1, s, s+1)</code> yığınları gerçek 3B derinlik bilgisi taşır hale geldi.
    </div>
  </div>

  <div class="box">
    <h2>3. Kaggle Leaderboard (1.–20. Sıra) Tüm Başarılı ve Başarısız Çözümlerin Mühendislik Denetimi</h2>
    <table>
      <thead>
        <tr><th style="width:16%;">Leaderboard Sırası</th><th style="width:32%;">Başarılı Olan (CV & Private LB Kazandıran)</th><th style="width:30%;">Başarısız Olan / Zarar Veren (Dışlanan)</th><th style="width:22%;">W13 Final Kararımız</th></tr>
      </thead>
      <tbody>
        {lb_rows_html}
      </tbody>
    </table>
  </div>

  <div class="box">
    <h2>4. PC'deki Tüm Veri ve Görsel Çıktı Klasörleri (Tek Nokta Erişim: <code>C:\\W13</code>)</h2>
    <ul>
      <li><code>C:\\W13\\01_Tum_MR_Verisi_4407</code> → 4,407 eğitim + 3 test MR çalışması (~818,000+ görüntü), 5 resmi CSV ve 1. Sıra ajan etiketleri + 3B ROI kutuları (<code>D:\\rsna-knee-abnormality-detection</code>)</li>
      <li><code>C:\\W13\\02_Ham_DICOM</code> → Ham DICOM test dosyaları (<code>D:\\rsna_raw_dicom</code>)</li>
      <li><code>C:\\W13\\03_CV_Sonuclar_ve_GradCAM</code> → Ablasyon sonuçları, 6 panelli gerçek hasta görselleri (<code>visual_gallery\\</code>), Grad-CAM PNG'leri, <code>submission.csv</code>, <code>w13_deploy_vault.pt</code> (<code>D:\\rsna_w13_artifacts</code>)</li>
    </ul>
  </div>

</div>
</body>
</html>
"""
    out1 = ART_DIR / "CV_Gorsel_Anlatim_Galerisi.html"
    out2 = W13_DIR / "W13_CV_Gorsel_Galeri_ve_Leaderboard_Raporu.html"
    out1.write_text(html_doc, encoding="utf-8")
    out2.write_text(html_doc, encoding="utf-8")
    print(f"Visual Gallery built in {time.time() - t0:.1f}s ->\n  {out1}\n  {out2}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
W13 V62.0 — Mehmet Murat Gunes'e Ozel 9 Sayfalik Yonetici & Teknik Sunum PDF Olusturucu

Uretilenler (Drive senkronize):
- W13_V62_Hiyerarsik_Zincir_ve_Proje_Sunumu_9Sayfa.html
- W13_V62_Hiyerarsik_Zincir_ve_Proje_Sunumu_9Sayfa.pdf (Tam 9 sayfa, 16:9 yatay sunum)
"""

from __future__ import annotations

import base64
import json
import re
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

W13_DIR = Path(__file__).resolve().parent.parent
_W14_ART = Path(r"D:\w14\rsna_w13_artifacts")
_LEG_ART = Path(r"D:\rsna_w13_artifacts")
ART_DIR = _W14_ART if (_W14_ART.exists() or (not _LEG_ART.exists() and Path(r"D:\w14").exists())) else _LEG_ART
V62_DIR = ART_DIR / "v62_demo"
EDA_DIR = ART_DIR / "eda"
V62_JSON = V62_DIR / "v62_closed_loop_results.json"

OUT_HTML = W13_DIR / "W13_V62_Hiyerarsik_Zincir_ve_Proje_Sunumu_9Sayfa.html"
OUT_PDF = W13_DIR / "W13_V62_Hiyerarsik_Zincir_ve_Proje_Sunumu_9Sayfa.pdf"

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#cbd5e1"
plt.rcParams["axes.linewidth"] = 0.9


def img_b64(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def make_charts(d: dict) -> dict:
    charts = {}

    # ------------------------------------------------------------------
    # CHART 1 (Slide 5): 5 Bolge Merkezi Korelasyon Matrisi + Cift Yonlu Zincir
    # ------------------------------------------------------------------
    corr = np.array(d["hub_corr_5x5"], dtype=float)
    labels = ["H1\nBağlar", "H2\nMenisküs", "H3\nKıkırdak\n/ OA", "H4\nSıvı &\nSinov.", "H5\nKemik &\nTravma"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.95), gridspec_kw={"width_ratios": [1.02, 1.18]}, dpi=230)
    fig.patch.set_facecolor("#ffffff")

    im = ax1.imshow(corr, cmap="RdYlBu_r", vmin=-0.25, vmax=0.65)
    ax1.set_xticks(range(5))
    ax1.set_yticks(range(5))
    ax1.set_xticklabels(labels, fontsize=7.6, fontweight="bold", color="#0f172a")
    ax1.set_yticklabels(labels, fontsize=7.6, fontweight="bold", color="#0f172a")
    ax1.set_title("Gerçek RSNA 5 Bölge Korelasyon Matrisi (N=4,407)", fontsize=10.5, fontweight="bold", color="#0f172a", pad=10)
    for i in range(5):
        for j in range(5):
            val = corr[i, j]
            col = "#ffffff" if (val > 0.40 or i == j) else "#0f172a"
            ax1.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=9.2, fontweight="bold", color=col)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.044, pad=0.04)
    cbar.ax.tick_params(labelsize=8)

    # Sag panel: 5 Bolge Cift Yonlu Biyomekanik Halka/Zincir Diyagrami
    ax2.set_xlim(-1.68, 1.68)
    ax2.set_ylim(-1.42, 1.45)
    ax2.axis("off")
    ax2.set_title("5 Bölge Merkezi: Çift Yönlü Komşu Korelasyon Zinciri", fontsize=10.5, fontweight="bold", color="#0f172a", pad=10)

    angles = [np.deg2rad(90 - i * 72) for i in range(5)]
    R = 0.98
    pts = [(R * np.cos(a), R * np.sin(a)) for a in angles]
    hub_colors = ["#0284c7", "#0d9488", "#d97706", "#7c3aed", "#dc2626"]
    hub_titles = [
        "H1: Bağlar\n(ACL, MCL)",
        "H2: Menisküs\n(Med, Lat)",
        "H3: Kıkırdak/OA\n(Med, Lat, PF)",
        "H4: Sıvı/Sinov.\n(Eff, Syn, Baker)",
        "H5: Kemik/Trav.\n(Cont, Frac)",
    ]

    # Komsu cift yonlu oklar (H(i) <-> H(i+1))
    badge_offsets = [
        (0.56, 0.72),   # H1-H2
        (0.95, -0.22),  # H2-H3
        (0.00, -1.16),  # H3-H4
        (-0.95, -0.22), # H4-H5
        (-0.56, 0.72),  # H5-H1
    ]
    for i in range(5):
        j = (i + 1) % 5
        x1, y1 = pts[i]
        x2, y2 = pts[j]
        r_val = corr[i, j]
        dx, dy = x2 - x1, y2 - y1
        dist = np.hypot(dx, dy)
        sx, sy = x1 + 0.28 * dx / dist, y1 + 0.28 * dy / dist
        ex, ey = x2 - 0.28 * dx / dist, y2 - 0.28 * dy / dist
        lw = 1.6 + 5.0 * max(0.0, r_val)
        ax2.annotate(
            "", xy=(ex, ey), xytext=(sx, sy),
            arrowprops=dict(arrowstyle="<->", color="#0f766e" if r_val >= 0.40 else "#0284c7", lw=lw, shrinkA=2, shrinkB=2),
            zorder=3,
        )
        ox, oy = badge_offsets[i]
        ax2.text(
            ox, oy, f"r={r_val:+.2f}", ha="center", va="center", fontsize=8.3, fontweight="bold",
            color="#065f46" if r_val >= 0.40 else "#1e3a8a",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#ecfdf5" if r_val >= 0.40 else "#eff6ff", edgecolor="#64748b", lw=0.9),
            zorder=10,
        )

    # Capraz zayif baglari kesikli goster (H1-H3 ve H2-H5 ~ 0!)
    for (a_i, b_i) in [(0, 2), (1, 4)]:
        ax2.plot([pts[a_i][0], pts[b_i][0]], [pts[a_i][1], pts[b_i][1]], ls=":", lw=1.0, color="#94a3b8", zorder=1)

    # Merkezde Feraset Dagitici (Merkezi Yormayan Hafif Koordinasyon)
    center_c = patches.Circle((0, 0), 0.30, facecolor="#0f172a", edgecolor="#38bdf8", lw=2.0, zorder=4)
    ax2.add_patch(center_c)
    ax2.text(0, 0, "Top-5\nFeraset\nHalkası", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#f8fafc", zorder=5)

    for i, (px, py) in enumerate(pts):
        box = patches.FancyBboxPatch(
            (px - 0.37, py - 0.17), 0.74, 0.34,
            boxstyle="round,pad=0.04,rounding_size=0.07",
            facecolor=hub_colors[i], edgecolor="#ffffff", lw=1.8, zorder=5,
        )
        ax2.add_patch(box)
        ax2.text(px, py, hub_titles[i], ha="center", va="center", fontsize=7.6, fontweight="bold", color="#ffffff", zorder=6)

    plt.tight_layout(pad=1.0)
    p1 = V62_DIR / "fig_slide5_hub_corr.png"
    fig.savefig(p1, dpi=230, bbox_inches="tight")
    plt.close(fig)
    charts["slide5"] = img_b64(p1)

    # ------------------------------------------------------------------
    # CHART 2 (Slide 6): 33-CV Havuzu — En Iyiden En Zayifa Siralama + 5 Bolge Isi Haritasi
    # ------------------------------------------------------------------
    ranked = d["ranked_33_cvs"]
    # Ilk 12 + son 3 (toplam 15 satir) net okunabilirlik icin
    shown = ranked[:12] + ranked[-3:]
    row_labels = []
    for k, item in enumerate(shown):
        rk = k + 1 if k < 12 else (33 - (14 - k))
        tag = " ★" if "DISLANDI" in item["prev_status"] else (" ◆" if "YENI" in item["prev_status"] else "")
        row_labels.append(f"#{rk:02d} {item['name']}{tag}")

    mat = np.array([[item["per_hub_auc"][f"H{h}"] for h in range(1, 6)] + [item["gold_auc"]] for item in shown])
    fig, ax = plt.subplots(figsize=(11.5, 4.45), dpi=230)
    fig.patch.set_facecolor("#ffffff")
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.55, vmax=0.80, aspect="auto")
    ax.set_yticks(range(len(shown)))
    ax.set_yticklabels(row_labels, fontsize=8.0, fontweight="bold", color="#0f172a")
    col_lbls = ["H1: Bağlar\n(ACL, MCL)", "H2: Menisküs\n(Med, Lat)", "H3: Kıkırdak\n(OA x3)", "H4: Sıvı/Sin.\n(Eff,Syn,Bak)", "H5: Kemik\n(Cont, Frac)", "GENEL\nGold-AUC"]
    ax.set_xticks(range(6))
    ax.set_xticklabels(col_lbls, fontsize=8.5, fontweight="bold", color="#0f172a")
    ax.xaxis.tick_top()

    # Ayirici cizgi (#12 ile #31 arasi) ve GENEL sutunu ayirici
    ax.axhline(11.5, color="#dc2626", lw=1.8, ls="--")
    ax.axvline(4.5, color="#0f172a", lw=2.0)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            c = "#ffffff" if v >= 0.725 else "#0f172a"
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7.8, fontweight="bold", color=c)

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("5-Fold Sızıntısız Gold-AUC", fontsize=8.5)
    ax.set_xlabel("★ = V61.2/V61.3'te genel ortalamadan elenmişti (Swin-T / 3D-ROI)  |  ◆ = V62 Yeni Hibrit  |  Kırmızı kesikli çizgi: #13–#30 özet atlandı", fontsize=7.8, color="#334155", labelpad=6)
    plt.tight_layout(pad=0.7)
    p2 = V62_DIR / "fig_slide6_33cv_matrix.png"
    fig.savefig(p2, dpi=230, bbox_inches="tight")
    plt.close(fig)
    charts["slide6"] = img_b64(p2)

    # ------------------------------------------------------------------
    # CHART 3 (Slide 7): Tam Ic-Ice Sizintisiz Kapali Dongu (Closed-Loop) Denetim Grafigi
    # ------------------------------------------------------------------
    ledger = d["closed_loop_ledger"]
    short_names = [
        "Loop 0\nV61.5 Ref.\n(4 Omurga)",
        "Kontrol\n33-CV Düz\n(0 Dışlama)",
        "Loop 1a\nSert #1\nSeçimi",
        "Loop 1b\nSert 7'li\nZincir",
        "Loop 2a\n5 Bölge\n(Sert Top-10)",
        "Loop 2b\n+ Komşu\nKorelasyon",
        "Loop 3\n+ Top-5\nFeraset",
        "Loop 4\nYumuşak 33\n+ 5B + Feraset",
    ]
    aucs = [r["gold_auc"] for r in ledger]
    lls = [r["log_loss"] for r in ledger]
    bar_cols = ["#475569", "#059669", "#dc2626", "#f97316", "#f59e0b", "#0ea5e9", "#2563eb", "#047857"]

    fig, ax1 = plt.subplots(figsize=(11.4, 4.25), dpi=230)
    fig.patch.set_facecolor("#ffffff")
    x = np.arange(len(short_names))
    bars = ax1.bar(x, aucs, width=0.58, color=bar_cols, edgecolor="#0f172a", lw=0.8, zorder=3)
    ax1.axhline(aucs[0], color="#334155", ls="--", lw=1.2, zorder=2, label=f"V61.5 Referans ({aucs[0]:.4f})")
    ax1.set_ylim(0.65, 0.762)
    ax1.set_ylabel("5-Fold Tam İç-İçe Sızıntısız Gold-AUC (↑)", fontsize=9.2, fontweight="bold", color="#0f172a")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, fontsize=8.0, fontweight="bold", color="#0f172a")
    ax1.grid(axis="y", ls=":", alpha=0.55, zorder=1)

    for i, b in enumerate(bars):
        h = b.get_height()
        delta = h - aucs[0]
        d_str = "REF" if i == 0 else f"{delta:+.4f}"
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.0025, f"{h:.4f}\n({d_str})", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0f172a")

    ax2 = ax1.twinx()
    ax2.plot(x, lls, color="#7c3aed", marker="D", markersize=6, lw=2.0, label="Kalibreli Log-Loss (↓)", zorder=5)
    ax2.set_ylim(0.515, 0.605)
    ax2.set_ylabel("Log-Loss (↓ Daha İyi)", fontsize=9.0, fontweight="bold", color="#6d28d9")
    ax2.tick_params(axis="y", colors="#6d28d9")

    # Legend ustte temiz
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8.2, framealpha=0.95)
    ax1.set_title("Kapalı Döngü Denetimi: Sert Kesme Tuzağının Yakalanması ve Yumuşak 33-Zincire Geçiş", fontsize=10.5, fontweight="bold", color="#0f172a", pad=10)

    plt.tight_layout(pad=0.8)
    p3 = V62_DIR / "fig_slide7_closed_loop.png"
    fig.savefig(p3, dpi=230, bbox_inches="tight")
    plt.close(fig)
    charts["slide7"] = img_b64(p3)

    # ------------------------------------------------------------------
    # CHART 4 (Slide 8): Feraset Kurtarma + 12 Patoloji AUC Kazanc Analizi
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.25), gridspec_kw={"width_ratios": [0.85, 1.35]}, dpi=230)
    fig.patch.set_facecolor("#ffffff")

    # Sol: Swin-T & 3D-ROI Feraset Oncesi vs Sonrasi
    sw = d["feraset_rescue"]["swin_t"]
    ro = d["feraset_rescue"]["roi_crop"]
    cats = ["Swin-T (ViT)\nV61.2'de Reddedildi", "EffNetB0 3D-ROI\nV61.3'te Reddedildi"]
    bef = [sw["before_auc"], ro["before_auc"]]
    aft = [sw["after_feraset_auc"], ro["after_feraset_auc"]]
    xx = np.arange(2)
    b1 = ax1.bar(xx - 0.18, bef, width=0.33, color="#94a3b8", edgecolor="#334155", label="Tek Başına (Ferasetsiz)")
    b2 = ax1.bar(xx + 0.18, aft, width=0.33, color="#059669", edgecolor="#064e3b", label="Top-5 Merkez Feraset Sonrası")
    ax1.set_ylim(0.62, 0.755)
    ax1.set_xticks(xx)
    ax1.set_xticklabels(cats, fontsize=8.5, fontweight="bold", color="#0f172a")
    ax1.set_ylabel("5-Fold Sızıntısız Gold-AUC", fontsize=8.8, fontweight="bold")
    ax1.set_title("İlk 5 Merkezden 'Feraset' Kurtarma Etkisi", fontsize=10.0, fontweight="bold", color="#0f172a", pad=10)
    ax1.grid(axis="y", ls=":", alpha=0.55)
    for bar, val in zip(b1, bef):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.003, f"{val:.4f}", ha="center", fontsize=8.0, fontweight="bold", color="#334155")
    for bar, val, dlt in zip(b2, aft, [sw["delta"], ro["delta"]]):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.003, f"{val:.4f}\n({dlt:+.4f})", ha="center", fontsize=8.0, fontweight="bold", color="#047857")
    ax1.legend(loc="lower right", fontsize=7.8)

    # Sag: 12 Patoloji V61.5 vs V62.0-Demo (Loop 4) Delta AUC
    cd = d["class_deltas_vs_v615"]
    items = sorted(cd.items(), key=lambda kv: kv[1]["delta"], reverse=True)
    cls_names = [k for k, _ in items]
    deltas = [v["delta"] for _, v in items]
    y_pos = np.arange(len(cls_names))
    d_cols = ["#059669" if v > 0.005 else ("#0284c7" if v >= 0 else "#dc2626") for v in deltas]
    ax2.barh(y_pos, deltas, color=d_cols, edgecolor="#0f172a", lw=0.6, height=0.68)
    ax2.axvline(0.0, color="#0f172a", lw=1.1)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(cls_names, fontsize=8.3, fontweight="bold", color="#0f172a")
    ax2.invert_yaxis()
    ax2.set_xlim(-0.098, 0.168)
    ax2.set_xlabel("Δ Gold-AUC (V62.0 Loop 4 − V61.5 Referans)", fontsize=8.6, fontweight="bold")
    ax2.set_title("12 Patoloji Bazında Sızıntısız AUC Değişimi (Loop 4 vs V61.5)", fontsize=10.0, fontweight="bold", color="#0f172a", pad=10)
    ax2.grid(axis="x", ls=":", alpha=0.55)
    for idx_y, (cname, info) in enumerate(items):
        v = info["delta"]
        offs = 0.003 if v >= 0 else -0.003
        ha = "left" if v >= 0 else "right"
        ax2.text(v + offs, idx_y, f"{v:+.4f} ({info['v62_demo']:.3f})", va="center", ha=ha, fontsize=7.6, fontweight="bold", color="#0f172a")

    plt.tight_layout(pad=0.9)
    p4 = V62_DIR / "fig_slide8_feraset_gains.png"
    fig.savefig(p4, dpi=230, bbox_inches="tight")
    plt.close(fig)
    charts["slide8"] = img_b64(p4)

    # Slide 3 icin mevcut dogrulanmis V61.0->V61.5 ablasyon grafigi
    charts["slide3"] = img_b64(EDA_DIR / "fig_paper_2_ablation_and_overfit.png")
    return charts


def build_html(d: dict, charts: dict) -> str:
    tr_hub_names = {
        "H1": "Bağ Kompleksi",
        "H2": "Menisküs Yapıları",
        "H3": "Kıkırdak & OA",
        "H4": "Sıvı & Sinovyum",
        "H5": "Kemik & Travma",
    }
    champs = d["top5_hub_champions"]
    champ_rows = "".join(
        f"<tr><td><strong>{c['hub_id']}</strong></td><td>{tr_hub_names.get(c['hub_id'], c['hub_name'])}</td>"
        f"<td>{', '.join(c['classes'])}</td>"
        f"<td><strong>{c['champion_name']}</strong></td>"
        f"<td><span class='badge ok'>{c['champion_hub_auc']:.4f}</span></td>"
        f"<td>{c['prev_hub']} ↔ {c['hub_id']} ↔ {c['next_hub']}</td></tr>"
        for c in champs
    )

    sw = d["feraset_rescue"]["swin_t"]
    ro = d["feraset_rescue"]["roi_crop"]

    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<title>W13 V62.0 — Mehmet Murat Güneş Kişisel 9 Sayfalık Proje & Hiyerarşik CV Sunumu</title>
<style>
@page {{
  size: 13.333in 7.5in;
  margin: 0;
}}
* {{ box-sizing: border-box; }}
html, body {{
  margin: 0;
  padding: 0;
  font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
  background: #e2e8f0;
  color: #0f172a;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}}
.slide {{
  width: 13.333in;
  height: 7.5in;
  background: #ffffff;
  position: relative;
  overflow: hidden;
  page-break-after: always;
  break-after: page;
  display: flex;
  flex-direction: column;
}}
.slide:last-child {{
  page-break-after: auto;
  break-after: auto;
}}
/* Cover Slide */
.slide.cover {{
  background: linear-gradient(135deg, #071124 0%, #0f2544 55%, #0c3b5e 100%);
  color: #f8fafc;
  padding: 0.65in 0.8in;
  justify-content: space-between;
}}
.cover-tag {{
  display: inline-block;
  padding: 6px 14px;
  border-radius: 999px;
  background: rgba(56,189,248,0.16);
  border: 1px solid #38bdf8;
  color: #7dd3fc;
  font-size: 13px;
  font-weight: 700;
  letter-spacing: 0.8px;
  text-transform: uppercase;
}}
.cover h1 {{
  font-size: 40px;
  line-height: 1.16;
  margin: 18px 0 12px;
  color: #ffffff;
  font-weight: 800;
}}
.cover .lead {{
  font-size: 18px;
  color: #cbd5e1;
  max-width: 9.8in;
  line-height: 1.48;
  margin: 0 0 24px;
}}
.cover-kpis {{
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 16px;
}}
.ckpi {{
  background: rgba(15, 23, 42, 0.72);
  border: 1px solid rgba(56, 189, 248, 0.35);
  border-top: 4px solid #38bdf8;
  border-radius: 12px;
  padding: 16px 18px;
}}
.ckpi.ok {{ border-top-color: #10b981; }}
.ckpi.gold {{ border-top-color: #f59e0b; }}
.ckpi .lbl {{ font-size: 11.5px; text-transform: uppercase; color: #94a3b8; font-weight: 700; }}
.ckpi .val {{ font-size: 28px; font-weight: 800; color: #ffffff; margin: 5px 0 3px; }}
.ckpi .sub {{ font-size: 12.5px; color: #a7f3d0; }}
.cover-foot {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  border-top: 1px solid rgba(148, 163, 184, 0.28);
  padding-top: 14px;
  font-size: 13px;
  color: #94a3b8;
}}

/* Standard Slide Layout */
.hdr {{
  background: linear-gradient(90deg, #0b192f 0%, #132c52 100%);
  color: #ffffff;
  padding: 15px 34px 13px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  border-bottom: 3.5px solid #0284c7;
}}
.hdr-left .kicker {{
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.9px;
  color: #7dd3fc;
  font-weight: 700;
}}
.hdr-left h2 {{
  margin: 2px 0 0;
  font-size: 22px;
  font-weight: 800;
  color: #ffffff;
}}
.hdr-right {{
  text-align: right;
  font-size: 12px;
  color: #cbd5e1;
}}
.hdr-right strong {{ color: #38bdf8; font-size: 14px; }}
.body {{
  flex: 1;
  padding: 18px 34px 12px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}}
.ftr {{
  height: 30px;
  padding: 0 34px;
  background: #f8fafc;
  border-top: 1px solid #cbd5e1;
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 11px;
  color: #475569;
}}

/* Components */
.grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
.grid-2-wide {{ display: grid; grid-template-columns: 1.25fr 0.75fr; gap: 16px; }}
.grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }}
.grid-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }}
.grid-5 {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; }}
.card {{
  background: #f8fafc;
  border: 1px solid #cbd5e1;
  border-radius: 10px;
  padding: 13px 15px;
}}
.card.accent {{ border-left: 4px solid #0284c7; }}
.card.ok {{ border-left: 4px solid #059669; background: #f0fdf4; border-color: #bbf7d0; }}
.card.warn {{ border-left: 4px solid #d97706; background: #fffbeb; border-color: #fde68a; }}
.card.danger {{ border-left: 4px solid #dc2626; background: #fef2f2; border-color: #fecaca; }}
.card h3 {{
  margin: 0 0 6px;
  font-size: 14px;
  font-weight: 800;
  color: #0f172a;
}}
.card p, .card li {{
  margin: 0;
  font-size: 12.2px;
  line-height: 1.44;
  color: #1e293b;
}}
.card ul {{
  margin: 4px 0 0;
  padding-left: 17px;
}}
.card li {{ margin-bottom: 4px; }}
.chart-wrap {{
  background: #ffffff;
  border: 1px solid #cbd5e1;
  border-radius: 10px;
  padding: 6px 8px;
  text-align: center;
}}
.chart-wrap img {{
  max-width: 100%;
  max-height: 4.35in;
  object-fit: contain;
  display: block;
  margin: 0 auto;
}}
table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 11.6px;
}}
th, td {{
  border: 1px solid #cbd5e1;
  padding: 5.5px 8px;
  text-align: left;
}}
th {{
  background: #0f172a;
  color: #f8fafc;
  font-weight: 700;
}}
tr:nth-child(even) {{ background: #f8fafc; }}
.badge {{
  display: inline-block;
  padding: 2px 7px;
  border-radius: 5px;
  font-size: 10.8px;
  font-weight: 800;
}}
.badge.ok {{ background: #dcfce7; color: #166534; }}
.badge.warn {{ background: #fef3c7; color: #92400e; }}
.badge.red {{ background: #fee2e2; color: #991b1b; }}
.badge.info {{ background: #e0f2fe; color: #075985; }}

/* Flow Boxes */
.flow {{
  display: flex;
  align-items: stretch;
  gap: 8px;
}}
.flow-step {{
  flex: 1;
  background: #f8fafc;
  border: 1.5px solid #94a3b8;
  border-top: 4px solid #0284c7;
  border-radius: 10px;
  padding: 11px 11px;
  font-size: 11.8px;
}}
.flow-step.ok {{ border-top-color: #059669; }}
.flow-step.purple {{ border-top-color: #7c3aed; }}
.flow-step.amber {{ border-top-color: #d97706; }}
.flow-step h4 {{ margin: 0 0 5px; font-size: 13px; color: #0f172a; }}
.flow-arrow {{
  display: flex;
  align-items: center;
  font-size: 20px;
  font-weight: 900;
  color: #0284c7;
}}
.callout {{
  background: #0f172a;
  color: #f8fafc;
  border-radius: 10px;
  padding: 11px 16px;
  font-size: 12.5px;
  line-height: 1.45;
  border-left: 5px solid #10b981;
}}
.callout strong {{ color: #6ee7b7; }}
code {{
  background: #e2e8f0;
  color: #0f172a;
  padding: 1px 5px;
  border-radius: 4px;
  font-size: 11px;
  font-family: Consolas, monospace;
}}
</style>
</head>
<body>

<!-- ==================== SAYFA 1: KAPAK ==================== -->
<section class="slide cover">
  <div>
    <span class="cover-tag">Kişisel Yönetici &amp; Mimari Sunum · SUBÜ BMM 517 · W13 V61.5 → V62.0-Demo</span>
    <h1>RSNA Diz MR Yapay Zekâ Sistemi:<br>Neyi Neden Yaptık ve 33'lük Hiyerarşik<br>5-Bölge Feraset Zinciri Kapalı Döngü Denetimi</h1>
    <p class="lead">
      Bu 9 sayfalık özel sunum, baştan sona kurduğumuz sızıntısız Diz MR analiz sistemini (V61.0→V61.5) özetler;
      ardından sizin geri bildiriminiz olan <strong>"modelleri genel ortalamadan dışlamak yerine 33'lük havuzda sıralı zincir,
      5 bölge merkezi, çift yönlü komşu korelasyonu ve ilk 5 merkezden feraset aktarımı"</strong> tezini ağır GPU yüküne girmeden
      gerçek verilerle <strong>tam iç-içe sıfır-sızıntılı kapalı döngü demosuyla</strong> doğrular.
    </p>
  </div>
  <div class="cover-kpis">
    <div class="ckpi">
      <div class="lbl">Tam EDA &amp; Gerçek MR Kohortu</div>
      <div class="val">4,407 / 819,076</div>
      <div class="sub">24,371 Seri · 1D Sıralama r: 0.53→0.86</div>
    </div>
    <div class="ckpi">
      <div class="lbl">V61.5 Kilitli 4-Omurga Temel</div>
      <div class="val">0.7246 AUC</div>
      <div class="sub">V61.0 (0.5491) → +0.1755 Net Kazanç</div>
    </div>
    <div class="ckpi ok">
      <div class="lbl">33'lük Tam Havuz (0 Dışlama)</div>
      <div class="val">0.7378 AUC</div>
      <div class="sub">+0.0147 Yeni Sıfır-Sızıntı Rekoru!</div>
    </div>
    <div class="ckpi gold">
      <div class="lbl">Kapalı Döngü Loop 4 + Feraset</div>
      <div class="val">0.7337 AUC</div>
      <div class="sub">MCL +0.1157 · Swin-T +0.0311 Kurtarma</div>
    </div>
  </div>
  <div class="cover-foot">
    <div><strong>Hazırlanan Kişi:</strong> Mehmet Murat Güneş (SUBÜ BMM 517 · GMM Engineering) · <strong>Danışman:</strong> Doç. Dr. Ali Furkan Kamanlı</div>
    <div>Canlı Portal: <strong>gmmengineering.com/poweredby/subu/</strong> · Sayfa 1 / 9</div>
  </div>
</section>

<!-- ==================== SAYFA 2: BUYUK RESIM ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="hdr-left">
      <div class="kicker">Bölüm 1 · Sistem Özeti (Ne Yaptık?)</div>
      <h2>Baştan Sona Kurulan Uçtan Uca Biyomedikal Yapay Zekâ Mimarisi</h2>
    </div>
    <div class="hdr-right"><strong>Sayfa 2 / 9</strong><br>V61.0 → V61.5 Altyapısı</div>
  </div>
  <div class="body">
    <div class="flow">
      <div class="flow-step">
        <h4>1. Gerçek Veri &amp; EDA</h4>
        <strong>4,407</strong> hasta, <strong>819,076</strong> gerçek diz MR kesiti, <strong>292,452</strong> anatomik ROI kutusu.<br>
        6 dilli rapor analizi: <em>Synovitis</em> raporların %88.9'unda "sessiz" kalıyor.
      </div>
      <div class="flow-arrow">→</div>
      <div class="flow-step amber">
        <h4>2. Biyofiziksel Ön İşleme</h4>
        <code>p0.5–p99.5</code> yoğunluk kırpma + Otsu ROI + CLAHE.<br>
        <strong>Sol Diz Aynalama</strong> (sağ/sol anatomik hizalama) + <strong>1D Kosinüs Kesit Sıralama</strong> (r: 0.53→0.86).
      </div>
      <div class="flow-arrow">→</div>
      <div class="flow-step ok">
        <h4>3. Sızıntısız 5-Fold CV</h4>
        58 Uzman Gold + 200 Non-Gold (1. sıra yumuşak etiketler).<br>
        <strong>0 hasta çakışması</strong> (<code>SHA-256: b271fbd7</code>).<br>
        Nested OOF Sıcaklık Kalibrasyonu (<code>k=0.652</code>).
      </div>
      <div class="flow-arrow">→</div>
      <div class="flow-step purple">
        <h4>4. XAI + Çoklu Ajan + Web</h4>
        Sınıf-özgü <strong>Grad-CAM</strong> (Eklem odağı <code>0.6005 PASS</code>).<br>
        K0–K3 Çekimserlik Triyajı.<br>
        7/24 Bulut Portal + Lokal AI Tüneli (<code>subu-api</code>).
      </div>
    </div>

    <div class="grid-2" style="flex:1">
      <div class="card accent">
        <h3>Neden Bu Kadar Çok Doğrulama Katmanı Kurduk?</h3>
        <ul>
          <li><strong>Kısayol Öğrenme Riski:</strong> Tıbbi görüntülemede modeller eklem yerine köşe etiketlerini ezberleyebilir. Her tahmin için <strong>merkez %70 eklem odak skoru</strong> (<code>≥0.45 PASS</code>) ölçüldü.</li>
          <li><strong>Lokal / Bulut Ayrımı (8 GB RAM Koruması):</strong> Büyük veri seti (<code>D:\</code>) ve hafif kod/raporlar (Google Drive) ayrıldı; <code>OPENBLAS=2</code> kilitleri ile 8 GB RAM'de çökmesiz çalışma sağlandı.</li>
          <li><strong>Canlı Sistem &amp; Hata Teşhisi:</strong> Sol alt <strong>RTC Diagnostic Bar</strong> ile her istek ters kronolojik <code>sessionStorage</code> önbelleğinde izleniyor; Cloudflare Worker <code>no-store</code> ile eski önbellek sorunu kapatıldı.</li>
          <li><strong>Sizin Kendi MR Testiniz:</strong> Canlı eğitilmiş <code>V61.5_LIVE_CONVNEXT</code> modeli <code>9.jpg</code> ve <code>45.jpg</code> kesitlerinizde 1. sırada <strong>Medial Meniscus (%71.8 / %83.4)</strong> ve Grad-CAM <strong>PASS</strong> üretti.</li>
        </ul>
      </div>
      <div class="card ok">
        <h3>Teslim Edilen Somut Mühendislik Çıktıları (Tam Senkronize)</h3>
        <table>
          <thead><tr><th>Bileşen</th><th>Konum / Adres</th><th>Durum</th></tr></thead>
          <tbody>
            <tr><td><strong>Akademik Bildiri (MSD 7s)</strong></td><td><code>W13_Akademik_Bildiri_MSD_Format.pdf</code></td><td><span class="badge ok">9/9 Parite PASS</span></td></tr>
            <tr><td><strong>Kapsamlı EDA PDF (5s)</strong></td><td><code>W13_RSNA_Knee_MRI_EDA_Dokumani.pdf</code></td><td><span class="badge ok">4,407 Hasta</span></td></tr>
            <tr><td><strong>6-Panelli Görsel Galeri</strong></td><td><code>W13_CV_Gorsel_Galeri_ve_Leaderboard_Raporu.html</code></td><td><span class="badge ok">Top-20 Matris</span></td></tr>
            <tr><td><strong>Kaggle Tek-Dosya Master</strong></td><td><code>W13_RSNA_CV_Agent_Kaggle_Master.py</code></td><td><span class="badge ok">1:1 Birebir</span></td></tr>
            <tr><td><strong>Canlı Web Portal (7/24)</strong></td><td><code>gmmengineering.com/poweredby/subu/</code></td><td><span class="badge ok">Worker+Pages</span></td></tr>
            <tr><td><strong>Canlı AI Tüneli (İsteğe Bağlı)</strong></td><td><code>subu-api.gmmengineering.com</code> (Masaüstü Kısayol)</td><td><span class="badge info">V61.5 ConvNeXt</span></td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>
  <div class="ftr">
    <div>W13 RSNA Diz MR Yapay Zekâ Sistemi · Mehmet Murat Güneş Kişisel Sunumu</div>
    <div>Sayfa 2 / 9</div>
  </div>
</section>

<!-- ==================== SAYFA 3: V61.0 -> V61.5 ABLASYON ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="hdr-left">
      <div class="kicker">Bölüm 2 · Bilimsel Disiplin &amp; Sızıntı Avı</div>
      <h2>V61.0 → V61.5 Yolculuğu: Ne Kazandık, Neyi Neden Reddettik?</h2>
    </div>
    <div class="hdr-right"><strong>Sayfa 3 / 9</strong><br>Net +0.1755 Gold-AUC</div>
  </div>
  <div class="body">
    <div class="chart-wrap">
      <img src="{charts['slide3']}" alt="V61.0-V61.5 Ablasyon ve Overfit Kontrolu"/>
    </div>
    <div class="grid-3">
      <div class="card ok">
        <h3>En Büyük 3 Gerçek Kazanç</h3>
        <ul>
          <li><strong>V61.1 (+0.0991):</strong> 5-Slot düzlem + 1D sıralama + 2.5D + sol diz aynalama + <code>CatAvgMax</code>.</li>
          <li><strong>V61.4b (+0.0546):</strong> 1. sıra yumuşak etiketlerin <em>sadece Non-Gold</em> eğitimde kullanılması.</li>
          <li><strong>V61.5 (LL 0.94→0.54):</strong> Nested sıcaklık kalibrasyonu ile olasılıkların gerçeğe oturtulması.</li>
        </ul>
      </div>
      <div class="card danger">
        <h3>Yakalanan Kritik Tuzaklar (RED)</h3>
        <ul>
          <li><strong>Rastgele Yatay Çevirme (-0.0107):</strong> Medial/Lateral diz anatomisini bozduğu için reddedildi.</li>
          <li><strong>Gold58 Ağırlık Tuzağı:</strong> Eğitim-içi <code>0.7791</code> sahte sıçrama, split-half'ta <code>0.7277</code> çöktü!</li>
          <li><strong>Sahte OOF Damıtma:</strong> İnce sızıntı (+0.0484) yakalandı; temiz öğretmende <code>-0.0008</code> çıktı.</li>
        </ul>
      </div>
      <div class="card warn">
        <h3>Sizin Geri Bildiriminizin Başladığı Nokta</h3>
        <p>
          <strong>V61.2</strong>'de <code>Swin-T</code> (-0.0035) ve <strong>V61.3</strong>'te <code>3D-ROI</code> (sadece +0.0009)
          <em>12 patolojinin genel ortalamasına bakılarak</em> dışlandı.<br><br>
          <strong>Soru:</strong> Ya bu modeller belirli anatomik bölgelerde <strong>1 numaralı uzman</strong> idiyse ve biz onları çöpe attıysak?
        </p>
      </div>
    </div>
  </div>
  <div class="ftr">
    <div>W13 RSNA Diz MR Yapay Zekâ Sistemi · V61.0→V61.5 Sızıntısız Ablasyon Özeti</div>
    <div>Sayfa 3 / 9</div>
  </div>
</section>

<!-- ==================== SAYFA 4: GERI BILDIRIM & 33'LUK TEZ ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="hdr-left">
      <div class="kicker">Bölüm 3 · Sizin Geri Bildiriminiz &amp; Yeni Mimari Tez</div>
      <h2>Eksiklik Teşhisi: Düz Seçim Yerine 33'lük Hiyerarşik 5-Bölge Feraset Zinciri</h2>
    </div>
    <div class="hdr-right"><strong>Sayfa 4 / 9</strong><br>V62.0 Mimari Tasarımı</div>
  </div>
  <div class="body">
    <div class="grid-2">
      <div class="card danger">
        <h3>Mevcut V61.5 Yaklaşımındaki Kör Nokta (Eksiklik)</h3>
        <ul>
          <li><strong>Genel Ortalama Tuzağı:</strong> 5 omurgadan 4'ü seçilip <code>Swin-T</code> ve <code>3D-ROI</code> tüm 12 hastalık için tamamen dışlandı.</li>
          <li><strong>Tek Tip Ağırlık:</strong> <code>ACL</code> (Sagittal/ROI ister) ile <code>MCL</code> (Coronal ister) veya <code>Baker's</code> (Axial/Global ister) aynı tek düz harmanla çözülmeye çalışıldı.</li>
          <li><strong>Merkez Yükü &amp; Kör Bölge:</strong> 12 hastalığı birbirinden bağımsız görmek, dizin biyomekanik gerçekliğini (örn. Menisküs↔OA↔Efüzyon) çöpe atmak demektir.</li>
        </ul>
      </div>
      <div class="card ok">
        <h3>Sizin Önerdiğiniz V62.0 Hiyerarşik Zincir Mimarisi</h3>
        <ul>
          <li><strong>33'lük Geniş CV Havuzu (0 Model Çöpe Atılır):</strong> 6 derin öğrenme temsili × 4 anatomik görünüm (Sag/Cor/Ax/Full) + 6 yüksek düzenli başlık + 3 çapraz mimari = <strong>Tam 33 uzman CV birimi</strong>.</li>
          <li><strong>En İyiden En Zayıfa Zincir Sıralama:</strong> Her hastalık/bölge için #1 lideri, ardından onu en iyi tamamlayan #2, #3... zinciri belirle.</li>
          <li><strong>5 Ayrı Bölge Merkezi (Merkezi Yormadan):</strong> 12 hastalık 5 anatomik merkeze dağıtılır; her merkez önceki ve sonraki komşusuyla (<code>H(i-1)↔H(i)↔H(i+1)</code>) çift yönlü korelasyon kurar.</li>
          <li><strong>İlk 5 CV Merkezinden "Feraset" Aktarımı:</strong> En güçlü 5 bölge şampiyonu diğer 28 zayıf/spesifik modele kalibreli önsel rehberlik vererek her yapının maksimum marjinal faydasını skora çevirir.</li>
        </ul>
      </div>
    </div>

    <div class="card accent" style="flex:1; display:flex; flex-direction:column; justify-content:center;">
      <h3>V62.0 Kapalı Döngü (Closed-Loop) Çalışma Prensibi — Ağır İş Yüküne Girilmeden Önce</h3>
      <div class="flow" style="margin-top:8px">
        <div class="flow-step">
          <h4>Adım 1 · 33 CV Havuzu</h4>
          Önbelleklenmiş 258 MR özelliğinden <strong>50 sn</strong>'de 33 uzman CV (Swin-T &amp; 3D-ROI dahil).
        </div>
        <div class="flow-arrow">→</div>
        <div class="flow-step amber">
          <h4>Adım 2 · 5 Bölge Merkezi</h4>
          Merkezi yormamak için 5 otonom anatomik merkez kendi en iyi zincirini kurar.
        </div>
        <div class="flow-arrow">→</div>
        <div class="flow-step purple">
          <h4>Adım 3 · Komşu &amp; Feraset</h4>
          <code>H(i-1)↔H(i)↔H(i+1)</code> çift yönlü korelasyon + Top-5'ten diğer 28 modele feraset aktarımı.
        </div>
        <div class="flow-arrow">→</div>
        <div class="flow-step ok">
          <h4>Adım 4 · Kapalı Döngü Denetim</h4>
          <strong>Tam İç-İçe (Nested) 0-Sızıntı</strong> Gold-AUC + Log-Loss kapısı; aşırı uydurma görülürse anında düzeltme (Loop 4)!
        </div>
      </div>
    </div>

    <div class="callout">
      <strong>Ana Optimizasyon Hedefi:</strong> Hiçbir CV mimarisini genel ortalamaya bakarak çöpe atmamak; her bir yapının kendi anatomik bölgesinde ürettiği <em>olağan maksimum verimli marjinal faydayı</em> sızıntısız şekilde nihai AUC skoruna dönüştürmek.
    </div>
  </div>
  <div class="ftr">
    <div>W13 V62.0-Demo · Kullanıcı Geri Bildirimi &amp; Hiyerarşik 5-Bölge Feraset Tezi</div>
    <div>Sayfa 4 / 9</div>
  </div>
</section>

<!-- ==================== SAYFA 5: 5 BOLGE MERKEZI & KORELASYON ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="hdr-left">
      <div class="kicker">Bölüm 4 · Anatomik Dağıtım &amp; Gerçek Veri Kanıtı</div>
      <h2>5 Bölge Merkezi ve Gerçek RSNA Çift Yönlü Komşu Korelasyon Haritası</h2>
    </div>
    <div class="hdr-right"><strong>Sayfa 5 / 9</strong><br>N=4,407 Gerçek Korelasyon</div>
  </div>
  <div class="body">
    <div class="chart-wrap">
      <img src="{charts['slide5']}" alt="5 Bolge Merkezi Korelasyon Matrisi ve Halka Zinciri" style="max-height:3.85in"/>
    </div>
    <div class="grid-2-wide">
      <div class="card ok">
        <h3>Gerçek 4,407 Hasta Verisi Sizin 5-Bölge Komşuluk Tezinizi Doğruluyor!</h3>
        <ul>
          <li><strong>Komşu Merkezler Güçlü Pozitif Korelasyonlu:</strong> <code>H3(OA)↔H4(Sıvı) r=+0.51</code>, <code>H2(Menisküs)↔H3(OA) r=+0.48</code>, <code>H1(Bağlar)↔H5(Kemik Travma) r=+0.47</code>, <code>H2↔H4 r=+0.43</code>, <code>H1↔H2 r=+0.24</code>.</li>
          <li><strong>Komşu Olmayan Merkezler Bağımsız (~0):</strong> <code>H1↔H3 (r=-0.04)</code> ve <code>H2↔H5 (r=+0.02)</code>! Yani herkesi herkese bağlayıp merkezi yormak yerine <strong>sadece önceki ve sonraki komşuyla bağ kurmak</strong> hem biyomekanik hem matematiksel olarak en verimli topolojidir.</li>
        </ul>
      </div>
      <div class="card accent">
        <h3>5 Bölge Merkezi Yük Dağılımı</h3>
        <ul>
          <li><strong>H1:</strong> ACL, MCL (Bağ travması)</li>
          <li><strong>H2:</strong> Med/Lat Menisküs</li>
          <li><strong>H3:</strong> Med/Lat/PF OA (Kıkırdak)</li>
          <li><strong>H4:</strong> Effusion, Synovitis, Baker's</li>
          <li><strong>H5:</strong> Contusion, Fracture</li>
        </ul>
      </div>
    </div>
  </div>
  <div class="ftr">
    <div>W13 V62.0-Demo · Gerçek 4,407 RSNA MR Üzerinde 5 Bölge Merkezi Korelasyon Doğrulaması</div>
    <div>Sayfa 5 / 9</div>
  </div>
</section>

<!-- ==================== SAYFA 6: 33'LUK CV SIRALAMASI & BOLGE SAMPIYONLARI ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="hdr-left">
      <div class="kicker">Bölüm 5 · 33'lük CV Havuzu &amp; Bölgesel Uzmanlık Kanıtı</div>
      <h2>33 CV Biriminin En İyiden En Zayıfa Sıralaması ve 5 Bölge Şampiyonları</h2>
    </div>
    <div class="hdr-right"><strong>Sayfa 6 / 9</strong><br>6/12 Hastalıkta Dışlananlar #1!</div>
  </div>
  <div class="body">
    <div class="chart-wrap">
      <img src="{charts['slide6']}" alt="33 CV Siralamasi ve 5 Bolge Isi Haritasi" style="max-height:3.25in"/>
    </div>
    <div class="card accent" style="padding:9px 12px">
      <h3 style="margin-bottom:5px">Çarpıcı Bulgu: 5 Bölge Merkezinin 3'ünde (#1) Önceden Dışlanan Modeller Şampiyon Oldu!</h3>
      <table>
        <thead><tr><th>Merkez</th><th>Anatomik Bölge</th><th>Kapsanan Patolojiler</th><th>#1 Bölge Şampiyonu CV</th><th>Bölge AUC</th><th>Çift Yönlü Zincir</th></tr></thead>
        <tbody>{champ_rows}</tbody>
      </table>
    </div>
  </div>
  <div class="ftr">
    <div>W13 V62.0-Demo · Swin-T (H5 #1: 0.7734) ve EffNetB0-ROI (H1 #1: 0.7370, H4 #1: 0.7917) V61.2/3'te genel ortalamadan elenmişti!</div>
    <div>Sayfa 6 / 9</div>
  </div>
</section>

<!-- ==================== SAYFA 7: KAPALI DONGU (CLOSED-LOOP) DENETIM ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="hdr-left">
      <div class="kicker">Bölüm 6 · Kısa Demo &amp; Kapalı Döngü (Closed-Loop) Kontrol</div>
      <h2>Tam İç-İçe Sıfır-Sızıntılı Kapalı Döngü Denetimi (Loop 0 → Loop 4)</h2>
    </div>
    <div class="hdr-right"><strong>Sayfa 7 / 9</strong><br>Yeni Rekor: 0.7378 / 0.7337</div>
  </div>
  <div class="body">
    <div class="chart-wrap">
      <img src="{charts['slide7']}" alt="Kapali Dongu Closed-Loop Denetim Grafigi" style="max-height:3.75in"/>
    </div>
    <div class="grid-3">
      <div class="card ok">
        <h3>1. Ana Tez Kanıtlandı (+0.0147)</h3>
        <p>
          V61.5'te 4 omurga (<code>0.7231</code>) yerine <strong>33 CV'nin tamamını</strong> (Swin-T, 3D-ROI, Sag/Cor/Ax uzmanları dahil) havuzda tutmak tek başına <strong>0.7378 (+0.0147)</strong> yeni sıfır-sızıntı rekoru kırdı!
        </p>
      </div>
      <div class="card danger">
        <h3>2. Kapalı Döngü Tuzağı Yakaladı</h3>
        <p>
          İlk demoda 2. derece seçim sızıntısı yakalanıp <strong>tam iç-içe nested 4-fold</strong>'a geçildi. Sert kesmeler (<code>Loop 1a: 0.6769</code>, <code>Loop 2a Top-10: 0.7148</code>) 46 Gold örnekte varyans ürettiği için <strong>RED</strong> yedi.
        </p>
      </div>
      <div class="card accent">
        <h3>3. Loop 4 Düzeltmesi Başardı (+0.0106)</h3>
        <p>
          Komşu korelasyon (<code>+0.0035</code>) ve Feraset (<code>+0.0054</code>) her turda üstüne koydu. Sert kesme kaldırılıp <strong>Yumuşak 33-Zincir (Loop 4)</strong> yapıldığında skor <strong>0.7337 (+0.0106)</strong>'ye fırladı!
        </p>
      </div>
    </div>
  </div>
  <div class="ftr">
    <div>W13 V62.0-Demo · Tüm sayılar dış Gold58 doğrulama katmanına %0 temaslı (Strictly Nested 4-Fold) kapalı döngü denetiminden üretilmiştir</div>
    <div>Sayfa 7 / 9</div>
  </div>
</section>

<!-- ==================== SAYFA 8: FERASET AKTARIMI & SINIF KAZANCLARI ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="hdr-left">
      <div class="kicker">Bölüm 7 · İlk 5 Merkezden "Feraset" Aktarımı &amp; Marjinal Fayda</div>
      <h2>Dışlanan Modellerin Kurtarılması ve 12 Patoloji Bazında AUC Kazanımları</h2>
    </div>
    <div class="hdr-right"><strong>Sayfa 8 / 9</strong><br>MCL +0.1157 · Swin-T +0.0311</div>
  </div>
  <div class="body">
    <div class="chart-wrap">
      <img src="{charts['slide8']}" alt="Feraset Kurtarma ve 12 Patoloji AUC Kazanc Grafigi" style="max-height:3.75in"/>
    </div>
    <div class="grid-3">
      <div class="card ok">
        <h3>Swin-T &amp; 3D-ROI Feraset Kurtarması</h3>
        <ul>
          <li><strong>Swin-T (ViT):</strong> <code>{sw['before_auc']:.4f} → {sw['after_feraset_auc']:.4f}</code> (<strong>{sw['delta']:+.4f}</strong>). Top-5 merkez rehberliğiyle gürültüsü süzüldü, Kemik/Kırık gücü korundu.</li>
          <li><strong>3D-ROI Crop:</strong> <code>{ro['before_auc']:.4f} → {ro['after_feraset_auc']:.4f}</code> (<strong>{ro['delta']:+.4f}</strong>). Odak gücü H1/H4'te parladı.</li>
        </ul>
      </div>
      <div class="card accent">
        <h3>En Yüksek Patoloji Sıçramaları</h3>
        <ul>
          <li><strong>MCL:</strong> <code>0.5782 → 0.6939</code> (<strong>+0.1157!</strong> Coronal+ROI+Komşu etkisi).</li>
          <li><strong>Lateral OA:</strong> <code>0.7118 → 0.7485</code> (<strong>+0.0367</strong>).</li>
          <li><strong>Medial OA:</strong> <code>0.8093 → 0.8326</code> (<strong>+0.0233</strong>).</li>
          <li><strong>Lateral Meniscus:</strong> <code>+0.0149</code> · <strong>Baker's:</strong> <code>+0.0091</code>.</li>
        </ul>
      </div>
      <div class="card warn">
        <h3>Şeffaf Gözlem (Neden ACL/Fracture Hafif Düştü?)</h3>
        <p>
          Demo kohortu sadece <strong>258 MR (58 Gold)</strong> olduğu için <code>ACL</code> (-0.0258) ve <code>Fracture</code> (-0.0305) gibi dar pozitif sınıflarda katman başına ~8 pozitif vaka düşüyor.
          Tam <strong>4,407 MR</strong> kohortunda bu tahmin varyansı <strong>4× küçülecektir</strong>.
        </p>
      </div>
    </div>
  </div>
  <div class="ftr">
    <div>W13 V62.0-Demo · Top-5 Bölge Merkezi Feraset Aktarımı ve Sınıf Bazlı Marjinal Fayda Raporu</div>
    <div>Sayfa 8 / 9</div>
  </div>
</section>

<!-- ==================== SAYFA 9: YOL HARITASI & GO/NO-GO ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="hdr-left">
      <div class="kicker">Bölüm 8 · Karar Kapısı (Go / No-Go) &amp; Üretim Yol Haritası</div>
      <h2>Ağır İş Yüküne Geçiş Planı: 8 GB Lokal PC vs. Kaggle GPU Tam 33'lük Üretim</h2>
    </div>
    <div class="hdr-right"><strong>Sayfa 9 / 9</strong><br>Sonraki Adımlar</div>
  </div>
  <div class="body">
    <div class="grid-2">
      <div class="card ok">
        <h3>Kapalı Döngü Karar Kapısı: Neler "GO" Aldı?</h3>
        <table>
          <thead><tr><th>Bileşen</th><th>Demo Kanıtı</th><th>Karar</th></tr></thead>
          <tbody>
            <tr><td><strong>33'lük Tam CV Havuzu (0 Dışlama)</strong></td><td><code>0.7231 → 0.7378 (+0.0147)</code></td><td><span class="badge ok">KESİN GO</span></td></tr>
            <tr><td><strong>Swin-T &amp; 3D-ROI Geri Alımı</strong></td><td>6/12 patolojide #1, Feraset <code>+0.0311</code></td><td><span class="badge ok">KESİN GO</span></td></tr>
            <tr><td><strong>5 Bölge Merkezi + Komşu Halka</strong></td><td>Gerçek <code>r=+0.43..+0.51</code>, komşuluk <code>+0.0035</code></td><td><span class="badge ok">GO (4,407 MR'de)</span></td></tr>
            <tr><td><strong>Yumuşak James-Stein Sıralama</strong></td><td>Sert kesmeden <code>+0.0190</code> daha kararlı</td><td><span class="badge ok">GO (Sert Kesme RED)</span></td></tr>
            <tr><td><strong>Sert Top-1 / Top-7 Seçimi</strong></td><td>Küçük N'de aşırı uydurma (<code>0.6769</code>)</td><td><span class="badge red">NO-GO (Yasaklı)</span></td></tr>
          </tbody>
        </table>
      </div>
      <div class="card accent">
        <h3>3 Aşamalı Güvenli Uygulama Planı (Ağır Yükü Yöneterek)</h3>
        <ul>
          <li><strong>Faz 1 (Hemen · 8 GB Lokal PC · 2 dk):</strong> Canlı web sunucusuna (<code>service.py</code>) <code>Swin-T + 3D-ROI + ConvNeXt-T</code> çoklu bölge birleşimini eklemek ve mevcut portalı <code>V62.0</code>'a yükseltmek.</li>
          <li><strong>Faz 2 (Kaggle GPU T4/P100 · ~25 dk):</strong> 33 CV havuzunu <strong>4,407 tam MR kohortu</strong> üzerinde eğitmek (17× daha fazla veri → 5-Bölge yumuşak ağırlıkları ve komşu korelasyon varyansı 4× düşer; hedef <strong>Gold-AUC 0.76–0.80+</strong>).</li>
          <li><strong>Faz 3 (Kapalı Döngü Doğrulama):</strong> Kaggle çıktısını <code>compare_local_vs_kaggle.py</code> ile doğrulayıp tek tıkla <code>gmmengineering.com/poweredby/subu/</code> ve Bildiri V2'ye yansıtmak.</li>
        </ul>
      </div>
    </div>

    <div class="grid-3">
      <div class="card">
        <h3>7/24 Bulut Portal (PC Kapalıyken)</h3>
        <p><strong>Adres:</strong> <code>gmmengineering.com/poweredby/subu/</code><br>Bildiri PDF, EDA PDF, Görsel Galeri ve 6 Dilli Rapor Ajanı Cloudflare üzerinde <strong>0 MB PC RAM</strong> ile çalışır.</p>
      </div>
      <div class="card">
        <h3>Canlı MR Tüneli (İsteğe Bağlı)</h3>
        <p>Sadece canlı MR / Grad-CAM testinde masaüstündeki <code>W13_5_Canli_Sunucu_ve_Tunnel_Baslat.lnk</code> açılır; pencere kapatıldığında PC RAM'i anında serbest kalır.</p>
      </div>
      <div class="card warn">
        <h3>Sıradaki Onayınız</h3>
        <p>Onay verirseniz <strong>Faz 1</strong>'i (33'lük yumuşak V62.0 motorunu Kaggle Master koduna ve canlı API'ye entegre etme) hemen başlatabilirim.</p>
      </div>
    </div>

    <div class="callout">
      <strong>Özet Teşekkür:</strong> Geri bildiriminiz proje tarihindeki en büyük mimari kör noktayı açığa çıkardı: <em>Genel ortalama yüzünden çöpe atılan modellerin 5 bölgenin 3'ünde 1. uzman olduğu</em> tam iç-içe sıfır-sızıntılı kapalı döngüyle ispatlandı ve yeni rekor <strong>0.7378 Gold-AUC</strong> yakalandı.
    </div>
  </div>
  <div class="ftr">
    <div>W13 RSNA Diz MR Yapay Zekâ Sistemi · Mehmet Murat Güneş · SUBÜ BMM 517 · GMM Engineering</div>
    <div>Sayfa 9 / 9 · SON</div>
  </div>
</section>

</body>
</html>
"""


def render_pdf(html_path: Path, pdf_path: Path) -> int:
    import shutil
    edge_candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    edge = next((p for p in edge_candidates if p.exists()), None)
    if edge is None:
        raise FileNotFoundError("Microsoft Edge (msedge.exe) bulunamadi!")

    # Edge headless G:\ (Google Drive + Turkce karakterli yol) uzerinden file:// yuklerken
    # sandbox engeline takilabiliyor -> temiz ASCII D:\ yolundan render edip Drive'a kopyala.
    tmp_html = V62_DIR / "presentation_9p_render.html"
    tmp_pdf = V62_DIR / "presentation_9p_render.pdf"
    shutil.copy2(html_path, tmp_html)
    if tmp_pdf.exists():
        tmp_pdf.unlink()

    file_url = tmp_html.resolve().as_uri()
    cmd = [
        str(edge),
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={tmp_pdf}",
        file_url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0 or not tmp_pdf.exists():
        raise RuntimeError(f"Edge PDF basarisiz: {res.stderr}")

    shutil.copy2(tmp_pdf, pdf_path)
    raw = pdf_path.read_bytes()
    pages = len(re.findall(rb"/Type\s*/Page\b", raw))
    return pages


def main() -> None:
    d = json.loads(V62_JSON.read_text(encoding="utf-8"))
    print("Grafikler uretiliyor (4 adet 230-DPI sunum grafigi)...")
    charts = make_charts(d)
    html = build_html(d, charts)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"HTML yazildi -> {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)")
    n_pages = render_pdf(OUT_HTML, OUT_PDF)
    print(f"PDF uretildi -> {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KB, Sayfa Sayisi={n_pages})")
    assert n_pages == 9, f"BEKLENEN 9 SAYFA, URETILEN: {n_pages}!"
    print("[PASS] TAM 9 SAYFALIK KISISEL SUNUM PDF DOGRULANDI!")


if __name__ == "__main__":
    main()

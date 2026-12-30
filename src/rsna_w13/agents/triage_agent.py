"""Ajan 2: Klinik Triyaj, K1–K4 Çekimserlik ve İnsan-Döngüde (Human-in-the-Loop) Hakem Ajanı.

Doç. Dr. Ali Furkan Kamanlı'nın "Kırmızı Düğme" (insan merkezli klinik güvenlik) prensibi ile
V52–V56 MATOZ Çekimserlik Kümeleri (K1..K4) ve Dekan -> Bölüm Başkanı anatomik mantığını birleştirir.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from ..config import DEAN_PATHOLOGIES, DEAN_TO_CHAIR_GRAPH, TARGET_COLS

CLUSTER_DESCRIPTIONS: Dict[int, str] = {
    0: "K0 - Kesin Karar (Çekimserlik bandı dışı)",
    1: "K1 - Saf Sınır Belirsizliği (erken evre / küçük lezyon şüphesi)",
    2: "K2 - Anatomik Düzlem Eksikliği / Çatışması",
    3: "K3 - Umut–Korku Ajan Çatışması (yüksek karar entropisi)",
    4: "K4 - Düşük Sinyal / Eksik MR Sekansı",
}

ACUTE_CRITICAL_PATHOLOGIES = {"ACL", "Fracture", "MCL"}


class ClinicalTriageAgent:
    """12 patoloji tahmini + K1–K4 çekimserlik + Grad-CAM kontrolünden klinik triyaj raporu üretir."""

    def __init__(self, abstention_low: float = 0.38, abstention_high: float = 0.62) -> None:
        self.abstention_low = abstention_low
        self.abstention_high = abstention_high

    def evaluate_study(
        self,
        study_uid: str,
        probs: np.ndarray | Dict[str, float],
        clusters: Optional[np.ndarray | List[int]] = None,
        gradcam_sanity: Optional[str] = None,
        gradcam_target: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Tek bir MR çalışması için yapılandırılmış triyaj kararı ve Türkçe klinik özet üretir."""
        if isinstance(probs, dict):
            prob_map = {c: float(probs.get(c, 0.0)) for c in TARGET_COLS}
        else:
            arr = np.asarray(probs, dtype=np.float32).ravel()
            prob_map = {c: float(arr[i]) for i, c in enumerate(TARGET_COLS)}

        if clusters is None:
            cl_arr = [
                1 if (self.abstention_low <= prob_map[c] <= self.abstention_high) else 0
                for c in TARGET_COLS
            ]
        else:
            cl_arr = [int(x) for x in np.asarray(clusters).ravel().tolist()]

        high_risk = [c for c in TARGET_COLS if prob_map[c] >= 0.65]
        borderline = [
            {"pathology": c, "probability": round(prob_map[c], 4), "cluster": CLUSTER_DESCRIPTIONS.get(cl_arr[i], "K1")}
            for i, c in enumerate(TARGET_COLS)
            if cl_arr[i] > 0 or (self.abstention_low <= prob_map[c] <= self.abstention_high)
        ]
        k3_alerts = [TARGET_COLS[i] for i, code in enumerate(cl_arr) if code == 3]
        acute_hits = [c for c in ACUTE_CRITICAL_PATHOLOGIES if prob_map[c] >= 0.55]

        # Dekan -> Bölüm Başkanı anatomik tutarlılık denetimi
        dean_chair_notes: List[str] = []
        for chair, deans in DEAN_TO_CHAIR_GRAPH.items():
            active_deans = [d for d in deans if prob_map[d] >= 0.60]
            if active_deans and (self.abstention_low <= prob_map[chair] <= self.abstention_high):
                dean_chair_notes.append(
                    f"Anatomik Danışman Uyarısı: Dekan patolojiler ({', '.join(active_deans)}) yüksek sinyal "
                    f"verirken '{chair}' sınır bandında (p={prob_map[chair]:.2f}) — hedef kesitler yakından incelenmelidir."
                )

        # İnsan-Döngüde (Human-in-the-Loop) karar kuralı
        hitl_reasons: List[str] = []
        if acute_hits:
            hitl_reasons.append(f"Akut kritik patoloji riski: {', '.join(acute_hits)}")
        if k3_alerts:
            hitl_reasons.append(f"K3 Umut-Korku ajan çatışması: {', '.join(k3_alerts)}")
        if gradcam_sanity == "WARNING_EDGE_FOCUS":
            hitl_reasons.append("Grad-CAM odak noktası MR kenar bölgesinde (kısayol öğrenme/artefakt kontrolü gerekli)")
        elif gradcam_sanity == "WARNING_DIFFUSE_FOCUS":
            hitl_reasons.append("Grad-CAM belirli bir bölgeye odaklanmıyor; ısı haritası kanıt sayılmamalı")
        if len(borderline) >= 3:
            hitl_reasons.append(f"{len(borderline)} patoloji çekimserlik bandında (0.38-0.62)")

        if acute_hits or gradcam_sanity == "WARNING_EDGE_FOCUS":
            urgency = "ACIL_RADYOLOG_INCELEMESI"
            hitl_required = True
        elif hitl_reasons or dean_chair_notes:
            urgency = "RADYOLOG_ONAYI_GEREKLI"
            hitl_required = True
        else:
            urgency = "RUTIN_DEGERLENDIRME"
            hitl_required = False

        # En yüksek olasılıklı 3 bulgu
        top3 = sorted(prob_map.items(), key=lambda kv: kv[1], reverse=True)[:3]
        top3_txt = ", ".join(f"{k} (%{v * 100:.1f})" for k, v in top3)

        report_lines = [
            f"Çalışma ID: {study_uid}",
            f"Triyaj Düzeyi: {urgency} | Radyolog Onayı: {'EVET (Zorunlu)' if hitl_required else 'Rutin'}",
            f"Öne Çıkan İlk 3 Bulgu: {top3_txt}",
        ]
        if high_risk:
            report_lines.append(f"Yüksek Olasılıklı Bulgular (≥%65): {', '.join(high_risk)}")
        if borderline:
            report_lines.append(
                "Çekimserlik / Sınır Bandı Bulguları: "
                + ", ".join(f"{b['pathology']} ({b['probability']:.2f})" for b in borderline[:5])
            )
        if dean_chair_notes:
            report_lines.extend(dean_chair_notes)
        if gradcam_target:
            report_lines.append(f"Grad-CAM XAI Denetimi ({gradcam_target}): {gradcam_sanity or 'UYGULANDI'}")
        report_lines.append(
            "Not: Bu çıktı klinik karar destek amaçlıdır; kesin tanı uzman radyolog onayına tabidir."
        )

        return {
            "agent": "ClinicalTriageAgent (V56 MATOZ + Human-in-the-Loop)",
            "study_uid": study_uid,
            "urgency_level": urgency,
            "human_in_the_loop_required": hitl_required,
            "hitl_reasons": hitl_reasons,
            "high_risk_pathologies": high_risk,
            "acute_critical_alerts": acute_hits,
            "borderline_abstentions": borderline,
            "dean_chair_advisories": dean_chair_notes,
            "top3_findings": [{"pathology": k, "probability": round(v, 4)} for k, v in top3],
            "clinical_report_tr": "\n".join(report_lines),
        }

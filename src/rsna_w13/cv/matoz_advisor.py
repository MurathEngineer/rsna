"""V52–V56 MATOZ Bağlam Hakemi (Context Referee), K1–K4 Çekimserlik ve Dekan->Bölüm Başkanı Transferi.

V55 Mühendislik Dersi & V56 Çözümü:
- Otorite katmanı baz CV modelini asla ezemez: `w_base >= 0.82` (Danışman Modu).
- Her patoloji için Out-Of-Fold Gold-AUC artırmayan danışman güncellemesi otomatik geri alınır.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from ..config import CHAIR_PATHOLOGIES, DEAN_PATHOLOGIES, DEAN_TO_CHAIR_GRAPH, TARGET_COLS


def safe_logit(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    return logit(np.clip(p, eps, 1.0 - eps))


def classify_abstention_clusters(
    probs_base: np.ndarray,
    probs_opp: np.ndarray,
    probs_avoid: np.ndarray,
    plane_coverage: np.ndarray,
    low: float = 0.38,
    high: float = 0.62,
) -> np.ndarray:
    """Her (vaka, patoloji) karar noktasını 4 fiziksel çekimserlik kümesine (K0..K4) ayırır.

    K0: Kesin Karar (çekimserlik bandı dışı)
    K1: Saf Sınır Belirsizliği (erken evre / küçük lezyon)
    K2: Anatomik Düzlem / Geometri Çatışması (eksik düzlem veya düşük kapsama)
    K3: Umut–Korku Çatışması (ajanlar arası yüksek varyans — en yüksek ΔGold-AUC sinyali)
    K4: Düşük Sinyal / Eksik Sekans
    """
    n, k = probs_base.shape
    clusters = np.zeros((n, k), dtype=np.int32)
    in_band = (probs_base >= low) & (probs_base <= high)
    disagreement = np.abs(probs_opp - probs_avoid)

    for i in range(n):
        pcov = float(plane_coverage[i]) if i < len(plane_coverage) else 3.0
        for j in range(k):
            if not in_band[i, j]:
                clusters[i, j] = 0
            elif pcov <= 1.0:
                clusters[i, j] = 4  # K4: Düşük sinyal / eksik sekans
            elif disagreement[i, j] >= 0.14:
                clusters[i, j] = 3  # K3: Umut–Korku çatışması
            elif pcov < 3.0:
                clusters[i, j] = 2  # K2: Düzlem eksikliği/çatışması
            else:
                clusters[i, j] = 1  # K1: Saf sınır belirsizliği
    return clusters


@dataclass
class MatozAdvisorReferee:
    """Sızıntısız Fit/Transform arayüzlü V56 Danışman Hakem Motoru."""

    min_base_weight: float = 0.82
    abstention_low: float = 0.38
    abstention_high: float = 0.62
    class_weights: Dict[str, Dict[str, float]] = field(default_factory=dict)
    audit_log: List[Dict[str, float | str | bool]] = field(default_factory=list)

    def fit(
        self,
        p_base: np.ndarray,
        p_opp: np.ndarray,
        p_avoid: np.ndarray,
        y_true: np.ndarray,
        plane_coverage: np.ndarray,
    ) -> "MatozAdvisorReferee":
        """Yalnızca eğitim/iç-katman verisi üzerinde patoloji bazlı güvenli danışman ağırlığı öğrenir."""
        self.class_weights = {}
        self.audit_log = []
        clusters = classify_abstention_clusters(
            p_base, p_opp, p_avoid, plane_coverage, self.abstention_low, self.abstention_high
        )
        name_to_idx = {c: idx for idx, c in enumerate(TARGET_COLS)}

        for j, cname in enumerate(TARGET_COLS):
            yj = y_true[:, j]
            if len(np.unique(yj)) < 2:
                self.class_weights[cname] = {"w_base": 1.0, "w_triad": 0.0, "w_dean": 0.0, "temp": 1.0}
                continue

            base_auc = float(roc_auc_score(yj, p_base[:, j]))
            best_auc = base_auc
            best_cfg = {"w_base": 1.0, "w_triad": 0.0, "w_dean": 0.0, "temp": 1.0}

            dean_indices = [name_to_idx[d] for d in DEAN_TO_CHAIR_GRAPH.get(cname, []) if d in name_to_idx]
            dean_sig = p_base[:, dean_indices].mean(axis=1) if dean_indices else p_base[:, j]
            triad_sig = 0.55 * p_opp[:, j] + 0.45 * p_avoid[:, j]
            in_abstain = (clusters[:, j] > 0).astype(np.float32)

            # V56 kuralı: w_base daima >= min_base_weight (0.82) — baz model ezilemez!
            for w_base in (1.0, 0.94, 0.88, max(0.82, self.min_base_weight)):
                rem = 1.0 - w_base
                for dean_share in (0.0, 0.35, 0.65) if dean_indices else (0.0,):
                    w_dean = rem * dean_share
                    w_triad = rem * (1.0 - dean_share)
                    cand_abstain = w_base * p_base[:, j] + w_triad * triad_sig + w_dean * dean_sig
                    # Çekimserlik dışındaki kesin vakalarda baz modeli %95 koru
                    cand = in_abstain * cand_abstain + (1.0 - in_abstain) * (
                        0.95 * p_base[:, j] + 0.05 * cand_abstain
                    )
                    auc = float(roc_auc_score(yj, cand))
                    if auc > best_auc + 1e-4:
                        best_auc = auc
                        best_cfg = {
                            "w_base": round(w_base, 3),
                            "w_triad": round(w_triad, 3),
                            "w_dean": round(w_dean, 3),
                            "temp": 1.0,
                        }

            accepted = best_auc > base_auc + 1e-4
            self.class_weights[cname] = best_cfg
            self.audit_log.append(
                {
                    "pathology": cname,
                    "role": "DEAN" if cname in DEAN_PATHOLOGIES else "CHAIR",
                    "base_auc": round(base_auc, 4),
                    "advisor_auc": round(best_auc, 4),
                    "delta_auc": round(best_auc - base_auc, 4),
                    "accepted": accepted,
                    "w_base": best_cfg["w_base"],
                }
            )
        return self

    def transform(
        self,
        p_base: np.ndarray,
        p_opp: np.ndarray,
        p_avoid: np.ndarray,
        plane_coverage: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Öğrenilen danışman politikasını sızıntısız şekilde doğrulama/test tahminlerine uygular."""
        clusters = classify_abstention_clusters(
            p_base, p_opp, p_avoid, plane_coverage, self.abstention_low, self.abstention_high
        )
        out = np.copy(p_base).astype(np.float32)
        name_to_idx = {c: idx for idx, c in enumerate(TARGET_COLS)}

        for j, cname in enumerate(TARGET_COLS):
            cfg = self.class_weights.get(cname, {"w_base": 1.0, "w_triad": 0.0, "w_dean": 0.0})
            w_base = max(self.min_base_weight, float(cfg["w_base"]))
            w_triad = float(cfg["w_triad"])
            w_dean = float(cfg["w_dean"])
            norm_sum = w_base + w_triad + w_dean
            if norm_sum > 0:
                w_base, w_triad, w_dean = w_base / norm_sum, w_triad / norm_sum, w_dean / norm_sum

            dean_indices = [name_to_idx[d] for d in DEAN_TO_CHAIR_GRAPH.get(cname, []) if d in name_to_idx]
            dean_sig = p_base[:, dean_indices].mean(axis=1) if dean_indices else p_base[:, j]
            triad_sig = 0.55 * p_opp[:, j] + 0.45 * p_avoid[:, j]
            in_abstain = (clusters[:, j] > 0).astype(np.float32)

            adj = w_base * p_base[:, j] + w_triad * triad_sig + w_dean * dean_sig
            out[:, j] = in_abstain * adj + (1.0 - in_abstain) * (0.95 * p_base[:, j] + 0.05 * adj)

        return np.clip(out, 1e-4, 1.0 - 1e-4), clusters

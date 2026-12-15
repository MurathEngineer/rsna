"""IRIS S05 · Calibration, V56 MATOZ & XAI Safety Sector (XAI & Klinik Güvenlik Ekibi).

Sorumluluklar:
- OOF Sıcaklık Kalibrasyonu (Log-Loss düşürme, Gold58 sıfır sızıntı)
- V56 Monotonik Danışman Koruma Kuralı (w_base >= 0.82):
  arXiv:2610.40708 bulgusuyla uyumlu olarak komşuluk düzeltmesi baz CV modelini asla ezemez.
- İnsan-Döngüde "Kırmızı Düğme" Triyaj (Doç. Dr. Ali Furkan Kamanlı prensibi)
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from ..config import CHAIR_PATHOLOGIES, DEAN_TO_CHAIR_GRAPH, TARGET_COLS


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    return np.log(pc / (1.0 - pc))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def calibrate_temperature_oof(
    oof_probs: np.ndarray,
    y_true: np.ndarray,
    k_grid: Tuple[float, ...] = (0.50, 0.60, 0.65, 0.70, 0.77, 0.85, 0.92, 1.00),
) -> Tuple[float, np.ndarray]:
    """OOF üzerinde en düşük BCE Log-Loss veren sıcaklık katsayısı k'yı seçer."""
    logits = _logit(oof_probs)
    y = np.asarray(y_true, dtype=np.float64)
    best_k = 1.0
    best_loss = float("inf")
    for k in k_grid:
        p = np.clip(_sigmoid(k * logits), 1e-6, 1.0 - 1e-6)
        loss = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        if loss < best_loss:
            best_loss = loss
            best_k = float(k)
    return best_k, _sigmoid(best_k * logits).astype(np.float32)


def apply_v56_monotonic_advisor(
    probs: Dict[str, float],
    w_base: float = 0.88,
) -> Dict[str, float]:
    """V56 MATOZ Monotonik Koruma: w_base >= 0.82 zorunludur; baz CV asla ezilmez."""
    w = max(0.82, min(1.0, float(w_base)))
    out = dict(probs)
    for chair in CHAIR_PATHOLOGIES:
        if chair not in probs:
            continue
        deans = [d for d in DEAN_TO_CHAIR_GRAPH.get(chair, []) if d in probs]
        if not deans:
            continue
        dean_signal = float(np.mean([probs[d] for d in deans]))
        base_p = float(probs[chair])
        out[chair] = round(w * base_p + (1.0 - w) * dean_signal, 4)
    return out


def clinical_red_button_triage(
    probs: Dict[str, float],
    abstention_low: float = 0.38,
    abstention_high: float = 0.62,
) -> Dict[str, object]:
    """BMM 517 Kırmızı Düğme protokolü: kritik akut bulgu veya çekimserlik bandı triyajı."""
    critical_targets = ("ACL", "Fracture", "MCL")
    high_risk = [c for c in TARGET_COLS if float(probs.get(c, 0.0)) >= 0.62]
    abstention = [c for c in TARGET_COLS if abstention_low <= float(probs.get(c, 0.0)) <= abstention_high]
    critical_alert = any(float(probs.get(c, 0.0)) >= 0.50 for c in critical_targets)

    if critical_alert:
        level = "K4_ACIL_RADYOLOG_ONAYI_GEREKLI"
    elif high_risk:
        level = "K2_ONCELIKLI_RADYOLOJI"
    elif abstention:
        level = "K1_SINIR_BELIRSIZLIGI"
    else:
        level = "K0_DUSUK_RISK_RUTIN"

    return {
        "triage_level": level,
        "red_button_active": bool(critical_alert or len(abstention) >= 3),
        "high_risk_findings": high_risk,
        "abstention_band_findings": abstention,
    }

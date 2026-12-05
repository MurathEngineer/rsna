"""Ajan 1: Kanıt-Öncelikli Çok Dilli Radyoloji Rapor Etiketleme & Trained Guide Ajanı.

RSNA 2026 1. Sıra (Team Kangaroo) prensibinden uyarlanmıştır:
- Önce kanıt (`report_evidence`), sonra kalibre olasılık (`present_probability`).
- 6 dil (EN, ES, DE, FR, PT, TR) + olumsuzlama koruması (Negation Guard).
- Gold58 üzerinde sızıntısız 5-Fold OOF TF-IDF + Ridge "Trained Guide" kalibrasyonu.
- Opsiyonel LLM bağlantısı (`OPENAI_API_KEY` veya `OLLAMA_HOST` varsa otomatik zenginleştirme).
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from ..config import TARGET_COLS
from ..cv.cross_validation import compute_clinical_metrics, multilabel_stratified_study_kfold

# 6 dilli klinik patoloji sözlüğü (V52 mirası + genişletilmiş Türkçe/İspanyolca/Almanca/Fransızca)
PATHOLOGY_PATTERNS: Dict[str, List[str]] = {
    "ACL": [
        r"\bacl\b", r"anterior cruciate", r"ligamento cruzado anterior", r"\blca\b",
        r"vorderes kreuzband", r"\bvkb\b", r"ön çapraz bağ", r"on capraz bag",
    ],
    "MCL": [
        r"\bmcl\b", r"medial collateral", r"ligamento colateral medial", r"\blcm\b",
        r"innenband", r"iç yan bağ", r"ic yan bag", r"ligamento colateral interno",
    ],
    "Medial Meniscus": [
        r"medial menisc", r"menisco interno", r"menisco medial", r"innenmenisk",
        r"ménisque interne", r"ménisque médial", r"medial menisküs", r"medial meniskus",
    ],
    "Lateral Meniscus": [
        r"lateral menisc", r"menisco externo", r"menisco lateral", r"außenmenisk",
        r"aussenmenisk", r"ménisque externe", r"ménisque latéral", r"lateral menisk",
    ],
    "Medial OA": [
        r"medial.{0,28}(osteoarthr|arthro|chondromalacia|cartilage loss|gonarthr|artrosis|arthrose)",
        r"(artrosis|arthrose|gonarthr|osteoarthr).{0,28}(medial|interno|femorotibial medial)",
        r"medial kompartman.{0,20}(dejener|artroz|kıkırdak)",
    ],
    "Lateral OA": [
        r"lateral.{0,28}(osteoarthr|arthro|chondromalacia|cartilage loss|gonarthr|artrosis|arthrose)",
        r"(artrosis|arthrose|gonarthr|osteoarthr).{0,28}(lateral|externo|femorotibial lateral)",
        r"lateral kompartman.{0,20}(dejener|artroz|kıkırdak)",
    ],
    "PF OA": [
        r"patellofemoral.{0,25}(arthro|osteoarthr|chondr|artrosis|arthrose|dejener)",
        r"retropatellar.{0,25}(chondr|arthro|cartilage)",
        r"chondromalacia patellae", r"condromalacia rotuliana", r"patellofemoral",
    ],
    "Effusion": [
        r"effusion", r"derrame", r"gelenkerguss", r"erguss", r"épanchement",
        r"epanchement", r"efüzyon", r"efuzyon", r"eklem içi sıvı artışı", r"sıvı artışı",
    ],
    "Synovitis": [
        r"synovitis", r"sinovitis", r"synovial thickening", r"synovial hypertrophy",
        r"synoviale", r"sinovit", r"sinovyal kalınlaşma",
    ],
    "Baker's": [
        r"baker'?s?\s*cyst", r"quiste de baker", r"baker-?zyste", r"kyste poplité",
        r"kyste de baker", r"popliteal cyst", r"baker kisti", r"popliteal kist",
    ],
    "Contusion": [
        r"contusion", r"bone bruise", r"marrow edema", r"bone marrow oedema",
        r"edema óseo", r"edema oseo", r"knochenmarködem", r"oedème osseux",
        r"kemik iliği ödemi", r"kontüzyon", r"kontuzyon",
    ],
    "Fracture": [
        r"fracture", r"fractura", r"fraktur", r"avulsion", r"impaction fracture",
        r"kırık", r"kirik", r"fraktür", r"fissür", r"subkondral kırık",
    ],
}

POSITIVE_ACTION_WORDS = re.compile(
    r"\b(tear|torn|ruptur\w*|rotura|riss|déchirure|yırtık|yirtik|sprain|lesion|lesión|injury|"
    r"edema|ödem|derrame|effusion|cyst|quiste|zyste|kist|fractur\w*|kırık|arthro\w*|artrosis|"
    r"chondromalacia|condromalacia|synovitis|sinovit|degenerat\w*|abnormal|high grade|complete|partial)\b",
    re.I,
)

NEGATION_WORDS = re.compile(
    r"\b(no\s+|without\s+|no evidence|normal|intact|unremarkable|preserved|negative|absent|"
    r"sin\s+|normalidad|íntegro|integro|conservado|kein\w*|unauffällig|regelrecht|intakt|"
    r"sans\s+|normal\w*|intact\w*|normal sınırlarda|izlenmedi|saptanmadı|yoktur|intakt)\b",
    re.I,
)


CONTRAST_WORDS = re.compile(r"\b(but|however|although|except|ancak|fakat|pero|jedoch|mais)\b", re.I)


def _split_clauses(text: str) -> List[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    parts = re.split(r"[\.\n;!?]+", text)
    return [p.strip() for p in parts if len(p.strip()) >= 4]


@dataclass
class RadiologyLabelingAgent:
    """Kanıt-öncelikli 6-dilli Radyoloji Rapor Etiketleme ve Trained Guide Ajanı."""

    seed: int = 42
    llm_model: Optional[str] = field(default_factory=lambda: os.environ.get("RSNA_LLM_MODEL"))
    vectorizer: Optional[TfidfVectorizer] = None
    ridge_models: Dict[str, Ridge] = field(default_factory=dict)
    trained_guide_gold_auc: Optional[float] = None
    is_fitted: bool = False

    def inspect_report_evidence(self, report_text: str) -> Dict[str, Dict[str, Any]]:
        """Tek bir radyoloji raporunu AGENTS.md şemasında kanıt-öncelikli olarak ayrıştırır."""
        clauses = _split_clauses(report_text)
        findings: Dict[str, Dict[str, Any]] = {}

        for cname in TARGET_COLS:
            pats = [re.compile(p, re.I) for p in PATHOLOGY_PATTERNS[cname]]
            pos_ev: List[str] = []
            neg_ev: List[str] = []

            for cl in clauses:
                if any(p.search(cl) for p in pats):
                    has_neg = bool(NEGATION_WORDS.search(cl))
                    has_pos = bool(POSITIVE_ACTION_WORDS.search(cl))
                    # Effusion/Baker's/Synovitis/Contusion/Fracture tek başına isimle de pozitif olabilir
                    direct_finding = cname in {"Effusion", "Baker's", "Synovitis", "Contusion", "Fracture", "PF OA"}
                    has_contrast = bool(CONTRAST_WORDS.search(cl))
                    if has_neg and not (has_contrast and has_pos):
                        neg_ev.append(cl[:160])
                    elif has_pos or direct_finding:
                        pos_ev.append(cl[:160])
                    else:
                        # Şüpheli/belirsiz anım
                        pos_ev.append(cl[:160])

            if pos_ev and not neg_ev:
                prob = min(0.95, 0.78 + 0.06 * len(pos_ev))
                tier = "HIGH"
            elif pos_ev and neg_ev:
                prob = 0.55
                tier = "UNCERTAIN_CONFLICT"
            elif neg_ev:
                prob = 0.06
                tier = "HIGH_NEGATIVE"
            else:
                prob = 0.12
                tier = "IMPLICIT_NEGATIVE"

            findings[cname] = {
                "report_evidence": pos_ev[:3] if pos_ev else neg_ev[:2],
                "negation_triggered": bool(neg_ev and not pos_ev),
                "present_probability": round(float(prob), 4),
                "confidence_tier": tier,
            }

        # Opsiyonel LLM zenginleştirme (OPENAI_API_KEY veya yerel OLLAMA_HOST tanımlıysa)
        llm_override = self._try_optional_llm_refinement(report_text)
        if llm_override:
            for cname in TARGET_COLS:
                if cname in llm_override and isinstance(llm_override[cname], dict):
                    p_llm = float(llm_override[cname].get("present_probability", findings[cname]["present_probability"]))
                    findings[cname]["present_probability"] = round(
                        0.5 * findings[cname]["present_probability"] + 0.5 * float(np.clip(p_llm, 0.01, 0.99)), 4
                    )
                    findings[cname]["llm_verified"] = True

        return findings

    def _try_optional_llm_refinement(self, report_text: str) -> Optional[Dict[str, Any]]:
        """Yerel Ollama veya OpenAI uyumlu uç nokta tanımlıysa yapılandırılmış JSON çıkarımı dener."""
        ollama_host = os.environ.get("OLLAMA_HOST")
        if not ollama_host or not self.llm_model or not report_text.strip():
            return None
        try:
            prompt = (
                "Extract JSON probabilities (0..1) for the 12 knee MRI findings "
                f"{TARGET_COLS} from this radiology report. Return ONLY valid JSON.\nReport: {report_text[:1500]}"
            )
            payload = json.dumps({"model": self.llm_model, "prompt": prompt, "stream": False}).encode("utf-8")
            req = urllib.request.Request(
                f"{ollama_host.rstrip('/')}/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                txt = body.get("response", "")
                start, end = txt.find("{"), txt.rfind("}") + 1
                if start >= 0 and end > start:
                    return json.loads(txt[start:end])
        except Exception:
            return None
        return None

    def extract_rule_matrix(self, reports: List[str]) -> np.ndarray:
        """Tüm raporlar için kural-tabanlı olasılık matrisi (N, 12) üretir."""
        n = len(reports)
        mat = np.zeros((n, len(TARGET_COLS)), dtype=np.float32)
        for i, txt in enumerate(reports):
            f = self.inspect_report_evidence(txt if isinstance(txt, str) else "")
            for j, cname in enumerate(TARGET_COLS):
                mat[i, j] = f[cname]["present_probability"]
        return mat

    def fit_trained_guide_oof(
        self,
        reports: List[str],
        y_gold: np.ndarray,
        gold_mask: np.ndarray,
        n_splits: int = 5,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """RSNA 1. Sıra 'Trained Guide' prensibi: 58 Gold vaka üzerinde 5-Fold OOF metin kalibrasyonu.

        - Tüm 4.407 rapor için önce 6-dilli kanıt-öncelikli kural matrisi çıkarılır.
        - TF-IDF (word + char_wb n-gram) + Ridge, 58 Gold vaka üzerinde katı 5-Fold OOF ile eğitilir.
        - Zayıf etiketli 4.349 vaka için kalibre edilmiş yumuşak etiketler (soft labels) üretilir.
        """
        clean_reports = [r if isinstance(r, str) else "" for r in reports]
        rule_probs = self.extract_rule_matrix(clean_reports)

        self.vectorizer = TfidfVectorizer(
            max_features=3500,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2,
        )
        X_txt = self.vectorizer.fit_transform(clean_reports)

        gold_idx = np.where(gold_mask)[0]
        weak_idx = np.where(~gold_mask)[0]
        n_cls = len(TARGET_COLS)

        oof_gold_txt = np.copy(rule_probs[gold_idx])
        weak_txt_preds = np.zeros((len(weak_idx), n_cls), dtype=np.float32)

        if len(gold_idx) >= n_splits:
            g_folds = multilabel_stratified_study_kfold(
                y_gold[gold_idx].astype(np.int32), n_splits=n_splits, seed=self.seed
            )
            for j, cname in enumerate(TARGET_COLS):
                for f in range(n_splits):
                    tr_g = gold_idx[g_folds != f]
                    va_g = gold_idx[g_folds == f]
                    va_pos = np.where(g_folds == f)[0]
                    reg = Ridge(alpha=2.5)
                    reg.fit(X_txt[tr_g], y_gold[tr_g, j])
                    p_va = np.clip(reg.predict(X_txt[va_g]), 0.02, 0.98)
                    oof_gold_txt[va_pos, j] = 0.55 * rule_probs[va_g, j] + 0.45 * p_va
                    if len(weak_idx) > 0:
                        weak_txt_preds[:, j] += np.clip(reg.predict(X_txt[weak_idx]), 0.02, 0.98) / float(n_splits)

                # Canlı API/Rapor ajanı çıkarımı için tüm Gold üzerinde final Ridge kilitle
                full_reg = Ridge(alpha=2.5).fit(X_txt[gold_idx], y_gold[gold_idx, j])
                self.ridge_models[cname] = full_reg

        calibrated = np.copy(rule_probs)
        calibrated[gold_idx] = oof_gold_txt
        if len(weak_idx) > 0:
            calibrated[weak_idx] = 0.62 * rule_probs[weak_idx] + 0.38 * weak_txt_preds
        calibrated = np.clip(calibrated, 0.02, 0.98).astype(np.float32)

        rule_metrics = compute_clinical_metrics(y_gold[gold_idx], rule_probs[gold_idx]) if len(gold_idx) else {}
        guide_metrics = compute_clinical_metrics(y_gold[gold_idx], oof_gold_txt) if len(gold_idx) else {}
        self.trained_guide_gold_auc = guide_metrics.get("macro_roc_auc")
        self.is_fitted = True

        summary = {
            "total_reports_processed": len(clean_reports),
            "gold_studies": int(len(gold_idx)),
            "weak_studies_labeled": int(len(weak_idx)),
            "rule_only_gold_auc": rule_metrics.get("macro_roc_auc"),
            "trained_guide_oof_gold_auc": guide_metrics.get("macro_roc_auc"),
            "trained_guide_oof_log_loss": guide_metrics.get("mean_log_loss"),
            "trained_guide_confident_errors": guide_metrics.get("confident_errors"),
            "per_class_gold_auc": {
                k: v["roc_auc"] for k, v in guide_metrics.get("per_class", {}).items()
            },
        }
        return calibrated, summary

    def analyze_single_report(self, report_text: str) -> Dict[str, Any]:
        """Deploy API için tek radyoloji raporunu kanıt + kalibre olasılıkla analiz eder."""
        findings = self.inspect_report_evidence(report_text)
        if self.is_fitted and self.vectorizer is not None:
            vec = self.vectorizer.transform([report_text or ""])
            for cname, reg in self.ridge_models.items():
                p_reg = float(np.clip(reg.predict(vec)[0], 0.02, 0.98))
                p_rule = findings[cname]["present_probability"]
                findings[cname]["present_probability"] = round(0.62 * p_rule + 0.38 * p_reg, 4)
                findings[cname]["calibrated_by_trained_guide"] = True

        positive_flags = [c for c, d in findings.items() if d["present_probability"] >= 0.5]
        return {
            "agent": "RadiologyLabelingAgent (AGENTS.md Evidence-First)",
            "positive_findings": positive_flags,
            "findings": findings,
        }

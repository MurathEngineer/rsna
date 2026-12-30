"""Sızıntısız (Leak-Free) Çok Etiketli Çalışma-Bazlı 5-Katlı Çapraz Doğrulama (K-Fold CV) Motoru.

Doç. Dr. Ali Furkan Kamanlı (BMM 517) + RSNA 1. Sıra Prensipleri:
1. Çalışma / Hasta Bazlı İzolasyon: Aynı StudyInstanceUID asla hem train hem val'de olmaz.
   Hasta kimliği biliniyorsa `group_ids` ile verilir; aynı hastanın tüm çalışmaları tek katmanda kalır.
2. Çok Etiketli İteratif Tabakalama (Multilabel Stratified K-Fold): Nadir sınıflar (Fracture, Synovitis)
   tüm 5 katmana dengeli dağıtılır.
3. Sınıf Dengesizliği Klinik Metrikleri: Accuracy yerine Macro ROC-AUC, Per-Class ROC-AUC,
   Macro-F1, Macro-Recall (Duyarlılık), Precision, Log-Loss ve Confident Error Count.
4. Sızıntısız Out-Of-Fold (OOF) Kalibrasyon: Temperature Scaling (`p' = σ(k · logit p)`) ve
   V56 MATOZ Danışman Hakemi yalnızca fold eğitim verisiyle fit edilip OOF üzerinde ölçülür.
5. Erken Durdurma: En iyi epoch, puanlanan katmanda değil eğitim katmanından ayrılan iç doğrulamada seçilir.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from ..config import TARGET_COLS, W13Config
from ..observability import InstitutionalSectorMemory, SingleLineOperationalTree
from .backbones import DualCoreClassifierHead, FocalBCELoss
from .matoz_advisor import MatozAdvisorReferee

INNER_SPLITS = 7  # erken durdurma için eğitim katmanının ~%15'i


def multilabel_stratified_study_kfold(
    y_binary: np.ndarray, n_splits: int = 5, seed: int = 42
) -> np.ndarray:
    """Harici kütüphane gerektirmeyen deterministik İteratif Çok-Etiketli Tabakalı K-Fold.

    Her çalışmayı, en nadir pozitif sınıftan başlayarak mevcut fold kapasitesini ve
    sınıf dengesini en iyi koruyan katmana atar.
    """
    n_samples, n_labels = y_binary.shape
    rng = np.random.default_rng(seed)
    folds = np.full(n_samples, -1, dtype=np.int32)

    desired_total = np.full(n_splits, n_samples / float(n_splits), dtype=np.float64)
    label_counts = y_binary.sum(axis=0).astype(np.float64)
    desired_label = np.outer(np.ones(n_splits) / float(n_splits), label_counts)

    unassigned = set(range(n_samples))
    while unassigned:
        # Kalanlar arasında en az pozitif örneğe sahip etiketi seç
        rem_idx = np.array(sorted(unassigned), dtype=np.int64)
        rem_counts = y_binary[rem_idx].sum(axis=0)
        pos_labels = np.where(rem_counts > 0)[0]

        if len(pos_labels) == 0:
            # Hiç pozitif etiketi olmayan (tamamen normal) vakaları dengeli dağıt
            rng.shuffle(rem_idx)
            for idx in rem_idx:
                best_f = int(np.argmax(desired_total))
                folds[idx] = best_f
                desired_total[best_f] -= 1.0
                unassigned.remove(int(idx))
            break

        rarest_count = rem_counts[pos_labels].min()
        cand_labels = pos_labels[rem_counts[pos_labels] == rarest_count]
        chosen_label = int(rng.choice(cand_labels))

        matching = rem_idx[y_binary[rem_idx, chosen_label] > 0]
        rng.shuffle(matching)
        for idx in matching:
            col = desired_label[:, chosen_label]
            max_need = col.max()
            cand_folds = np.where(np.isclose(col, max_need, atol=1e-9))[0]
            if len(cand_folds) > 1:
                tot_need = desired_total[cand_folds]
                cand_folds = cand_folds[np.isclose(tot_need, tot_need.max(), atol=1e-9)]
            best_f = int(rng.choice(cand_folds))

            folds[idx] = best_f
            desired_total[best_f] -= 1.0
            desired_label[best_f] -= y_binary[idx]
            unassigned.remove(int(idx))

    return folds


def grouped_multilabel_folds(
    y_binary: np.ndarray, group_ids: Sequence[Any], n_splits: int = 5, seed: int = 42
) -> np.ndarray:
    """Tabakalamayı satır yerine grup (hasta) düzeyinde yapar; bir grup asla iki katmana bölünmez.

    Her satır kendi grubuysa sonuç `multilabel_stratified_study_kfold` ile birebir aynıdır.
    """
    _, first, inv = np.unique(np.asarray(group_ids, dtype=str), return_index=True, return_inverse=True)
    rank = np.empty(len(first), dtype=np.int64)
    rank[np.argsort(first)] = np.arange(len(first))  # gruplar ilk görülme sırasında
    g = rank[inv]
    y_group = np.zeros((len(first), y_binary.shape[1]), dtype=y_binary.dtype)
    np.maximum.at(y_group, g, y_binary)
    return multilabel_stratified_study_kfold(y_group, n_splits=n_splits, seed=seed)[g]


def verify_zero_study_leakage(
    study_uids: Sequence[str], folds: np.ndarray, group_ids: Optional[Sequence[Any]] = None
) -> Dict[str, Any]:
    """Her fold'da eğitim ve doğrulama arasında 0 ortak çalışma (ve verildiyse 0 ortak hasta) olduğunu kanıtlar."""
    uids = np.asarray(study_uids)
    groups = None if group_ids is None else np.asarray(group_ids, dtype=str)
    group_overlaps = 0
    n_splits = int(folds.max()) + 1
    overlaps = 0
    fold_sizes = []
    for f in range(n_splits):
        val_set = set(uids[folds == f].tolist())
        tr_set = set(uids[folds != f].tolist())
        overlaps += len(val_set & tr_set)
        fold_sizes.append(len(val_set))
        if groups is not None:
            group_overlaps += len(set(groups[folds == f].tolist()) & set(groups[folds != f].tolist()))
    return {
        "leakage_free": overlaps == 0 and group_overlaps == 0,
        "overlapping_studies": overlaps,
        "overlapping_groups": group_overlaps if groups is not None else None,
        "isolation_level": "study" if groups is None else "group",
        "n_folds": n_splits,
        "fold_sizes": fold_sizes,
    }


def compute_clinical_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> Dict[str, Any]:
    """Klinik olarak geçerli çok-etiketli metrikler (Accuracy yerine Macro AUC, F1, Recall, LogLoss)."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    y_pred = (y_prob >= threshold).astype(np.int32)

    per_class: Dict[str, Dict[str, float]] = {}
    aucs, f1s, recalls, precs, losses = [], [], [], [], []
    confident_errors = 0

    for j, cname in enumerate(TARGET_COLS):
        yt = y_true[:, j]
        yp = y_prob[:, j]
        yh = y_pred[:, j]
        has_both = len(np.unique(yt)) >= 2

        auc = float(roc_auc_score(yt, yp)) if has_both else float("nan")
        ll = float(log_loss(yt, yp, labels=[0, 1]))
        f1 = float(f1_score(yt, yh, zero_division=0))
        rec = float(recall_score(yt, yh, zero_division=0))
        prec = float(precision_score(yt, yh, zero_division=0))
        ce = int(np.sum(np.abs(yp - yt) > 0.7))
        confident_errors += ce

        if not np.isnan(auc):
            aucs.append(auc)
        f1s.append(f1)
        recalls.append(rec)
        precs.append(prec)
        losses.append(ll)

        per_class[cname] = {
            "roc_auc": round(auc, 4) if not np.isnan(auc) else None,
            "f1": round(f1, 4),
            "recall": round(rec, 4),
            "precision": round(prec, 4),
            "log_loss": round(ll, 4),
            "positives": int(yt.sum()),
            "confident_errors": ce,
        }

    return {
        "macro_roc_auc": round(float(np.mean(aucs)) if aucs else 0.5, 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "macro_recall": round(float(np.mean(recalls)), 4),
        "macro_precision": round(float(np.mean(precs)), 4),
        "mean_log_loss": round(float(np.mean(losses)), 4),
        "confident_errors": int(confident_errors),
        "per_class": per_class,
    }


class TemperatureCalibrator:
    """RSNA 1. Sıra Sıcaklık Kalibrasyonu: p' = σ(k · logit(p) + b) — aşırı özgüveni törpüler."""

    def __init__(self) -> None:
        self.k = 1.0
        self.b = 0.0

    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> "TemperatureCalibrator":
        z = logit(np.clip(probs, 1e-4, 1.0 - 1e-4)).ravel()
        y = y_true.astype(np.float64).ravel()

        def nll(params: np.ndarray) -> float:
            k, b = params
            p = np.clip(expit(k * z + b), 1e-6, 1.0 - 1e-6)
            return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

        res = minimize(nll, x0=np.array([0.85, 0.0]), bounds=[(0.25, 2.5), (-1.5, 1.5)], method="L-BFGS-B")
        if res.success:
            self.k = float(res.x[0])
            self.b = float(res.x[1])
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        z = logit(np.clip(probs, 1e-4, 1.0 - 1e-4))
        return expit(self.k * z + self.b).astype(np.float32)


def _train_dualcore_fold(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    W_tr: np.ndarray,
    X_val: np.ndarray,
    groups_tr: Optional[np.ndarray] = None,
    seed: int = 42,
    epochs: int = 28,
    lr: float = 2e-3,
    weight_decay: float = 2e-2,
) -> Tuple[DualCoreClassifierHead, np.ndarray, np.ndarray, np.ndarray]:
    """DualCore (FP32 + BitLinear158) başlığını AdamW + CosineAnnealing + EarlyStopping ile eğitir.

    Epoch seçimi `X_tr` içinden ayrılan ~%15'lik iç doğrulamayla yapılır; `X_val` yalnızca tahmin
    içindir ve etiketleri buraya hiç verilmez. İç bölme için veri çok azsa tüm epoch'lar koşulur.
    """
    groups = np.arange(len(X_tr)) if groups_tr is None else np.asarray(groups_tr)
    inner = np.zeros(len(X_tr), dtype=bool)
    if len(np.unique(groups)) >= 4 * INNER_SPLITS:
        inner = grouped_multilabel_folds((Y_tr >= 0.5).astype(np.int32), groups, INNER_SPLITS, seed) == 0
    X_stop, Y_stop, W_stop = X_tr[inner], Y_tr[inner], W_tr[inner]
    X_tr, Y_tr, W_tr = X_tr[~inner], Y_tr[~inner], W_tr[~inner]
    torch.manual_seed(seed)
    device = torch.device("cpu")  # 8 GB RAM + eski NVIDIA sürücüsü için kararlı CPU (hızlı tablo/embedding)
    model = DualCoreClassifierHead(in_dim=X_tr.shape[1], num_classes=Y_tr.shape[1], hidden=128, dropout=0.25).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    xt = torch.from_numpy(X_tr.astype(np.float32)).to(device)
    yt = torch.from_numpy(Y_tr.astype(np.float32)).to(device)
    wt = torch.from_numpy(W_tr.astype(np.float32)).unsqueeze(1).to(device)
    xv = torch.from_numpy(X_val.astype(np.float32)).to(device)
    xs = torch.from_numpy(X_stop.astype(np.float32)).to(device)
    ys = torch.from_numpy(Y_stop.astype(np.float32)).to(device)
    ws = torch.from_numpy(W_stop.astype(np.float32)).unsqueeze(1).to(device)

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    patience, bad_epochs = 6, 0
    bs = 128

    for _ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xt))
        for start in range(0, len(xt), bs):
            idx = perm[start : start + bs]
            optimizer.zero_grad(set_to_none=True)
            out = model(xt[idx])
            bce = nn.functional.binary_cross_entropy_with_logits(out["logits"], yt[idx], reduction="none")
            loss = (bce * wt[idx]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()
        if not inner.any():
            continue

        model.eval()
        with torch.no_grad():
            s_bce = nn.functional.binary_cross_entropy_with_logits(model(xs)["logits"], ys, reduction="none")
            v_loss = float((s_bce * ws).mean().item())
        if v_loss < best_loss - 1e-4:
            best_loss = v_loss
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if inner.any():
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        v_out = model(xv)
        p_fused = torch.sigmoid(v_out["logits"]).cpu().numpy()
        p_fp32 = torch.sigmoid(v_out["fp32_logits"]).cpu().numpy()
        p_tern = torch.sigmoid(v_out["ternary_logits"]).cpu().numpy()
    return model, p_fused, p_fp32, p_tern


@dataclass
class CVRunArtifact:
    oof_probs_base: np.ndarray
    oof_probs_advisor: np.ndarray
    oof_clusters: np.ndarray
    test_probs: np.ndarray
    test_clusters: np.ndarray
    gold_metrics_base: Dict[str, Any]
    gold_metrics_advisor: Dict[str, Any]
    weak_metrics_advisor: Dict[str, Any]
    leakage_audit: Dict[str, Any]
    fold_models: List[Dict[str, Any]]
    temperature: Tuple[float, float]


class LeakFreeCVEngine:
    """Sızıntısız 5-Katlı Çapraz Doğrulama + DualCore (FP32 & BitLinear158) + GBDT + V56 Advisor."""

    def __init__(
        self,
        cfg: W13Config,
        tree: Optional[SingleLineOperationalTree] = None,
        memory: Optional[InstitutionalSectorMemory] = None,
    ) -> None:
        self.cfg = cfg
        self.tree = tree or SingleLineOperationalTree()
        self.memory = memory

    def run_5fold_cv(
        self,
        study_uids: List[str],
        X_train: np.ndarray,
        Y_gold_targets: np.ndarray,
        Y_weak_soft: np.ndarray,
        gold_mask: np.ndarray,
        plane_coverage_tr: np.ndarray,
        X_test: np.ndarray,
        plane_coverage_te: np.ndarray,
        group_ids: Optional[Sequence[Any]] = None,
    ) -> CVRunArtifact:
        """Tüm eğitim ve kalibrasyonu katı fold izolasyonuyla yürütür.

        `group_ids`: satır başına hasta kimliği. Verilmezse izolasyon çalışma (study) düzeyindedir.
        """
        t_start = time.time()
        n_tr = len(study_uids)
        n_te = len(X_test)
        n_cls = len(TARGET_COLS)

        # 1) Gold ve Weak çalışmalar için ayrı ayrı İteratif Çok-Etiketli Tabakalı 5-Fold
        folds = np.full(n_tr, -1, dtype=np.int32)
        groups = np.asarray(study_uids if group_ids is None else group_ids, dtype=str)
        # Gold çalışması olan bir hastanın weak çalışmaları da o hastanın gold katmanına gider
        gold_group = np.isin(groups, groups[gold_mask])
        gold_idx = np.where(gold_group)[0]
        weak_idx = np.where(~gold_group)[0]

        if len(gold_idx):
            y_g = np.where(gold_mask[gold_idx, None], Y_gold_targets[gold_idx], 0).astype(np.int32)
            folds[gold_idx] = grouped_multilabel_folds(
                y_g, groups[gold_idx], n_splits=self.cfg.n_folds, seed=self.cfg.seed
            )

        if len(weak_idx):
            w_bin = (Y_weak_soft[weak_idx] >= 0.5).astype(np.int32)
            folds[weak_idx] = grouped_multilabel_folds(
                w_bin, groups[weak_idx], n_splits=self.cfg.n_folds, seed=self.cfg.seed + 7
            )

        leak_audit = verify_zero_study_leakage(study_uids, folds, group_ids)
        assert leak_audit["leakage_free"], f"VERİ SIZINTISI TESPİT EDİLDİ: {leak_audit}"
        self.tree.emit(
            "W2_CV_ENGINE",
            "LEAKAGE_GUARD",
            f"MULTILABEL_STRATIFIED_{self.cfg.n_folds}FOLD",
            cost_s=time.time() - t_start,
            status=f"LEAK_FREE=TRUE | folds={leak_audit['fold_sizes']}",
        )

        # Hedef matrisi: Gold vakalarda gerçek etiket, weak vakalarda ajan yumuşak etiketi
        Y_super = np.copy(Y_weak_soft).astype(np.float32)
        Y_super[gold_mask] = Y_gold_targets[gold_mask].astype(np.float32)

        oof_base = np.zeros((n_tr, n_cls), dtype=np.float32)
        oof_opp = np.zeros((n_tr, n_cls), dtype=np.float32)
        oof_avoid = np.zeros((n_tr, n_cls), dtype=np.float32)
        oof_advisor = np.zeros((n_tr, n_cls), dtype=np.float32)
        oof_clusters = np.zeros((n_tr, n_cls), dtype=np.int32)

        te_base_folds = np.zeros((self.cfg.n_folds, n_te, n_cls), dtype=np.float32)
        te_opp_folds = np.zeros((self.cfg.n_folds, n_te, n_cls), dtype=np.float32)
        te_avoid_folds = np.zeros((self.cfg.n_folds, n_te, n_cls), dtype=np.float32)
        te_adv_folds = np.zeros((self.cfg.n_folds, n_te, n_cls), dtype=np.float32)
        fold_models: List[Dict[str, Any]] = []

        for f in range(self.cfg.n_folds):
            f_t0 = time.time()
            val_m = folds == f
            tr_m = ~val_m

            # Sızıntısız ölçekleme: scaler SADECE eğitim katmanında fit edilir!
            scaler = StandardScaler()
            Xtr_s = scaler.fit_transform(X_train[tr_m]).astype(np.float32)
            Xva_s = scaler.transform(X_train[val_m]).astype(np.float32)
            Xte_s = scaler.transform(X_test).astype(np.float32)

            # ANNA Güven Müfredatı ağırlıkları: Gold 12x + emin weak örnekler yüksek ağırlık
            tr_gold = gold_mask[tr_m]
            conf = np.abs(Y_super[tr_m] - 0.5).mean(axis=1) * 2.0  # 0..1
            sample_w = np.where(tr_gold, float(self.cfg.gold_oversample), 0.35 + 0.65 * conf).astype(np.float32)

            # A) PyTorch DualCore (FP32 Ultra + 1.58-Bit Ternary)
            nn_head, p_va_nn, p_va_fp32, p_va_tern = _train_dualcore_fold(
                Xtr_s,
                Y_super[tr_m],
                sample_w,
                Xva_s,
                groups_tr=groups[tr_m],
                seed=self.cfg.seed + f * 17,
            )
            with torch.no_grad():
                te_out = nn_head(torch.from_numpy(Xte_s))
                p_te_nn = torch.sigmoid(te_out["logits"]).numpy()
                p_te_fp32 = torch.sigmoid(te_out["fp32_logits"]).numpy()
                p_te_tern = torch.sigmoid(te_out["ternary_logits"]).numpy()

            # B) Sınıf bazlı Linear (L2) + GBDT (HistGradientBoosting)
            p_va_lin = np.zeros((val_m.sum(), n_cls), dtype=np.float32)
            p_te_lin = np.zeros((n_te, n_cls), dtype=np.float32)
            p_va_gbdt = np.zeros((val_m.sum(), n_cls), dtype=np.float32)
            p_te_gbdt = np.zeros((n_te, n_cls), dtype=np.float32)

            lr_models = []
            gbdt_models = []
            for j in range(n_cls):
                yj_bin = (Y_super[tr_m, j] >= 0.5).astype(np.int32)
                if len(np.unique(yj_bin)) < 2:
                    const_p = float(Y_super[tr_m, j].mean())
                    p_va_lin[:, j] = const_p
                    p_te_lin[:, j] = const_p
                    p_va_gbdt[:, j] = const_p
                    p_te_gbdt[:, j] = const_p
                    lr_models.append(None)
                    gbdt_models.append(None)
                    continue

                clf_lr = LogisticRegression(C=0.4, max_iter=300, class_weight="balanced")
                clf_lr.fit(Xtr_s, yj_bin, sample_weight=sample_w)
                p_va_lin[:, j] = clf_lr.predict_proba(Xva_s)[:, 1]
                p_te_lin[:, j] = clf_lr.predict_proba(Xte_s)[:, 1]
                lr_models.append(clf_lr)

                clf_gb = ExtraTreesClassifier(
                    n_estimators=60, max_depth=6, min_samples_leaf=3, class_weight="balanced", random_state=self.cfg.seed + f, n_jobs=1
                )
                clf_gb.fit(Xtr_s, yj_bin, sample_weight=sample_w)
                p_va_gbdt[:, j] = clf_gb.predict_proba(Xva_s)[:, 1]
                p_te_gbdt[:, j] = clf_gb.predict_proba(Xte_s)[:, 1]
                gbdt_models.append(clf_gb)

            # Ensemble + Umut (Opportunity: yüksek duyarlılık) & Korku (Avoidance: konservatif)
            p_va_base = 0.45 * p_va_nn + 0.30 * p_va_gbdt + 0.25 * p_va_lin
            p_te_base = 0.45 * p_te_nn + 0.30 * p_te_gbdt + 0.25 * p_te_lin

            p_va_opp = np.maximum.reduce([p_va_fp32, p_va_lin, p_va_base])
            p_va_avoid = np.minimum.reduce([p_va_tern, p_va_gbdt, p_va_base])
            p_te_opp = np.maximum.reduce([p_te_fp32, p_te_lin, p_te_base])
            p_te_avoid = np.minimum.reduce([p_te_tern, p_te_gbdt, p_te_base])

            oof_base[val_m] = p_va_base
            oof_opp[val_m] = p_va_opp
            oof_avoid[val_m] = p_va_avoid
            te_base_folds[f] = p_te_base
            te_opp_folds[f] = p_te_opp
            te_avoid_folds[f] = p_te_avoid

            # Fold-içi eğitim tahminleri üzerinde sızıntısız V56 Danışman Hakem fiti
            with torch.no_grad():
                tr_out = nn_head(torch.from_numpy(Xtr_s))
                p_tr_nn = torch.sigmoid(tr_out["logits"]).numpy()
                p_tr_fp32 = torch.sigmoid(tr_out["fp32_logits"]).numpy()
                p_tr_tern = torch.sigmoid(tr_out["ternary_logits"]).numpy()
            advisor = MatozAdvisorReferee(
                min_base_weight=self.cfg.advisor_min_base_weight,
                abstention_low=self.cfg.abstention_low,
                abstention_high=self.cfg.abstention_high,
            )
            advisor.fit(
                p_tr_nn,
                p_tr_fp32,
                p_tr_tern,
                (Y_super[tr_m] >= 0.5).astype(np.int32),
                plane_coverage_tr[tr_m],
            )
            p_va_adv, va_cl = advisor.transform(p_va_base, p_va_opp, p_va_avoid, plane_coverage_tr[val_m])
            p_te_adv, _ = advisor.transform(p_te_base, p_te_opp, p_te_avoid, plane_coverage_te)

            oof_advisor[val_m] = p_va_adv
            oof_clusters[val_m] = va_cl
            te_adv_folds[f] = p_te_adv

            # Fold Gold & Weak skoru
            val_gold = val_m & gold_mask
            f_gold_auc = (
                compute_clinical_metrics(Y_gold_targets[val_gold], oof_advisor[val_gold])["macro_roc_auc"]
                if val_gold.sum() >= 4
                else float("nan")
            )
            f_weak_auc = compute_clinical_metrics((Y_weak_soft[val_m] >= 0.5).astype(int), p_va_adv)["macro_roc_auc"]
            self.tree.emit(
                "W2_CV_ENGINE",
                f"FOLD_{f + 1}_OF_{self.cfg.n_folds}",
                "DUALCORE_GBDT_ADVISOR",
                gold_auc=f_gold_auc,
                pseudo_auc=f_weak_auc,
                cost_s=time.time() - f_t0,
                status="OOF_LOCKED",
            )

            fold_models.append(
                {
                    "fold": f,
                    "scaler": scaler,
                    "nn_state": {k: v.cpu() for k, v in nn_head.state_dict().items()},
                    "in_dim": X_train.shape[1],
                    "advisor_weights": advisor.class_weights,
                }
            )

        # Sızıntısız OOF Sıcaklık Kalibrasyonu (Gold üzerinde nested OOF, testte ortalama k,b)
        oof_cal = np.copy(oof_advisor)
        ks, bs = [], []
        for f in range(self.cfg.n_folds):
            tr_g = (folds != f) & gold_mask
            va_m = folds == f
            if tr_g.sum() >= 10:
                cal = TemperatureCalibrator().fit(oof_advisor[tr_g], Y_gold_targets[tr_g])
                oof_cal[va_m] = cal.transform(oof_advisor[va_m])
                ks.append(cal.k)
                bs.append(cal.b)
        mean_k = float(np.mean(ks)) if ks else 1.0
        mean_b = float(np.mean(bs)) if bs else 0.0

        test_probs_raw = te_adv_folds.mean(axis=0)
        test_probs = expit(mean_k * logit(np.clip(test_probs_raw, 1e-4, 1.0 - 1e-4)) + mean_b).astype(np.float32)

        # Test çekimserlik kümeleri
        _, test_clusters = MatozAdvisorReferee(
            min_base_weight=self.cfg.advisor_min_base_weight
        ).transform(
            te_base_folds.mean(axis=0),
            te_opp_folds.mean(axis=0),
            te_avoid_folds.mean(axis=0),
            plane_coverage_te,
        )

        # Final OOF metrikler (Gold58 + tüm 4.407 çalışma)
        gold_base_m = (
            compute_clinical_metrics(Y_gold_targets[gold_mask], oof_base[gold_mask])
            if gold_mask.any()
            else {"macro_roc_auc": 0.5}
        )
        gold_adv_m = (
            compute_clinical_metrics(Y_gold_targets[gold_mask], oof_cal[gold_mask])
            if gold_mask.any()
            else {"macro_roc_auc": 0.5}
        )
        weak_adv_m = compute_clinical_metrics((Y_weak_soft[~gold_mask] >= 0.5).astype(int), oof_cal[~gold_mask])

        # V56 Monotonik koruma: Eğer Advisor+Cal Gold-AUC bazdan düşükse baz'a dön
        if gold_adv_m["macro_roc_auc"] < gold_base_m["macro_roc_auc"] - 1e-4:
            oof_cal = oof_base
            gold_adv_m = gold_base_m
            test_probs = te_base_folds.mean(axis=0)
            guard_note = "ROLLBACK_TO_BASE"
        else:
            guard_note = "ADVISOR_CONFIRMED"

        total_s = time.time() - t_start
        self.tree.emit(
            "W2_CV_ENGINE",
            "FINAL_OOF_VERDICT",
            guard_note,
            gold_auc=gold_adv_m["macro_roc_auc"],
            pseudo_auc=weak_adv_m["macro_roc_auc"],
            cost_s=total_s,
            status=f"Temp(k={mean_k:.2f},b={mean_b:.2f}) | MacroF1={gold_adv_m.get('macro_f1', 0):.4f}",
        )
        if self.memory is not None:
            self.memory.register(
                sector="W2_5FOLD_CV",
                elapsed_s=total_s,
                delta_auc=gold_adv_m["macro_roc_auc"] - gold_base_m["macro_roc_auc"],
                problem="V55 Gold58 overfitting & plain KFold imbalance",
                solution="MultilabelStratifiedStudyKFold + DualCore(FP32+BitLinear158) + V56 Advisor(w_base>=0.82)",
                result_txt=f"GoldAUC={gold_adv_m['macro_roc_auc']:.4f}, WeakAUC={weak_adv_m['macro_roc_auc']:.4f}",
                next_step="Deploy FastAPI + Grad-CAM + D: DICOM fine-tuning",
            )

        return CVRunArtifact(
            oof_probs_base=oof_base,
            oof_probs_advisor=oof_cal,
            oof_clusters=oof_clusters,
            test_probs=test_probs,
            test_clusters=test_clusters,
            gold_metrics_base=gold_base_m,
            gold_metrics_advisor=gold_adv_m,
            weak_metrics_advisor=weak_adv_m,
            leakage_audit=leak_audit,
            fold_models=fold_models,
            temperature=(round(mean_k, 4), round(mean_b, 4)),
        )

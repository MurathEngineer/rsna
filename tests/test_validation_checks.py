"""Bölme, erken durdurma ve Grad-CAM odak kontrolü testleri. Yalnızca sentetik veri kullanır."""

import inspect
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rsna_w13.config import TARGET_COLS, W13Config
from rsna_w13.cv import cross_validation as cv
from rsna_w13.cv.gradcam import GradCAMExplainer, center_focus_check


def test_one_row_per_group_keeps_the_old_folds():
    y = (np.random.default_rng(0).random((200, 12)) < 0.2).astype(np.int32)
    uids = [f"u{i * 7919 % 1000:04d}" for i in range(200)]
    assert (cv.grouped_multilabel_folds(y, uids, 5, 42) == cv.multilabel_stratified_study_kfold(y, 5, 42)).all()


def test_audit_catches_a_patient_in_two_folds():
    uids, patients, folds = ["s1", "s2", "s3", "s4"], ["p1", "p1", "p2", "p3"], np.array([0, 1, 0, 1])
    assert cv.verify_zero_study_leakage(uids, folds)["leakage_free"]
    audit = cv.verify_zero_study_leakage(uids, folds, patients)
    assert not audit["leakage_free"] and audit["overlapping_groups"] > 0


@pytest.mark.parametrize("with_patients", [False, True])
def test_full_cv_keeps_patients_together(tmp_path, with_patients):
    rng = np.random.default_rng(1)
    n, c = 240, len(TARGET_COLS)
    patients = np.array([f"p{i // 2}" for i in range(n)])
    y = (rng.random((n, c)) < 0.3).astype(np.float32)
    art = cv.LeakFreeCVEngine(W13Config()).run_5fold_cv(
        study_uids=[f"s{i}" for i in range(n)], X_train=rng.normal(size=(n, 10)).astype(np.float32),
        Y_gold_targets=y, Y_weak_soft=np.clip(y, 0.05, 0.95), gold_mask=np.arange(n) % 4 == 0,
        plane_coverage_tr=np.ones(n), X_test=rng.normal(size=(5, 10)).astype(np.float32),
        plane_coverage_te=np.ones(5), group_ids=patients if with_patients else None,
    )
    assert art.leakage_audit["leakage_free"]
    assert art.leakage_audit["isolation_level"] == ("group" if with_patients else "study")
    assert np.isfinite(art.oof_probs_advisor).all() and np.isfinite(art.test_probs).all()


def test_early_stopping_never_sees_the_scored_fold_labels():
    assert "Y_val" not in inspect.signature(cv._train_dualcore_fold).parameters


@pytest.mark.parametrize("n", [12, 120])
def test_head_trains_with_and_without_inner_split(n):
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(n, 6)), (rng.random((n, 12)) < 0.4).astype(np.float32)
    _, p, _, _ = cv._train_dualcore_fold(x, y, np.ones(n), x[:5], epochs=3)
    assert p.shape == (5, 12) and np.isfinite(p).all()


def test_focus_check_rejects_flat_edge_and_fallback_maps():
    yy, xx = np.mgrid[:224, :224] / 224
    blob = lambda cx, cy: np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 0.02)
    assert center_focus_check(np.ones((224, 224)))[1] == "WARNING_DIFFUSE_FOCUS"
    assert center_focus_check(blob(0.05, 0.05))[1] == "WARNING_EDGE_FOCUS"
    assert center_focus_check(blob(0.5, 0.5))[1] == "PASS"
    assert center_focus_check(blob(0.5, 0.5), has_positive_evidence=False)[1] == "WARNING_DIFFUSE_FOCUS"


def test_explainer_does_not_pass_a_map_without_positive_evidence():
    conv = torch.nn.Conv2d(3, 4, 3, padding=1)
    head = torch.nn.Linear(4, 1)
    torch.nn.init.constant_(head.weight, -1.0)
    model = torch.nn.Sequential(conv, torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), head)
    res = GradCAMExplainer(model, model[1]).explain(torch.rand(1, 3, 32, 32), np.zeros((32, 32, 3), np.uint8), 0, "ACL")
    assert res.sanity_status == "WARNING_DIFFUSE_FOCUS"

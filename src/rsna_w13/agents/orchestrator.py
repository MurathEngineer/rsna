"""Ajan 3: Otonom RSNA Workflow Orkestratör Ajanı (Veri -> Etiketleme -> 5-Fold CV -> XAI -> Deploy).

Tüm araçları sıralı ve denetimli biçimde çalıştırır, sızıntı ve monotonik koruma
kontrollerini doğrular, model kasasını (vault), CV raporunu ve Kaggle `submission.csv`
dosyasını üretir.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from ..config import TARGET_COLS, W13Config, get_system_resources
from ..cv.backbones import KneeCVHybridNet
from ..cv.cross_validation import LeakFreeCVEngine
from ..cv.gradcam import GradCAMExplainer
from ..data.dataset import (
    detect_gold_mask,
    extract_series_geometry_features,
    inspect_local_image_availability,
    load_competition_tables,
)
from ..data.preprocessing import (
    discover_study_slices,
    generate_synthetic_knee_mri,
    preprocess_mri_slice,
    read_medical_image,
)
from ..observability import InstitutionalSectorMemory, SingleLineOperationalTree
from .labeling_agent import RadiologyLabelingAgent
from .triage_agent import ClinicalTriageAgent


class RSNAWorkflowAgent:
    """Uçtan uca W13 CV + Ajan + Deploy boru hattını yöneten otonom orkestratör ajan."""

    def __init__(self, cfg: W13Config) -> None:
        self.cfg = cfg
        self.tree = SingleLineOperationalTree()
        self.memory = InstitutionalSectorMemory(cfg.output_dir / "w13_sector_memory.json")
        self.labeling_agent = RadiologyLabelingAgent(seed=cfg.seed)
        self.triage_agent = ClinicalTriageAgent(cfg.abstention_low, cfg.abstention_high)

    def _extract_cv_embeddings_if_available(
        self,
        uids: List[str],
        series_root: Path,
        cv_model: KneeCVHybridNet,
        cache_name: str,
        knee_side_map: Dict[str, str],
        max_studies_live: int = 350,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """Diskte gerçek DICOM/JPEG varsa Pretrained EfficientNet+CBAM özellik çıkarımı yapar ve D:'ye önbellekler."""
        n = len(uids)
        emb = np.zeros((n, 128), dtype=np.float32)
        has_img = np.zeros(n, dtype=bool)
        if not series_root.exists():
            return emb, has_img, 0

        cache_path = self.cfg.output_dir / f"w13_emb_{cache_name}_{self.cfg.backbone_name}_{max_studies_live}.npz"
        if cache_path.exists():
            try:
                z = np.load(cache_path, allow_pickle=False)
                if len(z["emb"]) == n and int(z["extracted"]) > 0:
                    return z["emb"].astype(np.float32), z["has_img"].astype(bool), int(z["extracted"])
            except Exception:
                pass

        cv_model.eval()
        extracted = 0
        for idx, uid in enumerate(uids):
            slices = discover_study_slices(series_root / uid, max_slices=4)
            if not slices:
                continue
            lat_hint = "L" if knee_side_map.get(uid, "").lower().startswith("l") else "R"
            vecs = []
            for sp in slices:
                try:
                    raw, meta = read_medical_image(sp)
                    lat = meta.get("laterality", "UNKNOWN")
                    if lat == "UNKNOWN" and uid in knee_side_map:
                        lat = lat_hint
                    _, chw, _ = preprocess_mri_slice(
                        raw,
                        image_size=self.cfg.image_size,
                        laterality=lat,
                        plane=meta.get("plane", "UNKNOWN"),
                    )
                    with torch.no_grad():
                        out = cv_model.forward_detailed(torch.from_numpy(chw).unsqueeze(0))
                        v = out["embedding"][0].cpu().numpy()
                        # 1280 -> 64 mean + 64 std kompakt çok-ölçekli temsil (8 GB RAM dostu)
                        v_blk = v.reshape(64, -1)
                        vecs.append(np.concatenate([v_blk.mean(axis=1), v_blk.std(axis=1)]))
                except Exception:
                    continue
            if vecs:
                # Kesitler arası ortalama + maksimum sinyal
                arr_v = np.stack(vecs, axis=0)
                emb[idx] = 0.65 * arr_v.mean(axis=0) + 0.35 * arr_v.max(axis=0)
                has_img[idx] = True
                extracted += 1
                if extracted % 50 == 0:
                    print(f"  [CV-EMB:{cache_name}] {extracted}/{max_studies_live} gerçek MR çalışması işlendi...", flush=True)
            if extracted >= max_studies_live:
                break

        if extracted > 0:
            np.savez_compressed(cache_path, emb=emb, has_img=has_img, extracted=np.array(extracted))
        return emb, has_img, extracted

    def run_full_pipeline(self, pretrained_backbone: bool = False, max_image_studies: int = 350) -> Dict[str, Any]:
        """Tüm W13 boru hattını otonom olarak çalıştırır ve doğrulama raporu döndürür."""
        t0 = time.time()
        hw = get_system_resources()
        self.tree.emit(
            "W1_ORCHESTRATOR",
            "BOOT",
            f"DATA={self.cfg.data_dir.name}",
            cost_s=0.01,
            status=f"RAM={hw.get('ram_used_pct')}% | D_Free={hw.get('disk_free_gb')}GB",
        )

        # Adım 1: Veri ve Görüntü Bütünlüğü Denetimi
        tables = load_competition_tables(self.cfg.data_dir)
        train_df = tables["train"]
        train_series = tables["train_series"]
        test_df = tables["test"]
        test_series = tables["test_series"]
        sample_sub = tables["sample_submission"]
        if train_df.empty:
            raise FileNotFoundError(f"train.csv bulunamadı: {self.cfg.data_dir}")

        img_audit = inspect_local_image_availability(self.cfg.data_dir, sample_limit=100)
        gold_mask = detect_gold_mask(train_df)
        train_uids = train_df["StudyInstanceUID"].astype(str).tolist()
        test_uids = (
            test_df["StudyInstanceUID"].astype(str).tolist()
            if not test_df.empty
            else sample_sub["StudyInstanceUID"].astype(str).tolist()
        )
        # Yarışma tablolarında hasta kimliği yoktur; eklenirse aynı hasta tek katmanda tutulur
        patient_ids: Optional[np.ndarray] = None
        if "PatientID" in train_df.columns and train_df["PatientID"].notna().all():
            patient_ids = train_df["PatientID"].astype(str).to_numpy()
        Y_gold = np.nan_to_num(train_df[TARGET_COLS].to_numpy(dtype=np.float32), nan=0.0)

        self.tree.emit(
            "W1_ORCHESTRATOR",
            "DATA_AUDIT",
            f"N_TR={len(train_df)}_GOLD={int(gold_mask.sum())}",
            cost_s=time.time() - t0,
            status=f"DICOM_READY={img_audit['train_studies_with_images']}/{img_audit['train_studies_checked']}",
        )

        # Adım 2: Ajan 1 — Kanıt-Öncelikli Radyoloji Rapor Etiketleme & Trained Guide OOF
        t_lbl = time.time()
        reports = train_df["Report"].fillna("").astype(str).tolist() if "Report" in train_df.columns else [""] * len(train_df)
        Y_weak_soft, labeling_summary = self.labeling_agent.fit_trained_guide_oof(
            reports=reports, y_gold=Y_gold, gold_mask=gold_mask, n_splits=self.cfg.n_folds
        )

        # RSNA 1. Sıra Ajan Etiketleri (D:\rsna-knee-abnormality-detection\agent_labels_1st_place) varsa zayıf eğitim vakalarını güçlendir
        agent_1st_dir = self.cfg.data_dir / "agent_labels_1st_place"
        astra_csv = agent_1st_dir / "labels_astra_trained_guide.csv"
        knee_side_csv = agent_1st_dir / "knee_side.csv"
        knee_side_map: Dict[str, str] = {}
        if knee_side_csv.exists():
            ks_df = pd.read_csv(knee_side_csv)
            knee_side_map = dict(zip(ks_df["StudyInstanceUID"].astype(str), ks_df["knee_side"].astype(str)))

        if astra_csv.exists():
            adf = pd.read_csv(astra_csv).set_index("StudyInstanceUID")
            aligned = adf.reindex(train_uids)[TARGET_COLS].to_numpy(dtype=np.float32)
            valid_rows = ~np.isnan(aligned).any(axis=1)
            blend_mask = (~gold_mask) & valid_rows
            Y_weak_soft[blend_mask] = (
                0.25 * Y_weak_soft[blend_mask] + 0.75 * np.clip(aligned[blend_mask], 0.01, 0.99)
            )
            labeling_summary["external_1st_place_agent_labels_used"] = True
            labeling_summary["external_agent_blended_weak_studies"] = int(blend_mask.sum())
            if (gold_mask & valid_rows).any():
                from ..cv.cross_validation import compute_clinical_metrics

                g_ext = compute_clinical_metrics(Y_gold[gold_mask & valid_rows], aligned[gold_mask & valid_rows])
                labeling_summary["external_1st_place_agent_gold_auc"] = g_ext["macro_roc_auc"]

        self.tree.emit(
            "W3_MULTI_AGENT",
            "LABELING_AGENT",
            "TRAINED_GUIDE_OOF",
            gold_auc=labeling_summary.get("trained_guide_oof_gold_auc"),
            cost_s=time.time() - t_lbl,
            status=(
                f"ConfErr={labeling_summary.get('trained_guide_confident_errors')} | "
                f"1stPlaceAgentAUC={labeling_summary.get('external_1st_place_agent_gold_auc', '--')}"
            ),
        )

        # Adım 3: Biyofiziksel Seri Geometrisi + CV Omurga (DICOM/JPEG varsa canlı çıkarım)
        t_feat = time.time()
        X_geo_tr, geo_names = extract_series_geometry_features(train_uids, train_series)
        X_geo_te, _ = extract_series_geometry_features(test_uids, test_series)
        plane_cov_tr = X_geo_tr[:, geo_names.index("plane_coverage")]
        plane_cov_te = X_geo_te[:, geo_names.index("plane_coverage")]

        cv_model = KneeCVHybridNet(
            backbone_name=self.cfg.backbone_name,
            num_classes=len(TARGET_COLS),
            pretrained=pretrained_backbone,
        )
        # Gold58 çalışmaların her zaman görsel embedding'e dahil edilmesi için öncelikli sıraya koy
        gold_first_order = list(np.where(gold_mask)[0]) + list(np.where(~gold_mask)[0])
        ordered_tr_uids = [train_uids[i] for i in gold_first_order]
        X_img_tr_ord, has_img_ord, n_img_tr = self._extract_cv_embeddings_if_available(
            ordered_tr_uids,
            self.cfg.data_dir / "train_series",
            cv_model,
            "train",
            knee_side_map,
            max_studies_live=max_image_studies,
        )
        X_img_tr = np.zeros_like(X_img_tr_ord)
        has_img_tr = np.zeros(len(train_uids), dtype=bool)
        for pos, orig_i in enumerate(gold_first_order):
            X_img_tr[orig_i] = X_img_tr_ord[pos]
            has_img_tr[orig_i] = has_img_ord[pos]

        X_img_te, _, n_img_te = self._extract_cv_embeddings_if_available(
            test_uids, self.cfg.data_dir / "test_series", cv_model, "test", knee_side_map, max_studies_live=50
        )

        # Sızıntısız öznitelik matrisi: Eğitim & testte birebir aynı şema (metin raporu X'e ASLA girmez!)
        if n_img_tr > 0:
            active_idx = np.where(has_img_tr)[0]
            cv_uids = [train_uids[i] for i in active_idx]
            patient_ids = None if patient_ids is None else patient_ids[active_idx]
            X_tr = np.hstack([X_geo_tr[active_idx], X_img_tr[active_idx]]).astype(np.float32)
            X_te = np.hstack([X_geo_te, X_img_te]).astype(np.float32)
            Y_gold_cv = Y_gold[active_idx]
            Y_weak_cv = Y_weak_soft[active_idx]
            gold_mask_cv = gold_mask[active_idx]
            plane_cov_cv = plane_cov_tr[active_idx]
            modality_mode = f"MULTIMODAL_REAL_MRI+GEOMETRY ({n_img_tr} train / {n_img_te} test MRI studies)"
        else:
            cv_uids = train_uids
            X_tr = X_geo_tr.astype(np.float32)
            X_te = X_geo_te.astype(np.float32)
            Y_gold_cv = Y_gold
            Y_weak_cv = Y_weak_soft
            gold_mask_cv = gold_mask
            plane_cov_cv = plane_cov_tr
            modality_mode = "SERIES_GEOMETRY_PLUS_LIVE_CV_READY (D: DICOM bekleniyor)"

        self.tree.emit(
            "W2_CV_ENGINE",
            "FEATURE_LAYER",
            f"DIM={X_tr.shape[1]}",
            cost_s=time.time() - t_feat,
            status=modality_mode,
        )

        # Adım 4: Sızıntısız 5-Katlı Çapraz Doğrulama (CV) + V56 MATOZ Danışman Hakem
        cv_engine = LeakFreeCVEngine(self.cfg, tree=self.tree, memory=self.memory)
        cv_art = cv_engine.run_5fold_cv(
            study_uids=cv_uids,
            X_train=X_tr,
            Y_gold_targets=Y_gold_cv,
            Y_weak_soft=Y_weak_cv,
            gold_mask=gold_mask_cv,
            plane_coverage_tr=plane_cov_cv,
            X_test=X_te,
            plane_coverage_te=plane_cov_te,
            group_ids=patient_ids,
        )

        # Adım 5: Grad-CAM XAI Sağlamlık Testi (Gerçek MR kesiti varsa gerçek MR üzerinde, yoksa fantomda!)
        t_xai = time.time()
        real_test_slices = discover_study_slices(self.cfg.data_dir / "test_series" / test_uids[0], max_slices=3) if test_uids else []
        if real_test_slices:
            sample_raw, sample_meta = read_medical_image(real_test_slices[len(real_test_slices) // 2])
            rgb_u8, chw, prep_rep = preprocess_mri_slice(
                sample_raw,
                image_size=self.cfg.image_size,
                laterality=sample_meta.get("laterality", "UNKNOWN"),
                plane=sample_meta.get("plane", "UNKNOWN"),
            )
            xai_source = f"REAL_MRI:{real_test_slices[len(real_test_slices) // 2].name}"
        else:
            phantom = generate_synthetic_knee_mri(seed=self.cfg.seed, size=256)
            rgb_u8, chw, prep_rep = preprocess_mri_slice(phantom, image_size=self.cfg.image_size)
            xai_source = "SYNTHETIC_PHANTOM"
        explainer = GradCAMExplainer(cv_model, cv_model.get_gradcam_target_layer())
        cam_res = explainer.explain(
            torch.from_numpy(chw).unsqueeze(0), rgb_u8, class_idx=7, class_name="Effusion"
        )
        gradcam_png_path = self.cfg.output_dir / "gradcam_sanity_check.png"
        from PIL import Image

        Image.fromarray(cam_res.overlay_rgb).save(gradcam_png_path)
        self.tree.emit(
            "W2_CV_ENGINE",
            "XAI_GRADCAM",
            f"TARGET={cam_res.target_class_name}",
            cost_s=time.time() - t_xai,
            status=f"Sanity={cam_res.sanity_status} | Focus={cam_res.center_focus_score:.2f} | Peak={cam_res.peak_xy_norm}",
        )

        # Adım 6: Ajan 2 — Test Çalışmaları için Klinik Triyaj & Human-in-the-Loop Raporları
        t_tri = time.time()
        triage_reports = [
            self.triage_agent.evaluate_study(
                study_uid=uid,
                probs=cv_art.test_probs[i],
                clusters=cv_art.test_clusters[i],
                gradcam_sanity=cam_res.sanity_status,
                gradcam_target=cam_res.target_class_name,
            )
            for i, uid in enumerate(test_uids)
        ]
        hitl_count = sum(1 for r in triage_reports if r["human_in_the_loop_required"])
        self.tree.emit(
            "W3_MULTI_AGENT",
            "CLINICAL_TRIAGE",
            f"TEST_N={len(triage_reports)}",
            cost_s=time.time() - t_tri,
            status=f"HITL_FLAGGED={hitl_count}/{len(triage_reports)}",
        )

        # Adım 7: Kaggle submission.csv Üretimi & Şema Doğrulaması + Model Kasası (Vault) Kaydı
        sub_df = pd.DataFrame(cv_art.test_probs, columns=TARGET_COLS)
        sub_df.insert(0, "StudyInstanceUID", test_uids)
        sub_path = self.cfg.output_dir / "submission.csv"
        sub_df.to_csv(sub_path, index=False)

        sub_valid = (
            list(sub_df.columns) == ["StudyInstanceUID"] + TARGET_COLS
            and len(sub_df) == len(test_uids)
            and not sub_df[TARGET_COLS].isna().any().any()
            and float(sub_df[TARGET_COLS].min().min()) >= 0.0
            and float(sub_df[TARGET_COLS].max().max()) <= 1.0
        )

        # Deploy servisi için model & ajan kasasını kaydet
        vault_path = self.cfg.output_dir / "w13_deploy_vault.pt"
        torch.save(
            {
                "version": "13.0.0",
                "backbone_name": self.cfg.backbone_name,
                "cv_backbone_state": cv_model.state_dict(),
                "fold_models": cv_art.fold_models,
                "temperature": cv_art.temperature,
                "target_cols": TARGET_COLS,
                "modality_mode": modality_mode,
            },
            vault_path,
        )

        report_payload = {
            "version": "W13 Antigravity Deployable CV + Multi-Agent",
            "hardware": hw,
            "data_dir": str(self.cfg.data_dir),
            "output_dir": str(self.cfg.output_dir),
            "modality_mode": modality_mode,
            "image_availability": img_audit,
            "leakage_audit": cv_art.leakage_audit,
            "labeling_agent_summary": labeling_summary,
            "cv_gold_metrics_base": cv_art.gold_metrics_base,
            "cv_gold_metrics_advisor": cv_art.gold_metrics_advisor,
            "cv_weak_metrics_advisor": cv_art.weak_metrics_advisor,
            "temperature_calibration": {"k": cv_art.temperature[0], "b": cv_art.temperature[1]},
            "gradcam_sanity": {
                "target": cam_res.target_class_name,
                "center_focus_score": cam_res.center_focus_score,
                "peak_xy_norm": cam_res.peak_xy_norm,
                "status": cam_res.sanity_status,
                "artifact_path": str(gradcam_png_path),
            },
            "submission": {
                "path": str(sub_path),
                "rows": len(sub_df),
                "schema_valid": bool(sub_valid),
            },
            "vault_path": str(vault_path),
            "sample_triage_reports": triage_reports[:3],
            "operational_tree_events": self.tree.events,
            "total_elapsed_s": round(time.time() - t0, 2),
        }

        report_path = self.cfg.output_dir / "w13_cv_agent_report.json"
        report_path.write_text(json.dumps(report_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        self.tree.emit(
            "W4_DEPLOY",
            "PACKAGE_LOCKED",
            "VAULT_AND_SUBMISSION",
            gold_auc=cv_art.gold_metrics_advisor["macro_roc_auc"],
            pseudo_auc=cv_art.weak_metrics_advisor["macro_roc_auc"],
            cost_s=time.time() - t0,
            status=f"SUB_VALID={sub_valid} | Report={report_path.name}",
        )
        return report_payload

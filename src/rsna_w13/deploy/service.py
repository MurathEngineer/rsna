"""Üretim (Production) Çıkarım Servisi: Biyofiziksel CV + Grad-CAM XAI + Çoklu Ajan."""

from __future__ import annotations

import base64
import io
import json
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
import torch
from PIL import Image

from ..agents.labeling_agent import RadiologyLabelingAgent
from ..agents.triage_agent import ClinicalTriageAgent
from ..config import (
    DEAN_PATHOLOGIES,
    TARGET_COLS,
    W13Config,
    detect_compute_device,
    get_system_resources,
)
from ..cv.backbones import KneeCVHybridNet
from ..cv.gradcam import GradCAMExplainer, GradCAMResult
from ..data.preprocessing import (
    generate_synthetic_knee_mri,
    preprocess_mri_slice,
    read_medical_image,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p, 1e-5, 1.0 - 1e-5)
    return np.log(p_clip / (1.0 - p_clip))


def _rgb_to_b64(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class RSNADeployService:
    """FastAPI ve harici uygulamalar için tekil (singleton) CV + XAI + Ajan servisi."""

    def __init__(self, cfg: Optional[W13Config] = None) -> None:
        self.cfg = cfg or W13Config()
        dev_str, gpu_name, gpu_vram = detect_compute_device()
        self.device = torch.device(dev_str)
        self.gpu_name = gpu_name
        self.gpu_vram_gb = gpu_vram
        if self.device.type == "cpu":
            torch.set_num_threads(2)
        self.vault_loaded = False
        self.temperature = (1.0, 0.0)
        self.model_version = "W13_HYBRID_FALLBACK"
        self.live_v615: Optional[Dict[str, Any]] = None
        self.convnext: Optional[torch.nn.Module] = None
        self.model: Optional[KneeCVHybridNet] = None
        self.explainer: Optional[GradCAMExplainer] = None

        self._load_live_v615_if_exists()
        if self.live_v615 is None:
            self.model = KneeCVHybridNet(
                backbone_name=self.cfg.backbone_name,
                num_classes=len(TARGET_COLS),
                pretrained=False,
            ).to(self.device).eval()
            self._load_vault_if_exists()
            self.explainer = GradCAMExplainer(self.model, self.model.get_gradcam_target_layer())

        self.labeling_agent = RadiologyLabelingAgent(seed=self.cfg.seed)
        self.triage_agent = ClinicalTriageAgent(self.cfg.abstention_low, self.cfg.abstention_high)

    def _load_live_v615_if_exists(self) -> None:
        npz_path = self.cfg.output_dir / "v61_5_live_weights.npz"
        if not npz_path.exists():
            return
        try:
            from torchvision import models as tvm

            data = np.load(npz_path, allow_pickle=False)
            self.live_v615 = {
                "scaler_mean": data["scaler_mean"].astype(np.float32),
                "scaler_scale": data["scaler_scale"].astype(np.float32),
                "pca_mean": data["pca_mean"].astype(np.float32),
                "pca_components": data["pca_components"].astype(np.float32),
                "ridge_coef": data["ridge_coef"].astype(np.float32),
                "ridge_intercept": data["ridge_intercept"].astype(np.float32),
                "clf_coef": data["clf_coef"].astype(np.float32),
                "clf_intercept": data["clf_intercept"].astype(np.float32),
                "temperature_k": float(data["temperature_k"]),
                "n_views": int(data["n_views"]),
            }
            self.convnext = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.DEFAULT).to(self.device).eval()
            for p in self.convnext.parameters():
                p.requires_grad_(False)
            self.temperature = (self.live_v615["temperature_k"], 0.0)
            self.vault_loaded = True
            self.model_version = "V61.5_LIVE_CONVNEXT"
        except Exception:
            self.live_v615 = None
            self.convnext = None

    def _load_vault_if_exists(self) -> None:
        vault_path = self.cfg.output_dir / "w13_deploy_vault.pt"
        if not vault_path.exists() or self.model is None:
            return
        try:
            ckpt = torch.load(vault_path, map_location=self.device, weights_only=False)
            if "cv_backbone_state" in ckpt:
                self.model.load_state_dict(ckpt["cv_backbone_state"], strict=False)
                self.vault_loaded = True
            if "temperature" in ckpt:
                self.temperature = tuple(ckpt["temperature"])
        except Exception:
            self.vault_loaded = False

    def health(self) -> Dict[str, Any]:
        report_exists = (self.cfg.output_dir / "w13_cv_agent_report.json").exists()
        return {
            "status": "ok",
            "version": "13.5.0",
            "model_version": self.model_version,
            "backbone": "convnext_tiny_catavgmax" if self.live_v615 is not None else self.cfg.backbone_name,
            "device": str(self.device),
            "gpu_name": self.gpu_name,
            "gpu_vram_gb": self.gpu_vram_gb,
            "vault_loaded": self.vault_loaded,
            "trained_views": self.live_v615["n_views"] if self.live_v615 is not None else 0,
            "cv_report_available": report_exists,
            "data_dir": str(self.cfg.data_dir),
            "output_dir": str(self.cfg.output_dir),
            "hardware": get_system_resources(),
        }

    def get_cv_report(self) -> Dict[str, Any]:
        report_path = self.cfg.output_dir / "w13_cv_agent_report.json"
        if not report_path.exists():
            return {
                "status": "not_run_yet",
                "message": "Önce `scripts/run_cv_pipeline.py` çalıştırarak 5-Fold CV raporunu oluşturun.",
            }
        return json.loads(report_path.read_text(encoding="utf-8"))

    def _infer_live_v615(
        self,
        rgb_u8: np.ndarray,
        target_pathology: Optional[str],
    ):
        """RSNA-eğitimli V61.5 ConvNeXt-Tiny CatAvgMax + PCA + Ridge/LogReg + Sınıf-Özgü Grad-CAM."""
        assert self.live_v615 is not None and self.convnext is not None
        w = self.live_v615
        clahe_gray = rgb_u8[:, :, 1]
        img_f = clahe_gray.astype(np.float32) / 255.0
        chw = np.stack([img_f, img_f, img_f], axis=0)
        chw = (chw - IMAGENET_MEAN) / IMAGENET_STD
        inp = torch.from_numpy(chw).unsqueeze(0).to(self.device)

        with torch.no_grad():
            fmap_raw = self.convnext.features(inp)  # (1, 768, 7, 7)

        fmap = fmap_raw.detach().requires_grad_(True)
        gap = fmap.mean(dim=(2, 3))
        gmp = fmap.amax(dim=(2, 3))
        feat = torch.cat([gap, gmp], dim=1)  # (1, 1536)
        feat_norm = feat / (torch.linalg.norm(feat, dim=1, keepdim=True) + 1e-8)

        x_np = feat_norm.detach().cpu().numpy()  # (1, 1536)
        x_sc = (x_np - w["scaler_mean"]) / (w["scaler_scale"] + 1e-8)
        x_pca = (x_sc - w["pca_mean"]) @ w["pca_components"].T  # (1, 128)

        logits_ridge = (x_pca @ w["ridge_coef"].T + w["ridge_intercept"])[0]
        logits_clf = (x_pca @ w["clf_coef"].T + w["clf_intercept"])[0]
        probs_ridge = _sigmoid(logits_ridge)
        probs_clf = _sigmoid(logits_clf)
        probs_blend = np.clip(0.65 * probs_ridge + 0.35 * probs_clf, 1e-5, 1.0 - 1e-5)
        probs = _sigmoid(float(w["temperature_k"]) * _logit(probs_blend))

        if target_pathology and target_pathology in TARGET_COLS:
            cam_idx = TARGET_COLS.index(target_pathology)
        else:
            cam_idx = int(np.argmax(probs))
        cam_name = TARGET_COLS[cam_idx]

        # Sınıf-özgü gerçek Grad-CAM: lineer V61.5 ağırlığını 1536-d CatAvgMax uzayına geri yansıt
        w_pca = 0.65 * w["ridge_coef"][cam_idx] + 0.35 * w["clf_coef"][cam_idx]
        w_feat = (w_pca @ w["pca_components"]) / (w["scaler_scale"] + 1e-8)
        w_feat_t = torch.from_numpy(w_feat.astype(np.float32)).to(self.device)
        score = (feat_norm[0] * w_feat_t).sum()
        grad = torch.autograd.grad(score, fmap, retain_graph=False)[0][0]  # (768, 7, 7)
        acts = fmap.detach()[0]

        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam_t = torch.relu((weights * acts).sum(dim=0))
        if float(cam_t.max().item()) <= 1e-8:
            cam_t = (weights.abs() * acts.abs()).sum(dim=0)
        cam = cam_t.cpu().numpy()

        h, width = rgb_u8.shape[:2]
        c_min, c_max = float(cam.min()), float(cam.max())
        if c_max - c_min > 1e-8:
            cam_norm = (cam - c_min) / (c_max - c_min)
        else:
            act_map = acts.abs().mean(dim=0).cpu().numpy()
            cam_norm = (act_map - act_map.min()) / (act_map.max() - act_map.min() + 1e-8)

        cam_resized = np.clip(
            cv2.resize(cam_norm.astype(np.float32), (width, h), interpolation=cv2.INTER_CUBIC),
            0.0,
            1.0,
        )
        heatmap_u8 = (cam_resized * 255.0).astype(np.uint8)
        heat_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
        base_rgb = np.stack([clahe_gray, clahe_gray, clahe_gray], axis=-1)
        overlay_rgb = cv2.addWeighted(base_rgb, 0.58, heat_rgb, 0.42, 0)

        py, px = np.unravel_index(int(np.argmax(cam_resized)), cam_resized.shape)
        peak_xy = (round(float(px) / max(width, 1), 3), round(float(py) / max(h, 1), 3))
        y0, y1 = int(h * 0.15), int(h * 0.85)
        x0, x1 = int(width * 0.15), int(width * 0.85)
        center_focus = float(cam_resized[y0:y1, x0:x1].sum() / (float(cam_resized.sum()) + 1e-6))
        sanity = "PASS" if center_focus >= 0.45 else "WARNING_EDGE_FOCUS"

        cam_res = GradCAMResult(
            target_class_idx=cam_idx,
            target_class_name=cam_name,
            probability=round(float(probs[cam_idx]), 4),
            heatmap_u8=heatmap_u8,
            overlay_rgb=overlay_rgb,
            peak_xy_norm=peak_xy,
            center_focus_score=round(center_focus, 4),
            sanity_status=sanity,
        )
        return probs, probs_ridge, probs_clf, cam_name, cam_res

    def _infer_slice_array(
        self,
        raw_slice: np.ndarray,
        study_label: str,
        laterality: str = "UNKNOWN",
        plane: str = "UNKNOWN",
        target_pathology: Optional[str] = None,
    ) -> Dict[str, Any]:
        rgb_u8, chw, prep = preprocess_mri_slice(
            raw_slice,
            image_size=self.cfg.image_size,
            clip_limit=self.cfg.clahe_clip_limit,
            tile_grid=self.cfg.clahe_tile_grid,
            low_pct=self.cfg.window_low_pct,
            high_pct=self.cfg.window_high_pct,
            laterality=laterality,
            plane=plane,
        )

        if self.live_v615 is not None and self.convnext is not None:
            probs, probs_fp32, probs_tern, cam_name, cam_res = self._infer_live_v615(
                rgb_u8, target_pathology
            )
        else:
            assert self.model is not None and self.explainer is not None
            inp = torch.from_numpy(chw).unsqueeze(0).to(self.device)
            with torch.no_grad():
                det = self.model.forward_detailed(inp)
                k_temp, b_temp = self.temperature
                cal_logits = det["logits"] * float(k_temp) + float(b_temp)
                probs = torch.sigmoid(cal_logits)[0].cpu().numpy()
                probs_fp32 = torch.sigmoid(det["fp32_logits"])[0].cpu().numpy()
                probs_tern = torch.sigmoid(det["ternary_logits"])[0].cpu().numpy()

            if target_pathology and target_pathology in TARGET_COLS:
                cam_idx = TARGET_COLS.index(target_pathology)
            else:
                cam_idx = int(np.argmax(probs))
            cam_name = TARGET_COLS[cam_idx]
            cam_res = self.explainer.explain(inp, rgb_u8, class_idx=cam_idx, class_name=cam_name)

        # Çekimserlik kümesi hesabı (Ridge/FP32 = Umut, Balanced-LogReg/Ternary = Korku)
        disagreement = np.abs(probs_fp32 - probs_tern)
        clusters = []
        for i in range(len(TARGET_COLS)):
            if self.cfg.abstention_low <= probs[i] <= self.cfg.abstention_high:
                clusters.append(3 if disagreement[i] >= 0.14 else 1)
            else:
                clusters.append(0)

        triage = self.triage_agent.evaluate_study(
            study_uid=study_label,
            probs=probs,
            clusters=clusters,
            gradcam_sanity=cam_res.sanity_status,
            gradcam_target=cam_name,
        )

        predictions = [
            {
                "pathology": c,
                "role": "DEAN" if c in DEAN_PATHOLOGIES else "CHAIR",
                "probability": round(float(probs[i]), 4),
                "fp32_prob": round(float(probs_fp32[i]), 4),
                "ternary_158_prob": round(float(probs_tern[i]), 4),
                "abstention_cluster": f"K{clusters[i]}",
            }
            for i, c in enumerate(TARGET_COLS)
        ]

        # CLAHE ön-işlenmiş görüntüyü gri tonlamalı RGB olarak kodla
        clahe_gray = rgb_u8[:, :, 1]
        clahe_rgb = np.stack([clahe_gray, clahe_gray, clahe_gray], axis=-1)

        return {
            "study_id": study_label,
            "model_version": self.model_version,
            "preprocessing": {
                "orig_shape": list(prep.orig_shape),
                "roi_bbox": list(prep.roi_bbox),
                "foreground_ratio": prep.foreground_ratio,
                "mean_intensity": prep.mean_intensity,
                "std_intensity": prep.std_intensity,
                "clahe_applied": prep.clahe_applied,
                "mirrored_left_knee": prep.mirrored_left_knee,
            },
            "predictions": predictions,
            "gradcam": {
                "target_pathology": cam_name,
                "probability": cam_res.probability,
                "peak_xy_norm": list(cam_res.peak_xy_norm),
                "center_focus_score": cam_res.center_focus_score,
                "sanity_status": cam_res.sanity_status,
                "preprocessed_b64_png": _rgb_to_b64(clahe_rgb),
                "overlay_b64_png": cam_res.to_base64_png(),
            },
            "triage_agent": triage,
        }

    def predict_image_bytes(
        self, file_bytes: bytes, filename: str, target_pathology: Optional[str] = None
    ) -> Dict[str, Any]:
        suffix = Path(filename or "slice.png").suffix.lower() or ".png"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(file_bytes)
            tmp_path = Path(tmp.name)
        try:
            raw, meta = read_medical_image(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)
        return self._infer_slice_array(
            raw,
            study_label=filename or "uploaded_slice",
            laterality=meta.get("laterality", "UNKNOWN"),
            plane=meta.get("plane", "UNKNOWN"),
            target_pathology=target_pathology,
        )

    def predict_demo_phantom(
        self, seed: int = 42, target_pathology: Optional[str] = "Effusion"
    ) -> Dict[str, Any]:
        phantom = generate_synthetic_knee_mri(seed=seed, size=256)
        return self._infer_slice_array(
            phantom,
            study_label=f"DEMO_KNEE_MRI_PHANTOM_S{seed}",
            plane="Sagittal",
            target_pathology=target_pathology,
        )

    def analyze_report_with_agent(self, report_text: str, study_id: str = "CLINICAL_REPORT") -> Dict[str, Any]:
        lbl_out = self.labeling_agent.analyze_single_report(report_text)
        prob_map = {c: lbl_out["findings"][c]["present_probability"] for c in TARGET_COLS}
        triage = self.triage_agent.evaluate_study(study_uid=study_id, probs=prob_map)
        return {
            "labeling_agent": lbl_out,
            "triage_agent": triage,
        }

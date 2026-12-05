"""Üretim (Production) Çıkarım Servisi: Biyofiziksel CV + Grad-CAM XAI + Çoklu Ajan."""

from __future__ import annotations

import base64
import io
import json
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from PIL import Image

from ..agents.labeling_agent import RadiologyLabelingAgent
from ..agents.triage_agent import ClinicalTriageAgent
from ..config import DEAN_PATHOLOGIES, TARGET_COLS, W13Config, get_system_resources
from ..cv.backbones import KneeCVHybridNet
from ..cv.gradcam import GradCAMExplainer
from ..data.preprocessing import (
    generate_synthetic_knee_mri,
    preprocess_mri_slice,
    read_medical_image,
)


def _rgb_to_b64(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class RSNADeployService:
    """FastAPI ve harici uygulamalar için tekil (singleton) CV + XAI + Ajan servisi."""

    def __init__(self, cfg: Optional[W13Config] = None) -> None:
        self.cfg = cfg or W13Config()
        self.model = KneeCVHybridNet(
            backbone_name=self.cfg.backbone_name,
            num_classes=len(TARGET_COLS),
            pretrained=False,
        ).eval()
        self.vault_loaded = False
        self.temperature = (1.0, 0.0)
        self._load_vault_if_exists()

        self.explainer = GradCAMExplainer(self.model, self.model.get_gradcam_target_layer())
        self.labeling_agent = RadiologyLabelingAgent(seed=self.cfg.seed)
        self.triage_agent = ClinicalTriageAgent(self.cfg.abstention_low, self.cfg.abstention_high)

    def _load_vault_if_exists(self) -> None:
        vault_path = self.cfg.output_dir / "w13_deploy_vault.pt"
        if not vault_path.exists():
            return
        try:
            ckpt = torch.load(vault_path, map_location="cpu", weights_only=False)
            if "cv_backbone_state" in ckpt:
                self.model.load_state_dict(ckpt["cv_backbone_state"], strict=False)
            if "temperature" in ckpt:
                self.temperature = tuple(ckpt["temperature"])
            self.vault_loaded = True
        except Exception:
            self.vault_loaded = False

    def health(self) -> Dict[str, Any]:
        report_exists = (self.cfg.output_dir / "w13_cv_agent_report.json").exists()
        return {
            "status": "ok",
            "version": "13.0.0",
            "backbone": self.cfg.backbone_name,
            "vault_loaded": self.vault_loaded,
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
        inp = torch.from_numpy(chw).unsqueeze(0)
        with torch.no_grad():
            det = self.model.forward_detailed(inp)
            k_temp, b_temp = self.temperature
            cal_logits = det["logits"] * float(k_temp) + float(b_temp)
            probs = torch.sigmoid(cal_logits)[0].cpu().numpy()
            probs_fp32 = torch.sigmoid(det["fp32_logits"])[0].cpu().numpy()
            probs_tern = torch.sigmoid(det["ternary_logits"])[0].cpu().numpy()

        # Hedef patoloji seçilmediyse en yüksek olasılıklı patoloji için Grad-CAM üret
        if target_pathology and target_pathology in TARGET_COLS:
            cam_idx = TARGET_COLS.index(target_pathology)
        else:
            cam_idx = int(np.argmax(probs))
        cam_name = TARGET_COLS[cam_idx]
        cam_res = self.explainer.explain(inp, rgb_u8, class_idx=cam_idx, class_name=cam_name)

        # Çekimserlik kümesi hesabı (FP32 = Umut, Ternary = Korku)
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

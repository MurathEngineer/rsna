"""Hastane / Edge Deploy için KneeCVHybridNet modelini ONNX formatına aktarır."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rsna_w13.config import TARGET_COLS, W13Config
from rsna_w13.cv.backbones import KneeCVHybridNet


def main() -> int:
    cfg = W13Config()
    model = KneeCVHybridNet(backbone_name=cfg.backbone_name, num_classes=len(TARGET_COLS), pretrained=False).eval()
    vault = cfg.output_dir / "w13_deploy_vault.pt"
    if vault.exists():
        ckpt = torch.load(vault, map_location="cpu", weights_only=False)
        if "cv_backbone_state" in ckpt:
            model.load_state_dict(ckpt["cv_backbone_state"], strict=False)

    out_onnx = cfg.output_dir / f"rsna_w13_{cfg.backbone_name}.onnx"
    dummy = torch.randn(1, 3, cfg.image_size, cfg.image_size)
    try:
        torch.onnx.export(
            model,
            dummy,
            str(out_onnx),
            input_names=["mri_slice"],
            output_names=["pathology_logits"],
            dynamic_axes={"mri_slice": {0: "batch"}, "pathology_logits": {0: "batch"}},
            opset_version=17,
        )
        print(f"[OK] ONNX modeli dışa aktarıldı: {out_onnx}")
        return 0
    except Exception as exc:
        print(f"[BILGI] ONNX export için `pip install onnx onnxscript` gerekir: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

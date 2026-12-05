"""RSNA W13 Uçtan Uca Otomatik Doğrulama Testleri (CV + XAI + Ajanlar + FastAPI Deploy)."""

from __future__ import annotations

import io
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rsna_w13.config import TARGET_COLS
from rsna_w13.data.preprocessing import generate_synthetic_knee_mri, truncated_percentile_normalize
from rsna_w13.deploy.app import app


def run_all_tests() -> None:
    client = TestClient(app)

    # 1) Health & Dashboard
    r_home = client.get("/")
    assert r_home.status_code == 200 and "RSNA W13" in r_home.text
    r_health = client.get("/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["status"] == "ok" and h["vault_loaded"] is True and h["cv_report_available"] is True

    # 2) CV Report & Zero Leakage Audit
    r_cv = client.get("/api/cv-report")
    assert r_cv.status_code == 200
    rep = r_cv.json()
    assert rep["leakage_audit"]["leakage_free"] is True
    assert rep["submission"]["schema_valid"] is True
    assert rep["labeling_agent_summary"]["total_reports_processed"] == 4407

    # 3) Demo MRI Phantom CV + Grad-CAM + Triage Agent
    r_demo = client.post("/api/predict/demo", json={"seed": 42, "target_pathology": "ACL"})
    assert r_demo.status_code == 200
    d = r_demo.json()
    assert len(d["predictions"]) == len(TARGET_COLS)
    assert len(d["gradcam"]["overlay_b64_png"]) > 1000
    assert d["gradcam"]["target_pathology"] == "ACL"
    assert "Çalışma ID:" in d["triage_agent"]["clinical_report_tr"]

    # 4) Uploaded MRI Image Endpoint (Otsu ROI + CLAHE + CNN + Grad-CAM)
    phantom_u8 = truncated_percentile_normalize(generate_synthetic_knee_mri(seed=7, size=256))
    buf = io.BytesIO()
    Image.fromarray(phantom_u8).save(buf, format="PNG")
    buf.seek(0)
    r_up = client.post(
        "/api/predict/image",
        files={"file": ("knee_sagittal_test.png", buf.getvalue(), "image/png")},
        data={"target_pathology": "Effusion"},
    )
    assert r_up.status_code == 200
    u = r_up.json()
    assert u["preprocessing"]["clahe_applied"] is True
    assert len(u["predictions"]) == 12

    # 5) Multilingual Radiology Report Agent (Negation Guard Test)
    r_rep = client.post(
        "/api/agent/report",
        json={
            "study_id": "TEST_TR_001",
            "report_text": (
                "Ön çapraz bağda (ACL) tam kat yırtık ve eklem aralığında belirgin efüzyon izlenmiştir. "
                "Medial menisküs normal sınırlardadır, yırtık izlenmedi."
            ),
        },
    )
    assert r_rep.status_code == 200
    ag = r_rep.json()
    f = ag["labeling_agent"]["findings"]
    assert f["ACL"]["present_probability"] >= 0.70, f"ACL yüksek olmalı: {f['ACL']}"
    assert f["Effusion"]["present_probability"] >= 0.70, f"Effusion yüksek olmalı: {f['Effusion']}"
    assert f["Medial Meniscus"]["present_probability"] <= 0.30, f"Negation guard çalışmalı: {f['Medial Meniscus']}"
    assert ag["triage_agent"]["human_in_the_loop_required"] is True

    print("[ALL 5 E2E DEPLOY & AGENT TESTS PASSED!]")


if __name__ == "__main__":
    run_all_tests()

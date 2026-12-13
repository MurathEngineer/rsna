"""FastAPI Üretim Sunucusu — RSNA W13 CV + XAI (Grad-CAM) + Çoklu Ajan API & Web Arayüzü."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from ..config import TARGET_COLS, detect_output_dir, remap_moved_d_path
from .service import RSNADeployService

_fastapi_kwargs = {
    "title": "RSNA W13 — Biyomedikal CV + Çoklu Ajan Klinik Karar Destek Sistemi",
    "description": (
        "SUBÜ BMM 517 (Doç. Dr. Ali Furkan Kamanlı) prensipleri + V52–V60 MATOZ Danışman "
        "Otoritesi + RSNA 1. Sıra Kanıt-Öncelikli Çoklu Ajan Deploy Servisi."
    ),
    "version": "13.0.0",
}
if "telemetry" in inspect.signature(FastAPI.__init__).parameters:
    _fastapi_kwargs["telemetry"] = {
        "tracing": False,
        "metrics": False,
        "logs": False,
        "operation_spans": False,
    }

app = FastAPI(**_fastapi_kwargs)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_service: Optional[RSNADeployService] = None


def get_service() -> RSNADeployService:
    global _service
    if _service is None:
        _service = RSNADeployService()
    return _service


class ReportRequest(BaseModel):
    study_id: str = Field(default="CLINICAL_REPORT_001")
    report_text: str = Field(..., min_length=3, description="6 dilden herhangi birinde diz MR radyoloji raporu")


class DemoRequest(BaseModel):
    seed: int = Field(default=42, ge=0, le=9999)
    target_pathology: Optional[str] = Field(default="Effusion")


@app.get("/", response_class=HTMLResponse)
def dashboard() -> HTMLResponse:
    tpl = Path(__file__).parent / "templates" / "index.html"
    return HTMLResponse(content=tpl.read_text(encoding="utf-8"))


@app.get("/health")
def health():
    return get_service().health()


@app.get("/api/targets")
def targets():
    return {"targets": TARGET_COLS}


@app.get("/api/cv-report")
def cv_report():
    return get_service().get_cv_report()


@app.get("/api/ablation")
def ablation_ledger():
    import json
    p = detect_output_dir() / "ablation_v61" / "v61_ablation_ledger.json"
    if not p.exists():
        p = Path(__file__).resolve().parents[3] / "web_portal" / "ablation.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="V61 ablasyon kaydı bulunamadı.")
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/gallery", response_class=HTMLResponse)
def visual_gallery() -> HTMLResponse:
    for cand in [
        detect_output_dir() / "CV_Gorsel_Anlatim_Galerisi.html",
        Path(__file__).resolve().parents[3] / "W13_CV_Gorsel_Galeri_ve_Leaderboard_Raporu.html",
    ]:
        if cand.exists():
            return HTMLResponse(content=cand.read_text(encoding="utf-8"))
    raise HTTPException(status_code=404, detail="CV Görsel Galerisi henüz üretilmedi.")


@app.get("/paper.pdf")
def paper_pdf():
    p = Path(__file__).resolve().parents[3] / "W13_Akademik_Bildiri_MSD_Format.pdf"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Bildiri PDF bulunamadı.")
    return FileResponse(str(p), media_type="application/pdf", filename="W13_Akademik_Bildiri_MSD_Format.pdf")


@app.get("/eda.pdf")
def eda_pdf():
    p = Path(__file__).resolve().parents[3] / "W13_RSNA_Knee_MRI_EDA_Dokumani.pdf"
    if not p.exists():
        raise HTTPException(status_code=404, detail="EDA PDF bulunamadı.")
    return FileResponse(str(p), media_type="application/pdf", filename="W13_RSNA_Knee_MRI_EDA_Dokumani.pdf")


@app.get("/W13_RSNA_CV_Agent_Kaggle_Master.py")
def kaggle_master_py():
    p = Path(__file__).resolve().parents[3] / "W13_RSNA_CV_Agent_Kaggle_Master.py"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Kaggle Master .py bulunamadı.")
    return FileResponse(str(p), media_type="text/x-python", filename="W13_RSNA_CV_Agent_Kaggle_Master.py")


@app.post("/api/predict/demo")
def predict_demo(req: DemoRequest):
    return get_service().predict_demo_phantom(seed=req.seed, target_pathology=req.target_pathology)


@app.post("/api/predict/real-gold/{case_id}")
def predict_real_gold(case_id: int = 1, target_pathology: Optional[str] = "Effusion"):
    """Runs live CV + Grad-CAM + Triage on a real Gold58 patient knee MRI slice from D:\\w14 (or D:)."""
    import json
    ser_path = detect_output_dir() / "ablation_v61" / "seriated_slots_n258.json"
    if not ser_path.exists():
        raise HTTPException(status_code=404, detail="Gerçek Gold58 MR önbelleği bulunamadı.")
    ser = json.loads(ser_path.read_text(encoding="utf-8"))
    uids = [u for u, v in ser.items() if v.get("slots")]
    if not uids:
        raise HTTPException(status_code=404, detail="Uygun MR çalışması yok.")
    uid = uids[(max(1, case_id) - 1) % len(uids)]
    slots = ser[uid]["slots"]
    sname = next((s for s in ["SAG_FS", "COR_FS", "SAG_NOFS", "AX_FS"] if s in slots), list(slots.keys())[0])
    img_path = remap_moved_d_path(slots[sname]["triplet"][1])
    if not img_path.exists():
        raise HTTPException(status_code=404, detail=f"MR kesiti bulunamadı: {img_path}")
    res = get_service().predict_image_bytes(
        file_bytes=img_path.read_bytes(),
        filename=f"GOLD58_{uid[-10:]}_{sname}.jpeg",
        target_pathology=target_pathology or "Effusion",
    )
    res["real_study_uid"] = uid
    res["real_slot"] = sname
    return res


@app.post("/api/predict/image")
async def predict_image(
    file: UploadFile = File(...),
    target_pathology: Optional[str] = Form(default=None),
):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Boş dosya yüklendi.")
    try:
        return get_service().predict_image_bytes(
            file_bytes=data,
            filename=file.filename or "slice.dcm",
            target_pathology=target_pathology or None,
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Görüntü işlenemedi: {exc}") from exc


@app.post("/api/agent/report")
def analyze_report(req: ReportRequest):
    return get_service().analyze_report_with_agent(req.report_text, study_id=req.study_id)

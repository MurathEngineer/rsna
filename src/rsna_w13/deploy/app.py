"""FastAPI Üretim Sunucusu — RSNA W13 CV + XAI (Grad-CAM) + Çoklu Ajan API & Web Arayüzü."""

from __future__ import annotations

import inspect
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import httpx
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from ..config import TARGET_COLS, detect_output_dir, remap_moved_d_path
from .expert_store import ExpertVerificationStore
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


@app.middleware("http")
async def _allow_private_network_middleware(request, call_next):
    response = await call_next(request)
    response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response

_service: Optional[RSNADeployService] = None
_remote_gpu_cache: Dict[str, Any] = {
    "checked_at": 0.0,
    "online": False,
    "health": None,
}
_REMOTE_PROBE_TTL_SEC = 20.0


def get_service() -> RSNADeployService:
    global _service
    if _service is None:
        _service = RSNADeployService()
    return _service


def _get_remote_gpu_url() -> str:
    return os.environ.get("RSNA_GPU_WORKER_URL", "").strip().rstrip("/")


def _probe_remote_gpu_worker(force: bool = False) -> Dict[str, Any]:
    """Nitro 5 -> SUBÜ YAZEM RTX GPU arka plan destek sunucusunu hızlı yoklar (devre kesicili)."""
    url = _get_remote_gpu_url()
    if not url:
        return {"configured": False, "online": False, "url": None}
    now = time.monotonic()
    if not force and (now - float(_remote_gpu_cache["checked_at"])) < _REMOTE_PROBE_TTL_SEC:
        h = _remote_gpu_cache["health"] or {}
        return {
            "configured": True,
            "url": url,
            "online": bool(_remote_gpu_cache["online"]),
            "device": h.get("device"),
            "gpu_name": h.get("gpu_name"),
            "gpu_vram_gb": h.get("gpu_vram_gb"),
            "model_version": h.get("model_version"),
        }
    try:
        with httpx.Client(timeout=1.5) as client:
            resp = client.get(f"{url}/health", headers={"X-RSNA-Offload-Hop": "1"})
        if resp.status_code == 200:
            data = resp.json()
            _remote_gpu_cache.update({"checked_at": now, "online": True, "health": data})
            return {
                "configured": True,
                "url": url,
                "online": True,
                "device": data.get("device"),
                "gpu_name": data.get("gpu_name"),
                "gpu_vram_gb": data.get("gpu_vram_gb"),
                "model_version": data.get("model_version"),
            }
    except Exception:
        pass
    _remote_gpu_cache.update({"checked_at": now, "online": False, "health": None})
    return {"configured": True, "url": url, "online": False}


def _try_offload_image(
    file_bytes: bytes,
    filename: str,
    target_pathology: Optional[str],
    offload_hop: Optional[str],
) -> Optional[Dict[str, Any]]:
    """İnternet/Tailscale açıksa çıkarım + Grad-CAM işini SUBÜ YAZEM RTX GPU'ya aktarır; yoksa None döner."""
    if offload_hop == "1":
        return None
    status = _probe_remote_gpu_worker()
    if not status.get("online") or not status.get("url"):
        return None
    url = str(status["url"])
    try:
        form_data = {"target_pathology": target_pathology} if target_pathology else {}
        with httpx.Client(timeout=25.0) as client:
            resp = client.post(
                f"{url}/api/predict/image",
                files={"file": (filename, file_bytes, "application/octet-stream")},
                data=form_data,
                headers={"X-RSNA-Offload-Hop": "1"},
            )
        if resp.status_code == 200:
            out = resp.json()
            out["executed_on"] = f"remote_gpu_worker ({status.get('gpu_name') or status.get('device') or 'yazem'})"
            out["remote_worker_url"] = url
            return out
    except Exception:
        _remote_gpu_cache["checked_at"] = time.monotonic()
        _remote_gpu_cache["online"] = False
    return None


def _try_offload_demo(
    req: "DemoRequest",
    offload_hop: Optional[str],
) -> Optional[Dict[str, Any]]:
    if offload_hop == "1":
        return None
    status = _probe_remote_gpu_worker()
    if not status.get("online") or not status.get("url"):
        return None
    url = str(status["url"])
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(
                f"{url}/api/predict/demo",
                json={"seed": req.seed, "target_pathology": req.target_pathology},
                headers={"X-RSNA-Offload-Hop": "1"},
            )
        if resp.status_code == 200:
            out = resp.json()
            out["executed_on"] = f"remote_gpu_worker ({status.get('gpu_name') or status.get('device') or 'yazem'})"
            out["remote_worker_url"] = url
            return out
    except Exception:
        _remote_gpu_cache["checked_at"] = time.monotonic()
        _remote_gpu_cache["online"] = False
    return None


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
def health(x_rsna_offload_hop: Optional[str] = Header(default=None)):
    info = get_service().health()
    if x_rsna_offload_hop != "1":
        info["remote_gpu_worker"] = _probe_remote_gpu_worker(force=True)
    return info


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
def predict_demo(req: DemoRequest, x_rsna_offload_hop: Optional[str] = Header(default=None)):
    remote = _try_offload_demo(req, x_rsna_offload_hop)
    if remote is not None:
        return remote
    res = get_service().predict_demo_phantom(seed=req.seed, target_pathology=req.target_pathology)
    res["executed_on"] = "local"
    return res


@app.post("/api/predict/real-gold/{case_id}")
def predict_real_gold(
    case_id: int = 1,
    target_pathology: Optional[str] = "Effusion",
    x_rsna_offload_hop: Optional[str] = Header(default=None),
):
    """Runs live CV + Grad-CAM + Triage on a real Gold58 patient knee MRI slice from D:\\w14 (or C:\\w14)."""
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
    raw_bytes = img_path.read_bytes()
    fname = f"GOLD58_{uid[-10:]}_{sname}.jpeg"
    remote = _try_offload_image(raw_bytes, fname, target_pathology or "Effusion", x_rsna_offload_hop)
    if remote is not None:
        remote["real_study_uid"] = uid
        remote["real_slot"] = sname
        return remote
    res = get_service().predict_image_bytes(
        file_bytes=raw_bytes,
        filename=fname,
        target_pathology=target_pathology or "Effusion",
    )
    res["executed_on"] = "local"
    res["real_study_uid"] = uid
    res["real_slot"] = sname
    return res


@app.post("/api/predict/image")
async def predict_image(
    file: UploadFile = File(...),
    target_pathology: Optional[str] = Form(default=None),
    x_rsna_offload_hop: Optional[str] = Header(default=None),
):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Boş dosya yüklendi.")
    fname = file.filename or "slice.dcm"
    remote = _try_offload_image(data, fname, target_pathology or None, x_rsna_offload_hop)
    if remote is not None:
        return remote
    try:
        res = get_service().predict_image_bytes(
            file_bytes=data,
            filename=fname,
            target_pathology=target_pathology or None,
        )
        res["executed_on"] = "local"
        return res
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Görüntü işlenemedi: {exc}") from exc


@app.post("/api/agent/report")
def analyze_report(req: ReportRequest):
    return get_service().analyze_report_with_agent(req.report_text, study_id=req.study_id)


# ===== UZMAN HEKİM (EXPERT) DOĞRULAMA & FORCED LEARNING UÇ NOKTALARI =====
_expert_store: Optional[ExpertVerificationStore] = None


def get_expert_store() -> ExpertVerificationStore:
    global _expert_store
    if _expert_store is None:
        _expert_store = ExpertVerificationStore()
    return _expert_store


class ExpertRegisterRequest(BaseModel):
    sicil_no: str = Field(..., min_length=4, max_length=24, description="Doktor Sicil / Diploma Tescil No")
    email: str = Field(..., min_length=5, max_length=160, description="Geri bildirim ve e-Devlet doğrulama e-posta adresi")
    full_name: str = Field(default="", max_length=120)
    specialty: str = Field(default="Radyoloji", max_length=80)
    institution: str = Field(default="", max_length=120)
    edevlet_barcode: str = Field(default="", max_length=64, description="Opsiyonel e-Devlet barkod numarası")


class ExpertFeedbackRequest(BaseModel):
    sicil_no: str = Field(..., min_length=4, max_length=24)
    study_id: str = Field(..., min_length=1, max_length=200)
    slice_label: str = Field(default="", max_length=120)
    report_approved: bool = Field(default=True, description="Rapor doğru olarak onaylandı mı?")
    model_probs: Dict[str, float] = Field(default_factory=dict)
    expert_labels: Dict[str, Optional[int]] = Field(default_factory=dict)
    clinical_note: str = Field(default="", max_length=1000)


class ExpertAdminVerifyRequest(BaseModel):
    sicil_no: str = Field(..., min_length=4, max_length=24)
    approve: bool = Field(default=True)
    verified_by: str = Field(default="e-Devlet Barkod Doğrulama")
    promote_quarantined: bool = Field(default=True)


@app.post("/api/expert/register")
def expert_register(req: ExpertRegisterRequest):
    try:
        return get_expert_store().register_or_login(
            sicil_no=req.sicil_no,
            email=req.email,
            full_name=req.full_name,
            specialty=req.specialty,
            institution=req.institution,
            edevlet_barcode=req.edevlet_barcode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/expert/status/{sicil_no}")
def expert_status(sicil_no: str):
    st = get_expert_store().get_status(sicil_no)
    if st is None:
        raise HTTPException(status_code=404, detail="Bu sicil numarasıyla kayıt bulunamadı.")
    return st


@app.post("/api/expert/edevlet-doc")
async def expert_upload_edevlet(
    sicil_no: str = Form(...),
    barcode: str = Form(default=""),
    file: Optional[UploadFile] = File(default=None),
):
    data = await file.read() if file is not None else None
    try:
        return get_expert_store().attach_edevlet_document(
            sicil_no=sicil_no,
            barcode=barcode,
            filename=file.filename if file is not None else None,
            file_bytes=data,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/expert/feedback")
def expert_submit_feedback(req: ExpertFeedbackRequest):
    try:
        return get_expert_store().submit_feedback(
            sicil_no=req.sicil_no,
            study_id=req.study_id,
            report_approved=req.report_approved,
            model_probs=req.model_probs,
            expert_labels=req.expert_labels,
            slice_label=req.slice_label,
            clinical_note=req.clinical_note,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/expert/queue")
def expert_queue_summary():
    return get_expert_store().get_queue_summary()


@app.get("/api/expert/queue/export")
def expert_queue_export():
    store = get_expert_store()
    if not store.queue_jsonl_path.exists():
        store._rebuild_training_jsonl()
    return FileResponse(
        str(store.queue_jsonl_path),
        media_type="application/x-ndjson",
        filename="expert_forced_learning_queue.jsonl",
    )


@app.post("/api/expert/admin/verify")
def expert_admin_verify(
    req: ExpertAdminVerifyRequest,
    x_admin_key: Optional[str] = Header(default=None),
):
    expected = os.environ.get("RSNA_ADMIN_KEY", "").strip()
    if expected and x_admin_key != expected:
        raise HTTPException(status_code=403, detail="Geçersiz yönetici doğrulama anahtarı.")
    try:
        return get_expert_store().verify_expert(
            sicil_no=req.sicil_no,
            approve=req.approve,
            verified_by=req.verified_by,
            promote_quarantined=req.promote_quarantined,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


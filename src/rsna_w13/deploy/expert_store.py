"""Uzman Hekim (Doktor Sicil No + e-Devlet Barkodlu Belge) Doğrulama ve Forced Learning Kuyruğu.

Bu modül, RSNA W13 / MR4I Expert platformunda:
1. Doktor Sicil / Diploma Tescil No + E-posta ile uzman başvurusu alır.
2. En geç 24 saatlik doğrulama penceresi açar ve hekimin e-postasına e-Devlet
   barkodlu diploma/uzmanlık belgesi talep bildirimi oluşturur (SMTP ayarlıysa gönderir).
3. Hekimin yüklediği e-Devlet barkodlu belgeyi (PDF/görsel) + barkod kodunu SHA-256
   özetiyle arşivler.
4. Sadece e-Devlet barkoduyla doğrulanmış (`VERIFIED`) hekimlerin rapor onay/düzeltme
   tiklerini `expert_forced_learning_queue.jsonl` eğitim havuzuna (`eligible_for_training=True`)
   ekler. Doğrulanmamış hekimlerin geri bildirimleri etiket zehirlenmesini (label poisoning)
   önlemek için karantinada (`QUARANTINED_PENDING_VERIFICATION`) tutulur.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import smtplib
import sqlite3
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import TARGET_COLS, detect_output_dir

SICIL_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9\-\./]{3,23}$")
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
VERIFICATION_SLA_HOURS = 24


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def normalize_sicil(raw: str) -> str:
    return re.sub(r"\s+", "", (raw or "").strip().upper())


class ExpertVerificationStore:
    """SQLite + JSONL tabanlı uzman hekim doğrulama ve Forced Learning kayıt deposu."""

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        self.base_dir = Path(base_dir) if base_dir is not None else (detect_output_dir() / "expert_forced_learning")
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.docs_dir = self.base_dir / "edevlet_docs"
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.base_dir / "expert_registry.db"
        self.queue_jsonl_path = self.base_dir / "expert_forced_learning_queue.jsonl"
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS experts (
                    expert_id TEXT PRIMARY KEY,
                    sicil_no TEXT UNIQUE NOT NULL,
                    full_name TEXT NOT NULL,
                    specialty TEXT NOT NULL,
                    institution TEXT DEFAULT '',
                    email TEXT NOT NULL,
                    status TEXT NOT NULL,
                    verification_token TEXT NOT NULL,
                    edevlet_barcode TEXT DEFAULT '',
                    edevlet_doc_path TEXT DEFAULT '',
                    edevlet_doc_sha256 TEXT DEFAULT '',
                    created_at_utc TEXT NOT NULL,
                    sla_deadline_utc TEXT NOT NULL,
                    verified_at_utc TEXT DEFAULT '',
                    verified_by TEXT DEFAULT '',
                    email_notification_status TEXT DEFAULT 'QUEUED_NO_SMTP'
                );

                CREATE TABLE IF NOT EXISTS feedback_records (
                    feedback_id TEXT PRIMARY KEY,
                    expert_id TEXT NOT NULL,
                    sicil_no TEXT NOT NULL,
                    expert_status_at_submit TEXT NOT NULL,
                    eligible_for_training INTEGER NOT NULL DEFAULT 0,
                    study_id TEXT NOT NULL,
                    slice_label TEXT DEFAULT '',
                    report_approved INTEGER NOT NULL DEFAULT 1,
                    model_probs_json TEXT NOT NULL,
                    expert_labels_json TEXT NOT NULL,
                    clinical_note TEXT DEFAULT '',
                    created_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS email_outbox (
                    mail_id TEXT PRIMARY KEY,
                    expert_id TEXT NOT NULL,
                    recipient_email TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    body TEXT NOT NULL,
                    delivery_status TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                );
                """
            )

    def _send_or_queue_email(
        self,
        conn: sqlite3.Connection,
        expert_id: str,
        recipient_email: str,
        subject: str,
        body: str,
    ) -> str:
        """SMTP ayarlıysa gerçek e-posta gönderir; değilse denetlenebilir kuyruğa yazar."""
        smtp_host = os.environ.get("RSNA_SMTP_HOST", "").strip()
        smtp_port = int(os.environ.get("RSNA_SMTP_PORT", "587"))
        smtp_user = os.environ.get("RSNA_SMTP_USER", "").strip()
        smtp_pass = os.environ.get("RSNA_SMTP_PASS", "").strip()
        smtp_from = os.environ.get("RSNA_SMTP_FROM", smtp_user or "noreply@gmmengineering.com").strip()

        status = "QUEUED_NO_SMTP"
        if smtp_host and smtp_user and smtp_pass:
            try:
                msg = EmailMessage()
                msg["Subject"] = subject
                msg["From"] = smtp_from
                msg["To"] = recipient_email
                msg.set_content(body)
                with smtplib.SMTP(smtp_host, smtp_port, timeout=10) as server:
                    server.starttls()
                    server.login(smtp_user, smtp_pass)
                    server.send_message(msg)
                status = "SENT"
            except Exception:
                status = "FAILED_QUEUED"

        mail_id = f"MAIL-{_utc_now().strftime('%Y%m%d')}-{secrets.token_hex(3).upper()}"
        conn.execute(
            """
            INSERT INTO email_outbox (mail_id, expert_id, recipient_email, subject, body, delivery_status, created_at_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (mail_id, expert_id, recipient_email, subject, body, status, _iso(_utc_now())),
        )
        return status

    def _public_expert_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "expert_id": row["expert_id"],
            "sicil_no": row["sicil_no"],
            "full_name": row["full_name"],
            "specialty": row["specialty"],
            "institution": row["institution"],
            "email": row["email"],
            "status": row["status"],
            "is_verified": row["status"] == "VERIFIED",
            "edevlet_barcode": row["edevlet_barcode"],
            "edevlet_doc_uploaded": bool(row["edevlet_doc_path"]),
            "created_at_utc": row["created_at_utc"],
            "sla_deadline_utc": row["sla_deadline_utc"],
            "verified_at_utc": row["verified_at_utc"],
            "email_notification_status": row["email_notification_status"],
            "sla_hours": VERIFICATION_SLA_HOURS,
        }

    def register_or_login(
        self,
        sicil_no: str,
        email: str,
        full_name: str = "",
        specialty: str = "Radyoloji",
        institution: str = "",
        edevlet_barcode: str = "",
    ) -> Dict[str, Any]:
        norm_sicil = normalize_sicil(sicil_no)
        clean_email = (email or "").strip().lower()
        if not SICIL_PATTERN.match(norm_sicil):
            raise ValueError("Geçersiz Doktor Sicil / Diploma Tescil No formatı (en az 4 alfanümerik karakter).")
        if not EMAIL_PATTERN.match(clean_email):
            raise ValueError("Geçerli bir geri bildirim e-posta adresi giriniz.")

        now = _utc_now()
        deadline = now + timedelta(hours=VERIFICATION_SLA_HOURS)
        clean_barcode = (edevlet_barcode or "").strip().upper()

        with self._connect() as conn:
            existing = conn.execute("SELECT * FROM experts WHERE sicil_no = ?", (norm_sicil,)).fetchone()
            if existing is not None:
                # Mevcut kayıt varsa güncel e-posta/barkod bilgisini koru veya güncelle
                if clean_barcode and not existing["edevlet_barcode"] and existing["status"] == "PENDING_VERIFICATION":
                    conn.execute(
                        "UPDATE experts SET edevlet_barcode = ?, status = 'E_DEVLET_SUBMITTED' WHERE sicil_no = ?",
                        (clean_barcode, norm_sicil),
                    )
                    existing = conn.execute("SELECT * FROM experts WHERE sicil_no = ?", (norm_sicil,)).fetchone()
                out = self._public_expert_dict(existing)
                out["returning_user"] = True
                out["verification_token"] = existing["verification_token"]
                out["message"] = (
                    "Uzman hekim hesabınız doğrulanmış durumda. Rapor onaylarınız doğrudan Forced Learning havuzuna aktarılır."
                    if existing["status"] == "VERIFIED"
                    else "Sicil kaydınız doğrulama sürecindedir (en geç 24 saat). e-Devlet barkodlu belgenizi yükleyerek süreci hızlandırabilirsiniz."
                )
                return out

            expert_id = f"EXP-{now.strftime('%Y%m%d')}-{secrets.token_hex(3).upper()}"
            token = secrets.token_urlsafe(18)
            initial_status = "E_DEVLET_SUBMITTED" if clean_barcode else "PENDING_VERIFICATION"
            display_name = (full_name or "").strip() or f"Dr. {norm_sicil}"
            clean_spec = (specialty or "Radyoloji").strip() or "Radyoloji"

            subject = f"[MR4I Expert] Yetkinlik Doğrulama Talebi — Sicil: {norm_sicil} (e-Devlet Barkodlu Belge)"
            body = (
                f"Sayın {display_name},\n\n"
                f"MR4I Expert (RSNA Diz MR Klinik Karar Destek Sistemi) uzman hekim giriş başvurunuz alınmıştır.\n"
                f"Başvuru No: {expert_id}\n"
                f"Doktor Sicil / Tescil No: {norm_sicil}\n"
                f"Uzmanlık: {clean_spec}\n"
                f"Hedef Doğrulama Süresi: En geç {VERIFICATION_SLA_HOURS} saat ({_iso(deadline)})\n\n"
                "Yetkinlik doğrulamanızı tamamlamak için lütfen e-Devlet (turkiye.gov.tr) üzerinden alacağınız\n"
                "barkodlu Diploma / Uzmanlık Tescil Belgesi (PDF) dosyanızı ve barkod kodunuzu MR4I Expert\n"
                "Uzman Girişi panelindeki 'e-Devlet Belgesi Yükle' alanından iletiniz.\n"
                "Gelen belge e-Devlet barkod doğrulama sistemi üzerinden kontrol edilerek hesabınız aktif edilecektir.\n\n"
                "Doğrulama tamamlanana kadar yapacağınız rapor işaretlemeleri karantinada saklanır;\n"
                "onay sonrasında Forced Learning eğitim havuzuna güvenle dahil edilir.\n\n"
                "GMM Engineering · MR4I Expert (SUBÜ BMM 517)\n"
            )

            mail_status = self._send_or_queue_email(conn, expert_id, clean_email, subject, body)

            conn.execute(
                """
                INSERT INTO experts (
                    expert_id, sicil_no, full_name, specialty, institution, email,
                    status, verification_token, edevlet_barcode, created_at_utc,
                    sla_deadline_utc, email_notification_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    expert_id,
                    norm_sicil,
                    display_name,
                    clean_spec,
                    (institution or "").strip(),
                    clean_email,
                    initial_status,
                    token,
                    clean_barcode,
                    _iso(now),
                    _iso(deadline),
                    mail_status,
                ),
            )
            row = conn.execute("SELECT * FROM experts WHERE expert_id = ?", (expert_id,)).fetchone()

        out = self._public_expert_dict(row)
        out["returning_user"] = False
        out["verification_token"] = token
        out["message"] = (
            f"Başvurunuz alındı ({expert_id}). Sicil doğrulaması en geç {VERIFICATION_SLA_HOURS} saat içinde tamamlanacaktır. "
            "e-Devlet barkodlu belge talep bildirimi e-posta adresinize hazırlandı."
        )
        return out

    def get_status(self, sicil_no: str) -> Optional[Dict[str, Any]]:
        norm_sicil = normalize_sicil(sicil_no)
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM experts WHERE sicil_no = ?", (norm_sicil,)).fetchone()
            if row is None:
                return None
            out = self._public_expert_dict(row)
            cnt = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_fb,
                    SUM(CASE WHEN eligible_for_training = 1 THEN 1 ELSE 0 END) AS verified_fb
                FROM feedback_records WHERE sicil_no = ?
                """,
                (norm_sicil,),
            ).fetchone()
            out["feedback_total"] = int(cnt["total_fb"] or 0)
            out["feedback_verified_for_training"] = int(cnt["verified_fb"] or 0)
            return out

    def attach_edevlet_document(
        self,
        sicil_no: str,
        barcode: str,
        filename: Optional[str] = None,
        file_bytes: Optional[bytes] = None,
    ) -> Dict[str, Any]:
        norm_sicil = normalize_sicil(sicil_no)
        clean_barcode = (barcode or "").strip().upper()
        if not clean_barcode and not file_bytes:
            raise ValueError("e-Devlet barkod kodu veya barkodlu belge (PDF/görsel) gereklidir.")

        with self._connect() as conn:
            row = conn.execute("SELECT * FROM experts WHERE sicil_no = ?", (norm_sicil,)).fetchone()
            if row is None:
                raise KeyError(f"Sicil kaydı bulunamadı: {norm_sicil}")

            doc_path_str = row["edevlet_doc_path"]
            doc_sha = row["edevlet_doc_sha256"]
            if file_bytes:
                ext = Path(filename or "belge.pdf").suffix.lower() or ".pdf"
                if ext not in {".pdf", ".png", ".jpg", ".jpeg", ".webp"}:
                    ext = ".pdf"
                doc_sha = hashlib.sha256(file_bytes).hexdigest()
                target = self.docs_dir / f"{row['expert_id']}_{doc_sha[:10]}{ext}"
                target.write_bytes(file_bytes)
                doc_path_str = str(target)

            new_status = row["status"] if row["status"] == "VERIFIED" else "E_DEVLET_SUBMITTED"
            conn.execute(
                """
                UPDATE experts
                SET edevlet_barcode = COALESCE(NULLIF(?, ''), edevlet_barcode),
                    edevlet_doc_path = ?,
                    edevlet_doc_sha256 = ?,
                    status = ?
                WHERE sicil_no = ?
                """,
                (clean_barcode, doc_path_str, doc_sha, new_status, norm_sicil),
            )
            updated = conn.execute("SELECT * FROM experts WHERE sicil_no = ?", (norm_sicil,)).fetchone()

        out = self._public_expert_dict(updated)
        out["message"] = (
            "e-Devlet barkodlu belgeniz alındı ve doğrulama kuyruğuna eklendi. "
            f"Barkod kontrolü en geç {VERIFICATION_SLA_HOURS} saat içinde tamamlanarak e-postanıza bildirilecektir."
        )
        return out

    def verify_expert(
        self,
        sicil_no: str,
        approve: bool = True,
        verified_by: str = "e-Devlet Barkod Doğrulama",
        promote_quarantined: bool = True,
    ) -> Dict[str, Any]:
        norm_sicil = normalize_sicil(sicil_no)
        now_iso = _iso(_utc_now())
        new_status = "VERIFIED" if approve else "REJECTED"

        with self._connect() as conn:
            row = conn.execute("SELECT * FROM experts WHERE sicil_no = ?", (norm_sicil,)).fetchone()
            if row is None:
                raise KeyError(f"Sicil kaydı bulunamadı: {norm_sicil}")

            conn.execute(
                """
                UPDATE experts
                SET status = ?, verified_at_utc = ?, verified_by = ?
                WHERE sicil_no = ?
                """,
                (new_status, now_iso, verified_by, norm_sicil),
            )
            promoted_count = 0
            if approve and promote_quarantined:
                cur = conn.execute(
                    """
                    UPDATE feedback_records
                    SET eligible_for_training = 1
                    WHERE sicil_no = ? AND eligible_for_training = 0
                    """,
                    (norm_sicil,),
                )
                promoted_count = cur.rowcount

            subject = (
                f"[MR4I Expert] Yetkinliğiniz Doğrulandı — Sicil: {norm_sicil}"
                if approve
                else f"[MR4I Expert] Yetkinlik Doğrulama Bilgilendirmesi — Sicil: {norm_sicil}"
            )
            body = (
                f"Sayın {row['full_name']},\n\n"
                + (
                    f"e-Devlet barkodlu belge doğrulamanız tamamlandı. Artık MR4I Expert üzerinde onayladığınız "
                    f"raporlar doğrudan Forced Learning (V56 korumalı) eğitim havuzuna dahil edilecektir.\n"
                    f"Önceki bekleyen kayıtlarınızdan eğitim havuzuna aktarılan: {promoted_count}\n"
                    if approve
                    else "İletilen belge/sicil bilgileri e-Devlet barkod kontrolünden geçemedi. "
                    "Lütfen güncel barkodlu belgenizi yeniden yükleyiniz.\n"
                )
            )
            self._send_or_queue_email(conn, row["expert_id"], row["email"], subject, body)
            updated = conn.execute("SELECT * FROM experts WHERE sicil_no = ?", (norm_sicil,)).fetchone()

        if approve:
            self._rebuild_training_jsonl()

        out = self._public_expert_dict(updated)
        out["promoted_feedback_count"] = promoted_count
        return out

    def submit_feedback(
        self,
        sicil_no: str,
        study_id: str,
        report_approved: bool,
        model_probs: Dict[str, float],
        expert_labels: Dict[str, Optional[int]],
        slice_label: str = "",
        clinical_note: str = "",
    ) -> Dict[str, Any]:
        norm_sicil = normalize_sicil(sicil_no)
        with self._connect() as conn:
            expert = conn.execute("SELECT * FROM experts WHERE sicil_no = ?", (norm_sicil,)).fetchone()
            if expert is None:
                raise KeyError("Önce Uzman Girişi üzerinden Doktor Sicil No ve e-posta ile kayıt olmalısınız.")

            is_verified = expert["status"] == "VERIFIED"
            fb_id = f"FB-{_utc_now().strftime('%Y%m%d')}-{secrets.token_hex(3).upper()}"
            now_iso = _iso(_utc_now())

            clean_probs = {k: round(float(model_probs.get(k, 0.0)), 4) for k in TARGET_COLS}
            clean_labels: Dict[str, Optional[int]] = {}
            for k in TARGET_COLS:
                v = expert_labels.get(k)
                if v is None:
                    clean_labels[k] = 1 if (report_approved and clean_probs[k] >= 0.50) else (0 if report_approved else None)
                else:
                    clean_labels[k] = 1 if int(v) >= 1 else 0

            conn.execute(
                """
                INSERT INTO feedback_records (
                    feedback_id, expert_id, sicil_no, expert_status_at_submit,
                    eligible_for_training, study_id, slice_label, report_approved,
                    model_probs_json, expert_labels_json, clinical_note, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fb_id,
                    expert["expert_id"],
                    norm_sicil,
                    expert["status"],
                    1 if is_verified else 0,
                    (study_id or "UNKNOWN_STUDY").strip(),
                    (slice_label or "").strip(),
                    1 if report_approved else 0,
                    json.dumps(clean_probs, ensure_ascii=False),
                    json.dumps(clean_labels, ensure_ascii=False),
                    (clinical_note or "").strip()[:1000],
                    now_iso,
                ),
            )

        if is_verified:
            self._rebuild_training_jsonl()

        return {
            "feedback_id": fb_id,
            "expert_id": expert["expert_id"],
            "sicil_no": norm_sicil,
            "expert_status": expert["status"],
            "eligible_for_training": is_verified,
            "queue_state": "VERIFIED_FORCED_LEARNING" if is_verified else "QUARANTINED_PENDING_VERIFICATION",
            "study_id": study_id,
            "report_approved": bool(report_approved),
            "created_at_utc": now_iso,
            "message": (
                "Rapor onayı doğrulandı ve Forced Learning (Gold-Tier) eğitim havuzuna eklendi."
                if is_verified
                else "Rapor geri bildiriminiz karantinada kaydedildi. Sicil + e-Devlet doğrulamanız (≤24 saat) tamamlandığında otomatik olarak Forced Learning havuzuna aktarılacaktır."
            ),
        }

    def _rebuild_training_jsonl(self) -> int:
        """Yalnızca VERIFIED hekimlere ait kayıtları Colab/PyTorch Forced Learning JSONL dosyasına yazar."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT f.*, e.specialty
                FROM feedback_records f
                JOIN experts e ON e.expert_id = f.expert_id
                WHERE f.eligible_for_training = 1 AND e.status = 'VERIFIED'
                ORDER BY f.created_at_utc ASC
                """
            ).fetchall()

        lines: List[str] = []
        for r in rows:
            rec = {
                "feedback_id": r["feedback_id"],
                "expert_id": r["expert_id"],
                "expert_specialty": r["specialty"],
                "study_id": r["study_id"],
                "slice_label": r["slice_label"],
                "report_approved": bool(r["report_approved"]),
                "model_probs": json.loads(r["model_probs_json"]),
                "expert_labels": json.loads(r["expert_labels_json"]),
                "clinical_note": r["clinical_note"],
                "created_at_utc": r["created_at_utc"],
                "v56_guard_min_base_weight": 0.82,
            }
            lines.append(json.dumps(rec, ensure_ascii=False))

        self.queue_jsonl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return len(lines)

    def get_queue_summary(self) -> Dict[str, Any]:
        with self._connect() as conn:
            exp_stats = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_experts,
                    SUM(CASE WHEN status = 'VERIFIED' THEN 1 ELSE 0 END) AS verified_experts,
                    SUM(CASE WHEN status IN ('PENDING_VERIFICATION', 'E_DEVLET_SUBMITTED') THEN 1 ELSE 0 END) AS pending_experts
                FROM experts
                """
            ).fetchone()
            fb_stats = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_feedback,
                    SUM(CASE WHEN eligible_for_training = 1 THEN 1 ELSE 0 END) AS eligible_feedback,
                    SUM(CASE WHEN eligible_for_training = 0 THEN 1 ELSE 0 END) AS quarantined_feedback
                FROM feedback_records
                """
            ).fetchone()
            recent = conn.execute(
                """
                SELECT feedback_id, study_id, expert_status_at_submit, eligible_for_training, report_approved, created_at_utc
                FROM feedback_records
                ORDER BY created_at_utc DESC
                LIMIT 10
                """
            ).fetchall()

        return {
            "total_experts": int(exp_stats["total_experts"] or 0),
            "verified_experts": int(exp_stats["verified_experts"] or 0),
            "pending_experts": int(exp_stats["pending_experts"] or 0),
            "total_feedback": int(fb_stats["total_feedback"] or 0),
            "eligible_for_forced_learning": int(fb_stats["eligible_feedback"] or 0),
            "quarantined_pending_verification": int(fb_stats["quarantined_feedback"] or 0),
            "queue_jsonl_path": str(self.queue_jsonl_path),
            "v56_monotonic_guard": {"min_base_weight": 0.82, "oof_gold_auc_gate": True},
            "recent_feedback": [dict(r) for r in recent],
        }

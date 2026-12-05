"""V56/V60 Single-Line Operational Tree & Institutional Sector Memory (Cross-Platform)."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


class SingleLineOperationalTree:
    """[Dunya] -> [Ulke] -> [Baskent] hiyerarşik tek satır log formatı (V56-V60)."""

    def __init__(self) -> None:
        self.t0 = time.time()
        self.events: List[Dict[str, Any]] = []

    @staticmethod
    def fmt_elapsed(sec: float) -> str:
        sec = max(0.0, float(sec))
        if sec < 60.0:
            return f"{sec:05.2f}s"
        m, s = divmod(int(sec), 60)
        h, m = divmod(m, 60)
        return f"{h:02d}h{m:02d}m{s:02d}s" if h > 0 else f"{m:02d}m{s:02d}s"

    def emit(
        self,
        world: str,
        country: str,
        capital: str,
        gold_auc: Optional[float] = None,
        pseudo_auc: Optional[float] = None,
        cost_s: float = 0.0,
        status: str = "OK",
    ) -> str:
        g_txt = f"{gold_auc:.4f}" if gold_auc is not None and not math.isnan(gold_auc) else "  --  "
        p_txt = f"{pseudo_auc:.4f}" if pseudo_auc is not None and not math.isnan(pseudo_auc) else "  --  "
        elapsed = self.fmt_elapsed(time.time() - self.t0)
        line = (
            f"[{elapsed}] [{world}] -> [{country}] -> [{capital}] | "
            f"GoldAUC={g_txt} | WeakAUC={p_txt} | Cost={cost_s:5.2f}s | {status}"
        )
        print(line, flush=True)
        self.events.append(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "world": world,
                "country": country,
                "capital": capital,
                "gold_auc": None if gold_auc is None or math.isnan(gold_auc) else round(float(gold_auc), 5),
                "weak_auc": None if pseudo_auc is None or math.isnan(pseudo_auc) else round(float(pseudo_auc), 5),
                "cost_s": round(float(cost_s), 3),
                "status": status,
            }
        )
        return line


@dataclass
class InstitutionalSectorMemory:
    """Kurumsal Sektör Hafızası: süre, ΔAUC/Cost verimliliği ve nedensellik zinciri."""

    path: Path
    records: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    self.records = loaded[-200:]
            except Exception:
                self.records = []

    def register(
        self,
        sector: str,
        elapsed_s: float,
        delta_auc: float,
        problem: str,
        solution: str,
        result_txt: str,
        next_step: str,
    ) -> Dict[str, Any]:
        eff = float(delta_auc) / max(float(elapsed_s), 0.01)
        entry = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "sector": sector,
            "elapsed_s": round(float(elapsed_s), 3),
            "delta_auc": round(float(delta_auc), 5),
            "auc_per_sec": round(eff, 6),
            "problem": problem,
            "solution": solution,
            "result": result_txt,
            "next_step": next_step,
        }
        self.records.append(entry)
        self.save()
        return entry

    def save(self) -> None:
        self.path.write_text(
            json.dumps(self.records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

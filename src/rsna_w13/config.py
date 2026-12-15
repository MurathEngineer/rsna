"""Merkezi yapılandırma, cross-platform yol çözümleyici ve donanım koruması."""

from __future__ import annotations

import os
import platform
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

TARGET_COLS: List[str] = [
    "ACL",
    "MCL",
    "Medial Meniscus",
    "Lateral Meniscus",
    "Medial OA",
    "Lateral OA",
    "PF OA",
    "Effusion",
    "Synovitis",
    "Baker's",
    "Contusion",
    "Fracture",
]

# V56 MATOZ Otorite Rolleri: Dekanlar (yüksek güven) ve Bölüm Başkanları (rehberlik alanlar)
DEAN_PATHOLOGIES: List[str] = [
    "Baker's",
    "MCL",
    "Lateral OA",
    "Effusion",
    "Medial OA",
    "Lateral Meniscus",
]

CHAIR_PATHOLOGIES: List[str] = [
    "ACL",
    "Medial Meniscus",
    "PF OA",
    "Synovitis",
    "Contusion",
    "Fracture",
]

# Anatomik komşuluk haritası: Bölüm Başkanı -> Kendisine danışmanlık veren Dekanlar
DEAN_TO_CHAIR_GRAPH: Dict[str, List[str]] = {
    "ACL": ["Effusion", "MCL", "Lateral Meniscus"],
    "Medial Meniscus": ["Medial OA", "Effusion", "MCL"],
    "PF OA": ["Medial OA", "Lateral OA", "Effusion"],
    "Synovitis": ["Effusion", "Baker's", "Medial OA"],
    "Contusion": ["Effusion", "MCL", "Lateral Meniscus"],
    "Fracture": ["Effusion", "MCL", "Medial OA"],
}

PLANES: Tuple[str, str, str] = ("Sagittal", "Coronal", "Axial")


def _w14_roots() -> List[Path]:
    """Aranacak kök dizinler: RSNA_W14_DIR env, C:\\w14 (kısa yol), D:\\w14, W: (subst), ~/w14 (Linux)."""
    roots: List[Path] = []
    env_root = os.environ.get("RSNA_W14_DIR")
    if env_root:
        roots.append(Path(env_root))
    roots += [Path(r"C:\w14"), Path(r"D:\w14"), Path("W:\\"), Path(__file__).resolve().parents[3].parent / "W14", Path.home() / "w14"]
    return roots


def resolve_d_path(folder_name: str) -> Path:
    """<kök>\\<folder_name> arar (env, C:\\w14, D:\\w14, W:\\, ~/w14); yoksa eski D:\\<folder_name>."""
    roots = _w14_roots()
    for root in roots:
        cand = root / folder_name
        if cand.exists():
            return cand
    legacy_path = Path(rf"D:\{folder_name}")
    if legacy_path.exists():
        return legacy_path
    for root in roots:
        if root.exists():
            return root / folder_name
    return legacy_path


def remap_moved_d_path(raw_path: str | Path) -> Path:
    """Önbellekteki eski D:\\... yollarını taşınmış C:\\w14\\... veya D:\\w14\\... konumuna otomatik eşler."""
    p = Path(raw_path)
    if p.exists():
        return p
    s = str(raw_path)
    low = s.lower()
    for folder in (
        "rsna-knee-abnormality-detection",
        "rsna_w13_artifacts",
        "rsna_raw_dicom",
        "rsna_w13_venv",
    ):
        legacy_prefix = f"d:\\{folder}"
        w14_prefix = f"d:\\w14\\{folder}"
        if low.startswith(legacy_prefix):
            rel = s[3:]
            for cand in (Path("C:\\w14\\" + rel), Path("D:\\w14\\" + rel)):
                if cand.exists():
                    return cand
        elif low.startswith(w14_prefix):
            rel = s[7:]
            for cand in (Path("C:\\w14\\" + rel), Path("D:\\" + rel)):
                if cand.exists():
                    return cand
    return p


def detect_compute_device() -> Tuple[str, Optional[str], float]:
    """Güvenli CUDA GPU algılama (SUBÜ YAZEM RTX GPU -> cuda; eski sürücü/CPU PC -> cpu).

    RSNA_FORCE_CPU=1 ortam değişkeni ile her zaman CPU'ya zorlanabilir.
    """
    if os.environ.get("RSNA_FORCE_CPU", "").strip().lower() in ("1", "true", "yes"):
        return ("cpu", None, 0.0)
    try:
        import torch

        if torch.cuda.is_available():
            # Eski sürücü veya uyumsuz CUDA derlemesinde güvenli fallback için küçük duman testi
            _probe = torch.zeros(1, device="cuda")
            _ = float(_probe.item())
            props = torch.cuda.get_device_properties(0)
            vram_gb = round(props.total_memory / (1024**3), 2)
            return ("cuda", str(props.name), vram_gb)
    except Exception:
        pass
    return ("cpu", None, 0.0)


def detect_data_dir() -> Path:
    """Öncelik sırası: RSNA_DATA_DIR env -> C:\\w14 -> D:\\w14 -> D: -> Kaggle -> W08 data."""
    env_dir = os.environ.get("RSNA_DATA_DIR")
    if env_dir and Path(env_dir).exists():
        return Path(env_dir)

    candidates = [root / name for name in ("rsna-knee-abnormality-detection", "rsna_raw_dicom") for root in _w14_roots()] + [
        Path(r"D:\rsna-knee-abnormality-detection"),
        Path(r"D:\rsna_raw_dicom"),
        Path("/kaggle/input/rsna-knee-abnormality-detection"),
        Path("/kaggle/input/competitions/rsna-knee-abnormality-detection"),
        Path(__file__).resolve().parents[3].parent / "W08 data",
    ]
    for cand in candidates:
        if cand.exists() and (cand / "train.csv").exists():
            return cand
    return resolve_d_path("rsna-knee-abnormality-detection")


def detect_output_dir() -> Path:
    """Çıktı, model ağırlıkları, CV raporları ve submission klasörü (C:\\w14 / D:\\w14 öncelikli)."""
    env_out = os.environ.get("RSNA_OUT_DIR")
    if env_out:
        out = Path(env_out)
    elif Path("/kaggle/working").exists():
        out = Path("/kaggle/working/w13_outputs")
    elif any(r.exists() for r in _w14_roots()) or Path("D:\\").exists():
        out = resolve_d_path("rsna_w13_artifacts")
    else:
        out = Path(__file__).resolve().parents[3] / "artifacts"
    out.mkdir(parents=True, exist_ok=True)
    return out


def get_system_resources() -> Dict[str, float | str | int | bool]:
    """Windows ve Linux uyumlu güvenli RAM / Disk / CPU / NVIDIA GPU ölçümü (psutil gerekmez)."""
    info: Dict[str, float | str | int | bool] = {
        "os": platform.system(),
        "cpu_cores": os.cpu_count() or 4,
        "ram_total_gb": 0.0,
        "ram_avail_gb": 0.0,
        "ram_used_pct": 0.0,
    }
    try:
        if platform.system() == "Windows":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            info["ram_total_gb"] = round(stat.ullTotalPhys / (1024**3), 2)
            info["ram_avail_gb"] = round(stat.ullAvailPhys / (1024**3), 2)
            info["ram_used_pct"] = float(stat.dwMemoryLoad)
        elif Path("/proc/meminfo").exists():
            mem_total, mem_avail = 0, 0
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    mem_total = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    mem_avail = int(line.split()[1])
            if mem_total > 0:
                info["ram_total_gb"] = round(mem_total / (1024**2), 2)
                info["ram_avail_gb"] = round(mem_avail / (1024**2), 2)
                info["ram_used_pct"] = round(100.0 * (1.0 - mem_avail / mem_total), 1)
    except Exception:
        pass

    try:
        if Path(r"C:\w14").exists():
            disk_path = Path("C:\\")
        elif Path("D:\\").exists():
            disk_path = Path("D:\\")
        else:
            disk_path = Path.cwd()
        usage = shutil.disk_usage(disk_path)
        info["disk_path"] = str(disk_path)
        info["disk_free_gb"] = round(usage.free / (1024**3), 2)
        info["disk_total_gb"] = round(usage.total / (1024**3), 2)
        info["disk_used_pct"] = round(100.0 * usage.used / max(usage.total, 1), 1)
    except Exception:
        pass

    dev, gpu_name, vram_gb = detect_compute_device()
    info["gpu_available"] = dev == "cuda"
    info["gpu_name"] = gpu_name or "CPU"
    info["gpu_vram_gb"] = vram_gb
    return info


@dataclass
class W13Config:
    """W13 proje hiperparametreleri (8 GB RAM & 4 GB VRAM güvenli varsayılanlar)."""

    data_dir: Path = field(default_factory=detect_data_dir)
    output_dir: Path = field(default_factory=detect_output_dir)
    n_folds: int = 5
    seed: int = 42
    image_size: int = 224
    slices_per_plane: int = 8
    num_workers: int = 0  # Windows + Kaggle GDCM deadlock engelleyici (V19 dersi)
    batch_size: int = 8  # 8 GB RAM / 4 GB VRAM güvenli
    learning_rate: float = 3e-4
    weight_decay: float = 2e-2
    ema_decay: float = 0.995
    gold_oversample: int = 12
    advisor_min_base_weight: float = 0.82  # V56 Best Practice monotonik koruma
    abstention_low: float = 0.38
    abstention_high: float = 0.62
    backbone_name: str = "efficientnet_b0"  # efficientnet_b0 | resnet18 | convnext_tiny
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: Tuple[int, int] = (8, 8)
    window_low_pct: float = 0.5
    window_high_pct: float = 99.5
    max_ram_pct: float = 82.0

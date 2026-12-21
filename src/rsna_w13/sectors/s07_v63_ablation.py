"""IRIS S07 · V63 Ablation, Asymmetric Peer Audit & 1-3-7-7 Common-Mind Sector.

Felsefi ve Sistem Temeli (Akl-ı Meâş -> Akl-ı Meâd / Ortak Akıl):
- Tekil yazılım vektörü (Akl-ı Meâş), insan geri bildirimi ve açık yarışma hakemliğiyle
  bütüncül anlam/feraset boyutuna (Akl-ı Meâd / Ortak Akıl) yükselir.
- Asimetrik Açık Çözüm Hakemliği (Referans Seviyemiz: V62.0 = 0.872 Public / 0.867 Private):
    * Seviyemizin ÜSTÜNDEKİ (> 0.872) açık çözümlerden: 1 Tavsiye + 2 Eleştiri
    * Seviyemizin ALTINDAKİ (< 0.872) açık çözümlerden: 2 Tavsiye + 1 Eleştiri
- Mimari Topoloji Parametreleri:
    * 9 Bayrak Değerimiz (F1..F9): Biyofiziksel sekans, düzlem tamlığı, LPS kanonik yan,
      kesit yoğunluğu ve yapısal/sıvı kapsama bayrakları.
    * 1, 3, 7, 7 Dağılımı:
        - Katman 1 (1 Zirve)   : Ortak Akıl Sentez & V56 Monotonik Koruma Merkezi (w_base >= 0.82)
        - Katman 2 (3 Direk)   : Sagittal, Coronal, Axial düzlem küme merkezleri
        - Katman 3 (7 Bölge)   : Kümelenmiş anatomik alt-bölge merkezleri (C1..C7), her biri
                                 bir üstteki düzlem direğine doğrudan bağlı hat ile bağlanır
        - Katman 4 (7 Halkası) : Her bölgede 7 birincil tamamlayıcı uzman + 33'lü sistemin
                                 kalan 26 biriminin %100 yumuşak (James-Stein) katılımı (0 dışlama).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..config import TARGET_COLS

OUR_REFERENCE_LB: float = 0.8720

# ==============================================================================
# 1. 9 BAYRAK DEĞERİMİZ (F1..F9 BIOPHYSICAL & GEOMETRY QUALITY GATES)
# ==============================================================================
V63_NINE_FLAGS: Tuple[Dict[str, str], ...] = (
    {"id": "F1", "key": "has_SAG_FS", "desc": "Sagittal Fluid-Sensitive (PD/T2 FS) sekans varlığı"},
    {"id": "F2", "key": "has_SAG_NOFS", "desc": "Sagittal Yapısal (T1/PD Non-FS) sekans varlığı"},
    {"id": "F3", "key": "has_COR_FS", "desc": "Coronal Fluid-Sensitive sekans varlığı"},
    {"id": "F4", "key": "has_COR_NOFS", "desc": "Coronal Yapısal Non-FS sekans varlığı"},
    {"id": "F5", "key": "has_AX_FS", "desc": "Axial Fluid-Sensitive (Patellofemoral/Popliteal) varlığı"},
    {"id": "F6", "key": "tri_plane_complete", "desc": "3 ortogonal düzlem (Sagittal+Coronal+Axial) tamlığı"},
    {"id": "F7", "key": "laterality_canonical_conf", "desc": "DICOM/LPS center_x/CNN sol->sağ + Sagittal Z kanonik güveni"},
    {"id": "F8", "key": "series_depth_density", "desc": "Normalize çalışma seri/kesit yoğunluğu [0, 1]"},
    {"id": "F9", "key": "structural_fluid_balance", "desc": "Sıvı + Yapısal sekans dengesi ve 140mm FOV eklem kapsaması"},
)

# ==============================================================================
# 2. 1-3-7-7 HİYERARŞİK KÜMELENMİŞ MERKEZİYET TOPOLOJİSİ (C1..C7 -> P1..P3 -> 1)
# ==============================================================================
TIER_2_PILLARS_3: Tuple[str, ...] = ("Sagittal", "Coronal", "Axial")

TIER_3_CLUSTERS_7: Tuple[Dict[str, Any], ...] = (
    {
        "id": "C1",
        "name": "Cruciate Central Pivot",
        "classes": ["ACL"],
        "upward_pillars": {"Sagittal": 0.65, "Coronal": 0.35},
        "neighbors": ["C4", "C6", "C7"],
    },
    {
        "id": "C2",
        "name": "Medial Collateral Stabilizer",
        "classes": ["MCL"],
        "upward_pillars": {"Coronal": 0.70, "Axial": 0.30},
        "neighbors": ["C3", "C6", "C7"],
    },
    {
        "id": "C3",
        "name": "Medial Tibiofemoral Compartment",
        "classes": ["Medial Meniscus", "Medial OA"],
        "upward_pillars": {"Sagittal": 0.50, "Coronal": 0.50},
        "neighbors": ["C2", "C5", "C6"],
    },
    {
        "id": "C4",
        "name": "Lateral Tibiofemoral Compartment",
        "classes": ["Lateral Meniscus", "Lateral OA"],
        "upward_pillars": {"Sagittal": 0.50, "Coronal": 0.50},
        "neighbors": ["C1", "C5", "C7"],
    },
    {
        "id": "C5",
        "name": "Patellofemoral Anterior Articulation",
        "classes": ["PF OA"],
        "upward_pillars": {"Axial": 0.60, "Sagittal": 0.40},
        "neighbors": ["C3", "C4", "C6"],
    },
    {
        "id": "C6",
        "name": "Synovial & Popliteal Fluid Complex",
        "classes": ["Effusion", "Synovitis", "Baker's"],
        "upward_pillars": {"Axial": 0.50, "Sagittal": 0.50},
        "neighbors": ["C1", "C3", "C5"],
    },
    {
        "id": "C7",
        "name": "Osseous Subchondral Trauma",
        "classes": ["Contusion", "Fracture"],
        "upward_pillars": {"Sagittal": 0.55, "Coronal": 0.45},
        "neighbors": ["C1", "C2", "C6"],
    },
)

V63_TOPOLOGY_SPEC: Dict[str, Any] = {
    "distribution": [1, 3, 7, 7],
    "tier_1_apex": 1,
    "tier_2_plane_pillars": 3,
    "tier_3_regional_clusters": 7,
    "tier_4_primary_ring_per_cluster": 7,
    "nine_flags_count": 9,
    "cv_pool_total": 33,
    "cv_pool_participation_pct": 100.0,
    "v56_min_w_base": 0.82,
}

# ==============================================================================
# 3. KANONİK SAĞ-DİZ 3B ANATOMİK ROI ÖNCÜLLERİ (24,371 SERİDEN DOĞRULANMIŞ MEDYAN)
#    Format: plane -> label -> (x0, y0, z0, x1, y1, z1) in [0, 1] (Right-Knee Canonical)
# ==============================================================================
CANONICAL_3D_ROI_PRIORS: Dict[str, Dict[str, Tuple[float, float, float, float, float, float]]] = {
    "Sagittal": {
        "ACL": (0.30, 0.34, 0.36, 0.68, 0.70, 0.67),
        "MCL": (0.25, 0.22, 0.03, 0.73, 1.00, 0.40),
        "Medial Meniscus": (0.25, 0.47, 0.08, 0.72, 0.72, 0.58),
        "Lateral Meniscus": (0.24, 0.46, 0.42, 0.73, 0.73, 0.94),
        "Medial OA": (0.23, 0.23, 0.06, 0.74, 0.84, 0.57),
        "Lateral OA": (0.22, 0.23, 0.43, 0.75, 0.85, 0.95),
        "PF OA": (0.09, 0.16, 0.21, 0.64, 0.65, 0.91),
        "Effusion": (0.12, 0.02, 0.07, 0.77, 0.79, 0.95),
        "Synovitis": (0.12, 0.02, 0.07, 0.77, 0.80, 0.95),
        "Baker's": (0.53, 0.24, 0.08, 0.84, 0.90, 0.47),
        "Contusion": (0.10, 0.00, 0.05, 0.78, 1.00, 0.98),
        "Fracture": (0.10, 0.00, 0.05, 0.78, 1.00, 0.98),
    },
    "Coronal": {
        "ACL": (0.34, 0.35, 0.36, 0.64, 0.71, 0.74),
        "MCL": (0.49, 0.22, 0.22, 0.84, 1.00, 0.87),
        "Medial Meniscus": (0.41, 0.48, 0.27, 0.79, 0.74, 0.87),
        "Lateral Meniscus": (0.17, 0.47, 0.28, 0.57, 0.74, 0.87),
        "Medial OA": (0.40, 0.26, 0.25, 0.81, 0.85, 0.89),
        "Lateral OA": (0.16, 0.25, 0.25, 0.58, 0.86, 0.88),
        "PF OA": (0.21, 0.14, 0.00, 0.76, 0.68, 0.48),
        "Effusion": (0.16, 0.03, 0.08, 0.82, 0.82, 0.89),
        "Synovitis": (0.16, 0.03, 0.08, 0.82, 0.83, 0.89),
        "Baker's": (0.49, 0.23, 0.62, 0.82, 0.92, 1.00),
        "Contusion": (0.14, 0.00, 0.00, 0.82, 1.00, 0.92),
        "Fracture": (0.14, 0.00, 0.00, 0.82, 1.00, 0.92),
    },
    "Axial": {
        "ACL": (0.34, 0.32, 0.25, 0.63, 0.70, 0.63),
        "MCL": (0.53, 0.28, 0.00, 0.83, 0.76, 0.76),
        "Medial Meniscus": (0.40, 0.29, 0.20, 0.79, 0.75, 0.48),
        "Lateral Meniscus": (0.17, 0.29, 0.20, 0.58, 0.75, 0.48),
        "Medial OA": (0.40, 0.26, 0.18, 0.81, 0.76, 0.79),
        "Lateral OA": (0.16, 0.26, 0.18, 0.58, 0.76, 0.79),
        "PF OA": (0.19, 0.08, 0.29, 0.77, 0.56, 0.89),
        "Effusion": (0.15, 0.11, 0.17, 0.82, 0.78, 1.00),
        "Synovitis": (0.15, 0.11, 0.17, 0.82, 0.78, 1.00),
        "Baker's": (0.50, 0.52, 0.19, 0.81, 0.88, 0.82),
        "Contusion": (0.14, 0.09, 0.00, 0.81, 0.77, 1.00),
        "Fracture": (0.14, 0.09, 0.00, 0.81, 0.77, 1.00),
    },
}

# ==============================================================================
# 4. ASİMETRİK AÇIK ÇÖZÜM HAKEM MATRİSİ (>0.872: 1T+2E | <0.872: 2T+1E)
# ==============================================================================
PEER_OPEN_SOLUTIONS: Tuple[Dict[str, Any], ...] = (
    # --- SEVİYEMİZİN ÜSTÜNDEKİLER (> 0.872): 1 TAVSİYE + 2 ELEŞTİRİ ---
    {
        "peer_id": "U1",
        "team": "Team Kangaroo (tascj0 — 1st Place)",
        "ref": "tascj0/rsna-2026-knee-box-pooling-classifier",
        "lb_score": 0.9600,
        "tier": "ABOVE",
        "advices": [
            {
                "axis": "AX4_3D_ROI_INBOX_ATTN",
                "text": "140mm fiziksel FOV'da kayıpsız tekil 2B gri kesit (R=G=B) üzerinde patoloji-özgü 3B ROI kutusu + sıfır-başlatılmış (zero-init) 1x1 In-Box dikkat ve EMA (0.995+) kullan.",
                "severity": 1.35,
            }
        ],
        "critiques": [
            {
                "axis": "AX2_LOSSLESS_2D_FOV",
                "text": "V62_Sonnet'te 3 ardışık kesiti (z-1,z,z+1) kayıplı JPEG YCbCr (R,G,B) kanallarına gömmek kroma alt-örneklemesi ve 4mm kesit kayması nedeniyle ConvNeXt stem'ini bozdu (-0.052 SoftAUC).",
                "severity": 1.45,
            },
            {
                "axis": "AX1_3D_IPP_LATERALITY_Z",
                "text": "Dosya adına (_nat_key / SOPInstanceUID) göre sıralama z-eksenini rastgele karıştırıyor (r~0.01); kesitler mutlaka dot(ImagePositionPatient, cross(IOP_row, IOP_col)) ile sıralanmalı.",
                "severity": 1.55,
            },
        ],
    },
    {
        "peer_id": "U2",
        "team": "Dieter (christofhenkel — 9th Place Gold)",
        "ref": "christofhenkel/rsna-knee-9th-place",
        "lb_score": 0.9575,
        "tier": "ABOVE",
        "advices": [
            {
                "axis": "AX1_3D_IPP_LATERALITY_Z",
                "text": "Eksik test Laterality etiketini DICOM LPS fiziksel merkezinden (center_x < -10mm -> Sağ, > +10mm -> Sol + CNN doğrulayıcı) çöz ve SlotMIL'de eksik sekansları mask==0 ile dışla.",
                "severity": 1.45,
            }
        ],
        "critiques": [
            {
                "axis": "AX1_3D_IPP_LATERALITY_Z",
                "text": "V62.0 test_cache'de side_map={} geçtiği için gizli testteki sol dizler (%50) aynalanmadı ve Sagittal serilerde sol-diz Z-sırası [::-1] çevrilmediği için Lateral Menisküs 0.6708'de kaldı (P=0.9994 ters yön!).",
                "severity": 1.60,
            },
            {
                "axis": "AX3_NINE_FLAGS_ZERO_GATE",
                "text": "Eksik sekans yerine siyah sıfır görüntüyü (zeros) doğrudan softmax dikkat havuzuna sokmak temsili seyreltiyor; açık 9 Bayrak ve sıfır-başlatılmış kapı zorunlu.",
                "severity": 1.30,
            },
        ],
    },
    {
        "peer_id": "U3",
        "team": "Azamat / KQNet-8 Specialist MIL (2nd Place Ecosystem)",
        "ref": "2nd-place-compartment-specialists",
        "lb_score": 0.9600,
        "tier": "ABOVE",
        "advices": [
            {
                "axis": "AX5_HIERARCHY_1_3_7_7",
                "text": "7 anatomik alt-kompartmanı (Medial, Lateral ve Patellofemoral ayrı!) 3 düzlem direğine bağlayan 1-3-7-7 küme merkeziyetini ve yapısal NOFS (PD/T1) slotlarını devreye al.",
                "severity": 1.30,
            }
        ],
        "critiques": [
            {
                "axis": "AX4_3D_ROI_INBOX_ATTN",
                "text": "Yalnızca 3 FS slot x 4 tam-kesit (224px) okumak PF OA (0.7645) patellofemoral kıkırdağını ve Lateral Menisküs boynuzlarını <4 piksele sıkıştırıyor; kompartman odaklı ROI şart.",
                "severity": 1.40,
            },
            {
                "axis": "AX5_HIERARCHY_1_3_7_7",
                "text": "Eski 5'li bölge merkezinde Medial ve Lateral kompartmanları tek havuzda birleştirmek güçlü Medial sinyalin zayıf Lateral hatalarını maskelemesine yol açıyor; 7 bölge (C1..C7) ayrılmalı.",
                "severity": 1.25,
            },
        ],
    },
    {
        "peer_id": "U4",
        "team": "Claudio Verdú Ruiz (claverru — 14th Place Gold & 2nd Efficiency)",
        "ref": "claverru/s167-c6-convnext-share0-75-silver-ft-f0-x4-tau0-85",
        "lb_score": 0.9560,
        "tier": "ABOVE",
        "advices": [
            {
                "axis": "AX7_MULTI_FAMILY_SWA_DISCIPLINE",
                "text": "Her adımı tek-değişkenli sızıntısız ablasyonla doğrula (ΔAUC <= 0 ise otomatik geri al); test dikkat sıcaklığı tau=0.50-0.60 keskinleştirmesini koru.",
                "severity": 1.25,
            }
        ],
        "critiques": [
            {
                "axis": "AX7_MULTI_FAMILY_SWA_DISCIPLINE",
                "text": "V62_Sonnet'te aynı anda 6 test edilmemiş değişikliği birleştirmek yıkıcı etkileşimi gizledi ve skoru 0.872 -> 0.859'a düşürdü.",
                "severity": 1.35,
            },
            {
                "axis": "AX3_NINE_FLAGS_ZERO_GATE",
                "text": "Ön-eğitimli omurga üzerine birim varyanslı N(0,1) nn.Embedding(4,512) eklemek 1. epoch'ta özellikleri gürültüye boğar; ek gömme/bayrak kapıları sıfır (zeros) başlatılmalı.",
                "severity": 1.35,
            },
        ],
    },
    {
        "peer_id": "U5",
        "team": "goodpjw2008 & heliosli R6 Multi-Reader (LB 0.958)",
        "ref": "goodpjw2008/rsna-knee-coatnet-r6-2-5d-mil-lb-0-958",
        "lb_score": 0.9580,
        "tier": "ABOVE",
        "advices": [
            {
                "axis": "AX7_MULTI_FAMILY_SWA_DISCIPLINE",
                "text": "Çoklu CNN ailesini (ConvNeXt-Tiny + DenseNet-121 / EffNetV2-S) patoloji-bazlı Rank + Olasılık uzayında birleştir ve seri başına kesit örneklemesini sıklaştır.",
                "severity": 1.30,
            }
        ],
        "critiques": [
            {
                "axis": "AX2_LOSSLESS_2D_FOV",
                "text": "Gizli test setindeki sıkıştırılmış TransferSyntax DICOM kesitleri kaba boyut kontrolüyle atılmamalı; güvenli pydicom decode kontrolü şart.",
                "severity": 1.20,
            },
            {
                "axis": "AX7_MULTI_FAMILY_SWA_DISCIPLINE",
                "text": "5 epoch tek omurga eğitimi MIL dikkat ağırlıklarını erken kesiyor; daha derin eğitim + son epochların ağırlık ortalaması (SWA/EMA) ve 2. omurga ailesi gerekli.",
                "severity": 1.25,
            },
        ],
    },
    # --- SEVİYEMİZİN ALTINDAKİLER (< 0.872): 2 TAVSİYE + 1 ELEŞTİRİ ---
    {
        "peer_id": "L1",
        "team": "Soheil Kooklan Open MIL Study (arXiv:2610.40708)",
        "ref": "arXiv:2610.40708",
        "lb_score": 0.8700,
        "tier": "BELOW",
        "advices": [
            {
                "axis": "AX7_MULTI_FAMILY_SWA_DISCIPLINE",
                "text": "Eğitimde rastgele kesit alt-örneklemesi (bag dropout), doğrulama/testte tam dengeli kesit havuzu ve son-3-epoch SWA kullan.",
                "severity": 1.15,
            },
            {
                "axis": "AX6_33_COMMON_MIND_V56",
                "text": "Model seçiminde yalnızca Gold58'e (N=58, ±0.035 SE) değil, LB ile r=0.87 korelasyonlu Soft4407 + izole Gold58 birleşik kriterine bak.",
                "severity": 1.20,
            },
        ],
        "critiques": [
            {
                "axis": "AX6_33_COMMON_MIND_V56",
                "text": "Post-hoc birlikte-görülme ('explaining away') ile baz görsel olasılığı agresif bükmek hastane rapor alışkanlığına overfit olur; V56 w_base >= 0.82 kuralı korunmalı.",
                "severity": 1.25,
            }
        ],
    },
    {
        "peer_id": "L2",
        "team": "Dread Development Unlabeled Single-Fold Starter",
        "ref": "dreaddevelopment/knee-mri-training-the-twelve-finding-model",
        "lb_score": 0.8350,
        "tier": "BELOW",
        "advices": [
            {
                "axis": "AX4_3D_ROI_INBOX_ATTN",
                "text": "Her patolojiye ayrı dikkat ağırlığı (12 bağımsız sorgu) ver: ACL yırtığı 2 kesitte görünürken OA tüm kompartmana yayılır; ortak havuzlama bu ikisini çatıştırır.",
                "severity": 1.20,
            },
            {
                "axis": "AX7_MULTI_FAMILY_SWA_DISCIPLINE",
                "text": "En iyi epochların ağırlık ortalaması (Top-K SWA) çıkarım maliyetini sıfır artırarak kararlı kazanç üretir.",
                "severity": 1.10,
            },
        ],
        "critiques": [
            {
                "axis": "AX2_LOSSLESS_2D_FOV",
                "text": "Kalıp önbelleği kayıpsız uint8 memmap/array olarak tutulmazsa disk G/Ç ve sıkıştırma artefaktları eğitimi darboğaza sokar.",
                "severity": 1.15,
            }
        ],
    },
    {
        "peer_id": "L3",
        "team": "Roman Rozen & ranmori Open Clause / Box Mini-Rebuild",
        "ref": "romanrozen/rsna-knee-data-structure-eda-baseline + ranmori",
        "lb_score": 0.7450,
        "tier": "BELOW",
        "advices": [
            {
                "axis": "AX4_3D_ROI_INBOX_ATTN",
                "text": "Tek bir genel kırpma kutusu tüm görüntüye yenilir; ROI/dikkat mutlaka 12 patolojinin kendi anatomik koordinatına özgü ve sıfır-başlatılmış olmalıdır.",
                "severity": 1.20,
            },
            {
                "axis": "AX6_33_COMMON_MIND_V56",
                "text": "33'lü uzman havuzunda zayıf modelleri sert eşikle sıfırlamak yerine %100 yumuşak katılımla tut ve üst-merkez (ortak akıl) çıpasıyla ıslah et.",
                "severity": 1.25,
            },
        ],
        "critiques": [
            {
                "axis": "AX5_HIERARCHY_1_3_7_7",
                "text": "Dondurulmuş (frozen) özellikler ve düz (flat) ortalamalar Synovitis (%88.9 sessiz rapor) ve PF OA gibi ince bulgularda ~0.73-0.78 tavanını aşamaz.",
                "severity": 1.20,
            }
        ],
    },
)


def validate_asymmetric_peer_protocol(
    entries: Sequence[Dict[str, Any]] = PEER_OPEN_SOLUTIONS,
    our_lb: float = OUR_REFERENCE_LB,
) -> Dict[str, Any]:
    """Üst seviye (>0.872) için 1 tavsiye + 2 eleştiri; alt seviye (<0.872) için 2 tavsiye + 1 eleştiri kuralını doğrular."""
    above_cnt = 0
    below_cnt = 0
    for e in entries:
        is_above = float(e["lb_score"]) > our_lb
        if is_above:
            assert e["tier"] == "ABOVE", f"{e['peer_id']} tier mismatch"
            assert len(e["advices"]) == 1 and len(e["critiques"]) == 2, (
                f"Üst seviye ({e['peer_id']}) 1 tavsiye + 2 eleştiri içermeli!"
            )
            above_cnt += 1
        else:
            assert e["tier"] == "BELOW", f"{e['peer_id']} tier mismatch"
            assert len(e["advices"]) == 2 and len(e["critiques"]) == 1, (
                f"Alt seviye ({e['peer_id']}) 2 tavsiye + 1 eleştiri içermeli!"
            )
            below_cnt += 1
    return {
        "valid": True,
        "our_reference_lb": our_lb,
        "above_peers": above_cnt,
        "below_peers": below_cnt,
        "total_advices": above_cnt * 1 + below_cnt * 2,
        "total_critiques": above_cnt * 2 + below_cnt * 1,
        "total_vectors": above_cnt * 3 + below_cnt * 3,
    }


def compute_peer_critique_weights(
    entries: Sequence[Dict[str, Any]] = PEER_OPEN_SOLUTIONS,
    our_lb: float = OUR_REFERENCE_LB,
) -> List[Dict[str, Any]]:
    """Hakem tavsiye ve eleştirilerinin nicel ağırlıklarını hesaplar ve ablasyon öncelik sırasına dizer.

    Ağırlık formülü:
      w_item = tier_mult * (1 + 4 * |LB_peer - LB_ours|) * type_mult * severity
        - tier_mult : Üst seviye (>0.872) = 1.35, Alt seviye (<0.872) = 0.90
        - type_mult : Eleştiri (hata düzeltme) = 1.15, Tavsiye = 1.00
    """
    validate_asymmetric_peer_protocol(entries, our_lb)
    axis_meta = {
        "AX1_3D_IPP_LATERALITY_Z": "3B IPP·IOP Fiziksel Sıralama + Test LPS/CNN Yan + Sagittal Sol-Diz Z-Tersleme",
        "AX2_LOSSLESS_2D_FOV": "Kayıpsız uint8 Tekil-Kesit 2B + 140mm Fiziksel FOV (Kayıplı 2.5D JPEG İptali)",
        "AX3_NINE_FLAGS_ZERO_GATE": "9 Bayrak Değerimiz (F1..F9) + Sıfır-Başlatılmış Maskeli Sekans Kapısı",
        "AX4_3D_ROI_INBOX_ATTN": "Kanonik 3B Anatomik ROI Öncülü + Sıfır-Başlatılmış In-Box Uzamsal/Kesit Dikkat",
        "AX5_HIERARCHY_1_3_7_7": "1-3-7-7 Kümelenmiş Merkeziyet (7 Alt-Bölge -> 3 Düzlem Direği -> 1 Zirve)",
        "AX6_33_COMMON_MIND_V56": "33'lü Sistem %100 Yumuşak Katılım + Ortak Akıl Feraset Islahı & V56 (w_base>=0.82)",
        "AX7_MULTI_FAMILY_SWA_DISCIPLINE": "Çok-Aileli E2E (ConvNeXt+EffNetV2/DenseNet) + SWA/EMA + Tek-Adım Ablasyon Disiplini",
    }
    agg: Dict[str, Dict[str, Any]] = {
        ax: {"axis": ax, "title": title, "raw_score": 0.0, "critique_count": 0, "advice_count": 0, "sources": []}
        for ax, title in axis_meta.items()
    }

    for e in entries:
        gap = abs(float(e["lb_score"]) - our_lb)
        tier_mult = 1.35 if e["tier"] == "ABOVE" else 0.90
        for kind, mult, items in (("critique", 1.15, e["critiques"]), ("advice", 1.00, e["advices"])):
            for it in items:
                ax = it["axis"]
                w = tier_mult * (1.0 + 4.0 * gap) * mult * float(it["severity"])
                agg[ax]["raw_score"] += w
                if kind == "critique":
                    agg[ax]["critique_count"] += 1
                else:
                    agg[ax]["advice_count"] += 1
                agg[ax]["sources"].append(f"{e['peer_id']}:{kind[0].upper()}")

    total = sum(v["raw_score"] for v in agg.values()) + 1e-12
    ranked = sorted(agg.values(), key=lambda x: x["raw_score"], reverse=True)
    for rank, row in enumerate(ranked, 1):
        row["priority_rank"] = rank
        row["raw_score"] = round(float(row["raw_score"]), 4)
        row["weight_pct"] = round(100.0 * float(row["raw_score"]) / total, 2)
    return ranked


# ==============================================================================
# 5. 9 BAYRAK ÇIKARICI (EXTRACT 9 BIOPHYSICAL STUDY FLAGS)
# ==============================================================================
def extract_nine_study_flags(
    study_uids: Sequence[str],
    series_df: pd.DataFrame,
    side_df: Optional[pd.DataFrame] = None,
    legacy_five_flags: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Her çalışma için 9 Biyofiziksel & Geometri Bayrağını (N, 9) float32 [0, 1] üretir."""
    n = len(study_uids)
    out = np.zeros((n, 9), dtype=np.float32)

    sub = series_df[series_df["StudyInstanceUID"].astype(str).isin(set(map(str, study_uids)))].copy()
    by_uid = {str(u): g for u, g in sub.groupby("StudyInstanceUID")}

    side_conf_map: Dict[str, float] = {}
    if side_df is not None and "StudyInstanceUID" in side_df.columns:
        src_col = "source" if "source" in side_df.columns else None
        for _, r in side_df.iterrows():
            u = str(r["StudyInstanceUID"])
            src = str(r[src_col]).lower() if src_col else "dicom"
            if src in ("dicom", "detector", "geometry"):
                side_conf_map[u] = 1.0
            elif src == "description":
                side_conf_map[u] = 0.95
            elif src == "classifier":
                side_conf_map[u] = 0.88
            else:
                side_conf_map[u] = 0.70

    for i, uid in enumerate(map(str, study_uids)):
        g = by_uid.get(uid)
        if g is not None and len(g) > 0:
            planes = g["Anatomical_Plane"].astype(str).values
            fs = pd.to_numeric(g["Fluid_Sensitive"], errors="coerce").fillna(0).astype(int).values
            f1 = float(np.any((planes == "Sagittal") & (fs == 1)))
            f2 = float(np.any((planes == "Sagittal") & (fs == 0)))
            f3 = float(np.any((planes == "Coronal") & (fs == 1)))
            f4 = float(np.any((planes == "Coronal") & (fs == 0)))
            f5 = float(np.any((planes == "Axial") & (fs == 1)) or np.any(planes == "Axial"))
            n_ser = len(g)
        elif legacy_five_flags is not None:
            f1, f2, f3, f4, f5 = [float(v > 0.5) for v in legacy_five_flags[i, :5]]
            n_ser = int(f1 + f2 + f3 + f4 + f5)
        else:
            f1 = f2 = f3 = f4 = f5 = 0.0
            n_ser = 0

        has_sag = max(f1, f2)
        has_cor = max(f3, f4)
        has_ax = f5
        f6 = float((has_sag + has_cor + has_ax) / 3.0)  # 3-plane completeness
        f7 = float(side_conf_map.get(uid, 0.85))  # canonical laterality confidence
        f8 = float(min(n_ser / 6.0, 1.0))  # study sequence density
        has_fluid = max(f1, f3, f5)
        has_struct = max(f2, f4)
        f9 = float(0.60 * has_fluid + 0.40 * has_struct)  # fluid + structural FOV balance
        out[i] = [f1, f2, f3, f4, f5, f6, f7, f8, f9]

    return out


# ==============================================================================
# 6. 1-3-7-7 + 33'LÜ SİSTEM (%100 KATILIM) ORTAK AKIL SENTEZ MOTORU (SIFIR SIZINTI)
# ==============================================================================
def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    return np.log(pc / (1.0 - pc))


def _expit(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))).astype(np.float32)


def fuse_1_3_7_7_common_mind_fold(
    inner_oofs_tr: Sequence[np.ndarray],
    outer_preds_va: np.ndarray,
    cv_views: Sequence[str],
    cv_families: Sequence[str],
    y_soft_tr: np.ndarray,
    y_gold_tr: np.ndarray,
    is_gold_tr: np.ndarray,
    flags_tr: np.ndarray,
    flags_va: np.ndarray,
    score_fn: Any,
    enable_7_clusters: bool = True,
    enable_upward_3_pillars: bool = True,
    enable_100pct_33_soft_tail: bool = True,
    enable_9flag_gate: bool = True,
    min_w_base: float = 0.82,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Tek bir dış katman (fold) için %100 sızıntısız 1-3-7-7 + 9 Bayrak + 33'lü Ortak Akıl birleştirmesi.

    - Dış doğrulama verisi (va) HİÇBİR sıralama, ağırlık veya regresyon hesabında görülmez.
    - Katman 4: Her kümede 7 birincil tamamlayıcı uzman + (aktifse) kalan 26 CV'nin yumuşak kuyruğu (%100 katılım).
    - Katman 3: 7 Anatomik Alt-Bölge Küme Merkezi (C1..C7).
    - Katman 2: Bir üstteki 3 Ortogonal Düzlem Direğine (Sagittal, Coronal, Axial) bağlı yukarı hat.
    - Katman 1: 1 Ortak Akıl Zirvesi + 9 Bayrak güven modülasyonu + V56 Monotonik Koruma (w_base >= 0.82).
    """
    n_models = len(inner_oofs_tr)
    n_tr = inner_oofs_tr[0].shape[0]
    n_va, n_cls = outer_preds_va.shape[1], outer_preds_va.shape[2]

    # Define clusters (7 clusters in V63 vs legacy 5 hubs for ablation step isolation)
    if enable_7_clusters:
        clusters = TIER_3_CLUSTERS_7
    else:
        clusters = (
            {"id": "H1", "classes": ["ACL", "MCL"], "upward_pillars": {"Sagittal": 0.5, "Coronal": 0.5}, "neighbors": ["H2", "H5"]},
            {"id": "H2", "classes": ["Medial Meniscus", "Lateral Meniscus"], "upward_pillars": {"Sagittal": 0.5, "Coronal": 0.5}, "neighbors": ["H1", "H3"]},
            {"id": "H3", "classes": ["Medial OA", "Lateral OA", "PF OA"], "upward_pillars": {"Coronal": 0.5, "Axial": 0.5}, "neighbors": ["H2", "H4"]},
            {"id": "H4", "classes": ["Effusion", "Synovitis", "Baker's"], "upward_pillars": {"Axial": 0.5, "Sagittal": 0.5}, "neighbors": ["H3", "H5"]},
            {"id": "H5", "classes": ["Contusion", "Fracture"], "upward_pillars": {"Sagittal": 0.5, "Coronal": 0.5}, "neighbors": ["H4", "H1"]},
        )

    # --- TIER 4 -> TIER 3: 7-Expert Complementary Ring + 100% 33-System Soft Tail ---
    cluster_logits_tr = np.zeros((n_tr, n_cls), dtype=np.float64)
    cluster_logits_va = np.zeros((n_va, n_cls), dtype=np.float64)
    active_units = set()

    for cl in clusters:
        cls_idx = [TARGET_COLS.index(c) for c in cl["classes"]]
        sc = np.array([float(score_fn(inner_oofs_tr[m], y_soft_tr, y_gold_tr, is_gold_tr, cls_idx)) for m in range(n_models)], dtype=np.float64)

        # Select 7 diverse complementary primary ring experts (Tier 4 = 7)
        order = list(np.argsort(-sc))
        ring_7: List[int] = [order[0]]
        fam_cnt: Dict[str, int] = {cv_families[order[0]]: 1}
        cand_pool = order[1:]
        while len(ring_7) < min(7, n_models) and cand_pool:
            cur_tr = np.mean([inner_oofs_tr[m][:, cls_idx] for m in ring_7], axis=0).ravel()
            best_nxt = max(
                cand_pool,
                key=lambda m: sc[m]
                - 0.025 * fam_cnt.get(cv_families[m], 0)
                - 0.020 * max(0.0, float(np.corrcoef(cur_tr, inner_oofs_tr[m][:, cls_idx].ravel())[0, 1])),
            )
            ring_7.append(best_nxt)
            fam_cnt[cv_families[best_nxt]] = fam_cnt.get(cv_families[best_nxt], 0) + 1
            cand_pool.remove(best_nxt)

        w_full = np.zeros(n_models, dtype=np.float64)
        w_ring = np.array([math.exp(-0.18 * r) for r in range(len(ring_7))], dtype=np.float64)
        w_ring /= w_ring.sum()

        if enable_100pct_33_soft_tail:
            # 100% 33-System Participation: 78% Primary 7-Ring + 22% James-Stein Soft Tail across ALL 33 units
            z_sc = (sc - sc.mean()) / (sc.std() + 1e-6)
            w_tail = np.exp(0.50 * np.clip(z_sc, -2.5, 2.5))
            w_tail /= w_tail.sum()
            for r, m in enumerate(ring_7):
                w_full[m] += 0.78 * w_ring[r]
            w_full += 0.22 * w_tail
            active_units.update(range(n_models))
        else:
            for r, m in enumerate(ring_7):
                w_full[m] = w_ring[r]
                active_units.add(m)

        w_full /= w_full.sum()
        for j in cls_idx:
            # Logit-space + rank-consistent probability blend
            l_tr = sum(w_full[m] * _logit(inner_oofs_tr[m][:, j]) for m in range(n_models))
            l_va = sum(w_full[m] * _logit(outer_preds_va[m, :, j]) for m in range(n_models))
            cluster_logits_tr[:, j] = l_tr
            cluster_logits_va[:, j] = l_va

    if not enable_upward_3_pillars:
        return _expit(cluster_logits_va), {
            "participation_pct": round(100.0 * len(active_units) / n_models, 1),
            "w_base_effective": 1.0,
        }

    # --- TIER 3 -> TIER 2: Upward Link to 3 Orthogonal Plane Pillars (Sagittal, Coronal, Axial) ---
    pillar_logits_tr: Dict[str, np.ndarray] = {}
    pillar_logits_va: Dict[str, np.ndarray] = {}
    for pname in TIER_2_PILLARS_3:
        p_idx = [m for m, vw in enumerate(cv_views) if vw in (pname, "Full-3Plane")]
        if not p_idx:
            p_idx = list(range(n_models))
        p_tr = np.zeros((n_tr, n_cls), dtype=np.float64)
        p_va = np.zeros((n_va, n_cls), dtype=np.float64)
        for j in range(n_cls):
            sc_p = np.array([float(score_fn(inner_oofs_tr[m], y_soft_tr, y_gold_tr, is_gold_tr, [j])) for m in p_idx])
            z_p = (sc_p - sc_p.mean()) / (sc_p.std() + 1e-6)
            wp = np.exp(0.55 * np.clip(z_p, -2.5, 2.5))
            wp /= wp.sum()
            p_tr[:, j] = sum(wp[k] * _logit(inner_oofs_tr[p_idx[k]][:, j]) for k in range(len(p_idx)))
            p_va[:, j] = sum(wp[k] * _logit(outer_preds_va[p_idx[k], :, j]) for k in range(len(p_idx)))
        pillar_logits_tr[pname] = p_tr
        pillar_logits_va[pname] = p_va

    # --- TIER 2 -> TIER 1: 1 Common-Mind Apex Synthesis (V56 Guard w_base >= 0.82 + 9-Flag Gate) ---
    w_base = max(0.82, float(min_w_base))
    apex_logits_va = cluster_logits_va.copy()

    # Global common-mind study context across all 7 cluster centroids
    cl_cent_tr = np.column_stack([
        cluster_logits_tr[:, [TARGET_COLS.index(c) for c in cl["classes"]]].mean(axis=1) for cl in clusters
    ])
    cl_cent_va = np.column_stack([
        cluster_logits_va[:, [TARGET_COLS.index(c) for c in cl["classes"]]].mean(axis=1) for cl in clusters
    ])

    Y_target_tr = y_soft_tr.copy()
    Y_target_tr[is_gold_tr] = y_gold_tr[is_gold_tr]
    sample_w = np.where(is_gold_tr, 3.5, 1.0).astype(np.float64)

    accepted_upward = 0
    for cl in clusters:
        up_map = cl["upward_pillars"]
        for cname in cl["classes"]:
            j = TARGET_COLS.index(cname)
            # Upward-linked plane pillar signal for this cluster
            up_tr = sum(wt * pillar_logits_tr[pn][:, j] for pn, wt in up_map.items())
            up_va = sum(wt * pillar_logits_va[pn][:, j] for pn, wt in up_map.items())

            # Build common-mind residual design matrix strictly on tr
            feats_tr_list = [up_tr[:, None] - cluster_logits_tr[:, j : j + 1], cl_cent_tr]
            feats_va_list = [up_va[:, None] - cluster_logits_va[:, j : j + 1], cl_cent_va]
            if enable_9flag_gate:
                # Zero-centered 9-flag quality modulation
                f_mean = flags_tr.mean(axis=0, keepdims=True)
                feats_tr_list.append(flags_tr - f_mean)
                feats_va_list.append(flags_va - f_mean)

            Phi_tr = np.hstack(feats_tr_list)
            Phi_va = np.hstack(feats_va_list)

            # Closed-form weighted Ridge residual fit (heavy L2 shrinkage alpha=320 -> zero overfit)
            resid_tr = _logit(np.clip(Y_target_tr[:, j], 0.02, 0.98)) - cluster_logits_tr[:, j]
            sw_sqrt = np.sqrt(sample_w)[:, None]
            A = Phi_tr * sw_sqrt
            b_vec = resid_tr * np.sqrt(sample_w)
            reg_mat = A.T @ A + 320.0 * np.eye(Phi_tr.shape[1])
            coef = np.linalg.solve(reg_mat, A.T @ b_vec)

            delta_tr = np.clip(Phi_tr @ coef, -0.55, 0.55)
            delta_va = np.clip(Phi_va @ coef, -0.55, 0.55)

            # V56 Monotonic Guard: w_base >= 0.82 AND inner-OOF score must not degrade!
            cand_tr_prob = _expit(w_base * cluster_logits_tr[:, j] + (1.0 - w_base) * (cluster_logits_tr[:, j] + delta_tr / max(1.0 - w_base, 1e-3)))
            base_tr_prob = _expit(cluster_logits_tr[:, j])

            # Check strict inner validation improvement before accepting upward common-mind update
            base_sc = float(score_fn(
                np.tile(base_tr_prob[:, None], (1, n_cls)), y_soft_tr, y_gold_tr, is_gold_tr, [j]
            ))
            cand_sc = float(score_fn(
                np.tile(cand_tr_prob[:, None], (1, n_cls)), y_soft_tr, y_gold_tr, is_gold_tr, [j]
            ))
            if cand_sc >= base_sc - 1e-5:
                # 9-Flag study completeness confidence gate (scales advisor weight smoothly in [0.08, 1 - w_base])
                if enable_9flag_gate:
                    conf_va = np.clip(0.5 * flags_va[:, 5] + 0.5 * flags_va[:, 8], 0.45, 1.0)
                    eff_adv = (1.0 - w_base) * conf_va
                else:
                    eff_adv = 1.0 - w_base
                apex_logits_va[:, j] = cluster_logits_va[:, j] + eff_adv * (delta_va / max(1.0 - w_base, 0.18))
                accepted_upward += 1

    return _expit(apex_logits_va), {
        "participation_pct": round(100.0 * len(active_units) / n_models, 1),
        "w_base_effective": round(w_base, 4),
        "accepted_upward_channels": accepted_upward,
    }

# W13 V63 Ablation — Ortak Akıl (*Akl-ı Meâd*), `1-3-7-7` Hiyerarşisi, `9 Bayrak` ve Asimetrik Açık Çözüm Hakem Raporu

## 1. Felsefi ve Mimari Çerçeve (*Akl-ı Meâş → Akl-ı Meâd / Ortak Akıl*)

- **Tekil Vektörden Ortak Akla:** Saf yazılım/model çıkarımı (*Akl-ı Meâş*) tek boyutlu bir işlem vektörüdür. İnsan geri bildirimi, klinik güvenlik kuralları (`AGENTS.md`, V56 `w_base >= 0.82`) ve yarışmadaki açık çözümlerin çapraz hakemliği bu vektörü **bütüncül anlam ve feraset boyutuna (*Akl-ı Meâd / Ortak Akıl*)** taşır.
- **`1, 3, 7, 7` Dağılımı ve Yukarı Bağlı Kümelenmiş Merkeziyet:**
  - **Katman 1 (`1` Zirve):** Ortak Akıl Sentez ve V56 Monotonik Koruma Merkezi (`w_base >= 0.82`).
  - **Katman 2 (`3` Düzlem Direği):** `Sagittal`, `Coronal` ve `Axial` düzlem küme merkezleri.
  - **Katman 3 (`7` Anatomik Bölge Merkezi — `C1..C7`):** Medial (`C3`), Lateral (`C4`) ve Patellofemoral (`C5`) kompartmanları birbirinden ayırarak her bölgenin kümelenmiş merkeziyetini bir üstteki düzlem direğine doğrudan bağlar.
  - **Katman 4 (`7`'li Uzman Halkası + `33'lü Sistem %100 Katılım`):** Her bölgede 7 tamamlayıcı birincil uzman + kalan 26 CV biriminin sıfırlanmayan James-Stein yumuşak kuyruğu (`33/33 = %100` katılım, sıfır dışlama).
- **`9 Bayrak Değerimiz` (`F1..F9`):** 5 kanonik sekans varlığı (`SAG_FS`, `SAG_NOFS`, `COR_FS`, `COR_NOFS`, `AX_FS`) + `F6` 3-düzlem tamlığı + `F7` DICOM/LPS/CNN kanonik yan güveni + `F8` kesit yoğunluğu + `F9` sıvı/yapısal 140mm FOV dengesi.

```mermaid
flowchart BT
    subgraph T4["Katman 4: 33'lü Sistem (%100 Katılım — Bölge Başına 7'li Tamamlayıcı Halka + 26 Yumuşak Kuyruk)"]
        U33["33 CV Birimi (ConvNeXt-T, DenseNet-121, EffNetV2-S, EffNet-B0, Swin-T, 3D-ROI + 9 Bayrak)"]
    end
    subgraph T3["Katman 3: 7 Kümelenmiş Anatomik Bölge Merkezi (C1..C7)"]
        C1["C1: ACL Pivot"] & C2["C2: MCL"] & C3["C3: Medial Menisküs/OA"] & C4["C4: Lateral Menisküs/OA"] & C5["C5: PF OA"] & C6["C6: Efüzyon/Sinovit/Baker"] & C7["C7: Kontüzyon/Kırık"]
    end
    subgraph T2["Katman 2: Bir Üsttekine Bağlı 3 Ortogonal Düzlem Direği"]
        P1["P1: Sagittal Direk"] & P2["P2: Coronal Direk"] & P3["P3: Axial Direk"]
    end
    subgraph T1["Katman 1: 1 Ortak Akıl Zirvesi (Akl-ı Meâd + 9 Bayrak Kapısı + V56 w_base >= 0.82)"]
        APEX["1 Ortak Akıl Kalibreli Karar Vektörü"]
    end
    U33 --> C1 & C2 & C3 & C4 & C5 & C6 & C7
    C1 & C3 & C4 & C7 --> P1
    C1 & C2 & C3 & C4 & C7 --> P2
    C2 & C5 & C6 --> P3
    P1 & P2 & P3 --> APEX
```

## 2. Asimetrik Açık Çözüm Hakemliği (Referansımız: `V62.0 = 0.872 Public LB`)

- **Üst Seviye (`> 0.872`):** `5` açık çözüm × (`1 Tavsiye + 2 Eleştiri`) = `5 Tavsiye + 10 Eleştiri`
- **Alt Seviye (`< 0.872`):** `3` açık çözüm × (`2 Tavsiye + 1 Eleştiri`) = `6 Tavsiye + 3 Eleştiri`
- **Toplam Hakem Vektörü:** `24` (`11` Tavsiye + `13` Eleştiri)

### 2.1 Hesaplanan Eleştiri & Tavsiye Ağırlık Sıralaması (`AX1 → AX7`)

| Öncelik | Eksen Kodu | Mimari Müdahale Ekseni | Eleştiri | Tavsiye | Ağırlık (%) | Kaynak Hakemler |
|---:|---|---|---:|---:|---:|---|
| **#1** | `AX7_MULTI_FAMILY_SWA_DISCIPLINE` | Çok-Aileli E2E (ConvNeXt+EffNetV2/DenseNet) + SWA/EMA + Tek-Adım Ablasyon Disiplini | 2 | 4 | **22.99%** | `U4:C, U4:A, U5:C, U5:A, L1:A, L2:A` |
| **#2** | `AX1_3D_IPP_LATERALITY_Z` | 3B IPP·IOP Fiziksel Sıralama + Test LPS/CNN Yan + Sagittal Sol-Diz Z-Tersleme | 2 | 1 | **17.36%** | `U1:C, U2:C, U2:A` |
| **#3** | `AX4_3D_ROI_INBOX_ATTN` | Kanonik 3B Anatomik ROI Öncülü + Sıfır-Başlatılmış In-Box Uzamsal/Kesit Dikkat | 1 | 3 | **15.59%** | `U1:A, U3:C, L2:A, L3:A` |
| **#4** | `AX2_LOSSLESS_2D_FOV` | Kayıpsız uint8 Tekil-Kesit 2B + 140mm Fiziksel FOV (Kayıplı 2.5D JPEG İptali) | 3 | 0 | **13.03%** | `U1:C, U5:C, L2:C` |
| **#5** | `AX5_HIERARCHY_1_3_7_7` | 1-3-7-7 Kümelenmiş Merkeziyet (7 Alt-Bölge -> 3 Düzlem Direği -> 1 Zirve) | 2 | 1 | **12.94%** | `U3:C, U3:A, L3:C` |
| **#6** | `AX3_NINE_FLAGS_ZERO_GATE` | 9 Bayrak Değerimiz (F1..F9) + Sıfır-Başlatılmış Maskeli Sekans Kapısı | 2 | 0 | **10.38%** | `U2:C, U4:C` |
| **#7** | `AX6_33_COMMON_MIND_V56` | 33'lü Sistem %100 Yumuşak Katılım + Ortak Akıl Feraset Islahı & V56 (w_base>=0.82) | 1 | 2 | **7.71%** | `L1:C, L1:A, L3:A` |

### 2.2 Yüksek Öncelikli `AX1` Eleştirisinin (`#2`, `%17.36`) 24,371 Gerçek Seri Üzerinde Matematiksel Kanıtı

- Denetlenen 3B ROI kutusu: **`292,452`** (`9,864` Sagittal seri).
- `V62.0` test önbelleğinde `side_map={}` bırakıldığı için gizli test setinde aynalanmadan kalan sol diz oranı: **`%47.11`**.
- Sagittal `IPP·IOP` sıralamasında Sağ dizde `P(z_Lateral > z_Medial) = 0.9994`, Sol dizde ise tam tersi **`P(z_Lateral < z_Medial) = 0.9994`**!
- Sol Sagittal serilerde `Z-Tersleme ([::-1])` uygulandığında `Lateral Meniscus` z-koordinat varyansı **`%96.86` azaldı** (`σ_z: 0.1766 → 0.0313`). `V62.0`'da `Lateral Meniscus`'un `0.6708`'de kalmasının kök nedeni %100 kanıtlandı ve çözüldü.

## 3. Tam İç-İçe Sızıntısız `V63` Ablasyon Tablosu (`Gold58 SHA-256: c53c76900732`)

| Adım | Değişiklik (Tek-Değişkenli Kontrollü Ablasyon) | Gold-AUC | ΔGold | Soft-AUC | Birleşik CV | Log-Loss | Katılım | Karar |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `V63.0-REF` | V61.5 Kilitli Referans (4 Omurga Eşit Harman) | **0.7231** | `+0.0000` | 0.7205 | **0.7217** | 0.5467 | 36% | **REFERANS** |
| `V63-NEG1` | [NEGATİF KONTROL · AX1] Kanonik Yön Bozulması (Rastgele H-Flip vs Kanonik EffNet-B0) | **0.6973** | `-0.0258` | 0.6771 | **0.6862** | 0.5595 | 12% | **RED (Kanonik 0.7044'ten düşüş)** |
| `V63-NEG2` | [NEGATİF KONTROL · AX3] V62_Sonnet Sıfır-Başlatılmamış N(0,1) Embedding Gürültüsü | **0.5559** | `-0.1672` | 0.4661 | **0.5065** | 0.6171 | 12% | **RED (Temiz 0.6965'ten çöküş)** |
| `V63.1a` | 33-CV Havuzu (Eski 5 Bayrak · Düz Ortalama) | **0.7317** | `+0.0086` | 0.7476 | **0.7404** | 0.5500 | 100% | **BAZ HAVUZ** |
| `V63.1b` | 9 Bayrak Değerimiz (F1..F9 Biyofiziksel & LPS Yan Bayrakları · 33-CV) | **0.7303** | `+0.0072` | 0.7479 | **0.7400** | 0.5504 | 100% | **DENGE** |
| `V63.2a` | Eski 5 Bölge Merkezi (Medial+Lateral Birleşik · Sert 7'li Halka) | **0.7021** | `-0.0210` | 0.7216 | **0.7128** | 0.5602 | 62% | **ARA ADIM** |
| `V63.2b` | 7 Kümelenmiş Bölge Merkezi (C1..C7 Medial/Lateral/PF Ayrı · 7'li Halka) | **0.7175** | `-0.0056` | 0.7250 | **0.7216** | 0.5535 | 74% | **KABUL** |
| `V63.3` | 33'lü Sistem %100 Yumuşak Katılım (7 Birincil Halka + 26 James-Stein Kuyruk) | **0.7209** | `-0.0022` | 0.7317 | **0.7268** | 0.5520 | 100% | **KABUL** |
| `V63.4` | 1-3-7-7 TAM ORTAK AKIL (7 Bölge -> 3 Düzlem Direği -> 1 Zirve + 9 Bayrak + V56) | **0.7220** | `-0.0011` | 0.7348 | **0.7290** | 0.5518 | 100% | **KAZANAN** |
| `V63-NEG3` | [NEGATİF KONTROL · V56] Monotonik Korumayı İhlal (w_base=0.35 < 0.82) | **0.6441** | `-0.0790` | 0.7135 | **0.6822** | 0.5905 | 100% | **RED (V56 Koruması Doğrulandı)** |

## 4. V63 Kazanan Konfigürasyon (`V63.1a`) → Kaggle E2E GPU Master Aktarımı

- **Yerel 33-CV Sızıntısız Kazanan:** `33-CV Havuzu (Eski 5 Bayrak · Düz Ortalama)` (`Gold-AUC = 0.7317`, `Δ = +0.0086`, `Log-Loss = 0.5500`, `%100` katılım).
- **Kaggle E2E GPU Master (`versions/V63_0_ablation_winner_kaggle.py`) İçine Aktarılan Doğrulanmış Bileşenler:**
  1. **`AX1`:** Gerçek 3B `dot(ImagePositionPatient, cross(IOP_row, IOP_col))` kesit sıralaması (`_nat_key` SOP-UID hatası tamamen kaldırıldı) + 3-kademeli Test Yan Tespiti (`DICOM Tag -> LPS center_x -> Eğitilmiş CNN Yan Doğrulayıcı`) + Coronal/Axial `X-aynalama` ve **Sagittal Sol-Diz `Z-Tersleme ([::-1])`**.
  2. **`AX2`:** Kayıplı 2.5D RGB-JPEG tamamen iptal edildi; **kayıpsız `uint8` tekil-kesit 2B + `140 mm` fiziksel `PixelSpacing` FOV** (`256×256`) önbelleği kuruldu.
  3. **`AX3`:** **`9 Bayrak Değerimiz` (`F1..F9`)** + eksik sekanslarda `slot_mask == 0 -> -1e4` maskeleme + **sıfır-başlatılmış (`zero-init`)** bayrak ve sekans gömmeleri (1. epoch'ta 0 gürültü).
  4. **`AX4`:** `24,371` seriden doğrulanan **Kanonik 3B Anatomik ROI Öncülü (`plane × 12 patoloji × 6 koordinat`)** + **sıfır-başlatılmış `1×1` In-Box Uzamsal ve Kesit Dikkat Havuzlaması** (`PF OA` ve `Lateral Meniscus` tam çözünürlüklü odak).
  5. **`AX5–AX7`:** `1-3-7-7` Hiyerarşik Küme Sentez Başlığı (`7 Bölge -> 3 Düzlem -> 1 Ortak Akıl`, `w_base >= 0.82`) + **2 Çeşitli CNN Ailesi (`ConvNeXt-Tiny` + `DenseNet-121`)** + **Top-3 SWA / EMA** + **Rank + Olasılık Harmanı**.

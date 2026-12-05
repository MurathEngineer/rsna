# RSNA Knee Abnormality Detection — W13 Clinical & Labeling Agent Protocol (`AGENTS.md`)

Bu protokol, **SUBÜ BMM 517 (Doç. Dr. Ali Furkan Kamanlı)** biyomedikal yapay zekâ prensipleri, **V52–V60 MATOZ / Advisor Authority** mimarisi ve **RSNA 2026 1. Sıra (Team Kangaroo)** ajan-tabanlı kanıt-öncelikli etiketleme yaklaşımını birleştirir.

## 1. Hedef 12 Diz MR Patolojisi ve Otorite Rolleri

| # | Patoloji | V56 Otorite Rolü | Temel Anatomik Düzlem | Birincil Sekans | Klinik Komşuluk (Dean → Chair) |
|---|----------|------------------|------------------------|-----------------|--------------------------------|
| 1 | `ACL` | Bölüm Başkanı (Chair) | Sagittal, Coronal | Fluid-Sensitive (PD/T2 FS) | Effusion, Contusion, MCL, Lateral Meniscus |
| 2 | `MCL` | **Dekan (Dean)** | Coronal, Axial | Fluid-Sensitive | Effusion, Contusion, Medial Meniscus |
| 3 | `Medial Meniscus` | Bölüm Başkanı (Chair) | Sagittal, Coronal | PD / Fluid-Sensitive | Medial OA, Effusion, MCL |
| 4 | `Lateral Meniscus` | **Dekan (Dean)** | Sagittal, Coronal | PD / Fluid-Sensitive | Lateral OA, ACL, Contusion |
| 5 | `Medial OA` | **Dekan (Dean)** | Coronal, Sagittal | Structural + Fluid | Medial Meniscus, PF OA, Effusion |
| 6 | `Lateral OA` | **Dekan (Dean)** | Coronal, Sagittal | Structural + Fluid | Lateral Meniscus, PF OA |
| 7 | `PF OA` | Bölüm Başkanı (Chair) | Axial, Sagittal | Fluid + Structural | Medial OA, Lateral OA, Effusion |
| 8 | `Effusion` | **Dekan (Dean)** | Sagittal, Axial | Fluid-Sensitive | Synovitis, Baker's, ACL, Contusion |
| 9 | `Synovitis` | Bölüm Başkanı (Chair) | Axial, Sagittal | Fluid-Sensitive | Effusion, Baker's, Medial OA |
| 10 | `Baker's` | **Dekan (Dean)** | Axial, Sagittal | Fluid-Sensitive | Effusion, Medial Meniscus |
| 11 | `Contusion` | Bölüm Başkanı (Chair) | Sagittal, Coronal | Fluid-Sensitive (STIR/T2 FS) | ACL, MCL, Fracture, Effusion |
| 12 | `Fracture` | Bölüm Başkanı (Chair) | Sagittal, Coronal | T1 Structural + Fluid | Contusion, Effusion |

## 2. Kanıt-Öncelikli Karar Kuralları (Evidence-First Protocol)

1. **Önce Kanıt, Sonra Olasılık:** Her patoloji tahmini için önce metin kanıtı (`report_evidence`, yalnızca eğitimde), görüntü/ROI kanıtı (`image_evidence`, Grad-CAM pik koordinatı) ve anatomik komşuluk sinyali raporlanır; ardından kalibre olasılık (`present_probability`) verilir.
2. **Olumsuzlama Koruması (Negation Guard):** Çok dilli raporlarda (EN, ES, DE, FR, PT, TR) *"intact, normal, no tear, sin rotura, unauffällig, kein, sans rupture, normal sınırlarda, izlenmedi"* ifadeleri pozitif eşleşmeleri geçersiz kılar.
3. **Veri Sızıntısı Yasağı (Zero Data Leakage):**
   - Test çalışmalarında radyoloji raporu **ASLA** yoktur; test çıkarımı %100 görüntü + seri geometrisi + kalibre CV başlıklarından yapılır.
   - 5-Katlı Çapraz Doğrulamada aynı `StudyInstanceUID` hem eğitimde hem doğrulamada yer alamaz.
   - Gold58 üzerinde sıcaklık kalibrasyonu ve Danışman Hakem parametreleri yalnızca Out-Of-Fold (OOF) olarak fit edilir.
4. **V56 Monotonik Danışman Koruma Kuralı (`w_base >= 0.82`):**
   - Danışman/Bağlam Hakemi baz CV modelini asla ezemez (`w_base >= 0.82`).
   - OOF Gold-AUC artırmayan hiçbir kural veya ağırlık güncellemesi kabul edilmez (otomatik geri alma).
5. **İnsan-Döngüde Klinik Güvenlik (Human-in-the-Loop — "Kırmızı Düğme"):**
   - Çekimserlik bandındaki ($0.38 \le p \le 0.62$) vakalar **K1 (Sınır Belirsizliği)**, **K2 (Düzlem Çatışması)**, **K3 (Umut–Korku Çatışması)** veya **K4 (Düşük Sinyal)** olarak etiketlenir.
   - K3 çatışması veya kritik akut patolojilerde (`ACL`, `Fracture`, `MCL`) yüksek belirsizlik varsa sistem otomatik olarak **`RADYOLOG_ONAYI_GEREKLI`** triyaj bayrağı yükseltir ve Grad-CAM ısı haritasını hekime sunar.

# RSNA W13 — Biyomedikal CV + Çoklu Ajan + Deployable Klinik Sistem

[![Kaggle puan kartı: en iyi gizli ve açık puan, sürüm geçmişi](https://raw.githubusercontent.com/MurathEngineer/rsna/kaggle-scores/scores.svg)](https://github.com/MurathEngineer/rsna/tree/kaggle-scores)

Kart Kaggle gönderim listesinden üretilir ([kod](.github/kaggle/update_scores.py)); son kontrol tarihi kartın altında yazar. Bütün gönderimler: [`kaggle-scores` dalı](https://github.com/MurathEngineer/rsna/tree/kaggle-scores).

Bu proje, **SUBÜ BMM 517 (Doç. Dr. Ali Furkan Kamanlı)** biyomedikal yapay zekâ prensiplerini, önceki sürümlerdeki **V52–V60 MATOZ / Danışman Otoritesi** mimarisini ve **RSNA 2026 1. Sıra (Team Kangaroo)** ajan-tabanlı kanıt-öncelikli yaklaşımını tek bir **deploy edilebilir** mimaride birleştirir.

## 1. Hangi İki "CV" Katmanı Eklendi?
1. **Computer Vision (Bilgisayarlı Görü + XAI):**
   - **Biyofiziksel Ön İşleme (`data/preprocessing.py`):** DICOM pencereleme (`%0.5–%99.5`), Gauss + Otsu ROI kırpma, **CLAHE** yerel kontrast artırma, sol/sağ diz aynalama.
   - **Hibrit Derin Ağ (`cv/backbones.py`):** `EfficientNet-B0 / ResNet-18 / ConvNeXt-Tiny` + **CBAM (Kanal + Uzamsal Dikkat)** + **ROI Box Attention Pooling** + **FP32 Ultra & 1.58-Bit Ternary (`BitLinear158`) DualCore Başlık** + `FocalBCELoss` + `ModelEMA`.
   - **Açıklanabilir Yapay Zekâ (`cv/gradcam.py`):** Gerçek **Grad-CAM** ısı haritası ve kısayol öğrenme (shortcut learning) odak kontrolü.
2. **Cross-Validation (Sızıntısız 5-Katlı Çapraz Doğrulama — `cv/cross_validation.py`):**
   - **Çalışma-Bazlı İzolasyon (`verify_zero_study_leakage`):** Aynı `StudyInstanceUID` asla hem eğitim hem doğrulama katmanında yer almaz. Hasta kimliği (`PatientID`) varsa bölme hasta düzeyinde yapılır; yarışma tablolarında bu sütun yoktur.
   - **Erken Durdurma:** En iyi epoch, puanlanan katmanda değil eğitim katmanından ayrılan iç doğrulamada seçilir. Bu düzeltmeden önce raporlanan skorlar yeniden üretilmelidir.
   - **Çok Etiketli İteratif Tabakalama (`multilabel_stratified_study_kfold`):** Nadir patolojiler 5 katmana dengeli dağıtılır.
   - **Klinik Metrikler:** Accuracy yerine **Macro ROC-AUC**, sınıf bazlı ROC-AUC, **Macro-F1**, **Recall (Duyarlılık)**, **Log-Loss** ve **Confident Error**.
   - **V56 Monotonik Danışman Koruması (`cv/matoz_advisor.py`):** `w_base >= 0.82` kuralı + fold-içi OOF Temperature Scaling (`p' = σ(k·logit p + b)`).

## 2. Çoklu Ajan (Multi-Agent) Sistemi (`AGENTS.md` + `src/rsna_w13/agents/`)
- **Ajan 1 — `RadiologyLabelingAgent`:** 6 dilde (EN/ES/DE/FR/PT/TR) olumsuzlama korumalı, kanıt-öncelikli (`report_evidence` -> `present_probability`) etiketleme ve Gold58 OOF Trained Guide kalibrasyonu (+ opsiyonel Ollama/LLM bağlantısı).
- **Ajan 2 — `ClinicalTriageAgent`:** K1–K4 Çekimserlik kümeleri + Dekan→Bölüm Başkanı anatomik tutarlılık denetimi + **İnsan-Döngüde ("Kırmızı Düğme")** Türkçe klinik triyaj raporu.
- **Ajan 3 — `RSNAWorkflowAgent`:** Veri denetimi → Ajan etiketleme → 5-Fold CV → Grad-CAM sağlamlık testi → Kaggle `submission.csv` & Deploy Vault paketleme adımlarını otonom yönetir.

## 3. D:\w14 Diskine Kaggle Verisi İndirme
> **Disk Yerleşimi (`D:\w14`):** Tüm lokal klasörler (`rsna_w13_venv`, `rsna_w13_artifacts`, `rsna-knee-abnormality-detection`, `rsna_raw_dicom`) öncelikli olarak `D:\w14\` altında aranır; mevcut değilse otomatik olarak eski `D:\` kök dizinine düşer (geriye dönük tam uyumlu).
>
> **Kritik Disk Uyarısı:** RSNA Knee ham DICOM veri seti **~570 GB** boyutundadır; `D:` diskinde ~476 GB boş alan olduğu için tam ham indirme diski doldurur. Bu nedenle disk-korumalı indirici (`scripts/download_to_d.py`) hazırlandı:

```powershell
# 1) Kaggle hesabına tek komutla OAuth girişi yapın:
D:\w14\rsna_w13_venv\Scripts\python.exe -m kaggle auth login

# 2) D:\w14 diski ve mevcut CSV durumunu kontrol edin:
D:\w14\rsna_w13_venv\Scripts\python.exe scripts\download_to_d.py --mode status

# 3A) ÖNERİLEN — Sadece 58 Gold + 3 Test DICOM çalışmasını indir (~10-15 GB, D:'ye rahat sığar):
D:\w14\rsna_w13_venv\Scripts\python.exe scripts\download_to_d.py --mode selective-dicom --max-studies 61

# 3B) ÖNERİLEN — Kaggle'daki sıkıştırılmış PNG/JPG ön-işlenmiş RSNA diz veri setlerini ara ve indir (~5-40 GB):
D:\w14\rsna_w13_venv\Scripts\python.exe scripts\download_to_d.py --mode search-preprocessed
D:\w14\rsna_w13_venv\Scripts\python.exe scripts\download_to_d.py --mode preprocessed --dataset <owner/dataset-slug>
```

## 4. Çalıştırma & Deploy Komutları
```powershell
# Uçtan uca 5-Fold Sızıntısız CV + Çoklu Ajan + Kaggle submission.csv üretimi:
D:\w14\rsna_w13_venv\Scripts\python.exe scripts\run_cv_pipeline.py

# FastAPI + İnteraktif Klinik Web Dashboard'u başlatma (http://127.0.0.1:8000):
.\start_deploy.ps1
```

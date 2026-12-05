# RSNA Knee Abnormality Detection 2026 — Kapsamlı Keşifçi Veri Analizi (EDA) Özeti

- **Kohort:** 4,407 eğitim çalışması (`58` Gold58 = `%1.32`, `4,349` çok dilli rapor = `%98.68`), `3` test çalışması, `24,371` seri, **`819,076` gerçek MR kesiti**.
- **Kritik EDA Keşfi #1 (SOPInstanceUID Kesit Karışması):** 30 gerçek seride alfabetik sıralama `r = 0.5283` → 1D Kosinüs Anatomik Sıralama **`r = 0.8617`** (`+0.3334`).
- **Kritik EDA Keşfi #2 (Sessiz Rapor Boşluğu):** `Synovitis` raporların sadece `%3.38`'sinde geçiyor; Gold58 pozitiflerinin `%88.9`'i raporda sessiz (`Effusion ↔ Synovitis r = 0.681`).
- **Kritik EDA Keşfi #3 (Kanonik 5-Slot):** `AX_FS 100%`, `SAG_NOFS 96.8%`, `COR_FS 96.4%`, `SAG_FS 94.2%`, `COR_NOFS 77.3%` (`AX_NOFS` yalnızca `19.45%` -> dışlandı).
- **Kritik EDA Keşfi #4 (Laterality & ROI Ölçeği):** Sağ `%52.9` / Sol `%47.1` (DICOM tag yalnızca `%49.4`); fokal `ACL` alanı `%6.2` iken diffüz `Contusion/Fracture` `%54.6` -> `CatAvgMax` + Sol Aynalama (`+0.0991` CV kazancı).
- **Tam baskı sürümü ve 5 adet 260-DPI EDA grafiği:** `W13_RSNA_Knee_MRI_EDA_Dokumani.pdf` ve `W13_RSNA_Knee_MRI_EDA_Dokumani.html`.

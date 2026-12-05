# W13 V61.5 — Lokal CPU vs. Kaggle GPU 1'e 1 Karşılaştırma Raporu

| Metrik / Parametre | Lokal PC (Windows CPU) | Kaggle GPU (T4 / P100) | Fark (Kaggle - Lokal) |
| :--- | :---: | :---: | :---: |
| **Kod Sürümü** | `V61.5` | _[Kaggle GPU Çalıştırması Bekleniyor]_ | Birebir Aynı Tek Dosya |
| **Donanım** | `Intel64 Family 6 Model 158 Stepping 10, GenuineIntel (8 threads)` | _[Kaggle GPU Çalıştırması Bekleniyor]_ | — |
| **Eğitim Çalışma Sayısı (N)** | `258` (`58 Gold + 200 NG`) | _[Kaggle GPU Çalıştırması Bekleniyor]_ | — |
| **Gold58 5-Fold SHA-256 İmzası** | `b271fbd766b2...` | _[Bekleniyor]_ | `—` |
| **Sızıntısız 5-Fold Gold-AUC** | **`0.7246`** | _[Kaggle GPU Çalıştırması Bekleniyor]_ | — |
| **Log-Loss (Kalibreli)** | **`0.5418`** | _[Kaggle GPU Çalıştırması Bekleniyor]_ | — |
| **Macro-F1** | `0.4277` | _[Kaggle GPU Çalıştırması Bekleniyor]_ | — |
| **Macro-Recall** | `0.3731` | _[Kaggle GPU Çalıştırması Bekleniyor]_ | — |
| **Sıcaklık Kalibrasyon `k`** | `0.652` | _[Kaggle GPU Çalıştırması Bekleniyor]_ | — |
| **Grad-CAM Eklem Odak Oranı** | `0.6005` (`PASS`) | _[Kaggle GPU Çalıştırması Bekleniyor]_ | — |
| **Toplam Çalışma Süresi (sn)** | `18.73s` | _[Kaggle GPU Çalıştırması Bekleniyor]_ | — |

## 12 Patoloji Bazlı Gold58 ROC-AUC Karşılaştırması

| Patoloji | Lokal (N=258) | Kaggle GPU | ΔAUC |
| :--- | :---: | :---: | :---: |
| ACL | `0.7108` | _[Bekleniyor]_ | — |
| MCL | `0.5964` | _[Bekleniyor]_ | — |
| Medial Meniscus | `0.7861` | _[Bekleniyor]_ | — |
| Lateral Meniscus | `0.6211` | _[Bekleniyor]_ | — |
| Medial OA | `0.8155` | _[Bekleniyor]_ | — |
| Lateral OA | `0.7137` | _[Bekleniyor]_ | — |
| PF OA | `0.6680` | _[Bekleniyor]_ | — |
| Effusion | `0.8497` | _[Bekleniyor]_ | — |
| Synovitis | `0.5711` | _[Bekleniyor]_ | — |
| Baker's | `0.8551` | _[Bekleniyor]_ | — |
| Contusion | `0.7652` | _[Bekleniyor]_ | — |
| Fracture | `0.7431` | _[Bekleniyor]_ | — |

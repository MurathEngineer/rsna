# Leak-Free Multi-Backbone 2.5D Computer Vision, 1D Anatomical Slice Seriation, and Explainable Multi-Agent Triage for Multi-Label Knee MRI Abnormality Detection

**Running Title:** Leak-Free 2.5D Computer Vision and Multi-Agent Knee MRI Triage  
**Author:** Mehmet Murat Güneş¹* (Sakarya University of Applied Sciences — SUBÜ, ORCID: https://orcid.org/0000-0003-3491-2908, E-mail: 26500405039@subu.edu.tr)  
**Format:** Medical Science and Discovery (MSD) Original Research Article / SUBÜ BMM 517 Conference Proceeding  
**Reproducible Code Proof:** `W13_RSNA_CV_Agent_Kaggle_Master.py` (`V61.5`, Gold58 Fold SHA-256: `b271fbd766b2`)

---

## ABSTRACT
- **Objective:** Address extreme expert label scarcity (58/4,407 Gold58 = 1.32%), SOPInstanceUID slice-order scrambling, and ensembling overfitting in 12-pathology knee MRI detection via a leak-free, deployable CV + XAI + Multi-Agent system (`W13 V61.5`).
- **Material and Methods:** Full-cohort EDA (4,407 studies, 819,076 slices), dual-mode DICOM 3D / 1D cosine anatomical slice seriation (`r: 0.5283 -> 0.8617`), 5-slot 2.5D triplets with left-knee canonical mirroring, controlled 5-fold leak-free ablation (`V61.0 -> V61.5`) screening five pretrained families + six negative controls, nested OOF temperature scaling (`k = 0.652`), live ConvNeXt Grad-CAM, and K1–K4 Human-in-the-Loop triage.
- **Results:** Strict 5-fold Gold58 Macro ROC-AUC rose from **0.5491** (`V61.0`) to **0.7246** (`V61.5`, **+0.1755** net gain), while Log-Loss dropped from **0.9431** to **0.5418** (-0.4013). Four diverse CNNs (`EfficientNet-B0`, `ConvNeXt-Tiny`, `DenseNet-121`, `EfficientNetV2-S`) were accepted; `Swin-T` (-0.0035), random H-Flip (-0.0107), look-alike seeds (-0.0038), ROI-only cropping (-0.0118), indirect OOF leakage, and Gold58 weight tuning were quantitatively rejected. Grad-CAM passed (`Focus = 0.6005`).
- **Conclusion:** Anatomy-preserving preprocessing, cross-family CNN diversity, and rigorous negative-control validation deliver verifiable, Kaggle-reproducible clinical MRI gains.

**Keywords (MeSH):** Magnetic Resonance Imaging; Knee Joint; Deep Learning; Computer Vision; Explainable Artificial Intelligence; Cross-Validation; Multi-Agent Systems; Clinical Decision Support.

---

*(Tam iki sütunlu baskı sürümü, 4 adet 260-DPI şekil ve 3 akademik tablo için `W13_Akademik_Bildiri_MSD_Format.pdf` ve `W13_Akademik_Bildiri_MSD_Format.html` dosyalarına bakınız.)*

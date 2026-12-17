# Final Academic Documentation Report

**Application Name:** Bone Fracture Prediction  
**Full Research Title:** Reliable and Explainable Deep Learning for Bone Fracture Classification Under Domain Shift  
**Project Folder:** `D:\Bone_Fracture_Research_Project`

---

## 1. Documents Created & Updated

Created inside `Reports/`:
1. `Reports/Final_Research_Report.md` — 18-chapter M.E. research report with Mermaid methodology diagram, dataset audit, experimental tables, calibration, Grad-CAM, error analysis, limitations, and verified references.
2. `Reports/Results_and_Figures_Index.md` — Complete index of existing CSV, JSON, PNG, and text artifacts mapped to report chapters.
3. `Reports/Final_Presentation_Content.md` — 15-slide M.E. presentation deck outline with bullet points, suggested project figures, and speaker notes.
4. `Reports/5_Minute_Project_Explanation.md` — Natural spoken-English 5-minute presentation script with section timing (`0:00 – 5:00`).

Updated / Created at project root:
5. `README.md` — Updated to include both short app name (**Bone Fracture Prediction**) and full academic title, dataset/model details, updated UI page names, run command, and `Reports/` documentation paths.
6. `FINAL_ACADEMIC_DOCUMENTATION_REPORT.md` — This audit report.

---

## 2. Project Files Used as Primary Sources

All documentation was grounded exclusively in actual files present in `D:\Bone_Fracture_Research_Project`:

- **Configuration & Selection:** `project_config.json`, `Models/Best_Model/FINAL_MODEL_SELECTION.txt`, `Models/Best_Model/DenseNet121_selected_baseline.pth`
- **Dataset & Splits:** `Dataset/Original_Zip/FracAtlas.zip` (`FracAtlas/dataset.csv`), `Dataset/Original_Classification/classification_manifest.csv`, `Dataset/Original_Classification/images/` (`4,082` `.jpg` images inspected for dimensions/color modes), `Dataset/Classification_Splits/{train,validation,test}.csv`
- **Metrics & Training Histories:** `Results/Metrics/baseline_test_comparison.csv`, `Results/Metrics/baseline_validation_comparison.csv`, `Results/Metrics/robust_training_test_comparison.csv`, `Results/Metrics/final_model_comparison.csv`, `Results/Metrics/*_history.json`
- **Domain Shift & Calibration:** `Results/Domain_Shift/{baseline_domain_shift_results,robust_training_domain_shift_results,all_domain_shift_results}.csv`, `Results/Domain_Shift/baseline_domain_shift_f1.png`, `Results/Calibration/calibration_comparison.csv`, `Results/Calibration/*_calibration.json`
- **Explainability & Error Analysis:** `Results/GradCAM/GradCAM_Analysis_Report.md`, `Results/GradCAM/GradCAM_Summary.csv`, `Results/GradCAM/{TP,FP,FN,DenseNet121}/*.png`, `Results/Confusion_Matrices/*.png`, `Results/Error_Analysis/DenseNet121_test_errors.csv`
- **Application & Verification Reports:** `app/{model_loader,predict,gradcam,components,main}.py`, `tests/test_backend.py`, `requirements.txt`, `UI_REDESIGN_COMPLETION_REPORT.md`

---

## 3. Research Results Referenced

- **Baseline Test Comparison (`Results/Metrics/baseline_test_comparison.csv`, 613 test images, threshold `0.5`):**
  - `DenseNet121`: Accuracy `90.21%`, Precision `77.27%`, Recall `62.96%`, F1 `69.39%`, ROC-AUC `84.97%`, FNR `37.04%` (`TP=68, FP=20, FN=40, TN=485`)
  - `EfficientNet-B0`: Accuracy `86.46%`, Precision `62.63%`, Recall `57.41%`, F1 `59.90%`, ROC-AUC `86.69%`, FNR `42.59%` (`TP=62, FP=37, FN=46, TN=468`)
  - `ResNet50`: Accuracy `85.81%`, Precision `59.29%`, Recall `62.04%`, F1 `60.63%`, ROC-AUC `84.66%`, FNR `37.96%` (`TP=67, FP=46, FN=41, TN=459`)
- **Robustness Training (`Results/Metrics/robust_training_test_comparison.csv`):**
  - `ResNet50`: Accuracy `88.91%`, F1 `64.95%`, FNR `41.67%`
  - `DenseNet121`: Accuracy `88.74%`, F1 `66.01%`, FNR `37.96%`
  - `EfficientNet-B0`: Accuracy `87.44%`, F1 `64.19%`, FNR `36.11%`
- **Domain Shift (`Results/Domain_Shift/`):** Mean shifted F1 across `brightness`, `contrast`, `noise`, `blur`, `resolution`, `compression`, `combined` (`DenseNet121` Base `61.29%` / Robust `61.70%`; `ResNet50` Base `54.43%` / Robust `62.63%`; `EfficientNet-B0` Base `52.12%` / Robust `55.21%`).
- **Calibration (`Results/Calibration/calibration_comparison.csv`):** `DenseNet121` ECE `0.087518` / Brier `0.094230`; `EfficientNet-B0` ECE `0.098331` / Brier `0.113925`; `ResNet50` ECE `0.110406` / Brier `0.123114`.
- **Error Analysis & Grad-CAM:** `553` Correct, `40` False Negatives (mean prob `0.0418`), `20` False Positives (mean prob `0.9102`), plus qualitative findings from `9` Grad-CAM cases (`3 TP`, `3 FN`, `3 FP`).

---

## 4. Missing Information (Reported Without Fabrication)

1. **Colab Training Notebooks (`Notebooks/` is empty):** Exact DataLoader batch size, exact class-weight numerical formula, and exact augmentation probability/severity parameters for baseline and `robust_aug` training and domain-shift corruption generation are not stored in `D:\Bone_Fracture_Research_Project`.
2. **Written Research Proposal:** No standalone proposal document exists in the project folder; project scope and settings were sourced from `project_config.json` and `Models/Best_Model/FINAL_MODEL_SELECTION.txt`.
3. **Dataset Distribution Chart PNG:** No standalone dataset-distribution `.png` figure exists in `Dataset/` or `Results/`; exact counts were computed directly from `classification_manifest.csv` and `Classification_Splits/*.csv`.
4. **Manifest vs. Zip Count Difference:** `FracAtlas/dataset.csv` inside `FracAtlas.zip` contains `4,083` rows, whereas `classification_manifest.csv` and `Dataset/Original_Classification/images/` contain `4,082` cleaned images (`IMG0002125.jpg` absent from `classification_manifest.csv`).

---

## 5. Missing Literature References

- No external research paper PDFs, BibTeX files, or literature-review notes exist in `D:\Bone_Fracture_Research_Project`.
- In accordance with academic accuracy rules, no external paper titles, authors, years, or metrics were fabricated in Chapter 3 or the References section of `Reports/Final_Research_Report.md`. A clear placeholder note was added indicating where the author should insert their 4–5 reviewed papers before thesis submission.

---

## 6. Academic Limitations Documented

- **False Negatives:** DenseNet121 Baseline missed `40` of `108` fractured test scans (`FNR = 37.04%`).
- **Class Imbalance:** Only `17.61%` (`719 / 4,082`) of cleaned images are fractured.
- **Image-Level Split:** Patient identifiers were unavailable in `FracAtlas/dataset.csv` (`patient_level_split: false`).
- **Domain-Shift Sensitivity & Artifact Confounding:** Performance degrades under image shifts (especially Gaussian noise and JPEG compression), and Grad-CAM shows occasional activation on metal hardware and image boundaries.
- **No Clinical Validation:** System is strictly an academic research prototype and not a certified medical device.

---

## 7. Final Documentation Status

- All 4 requested M.E. documents in `Reports/`, updated `README.md`, and `FINAL_ACADEMIC_DOCUMENTATION_REPORT.md` have been created and verified present on disk.
- Application code (`app/`), trained checkpoint (`Models/Best_Model/DenseNet121_selected_baseline.pth`), and all saved experimental results (`Results/`, `Dataset/`) remain completely unmodified.

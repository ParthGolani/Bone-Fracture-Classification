# Results and Figures Index

**Project:** Reliable and Explainable Deep Learning for Bone Fracture Classification Under Domain Shift  
**Purpose:** Catalog of all verified figures, CSV tables, JSON outputs, and selection artifacts currently existing in `D:\Bone_Fracture_Research_Project`, mapped to their chapters in `Reports/Final_Research_Report.md`.

> **Audit Note on Dataset Distribution Charts:** No standalone dataset-distribution PNG chart currently exists in `Dataset/` or `Results/`. Exact class counts (`4,082` cleaned images; `3,363` Non-fractured, `719` Fractured) are recorded in the dataset split CSVs listed below (and can be plotted directly from them if a figure is desired).

---

## 1. Dataset Distribution & Split Records (CSV)

| Artifact / Relative Path | What It Demonstrates | Report Chapter |
| :--- | :--- | :--- |
| `Dataset/Original_Classification/classification_manifest.csv` | Complete cleaned dataset (`4,082` rows: `3,363` Non-fractured, `719` Fractured). | Chapter 6 |
| `Dataset/Classification_Splits/train.csv` | Stratified 70% training split (`2,857` rows: `2,354` Non-fractured, `503` Fractured). | Chapter 6, Chapter 7 |
| `Dataset/Classification_Splits/validation.csv` | Stratified 15% validation split (`612` rows: `504` Non-fractured, `108` Fractured). | Chapter 6, Chapter 7 |
| `Dataset/Classification_Splits/test.csv` | Stratified 15% test split (`613` rows: `505` Non-fractured, `108` Fractured). | Chapter 6, Chapter 7 |

---

## 2. Confusion Matrices (PNG)

| Artifact / Relative Path | What It Demonstrates | Report Chapter |
| :--- | :--- | :--- |
| `Results/Confusion_Matrices/DenseNet121_baseline_test.png` | DenseNet121 Baseline test confusion matrix (`TN=485, FP=20, FN=40, TP=68`). | Chapter 9, Chapter 14 |
| `Results/Confusion_Matrices/ResNet50_baseline_test.png` | ResNet50 Baseline test confusion matrix (`TN=459, FP=46, FN=41, TP=67`). | Chapter 9 |
| `Results/Confusion_Matrices/EfficientNetB0_baseline_test.png` | EfficientNet-B0 Baseline test confusion matrix (`TN=468, FP=37, FN=46, TP=62`). | Chapter 9 |
| `Results/Confusion_Matrices/DenseNet121_robust_aug_test.png` | DenseNet121 Robustness-trained test confusion matrix (`TN=477, FP=28, FN=41, TP=67`). | Chapter 10 |
| `Results/Confusion_Matrices/ResNet50_robust_aug_test.png` | ResNet50 Robustness-trained test confusion matrix (`TN=482, FP=23, FN=45, TP=63`). | Chapter 10 |
| `Results/Confusion_Matrices/EfficientNetB0_robust_aug_test.png` | EfficientNet-B0 Robustness-trained test confusion matrix (`TN=467, FP=38, FN=39, TP=69`). | Chapter 10 |

---

## 3. Baseline & Robustness Model Comparison (CSV & JSON)

| Artifact / Relative Path | What It Demonstrates | Report Chapter |
| :--- | :--- | :--- |
| `Results/Metrics/baseline_validation_comparison.csv` | Clean validation metrics for DenseNet121, EfficientNet-B0, and ResNet50 baselines. | Chapter 7 |
| `Results/Metrics/baseline_test_comparison.csv` | Clean test metrics (`accuracy`, `precision`, `recall`, `f1`, `roc_auc`, `FNR`, confusion counts) for all 3 baseline models. | Chapter 9, Chapter 15 |
| `Results/Metrics/robust_training_test_comparison.csv` | Clean test metrics for all 3 robustness-trained (`robust_aug`) models. | Chapter 10 |
| `Results/Metrics/final_model_comparison.csv` | Combined summary comparing baseline validation, clean test, mean shifted F1, ECE, and Brier score across the 3 architectures. | Chapter 9, Chapter 15 |
| `Results/Metrics/DenseNet121_baseline_history.json` | Per-epoch training/validation loss, accuracy, precision, recall, and F1 for DenseNet121 Baseline (`11` epochs, best epoch `6`). | Chapter 7 |
| `Results/Metrics/ResNet50_baseline_history.json` | Per-epoch training/validation metrics for ResNet50 Baseline (`14` epochs, best epoch `9`). | Chapter 7 |
| `Results/Metrics/EfficientNetB0_baseline_history.json` | Per-epoch training/validation metrics for EfficientNet-B0 Baseline (`15` epochs, best epoch `10`). | Chapter 7 |
| `Results/Metrics/DenseNet121_robust_aug_history.json` | Per-epoch training/validation metrics for DenseNet121 Robust Aug (`9` epochs, best epoch `4`). | Chapter 7, Chapter 10 |
| `Results/Metrics/ResNet50_robust_aug_history.json` | Per-epoch training/validation metrics for ResNet50 Robust Aug (`19` epochs, best epoch `14`). | Chapter 7, Chapter 10 |
| `Results/Metrics/EfficientNetB0_robust_aug_history.json` | Per-epoch training/validation metrics for EfficientNet-B0 Robust Aug (`17` epochs, best epoch `12`). | Chapter 7, Chapter 10 |

---

## 4. Domain-Shift Charts & Tables (PNG & CSV)

| Artifact / Relative Path | What It Demonstrates | Report Chapter |
| :--- | :--- | :--- |
| `Results/Domain_Shift/baseline_domain_shift_f1.png` | Visual comparison of Baseline fracture F1-scores across the 7 domain-shift conditions. | Chapter 11 |
| `Results/Domain_Shift/baseline_domain_shift_results.csv` | Detailed test metrics across all 7 domain shifts (`brightness`, `contrast`, `noise`, `blur`, `resolution`, `compression`, `combined`) for the 3 baseline models (`21` rows). | Chapter 11 |
| `Results/Domain_Shift/robust_training_domain_shift_results.csv` | Detailed test metrics across all 7 domain shifts for the 3 robustness-trained models (`21` rows). | Chapter 11 |
| `Results/Domain_Shift/all_domain_shift_results.csv` | Unified 42-row domain-shift evaluation table combining `baseline` and `robust_aug` experiments. | Chapter 11 |

---

## 5. Calibration Comparison (CSV & JSON)

| Artifact / Relative Path | What It Demonstrates | Report Chapter |
| :--- | :--- | :--- |
| `Results/Calibration/calibration_comparison.csv` | Comparison of Expected Calibration Error (`ECE`) and `Brier_score` for DenseNet121 (`0.087518` / `0.094230`), EfficientNet-B0 (`0.098331` / `0.113925`), and ResNet50 (`0.110406` / `0.123114`). | Chapter 12, Chapter 15 |
| `Results/Calibration/DenseNet121_calibration.json` | Saved calibration JSON for DenseNet121 Baseline. | Chapter 12 |
| `Results/Calibration/EfficientNetB0_calibration.json` | Saved calibration JSON for EfficientNet-B0 Baseline. | Chapter 12 |
| `Results/Calibration/ResNet50_calibration.json` | Saved calibration JSON for ResNet50 Baseline. | Chapter 12 |

---

## 6. Grad-CAM Explainability Examples & Summary (PNG, CSV, MD)

| Artifact / Relative Path | What It Demonstrates | Report Chapter |
| :--- | :--- | :--- |
| `Results/GradCAM/GradCAM_Analysis_Report.md` | Qualitative findings across `3 TP`, `3 FN`, and `3 FP` DenseNet121 Grad-CAM cases. | Chapter 13 |
| `Results/GradCAM/GradCAM_Summary.csv` | Summary table with image IDs, category (`TP`/`FN`/`FP`), true/predicted labels, and fracture probabilities. | Chapter 13 |
| `Results/GradCAM/TP/IMG0002384.jpg_GradCAM.png` | True Positive Grad-CAM visualization (`prob = 0.999991`). | Chapter 13 |
| `Results/GradCAM/TP/IMG0002456.jpg_GradCAM.png` | True Positive Grad-CAM visualization (`prob = 0.985404`). | Chapter 13 |
| `Results/GradCAM/TP/IMG0002527.jpg_GradCAM.png` | True Positive Grad-CAM visualization (`prob = 0.999991`). | Chapter 13 |
| `Results/GradCAM/FN/IMG0000319.jpg_GradCAM.png` | False Negative Grad-CAM visualization (`prob = 0.022497`). | Chapter 13, Chapter 14 |
| `Results/GradCAM/FN/IMG0002424.jpg_GradCAM.png` | False Negative Grad-CAM visualization (`prob = 0.000568`). | Chapter 13, Chapter 14 |
| `Results/GradCAM/FN/IMG0003586.jpg_GradCAM.png` | False Negative Grad-CAM visualization (`prob = 0.096442`). | Chapter 13, Chapter 14 |
| `Results/GradCAM/FP/IMG0001254.jpg_GradCAM.png` | False Positive Grad-CAM visualization (`prob = 0.998263`). | Chapter 13, Chapter 14 |
| `Results/GradCAM/FP/IMG0002219.jpg_GradCAM.png` | False Positive Grad-CAM visualization (`prob = 0.994640`). | Chapter 13, Chapter 14 |
| `Results/GradCAM/FP/IMG0002242.jpg_GradCAM.png` | False Positive Grad-CAM visualization (`prob = 0.626416`). | Chapter 13, Chapter 14 |
| `Results/GradCAM/DenseNet121/gradcam_0.png` – `gradcam_5.png` | Six additional DenseNet121 Grad-CAM visualizations (`gradcam_0.png` through `gradcam_5.png`). | Chapter 13 |

---

## 7. Error Analysis & Final Model Selection

| Artifact / Relative Path | What It Demonstrates | Report Chapter |
| :--- | :--- | :--- |
| `Results/Error_Analysis/DenseNet121_test_errors.csv` | Per-image predictions, probabilities, and error types (`553` Correct, `40` False Negative, `20` False Positive) across all `613` test images. | Chapter 14 |
| `Models/Best_Model/FINAL_MODEL_SELECTION.txt` | Formal rationale for selecting DenseNet121 Baseline and documented `40/108` FN limitation. | Chapter 15 |
| `Models/Best_Model/DenseNet121_selected_baseline.pth` | Selected PyTorch checkpoint dictionary (`28,442,139` bytes) deployed in the Streamlit backend. | Chapter 15, Chapter 16 |

# Dataset and Experiment Consistency Audit

**Audit Type:** Read-Only Forensic Audit (No existing files modified, deleted, retrained, or overwritten)  
**Project Folder:** `D:\Bone_Fracture_Research_Project`  
**Audit Question:** Investigate the discrepancy between the earlier `4,083`-image split assumption (`2,858` train, `612` validation, `613` test) and the actual workspace counts (`4,082` usable images, `2,857` train, `612` validation, `613` test).

---

## Executive Conclusion

All saved baseline, robustness-training, domain-shift, calibration, confusion-matrix, Grad-CAM, and error-analysis results were generated using the **`4,082`-image cleaned dataset** (`Dataset/Original_Classification/classification_manifest.csv`) and its exact split files (`2,857` train, `612` validation, `613` test), **not** a `4,083`-image / `2,858`-train split.

The `4,083` figure originates from the raw row count of `FracAtlas/dataset.csv` inside `Dataset/Original_Zip/FracAtlas.zip` (`4,083 × 0.70 = 2,858.1`, often rounded to `2,858`). In the actual prepared dataset, one record (`IMG0002125.jpg`) was excluded prior to manifest creation, yielding `4,082` images (`4,082 × 0.70 = 2,857.4 → 2,857` train, `612` validation, `613` test).

`Reports/Final_Research_Report.md` already matches the true `4,082`-image (`2,857 / 612 / 613`) experimental dataset and splits.

---

## 1. Investigation of `IMG0002125.jpg` Exclusion

Inspected `Dataset/Original_Zip/FracAtlas.zip`, `Dataset/Original_Classification/classification_manifest.csv`, and `Dataset/Original_Classification/images/`:

- **Presence in Source Archive (`Dataset/Original_Zip/FracAtlas.zip`):**
  - `FracAtlas/dataset.csv` contains **4,083** unique `image_id` rows (`3,364` `fractured=0`, `719` `fractured=1`).
  - `IMG0002125.jpg` appears at row index `2097` of `FracAtlas/dataset.csv` with metadata: `hand=1, leg=0, hip=0, shoulder=1, mixed=1, hardware=0, multiscan=0, fractured=0, fracture_count=0, frontal=1, lateral=0, oblique=0` (no null values).
  - The image file `FracAtlas/images/Non_fractured/IMG0002125.jpg` exists in the zip (`20,511` bytes compressed from `20,092` -> valid JFIF JPEG header/EOI marker, `373 × 454` RGB, passes `PIL.Image.verify()` and `load()` with `ImageFile.LOAD_TRUNCATED_IMAGES = False`).
  - Companion annotation members exist in the zip (`FracAtlas/Annotations/PASCAL VOC/IMG0002125.xml` with `373×454×3` dimensions, and empty `FracAtlas/Annotations/YOLO/IMG0002125.txt`).
- **Absence from Extracted Classification Dataset:**
  - `Dataset/Original_Classification/classification_manifest.csv` omits `IMG0002125.jpg` while preserving the exact row order of the remaining `4,082` entries from `FracAtlas/dataset.csv`.
  - `Dataset/Original_Classification/images/` contains `4,082` `.jpg` files; `IMG0002125.jpg` is absent from disk and absent from `train.csv`, `validation.csv`, and `test.csv`.
- **Checks Performed to Identify Cause of Exclusion:**
  - *Corruption/truncation check:* **Negative** — `IMG0002125.jpg` decodes cleanly (`59` other truncated JPEGs `IMG0004028.jpg`–`IMG0004347.jpg` *were* retained in `classification_manifest.csv`).
  - *Duplicate file check:* **Negative** — `IMG0002125.jpg` has a unique SHA-256 hash (`fc763ea4d04520155af2a0c0bf4979393df2f98c13741b6e9295cd2c956132ca`) and zero pixel-level matches (`< 2.0` MAE) among `(373, 454)` zip images. (By contrast, `FracAtlas/images/` contains `4,085` members because `IMG0003375.jpg` and `IMG0003376.jpg` appear in both `Non_fractured/` and `Fractured/`, and both were retained in `classification_manifest.csv` under `Fractured/`.)
  - *`mixed=1` filter check:* **Negative** — `397` of `398` `mixed=1` rows remain in `classification_manifest.csv`.
- **Exact Audit Finding:** Because the original Google Colab preprocessing notebook is not present in `Notebooks/` (`0` files), **the exact programmatic or manual reason why `IMG0002125.jpg` was excluded from `classification_manifest.csv` cannot be verified from the workspace files alone** and is documented as unconfirmed rather than assumed.

---

## 2. Verification of Classification Manifest and Split Files

Direct read-only verification of CSVs in `Dataset/`:

| File Path | Rows | Unique `image_id` | Non-Fractured (`0`) | Fractured (`1`) |
| :--- | :---: | :---: | :---: | :---: |
| `FracAtlas.zip :: FracAtlas/dataset.csv` | 4,083 | 4,083 | 3,364 | 719 |
| `Dataset/Original_Classification/classification_manifest.csv` | 4,082 | 4,082 | 3,363 | 719 |
| `Dataset/Classification_Splits/train.csv` | 2,857 | 2,857 | 2,354 | 503 |
| `Dataset/Classification_Splits/validation.csv` | 612 | 612 | 504 | 108 |
| `Dataset/Classification_Splits/test.csv` | 613 | 613 | 505 | 108 |

Consistency checks on `train.csv`, `validation.csv`, and `test.csv`:
- **Sum of split sizes:** `2,857 + 612 + 613 = 4,082` (`2,354 + 504 + 505 = 3,363`; `503 + 108 + 108 = 719`).
- **Pairwise overlaps:** `train ∩ validation = 0`, `train ∩ test = 0`, `validation ∩ test = 0`.
- **Exact partition:** `(train ∪ validation ∪ test) == set(classification_manifest.csv)` (`True`).

---

## 3. Exact Dataset Split Used for Saved Baseline & Robustness Results

Every saved evaluation file in `Results/` matches the `4,082`-image splits (`612` validation / `613` test) with zero discrepancy:

1. **Validation Results (`Results/Metrics/baseline_validation_comparison.csv`):**
   - All 3 baseline models (`DenseNet121`, `EfficientNetB0`, `ResNet50`) report `TN + FP = 504`, `FN + TP = 108`, total support = **`612`** — matching `Dataset/Classification_Splits/validation.csv`.
2. **Baseline Test Results (`Results/Metrics/baseline_test_comparison.csv`):**
   - All 3 baseline models report `TN + FP = 505`, `FN + TP = 108`, total support = **`613`** — matching `Dataset/Classification_Splits/test.csv`.
3. **Robustness-Training Test Results (`Results/Metrics/robust_training_test_comparison.csv`):**
   - All 3 `robust_aug` models report `TN + FP = 505`, `FN + TP = 108`, total support = **`613`** — matching `Dataset/Classification_Splits/test.csv`.
4. **Domain-Shift Results (`Results/Domain_Shift/baseline_domain_shift_results.csv` & `robust_training_domain_shift_results.csv`):**
   - Across all `42` rows (`7` conditions × `3` models × `2` training regimes), every row reports `TN + FP = 505`, `FN + TP = 108`, total support = **`613`**.
5. **Error Analysis (`Results/Error_Analysis/DenseNet121_test_errors.csv`):**
   - Contains `613` rows whose `image_id` sequence and `true_label` sequence match `Dataset/Classification_Splits/test.csv` (`image_id` and `fractured`) **element-for-element in exact order** (`True`).
6. **Grad-CAM Summary (`Results/GradCAM/GradCAM_Summary.csv`):**
   - All `9` inspected `image_id`s are verified members of `Dataset/Classification_Splits/test.csv`.

---

## 4. Verification of Confusion Matrices and Test Supports

Visual inspection of all six PNG confusion matrices in `Results/Confusion_Matrices/` confirms exact agreement with the CSV tables and `Dataset/Classification_Splits/test.csv` (`505` Non-fractured + `108` Fractured = `613` total):

| Confusion Matrix PNG Path | TN | FP | FN | TP | Non-Frac. Support | Frac. Support | Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Results/Confusion_Matrices/DenseNet121_baseline_test.png` | 485 | 20 | 40 | 68 | 505 | 108 | 613 |
| `Results/Confusion_Matrices/ResNet50_baseline_test.png` | 459 | 46 | 41 | 67 | 505 | 108 | 613 |
| `Results/Confusion_Matrices/EfficientNetB0_baseline_test.png` | 468 | 37 | 46 | 62 | 505 | 108 | 613 |
| `Results/Confusion_Matrices/DenseNet121_robust_aug_test.png` | 477 | 28 | 41 | 67 | 505 | 108 | 613 |
| `Results/Confusion_Matrices/ResNet50_robust_aug_test.png` | 482 | 23 | 45 | 63 | 505 | 108 | 613 |
| `Results/Confusion_Matrices/EfficientNetB0_robust_aug_test.png` | 467 | 38 | 39 | 69 | 505 | 108 | 613 |

---

## 5. Consistency Check of `Reports/Final_Research_Report.md` (and Related UI/Docs)

- **`Reports/Final_Research_Report.md` — CONSISTENT:**
  - Correctly distinguishes `4,083` records in `FracAtlas/dataset.csv` from `4,082` cleaned images in `classification_manifest.csv` (`IMG0002125.jpg` excluded).
  - Correctly reports `3,363` Non-fractured (`82.39%`) and `719` Fractured (`17.61%`), and exact splits: `2,857` train (`2,354` / `503`), `612` validation (`504` / `108`), and `613` test (`505` / `108`) across Chapters 5, 6, 7, 9, 11, 14, 18, and References.
- **`Reports/Results_and_Figures_Index.md`, `Reports/Final_Presentation_Content.md`, `Reports/5_Minute_Project_Explanation.md`, `README.md`, `FINAL_ACADEMIC_DOCUMENTATION_REPORT.md` — CONSISTENT:**
  - All report `4,082` cleaned images and `2,857 / 612 / 613` splits accurately.
- **Minor Legacy Text Note (Observed, Not Modified):**
  - `app/components.py` (lines 746 and 1129) and earlier reports (`ANTIGRAVITY_PROMPT_1_REPORT.md`, `ANTIGRAVITY_PROMPT_2_REPORT.md`, `UI_REDESIGN_COMPLETION_REPORT.md`) refer to `"FracAtlas (4,083 X-Rays)"` / `"4,083 classification images"` from the initial project brief (`FracAtlas/dataset.csv` row count) without noting the 1-image difference (`4,082` cleaned images). Because `app/` only performs single-image inference and reads model metrics from `Results/` CSVs, this label text does not affect any model predictions or experimental metrics.

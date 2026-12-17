# Bone Fracture Model Error Analysis & Performance Improvement Report

**Project:** Bone Fracture Prediction  
**Research Title:** Reliable and Explainable Deep Learning for Bone Fracture Classification Under Domain Shift  
**Dataset:** FracAtlas (`4,082` cleaned images: `2,857` train / `612` validation / `613` test)  
**Selected Baseline Model:** DenseNet121 Baseline (`Models/Best_Model/DenseNet121_selected_baseline.pth`)

> **Preservation Notice:** All original model checkpoints, dataset splits, `Results/` baseline/domain-shift/calibration CSVs, and the Streamlit application UI remain completely untouched. New experiments and analysis outputs were saved separately under `Models/Improvement_Experiments/` and `Results/Improvement_Analysis/`.

---

## 1. Problem Identified

Although **DenseNet121 Baseline** achieved `90.21%` accuracy on the held-out `613`-image test set at the `0.50` threshold, it missed **`40` out of `108` fractured test radiographs (`FNR = 37.04%`, Recall = `62.96%`)**. Because missed fractures carry high clinical risk in screening contexts, this investigation diagnosed why all three baseline CNNs (`ResNet50`, `DenseNet121`, `EfficientNet-B0`) miss fractures and tested controlled, validation-guided improvements without test-set leakage.

---

## 2. Original Baseline Performance (Reproduced & Verified)

Reproduced inference on the unmodified checkpoints matches `Results/Metrics/baseline_validation_comparison.csv` and `baseline_test_comparison.csv` identically (`threshold = 0.50`):

### Validation Split (`N = 612`: `504` Non-fractured, `108` Fractured)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | TN / FP / FN / TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DenseNet121** | **91.01%** | **76.77%** | 70.37% | **73.43%** | 91.77% | 481 / 23 / 32 / 76 |
| **EfficientNet-B0** | 90.69% | 75.25% | 70.37% | 72.73% | 89.78% | 479 / 25 / 32 / 76 |
| **ResNet50** | 90.52% | 74.04% | **71.30%** | 72.64% | **92.04%** | 477 / 27 / 31 / 77 |

### Held-Out Test Split (`N = 613`: `505` Non-fractured, `108` Fractured)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | FNR | FPR | TN / FP / FN / TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DenseNet121** | **90.21%** | **77.27%** | **62.96%** | **69.39%** | 84.97% | **37.04%** | **3.96%** | 485 / 20 / 40 / 68 |
| **EfficientNet-B0** | 86.46% | 62.63% | 57.41% | 59.90% | **86.69%** | 42.59% | 7.33% | 468 / 37 / 46 / 62 |
| **ResNet50** | 85.81% | 59.29% | 62.04% | 60.63% | 84.66% | 37.96% | 9.11% | 459 / 46 / 41 / 67 |

---

## 3. Three-Model Error Comparison

Saved in `Results/Improvement_Analysis/three_model_error_comparison.csv` (`N = 613` test images):

- **All three models correct (`all_correct`):** `488` images (`79.61%`)
- **All three models incorrect (`all_incorrect`):** `40` images (`6.53%`)
- **Single-model errors (`60` images, `9.79%`):** `wrong_ResNet50` (`27`), `wrong_EfficientNetB0` (`25`), `wrong_DenseNet121` (`8`)
- **Two-model errors (`25` images, `4.08%`):** `wrong_ResNet50_EfficientNetB0` (`13`), `wrong_ResNet50_DenseNet121` (`7`), `wrong_DenseNet121_EfficientNetB0` (`5`)
- **Total model-disagreement cases:** `85` images (`13.87%`)
- **Fractured images (`108` total) missed by `k` models:**
  - Missed by `0` models (detected by all 3): `50` (`46.3%`)
  - Missed by `1` model only: `17` (`15.7%`)
  - Missed by `2` models: `13` (`12.0%`)
  - Missed by **all `3` models**: **`28` (`25.9%`)**

Notice that over a quarter of all fractured test cases (`28/108`) are missed simultaneously by all three architectures, indicating shared data/resolution bottlenecks rather than purely model-specific errors.

---

## 4. False-Negative Analysis

Saved in `Results/Improvement_Analysis/false_negative_analysis.csv` (`40` DenseNet121 test False Negatives), enriched with PASCAL VOC fracture bounding-box areas, pixel statistics, metadata from `FracAtlas/dataset.csv`, and direct visual inspections:

1. **Very Small Fracture Regions:** From `FracAtlas/Annotations/PASCAL VOC`, **`35 / 40` (`87.5%`) of False Negatives have ground-truth fracture bounding boxes covering `< 1%` of the image area** (mean relative area `0.00601`, median `0.00381` vs. TP mean `0.00743`, median `0.00522`). At `224 × 224`, a `0.38%` area fracture spans roughly `~14 × 14` pixels.
2. **Lower Contrast & Resolution:** FN images had lower pixel contrast (`contrast_std` mean `39.29` vs. `45.08` for TP), lower Laplacian sharpness (`107.4` vs. `120.7`), and smaller source dimensions (`orig_width` mean `628.6 px` vs. `702.5 px` for TP; `35/40` below `600 px` wide).
3. **Anatomical Region & View Imbalance:** `47.5%` of FNs were `leg` radiographs (vs. `25.0%` of TPs), whereas `72.1%` of TPs were `hand` radiographs (vs. `47.5%` of FNs). `lateral` views (`25.0%` FN vs. `54.4%` TP), `multiscan` (`0.0%` FN vs. `17.6%` TP), and `hardware` (`0.0%` FN vs. `8.8%` TP) strongly separated detected vs. missed cases.
4. **Extreme Low-Confidence Concentration:** **`37 / 40` FNs had DenseNet121 fracture probability `< 0.25`** (all 10 lowest-probability FNs `0.000211–0.000908` were missed by all 3 baselines), and only `3` borderline FNs had probability `>= 0.25` (`IMG0000751.jpg` `0.2691`, `IMG0002550.jpg` `0.3137`, `IMG0003619.jpg` `0.3620`).
5. **Direct Visual Inspections (`8` FN images & Grad-CAM overlays):**
   - `IMG0002437.jpg`, `IMG0002106.jpg`, `IMG0000319.jpg`, `IMG0003619.jpg`: wide dark borders or full-limb framing leave the localized bone fracture tiny at `224 × 224`.
   - `IMG0002424.jpg` (`prob=0.0006`) & `IMG0002550.jpg` (`prob=0.3137`): horizontal/90°-rotated orientation (`elbow` / `pelvis-hip`) with low soft-tissue contrast.
   - `IMG0002307.jpg` (`2304×2880`, `prob=0.0005`): overlaid clinic text/logo (`R ANKLE`, `PRIME CLINIC`) and fine distal detail lost under `10×` downscaling to `224 × 224`.
   - `IMG0003586.jpg` (`prob=0.0964`): metallic bracelet/ring and white border artifacts drawing Grad-CAM attention away from the fingers.

---

## 5. Preprocessing Investigation

Verified across `train.csv` (`2,857`), `validation.csv` (`612`), and `test.csv` (`613`):
- Zero missing files and zero split overlaps.
- Evaluation preprocessing (`RGB` conversion + `Resize((224, 224))` + `ToTensor()` + ImageNet `Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])`) **reproduced Colab metrics identically** on both validation and test splits (`90.21%` test accuracy, `TP=68, FP=20, FN=40, TN=485`).
- **Conclusion:** There is **no** preprocessing mismatch between notebook evaluation and Streamlit inference. However:
  1. Direct downscaling to `224 × 224` on radiographs with wide dark margins shrinks sub-1% fracture regions below reliable visual resolution.
  2. Strict JPEG loading (`LOAD_TRUNCATED_IMAGES=False`) flags `59` truncated JPEGs (`38` train, `11` val, `10` test). All `10` truncated test images are Non-fractured (`0`) and did not cause any False Negatives (`9/10` predicted `0`), though strict `app/predict.py` decoding rejects truncated files by design.

---

## 6. Validation-Only Threshold Comparison

Saved in `Results/Improvement_Analysis/threshold_comparison.csv` (`validation.csv`, `N = 612` — test set untouched):

| Threshold | Val Accuracy | Val Precision | Val Recall | Val F1-Score | Val FNR | Val FPR | TP / FP / FN / TN |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.20` | 90.36% | 72.07% | 74.07% | 73.06% | 25.93% | 6.15% | 80 / 31 / 28 / 473 |
| `0.25` | 90.52% | 72.73% | 74.07% | 73.39% | 25.93% | 5.95% | 80 / 30 / 28 / 474 |
| **`0.30`** | **91.18%** | 75.47% | **74.07%** | **74.77%** | **25.93%** | 5.16% | **80 / 26 / 28 / 478** |
| `0.35` | 90.85% | 75.00% | 72.22% | 73.58% | 27.78% | 5.16% | 78 / 26 / 30 / 478 |
| `0.40` | 91.18% | 76.47% | 72.22% | 74.29% | 27.78% | 4.76% | 78 / 24 / 30 / 480 |
| `0.45` | 90.85% | 76.00% | 70.37% | 73.08% | 29.63% | 4.76% | 76 / 24 / 32 / 480 |
| `0.50` *(Baseline)* | 91.01% | 76.77% | 70.37% | 73.43% | 29.63% | 4.56% | 76 / 23 / 32 / 481 |
| `0.60` | 91.01% | 77.89% | 68.52% | 72.91% | 31.48% | 4.17% | 74 / 21 / 34 / 483 |
| `0.70` | 90.69% | 78.65% | 64.81% | 71.07% | 35.19% | 3.77% | 70 / 19 / 38 / 485 |

**Validation Selection:** Threshold **`0.30`** achieved the highest validation F1-score (`74.77%`), highest accuracy (`91.18%`), and reduced validation FNR (`29.63% → 25.93%`) with only `3` additional false positives (`23 → 26`).

---

## 7. Improvement Experiments Performed (Validation-Guided)

Saved under `Models/Improvement_Experiments/`:
1. **Exp 1 (`ValThreshold_0.30`):** Validation-selected `0.30` threshold on unmodified `DenseNet121_selected_baseline.pth`.
2. **Exp 2 (`3-Model Soft-Voting Ensemble`):** Mean probability of `DenseNet121` + `ResNet50` + `EfficientNet-B0` baselines evaluated on validation (`@ 0.40` selected for balanced recall + F1).
3. **Exp 3 (`DenseNet121_head_focal_best.pth` & `DenseNet121_head_posweight6_best.pth`):** Classifier-head retraining (`Linear(1024 -> 2)`, `AdamW lr=5e-4`, `40` epochs, `weight_decay=1e-3`, frozen DenseNet121 backbone features) using Focal Loss (`gamma=2.0`, `alpha=[0.18, 0.82]`) and boosted positive class weight (`[1.0, 6.0]`). *(Full-backbone CPU fine-tuning took ~440s/epoch and top-block fine-tuning took ~173s/epoch; frozen-feature head tuning + temperature scaling was completed cleanly within runtime constraints.)*
4. **Exp 4 (`temperature_scaling.json`):** Post-hoc Temperature Scaling fitted via L-BFGS on `validation.csv` logits (`optimal T = 1.8870`).

---

## 8. Validation Results Summary (`N = 612`)

| Experiment Candidate | Threshold | Val Acc | Val Prec | Val Rec | Val F1 | FN / FP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `DenseNet121 Baseline` | `0.50` | 91.01% | 76.77% | 70.37% | 73.43% | 32 / 23 |
| **`Exp1: DenseNet121 @ 0.30`** | `0.30` | 91.18% | 75.47% | **74.07%** | 74.77% | **28** / 26 |
| **`Exp2: 3-Model Soft-Voting Ensemble`** | `0.40` | **91.83%** | **80.21%** | 71.30% | **75.49%** | 31 / **19** |
| `Exp3a: Head Focal Loss` | `0.50` | 91.01% | 77.89% | 68.52% | 72.91% | 34 / 21 |
| `Exp3b: Head PosWeight6` | `0.50` | 91.18% | 78.12% | 69.44% | 73.53% | 33 / 21 |
| `Exp4: Temp Scaling (T=1.8870)` | — | — | — | — | — | Val Brier: `0.0758 → 0.0699` |

---

## 9. Final Held-Out Test Comparison (`test.csv`, `N = 613`)

Evaluated ONCE on `test.csv` (`Results/Improvement_Analysis/final_improvement_comparison.csv`):

| Candidate | Thr | Acc | Prec | Rec | F1 | FNR | FPR | TP/FP/FN/TN | ECE (10-bin) | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DenseNet121 Baseline (Original)** | `0.50` | **90.21%** | 77.27% | 62.96% | **69.39%** | 37.04% | 3.96% | 68 / 20 / 40 / 485 | 0.087518 | 0.094230 |
| `Exp1: DenseNet121 @ 0.30` | `0.30` | 88.91% | 70.00% | **64.81%** | 67.31% | **35.19%** | 5.94% | **70** / 30 / **38** / 475 | 0.087518 | 0.094230 |
| `Exp2: 3-Model Ensemble @ 0.40` | `0.40` | 88.58% | 69.39% | 62.96% | 66.02% | 37.04% | 5.94% | 68 / 30 / 40 / 475 | **0.055693** | **0.090390** |
| `Exp3b: Head PosWeight6` | `0.50` | 89.89% | **77.38%** | 60.19% | 67.71% | 39.81% | **3.76%** | 65 / **19** / 43 / 486 | 0.085233 | 0.094528 |
| **`Exp4: TempScaled (T=1.8870)`** | `0.50` | **90.21%** | 77.27% | 62.96% | **69.39%** | 37.04% | 3.96% | 68 / 20 / 40 / 485 | 0.057603 | 0.090651 |

### Critical Evaluation of Test Results
- **Did fracture recall improve / FN decrease?** Only marginally for `Exp1 (thr=0.30)`: recall rose `+1.85%` (`62.96% → 64.81%`, `FN: 40 → 38`), while `Exp2` (`FN=40`) and `Exp3b` (`FN=43`) did not reduce False Negatives.
- **Did false positives increase?** Yes: `Exp1` and `Exp2` both increased False Positives by `+50%` (`20 → 30`), dropping overall accuracy (`90.21% → 88.91%` / `88.58%`) and fracture F1 (`69.39% → 67.31%` / `66.02%`).
- **Is the classification improvement meaningful?** **No.** Recovering `2` fractures at the expense of `10` additional False Positives and `-2.08` F1 points is not a net improvement—because `37/40` FNs lie below probability `0.25` in the underlying feature representation.
- **Did calibration improve meaningfully?** **Yes.** Validation-fitted **Temperature Scaling (`T = 1.8870`)** reduced test ECE by **`34.2%`** (`0.087518 → 0.057603`) and Brier Score (`0.094230 → 0.090651`) with zero loss in accuracy or F1.

---

## 10. Grad-CAM Observations (`Results/Improvement_Analysis/GradCAM/`)

Six side-by-side comparison figures (Original, Baseline `DenseNet121` Class-1 CAM, and `PosWeight6 Head` Class-1 CAM) were generated and inspected:
- `TP_IMG0002527_comparison.png`: Both models localize cleanly along the distal tibia/fibula shaft (`prob=1.0000`).
- `FN_borderline_recovered_at_030_IMG0003619_comparison.png`: Baseline focuses on the hand/wrist region (`prob=0.3620`, recovered at `thr=0.30`), whereas `PosWeight6 Head` drops to `0.2941`.
- `FN_severe_IMG0002424_comparison.png` & `FN_severe_IMG0002437_comparison.png`: In `IMG0002424.jpg` (`prob=0.0006`), Class-1 Grad-CAM highlights the empty bottom-right background rather than the elbow bone fragment, confirming the frozen backbone failed to extract fracture features.
- `FP_IMG0001254_comparison.png`: Both models strongly activate (`0.9983` / `0.9992`) on the tibial/fibular region near splint edges in a Non-fractured leg scan.

*(Grad-CAM explains spatial sensitivity only and does not prove medical correctness.)*

---

## 11. Final Recommendation

1. **Preserve the Original `DenseNet121 Baseline` as the Selected Primary Model:** None of the post-hoc threshold, ensemble, or frozen-head retraining candidates outperformed `DenseNet121 Baseline (thr=0.50)` on held-out test accuracy (`90.21%`) and fracture F1 (`69.39%`). Replacing the selected model is **not** justified by the test evidence.
2. **Adopt Temperature Scaling (`T = 1.8870`) as an Optional Calibration Finding:** For future research iterations, post-hoc temperature scaling reliably reduces probability overconfidence (`ECE: 0.0875 → 0.0576`) without hurting classification accuracy.
3. **Actionable Path for Future GPU Training:** Because `87.5%` of FNs have fracture bounding boxes `< 1%` of image area and `47.5%` are `leg` scans, meaningful FN reduction requires **GPU-based end-to-end training** with higher input resolution (`384×384` or `512×512`), foreground/bone cropping to remove wide black borders, or two-stage ROI fracture localization.

---

## 12. Limitations

- **CPU Compute Constraint:** On this CPU-only PyTorch environment, full-backbone DenseNet121 fine-tuning (`~440s/epoch`) and top-block fine-tuning (`~173s/epoch`) were too slow for multi-run hyperparameter sweeps, restricting training experiments to frozen-backbone classifier heads and post-hoc calibration/thresholding.
- **Single-Split Evaluation & Image-Level Split:** All splits reflect image-level stratification without patient IDs (`patient_level_split: false`), and the system remains an unvalidated academic research prototype.

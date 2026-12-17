# Final Presentation Content (15 Slides)

**Research Title:** Reliable and Explainable Deep Learning for Bone Fracture Classification Under Domain Shift  
**Application Name:** Bone Fracture Prediction  
**Target Audience:** M.E. Project Evaluation Panel / Faculty Reviewers

---

## Slide 1: Title Slide
- **Main Bullet Points:**
  - **Title:** Reliable and Explainable Deep Learning for Bone Fracture Classification Under Domain Shift
  - **Application Prototype:** Bone Fracture Prediction (PyTorch + Streamlit)
  - **Dataset:** FracAtlas (`4,083` records; `4,082` cleaned images)
  - **Selected Primary Model:** DenseNet121 Baseline
- **Suggested Image / Chart / Diagram:** Screenshot of the **Bone Fracture Prediction** Home page Hero banner (or sample TP X-ray + Grad-CAM overlay `Results/GradCAM/TP/IMG0002527.jpg_GradCAM.png`).
- **Speaker Explanation:** Good morning/afternoon respected panel members. Today I will present my M.E. research project titled *"Reliable and Explainable Deep Learning for Bone Fracture Classification Under Domain Shift"*, along with our working prototype application, **Bone Fracture Prediction**.

---

## Slide 2: Introduction
- **Main Bullet Points:**
  - Radiographic X-rays are the primary first-line tool for detecting bone fractures.
  - Binary classification task: **Non-fractured (`0`)** vs. **Fractured (`1`)**.
  - Deep CNNs with ImageNet transfer learning can extract fracture features automatically.
  - Real-world deployment requires accuracy, low false negatives, calibration, robustness, and explainability.
- **Suggested Image / Chart / Diagram:** Side-by-side sample X-rays from `Dataset/Original_Classification/images/` (`IMG0000550.jpg` Non-fractured vs. `IMG0002527.jpg` Fractured).
- **Speaker Explanation:** Bone fractures are among the most common injuries seen in clinical settings. While deep learning models can classify X-rays rapidly, relying solely on clean-test accuracy is insufficient in medical AI—we must also study missed fractures, probability reliability, and robustness when image quality changes.

---

## Slide 3: Problem Statement
- **Main Bullet Points:**
  - Class imbalance in FracAtlas (`82.39%` Non-fractured vs. `17.61%` Fractured).
  - High accuracy can hide missed fractures (False Negatives).
  - Real X-rays vary in exposure, noise, blur, resolution, and JPEG compression.
  - Black-box predictions lack spatial transparency and calibrated confidence.
- **Suggested Image / Chart / Diagram:** Summary block diagram contrasting Clean Evaluation vs. Real-World Challenges (Imbalance, Domain Shift, Miscalibration, Opaque Predictions).
- **Speaker Explanation:** Our core problem is that standard CNN training optimizes clean-set accuracy, which can obscure high false negative rates on imbalanced fracture data and leave models vulnerable when image quality degrades across different scanners or storage pipelines.

---

## Slide 4: Research Gap
- **Main Bullet Points:**
  - Clean benchmarks rarely test controlled image-quality perturbations together.
  - Architecture comparison is needed across clean accuracy, FNR, calibration, and shifted F1.
  - Grad-CAM inspection is essential to spot hardware or border shortcuts.
  - **Contribution:** Systematic reliability evaluation and explainable prototype (not a new CNN architecture).
- **Suggested Image / Chart / Diagram:** Four-pillar diagram: *Clean Benchmark* + *7 Domain Shifts* + *Calibration (ECE/Brier)* + *Grad-CAM Explainability*.
- **Speaker Explanation:** Instead of proposing a new neural network architecture, our contribution addresses an evaluation gap: systematically comparing three established CNNs across clean performance, seven simulated domain shifts, probability calibration, and qualitative Grad-CAM explanations.

---

## Slide 5: Research Objectives
- **Main Bullet Points:**
  - Build reproducible stratified splits on FracAtlas (`70% / 15% / 15%`, seed `42`).
  - Train and compare **ResNet50**, **DenseNet121**, and **EfficientNet-B0** using class-weighted loss.
  - Evaluate baseline vs. robustness-trained models across 7 domain-shift conditions.
  - Measure probability calibration (`ECE`, `Brier Score`) and inspect Grad-CAM (`features.norm5`) + errors.
  - Deploy the strongest verified baseline in a user-friendly Streamlit web application.
- **Suggested Image / Chart / Diagram:** Screenshot of the 4 Project Objective cards from the **Bone Fracture Prediction** Home page.
- **Speaker Explanation:** We defined five clear objectives spanning reproducible data splitting, multi-architecture benchmarking, domain-shift robustness testing, calibration and Grad-CAM auditing, and local deployment of the selected model.

---

## Slide 6: Dataset Description
- **Main Bullet Points:**
  - **Source:** FracAtlas (`4,083` rows in `dataset.csv`; `4,082` cleaned images).
  - **Class Balance:** `3,363` Non-fractured (`82.39%`) and `719` Fractured (`17.61%`).
  - **Splits:** Train `2,857` (`503` frac.), Validation `612` (`108` frac.), Test `613` (`108` frac.).
  - **Image Diversity:** `3,477` RGB + `605` grayscale (`L`), widths `181–2,880 px`, heights `214–2,880 px`.
  - **Limitation:** No patient ID in CSV → image-level stratified split used (`patient_level_split: false`).
- **Suggested Image / Chart / Diagram:** Split & Class Distribution table generated from `Dataset/Classification_Splits/*.csv`.
- **Speaker Explanation:** We used the FracAtlas dataset. After excluding one missing manifest entry, 4,082 X-rays were stratified into 70% train, 15% validation, and 15% test sets. Notably, no patient identifier was available in the CSV, so we transparently document image-level splitting as a limitation.

---

## Slide 7: Proposed Methodology
- **Main Bullet Points:**
  - **Preprocessing:** Convert to RGB → Resize `224 × 224` → Tensor → ImageNet normalization.
  - **Training:** `AdamW` (`lr = 0.0001`), class-weighted loss, `epochs_max = 20`, early stopping (`patience = 5`), best val F1 checkpointing.
  - **Regimes:** Standard Baseline vs. Robustness-Augmented (`robust_aug`).
  - **Evaluation (`threshold = 0.5`):** Clean test metrics, 7 domain shifts, calibration, Grad-CAM, and error analysis.
- **Suggested Image / Chart / Diagram:** The 14-stage Mermaid workflow diagram from Chapter 5 of `Reports/Final_Research_Report.md`.
- **Speaker Explanation:** Every image is converted to RGB, resized to 224×224, and normalized with ImageNet statistics. Both baseline and robustness-trained models were trained using AdamW with class-weighted loss and early stopping, then evaluated uniformly at a 0.5 classification threshold.

---

## Slide 8: Deep Learning Models
- **Main Bullet Points:**
  - **ResNet50:** 50-layer residual network with identity skip connections (`~94.4 MB` checkpoint).
  - **DenseNet121:** Dense block concatenation encouraging feature reuse; `features.norm5` (`1024 × 7 × 7`) before `Linear(1024, 2)` (`~28.4 MB`).
  - **EfficientNet-B0:** Compound-scaled compact network with MBConv blocks (`~16.3 MB`).
  - All three adapted via transfer learning with 2-class output heads.
- **Suggested Image / Chart / Diagram:** Three architecture comparison cards from the Streamlit Home page or a clean schematic of `Backbone -> Global Avg Pool -> Linear(1024/2048/1280 -> 2)`.
- **Speaker Explanation:** We selected three diverse ImageNet-pretrained backbones: ResNet50 for classical residual learning, DenseNet121 for dense multi-scale feature reuse, and EfficientNet-B0 for lightweight compound scaling.

---

## Slide 9: Baseline Results
- **Main Bullet Points:**
  - **DenseNet121 Baseline:** **90.21%** Accuracy | **77.27%** Prec | **62.96%** Recall | **69.39%** F1 | 84.97% AUC | **37.04%** FNR.
  - **EfficientNet-B0 Baseline:** 86.46% Accuracy | 62.63% Prec | 57.41% Recall | 59.90% F1 | **86.69%** AUC | 42.59% FNR.
  - **ResNet50 Baseline:** 85.81% Accuracy | 59.29% Prec | 62.04% Recall | 60.63% F1 | 84.66% AUC | 37.96% FNR.
  - DenseNet121 led across accuracy, precision, recall, F1-score, and lowest FNR.
- **Suggested Image / Chart / Diagram:** `Results/Confusion_Matrices/DenseNet121_baseline_test.png` alongside the Baseline comparison chart from the Performance Dashboard.
- **Speaker Explanation:** On the held-out 613-image test set, DenseNet121 Baseline clearly outperformed ResNet50 and EfficientNet-B0—achieving 90.21% accuracy, 69.39% fracture F1-score, and only 20 false positives while identifying 68 of 108 fractures.

---

## Slide 10: Robustness and Domain Shift
- **Main Bullet Points:**
  - **7 Conditions:** Brightness, Contrast, Gaussian Noise, Blur, Resolution, Compression, Combined.
  - **Baseline Drops:** EfficientNet-B0 collapsed on Gaussian noise (`24.54%` F1) and compression (`FP = 238`); DenseNet121 kept highest baseline mean shifted F1 (`61.29%`).
  - **Robustness Training (`robust_aug`):** ResNet50 gained strongly (`54.43% → 62.63%` mean shifted F1; clean F1 `60.63% → 64.95%`), while DenseNet121 traded clean F1 (`69.39% → 66.01%`) and noise F1 (`58.33% → 49.11%`) for compression/brightness gains.
- **Suggested Image / Chart / Diagram:** `Results/Domain_Shift/baseline_domain_shift_f1.png` and the Domain Shift comparison chart (`DenseNet121`) from the Streamlit app.
- **Speaker Explanation:** When we applied seven realistic image corruptions, all baseline models lost F1-score—with EfficientNet-B0 collapsing on Gaussian noise. Robustness training markedly improved ResNet50 under shifts, whereas on DenseNet121 it improved compression and brightness at the cost of clean and noise F1.

---

## Slide 11: Calibration and Explainability
- **Main Bullet Points:**
  - **Calibration (`calibration_comparison.csv`):** DenseNet121 achieved best **ECE (`0.087518`)** and **Brier Score (`0.094230`)** vs. EfficientNet-B0 (`0.098331` / `0.113925`) and ResNet50 (`0.110406` / `0.123114`).
  - **Grad-CAM (`features.norm5`):** Visualized `3 TP`, `3 FN`, and `3 FP` cases.
  - **Key Finding:** Heatmaps sometimes highlight bone regions, but also metal hardware (`TP`) and borders/surrounding tissue (`FP`).
  - Grad-CAM is qualitative attribution, not proof of medical correctness.
- **Suggested Image / Chart / Diagram:** Calibration chart + `Results/GradCAM/TP/IMG0002527.jpg_GradCAM.png` and `Results/GradCAM/FP/IMG0001254.jpg_GradCAM.png`.
- **Speaker Explanation:** DenseNet121 also produced the best probability calibration among the three baselines. Inspecting Grad-CAM overlays from `features.norm5` revealed that while true positives often highlight bone, the model can also react to orthopedic hardware or image edges—showing why explainability is vital for auditing errors.

---

## Slide 12: Error Analysis
- **Main Bullet Points:**
  - **613 Test Images (`DenseNet121_test_errors.csv`):** `553` Correct (`485` TN + `68` TP), **`40` False Negatives**, `20` False Positives.
  - **FNR = `37.04%`:** `40` out of `108` fractured test scans were missed.
  - **Confident Errors:** FN mean fracture probability `0.0418` (e.g., `IMG0002424.jpg` at `0.000568`); FP mean `0.9102` (e.g., `IMG0001254.jpg` at `0.998263`).
  - Honest reporting of False Negatives is critical for medical AI evaluation.
- **Suggested Image / Chart / Diagram:** `Results/GradCAM/FN/IMG0002424.jpg_GradCAM.png` and `Results/Confusion_Matrices/DenseNet121_baseline_test.png`.
- **Speaker Explanation:** Looking closely at the 613 test predictions, DenseNet121 got 553 right, made 20 false positives, and missed 40 out of 108 fractured scans—sometimes with very low predicted probability. Reporting these false negatives honestly is essential because missed fractures carry the highest risk in clinical screening.

---

## Slide 13: Final Model Selection
- **Main Bullet Points:**
  - **Selected Model:** **DenseNet121 Baseline** (`DenseNet121_selected_baseline.pth`).
  - **Selection Evidence:** Highest clean test accuracy (`90.21%`), highest fracture F1 (`69.39%`), highest precision (`77.27%`), lowest baseline FNR (`37.04%`), best calibration (`ECE 0.087518`, `Brier 0.094230`), and highest baseline mean shifted F1 (`61.29%`).
  - **Trade-Off:** Chosen over `ResNet50 (robust_aug)` because preserving clean fracture F1 and precision was prioritized for the prototype.
  - **Status:** Strictly an academic research prototype, not for clinical use.
- **Suggested Image / Chart / Diagram:** Summary scorecard comparing `DenseNet121 Baseline` vs. `ResNet50` and `EfficientNet-B0` (`Results/Metrics/final_model_comparison.csv`).
- **Speaker Explanation:** Combining clean test metrics, calibration, and baseline domain-shift stability, we selected DenseNet121 Baseline as our primary model while openly documenting its 37.04% false negative rate and non-clinical research status.

---

## Slide 14: Streamlit Application Demonstration
- **Main Bullet Points:**
  - **App Name:** **Bone Fracture Prediction** (`python -m streamlit run app/main.py`).
  - **Modular Backend:** `model_loader.py` (checkpoint validation), `predict.py` (RGB `224 × 224` preprocessing, `0.5` threshold), `gradcam.py` (`features.norm5`, non-inplace ReLU safe).
  - **5 Interactive Pages:** Home, X-Ray Analysis (upload, invalid-file handling, prediction cards, probability chart, 3-panel Grad-CAM), Performance Dashboard, Domain Shift Research, and Model Information.
  - Verified with `5/5` backend unit tests and live browser checks.
- **Suggested Image / Chart / Diagram:** Live demo or screenshots of the **Bone Fracture Prediction** X-Ray Analysis page (showing `IMG0002527.jpg` prediction + 3 Grad-CAM panels) and Domain Shift page.
- **Speaker Explanation:** We wrapped the unmodified DenseNet121 checkpoint into a modern Streamlit application called **Bone Fracture Prediction**. Users can upload JPG or PNG X-rays, trigger classification and Grad-CAM on demand, and explore all offline benchmark and domain-shift charts interactively.

---

## Slide 15: Conclusion and Future Scope
- **Main Bullet Points:**
  - **Conclusion:** Comprehensive reliability study on `4,082` FracAtlas scans showing **DenseNet121 Baseline** leads clean accuracy (`90.21%`), F1 (`69.39%`), and calibration (`ECE 0.087518`), while domain shifts and `37.04%` FNR remain key challenges.
  - **Future Scope:** Multi-center external datasets with patient-level splits, threshold tuning to lower FNR, artifact/hardware robustness, and clinical validation.
- **Suggested Image / Chart / Diagram:** Summary takeaway graphic linking *Current Prototype* → *Key Findings* → *Future Clinical Validation Roadmap*.
- **Speaker Explanation:** In conclusion, our study shows why evaluating calibration, domain shifts, and Grad-CAM alongside accuracy is vital for medical imaging AI. In future work, we aim to validate on multi-center patient-grouped datasets and reduce false negatives before any clinical translation. Thank you—I am happy to take your questions.

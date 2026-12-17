# Reliable and Explainable Deep Learning for Bone Fracture Classification Under Domain Shift

**Degree Level:** Master of Engineering (M.E.) Research Project Report  
**Application Name:** Bone Fracture Prediction  
**Dataset:** FracAtlas (`4,083` records in source `dataset.csv`; `4,082` cleaned images in `classification_manifest.csv`)  
**Primary Selected Model:** DenseNet121 Baseline (`Models/Best_Model/DenseNet121_selected_baseline.pth`)

> **Research Notice:** All findings documented in this report are offline experimental results from an academic research prototype. The system is **not** a certified medical device, has **not** undergone prospective clinical validation, and must not be used for clinical diagnosis.

---

## Chapter 1: Introduction

### 1.1 Introduction to Bone Fracture Classification
Bone fractures are among the most common musculoskeletal injuries evaluated in emergency departments and orthopedic clinics worldwide. Radiographic X-ray imaging remains the primary first-line diagnostic modality because it is fast, widely accessible, and cost-effective. In automated computer vision, **bone fracture classification** is formulated as a supervised image classification problem—in this project, a binary task distinguishing **Non-fractured (`0`)** radiographs from **Fractured (`1`)** radiographs.

### 1.2 Importance of Automated Medical Image Analysis
Manual interpretation of skeletal radiographs can be challenging under high patient volume, fatigue, or subtle fracture presentations (such as hairline cortical breaks, overlapping anatomical structures, or orthopedic hardware). Automated image analysis systems are studied as decision-support aids that can prioritize urgent scans, reduce oversight errors, and provide consistent second-reader cues. However, deploying automated systems safely requires more than headline accuracy: models must be evaluated for missed fractures (false negatives), probability calibration, robustness to imaging-condition changes, and interpretability.

### 1.3 Role of Deep Learning in X-Ray Image Classification
Convolutional Neural Networks (CNNs) pretrained on large natural-image datasets (such as ImageNet) and adapted via transfer learning have become standard baselines for radiographic classification. Pretrained backbones such as **ResNet50**, **DenseNet121**, and **EfficientNet-B0** extract hierarchical edge, texture, and structural features that can be fine-tuned to detect bone discontinuities from labeled X-ray datasets.

### 1.4 Research Motivation
Standard deep learning benchmarks typically evaluate models on clean, identically distributed test splits. In real clinical workflows, however, X-ray scans vary across acquisition devices, exposure settings, detector noise, motion blur, downscaling, and JPEG compression—collectively referred to as **domain shift**. Moreover, a model that outputs overconfident probabilities without spatial explanations offers limited transparency to researchers and clinicians. These concerns motivate evaluating **classification accuracy, domain-shift robustness, confidence calibration, and Grad-CAM explainability** together within a unified experimental framework and demonstrating the selected model through the **Bone Fracture Prediction** Streamlit web application.

---

## Chapter 2: Problem Statement and Objectives

### 2.1 Research Problem
Given an imbalanced skeletal X-ray dataset (`FracAtlas`, where only `17.61%` of cleaned images are fractured) without patient-level identifiers in the selected CSV, how do standard CNN architectures (`ResNet50`, `DenseNet121`, `EfficientNet-B0`) perform in terms of fracture detection, false negative rate, confidence calibration, and robustness under realistic radiographic domain shifts—and can an interpretable, reproducible prototype be built around the strongest verified baseline?

### 2.2 Research Motivation
1. **High Cost of Missed Fractures:** Under class imbalance, high overall accuracy can mask a high False Negative Rate (FNR).
2. **Sensitivity to Image Degradation:** Acquisition variations (brightness, contrast, noise, blur, resolution, compression) can sharply alter model sensitivity and false positive rates.
3. **Need for Calibrated Confidence:** Softmax scores should reflect empirical likelihoods (quantified via ECE and Brier score) rather than overconfident predictions.
4. **Need for Visual Interpretability:** Gradient-weighted Class Activation Mapping (Grad-CAM) helps inspect whether predictions rely on bone regions or spurious artifacts such as orthopedic hardware and image borders.

### 2.3 Main Objectives
1. Preprocess and partition the FracAtlas classification dataset into reproducible stratified train, validation, and test splits (`70% / 15% / 15%`, random seed `42`).
2. Train and compare three established transfer-learning architectures (**ResNet50**, **DenseNet121**, **EfficientNet-B0**) using class-weighted loss.
3. Evaluate robustness under seven simulated domain-shift conditions (`brightness`, `contrast`, `noise`, `blur`, `resolution`, `compression`, and `combined`) for both baseline and robustness-augmented training regimes.
4. Quantify probability calibration using Expected Calibration Error (ECE) and Brier Score.
5. Inspect DenseNet121 predictions qualitatively using **Grad-CAM** (`features.norm5`) and conduct test-set error analysis (`TP`, `FP`, `FN`, `TN`).
6. Select the primary baseline model and deploy it inside an interactive **Streamlit** application (**Bone Fracture Prediction**) for X-ray inference, Grad-CAM visualization, and offline result exploration.

### 2.4 Scope of the Project
- **In Scope:** Binary image-level classification (`Non-fractured` vs. `Fractured`), offline benchmarking of three existing CNN architectures, simulated domain-shift and robustness-training experiments, calibration and error analysis, Grad-CAM inspection, and local Streamlit web deployment.
- **Out of Scope:** Designing a new neural network architecture, fracture bounding-box localization/segmentation, multi-center external hospital validation, DICOM PACS integration, and clinical diagnostic certification.

---

## Chapter 3: Literature Review

### 3.1 Audit of Available Literature Sources in the Project Folder
During the project file audit (`D:\Bone_Fracture_Research_Project`), **no external research paper PDFs, bibliography files, or written literature-review summaries were found inside the project folder** (`Reports/` and `Notebooks/` were empty prior to documentation generation). In accordance with strict academic integrity rules, no paper titles, authors, publication years, or external numerical results are fabricated here.

### 3.2 Documented Methodological Foundations Referenced in Project Artifacts
Based strictly on the artifacts present in the repository (`project_config.json`, `Models/Best_Model/FINAL_MODEL_SELECTION.txt`, `Results/GradCAM/GradCAM_Analysis_Report.md`, and `app/`), the project builds upon the following established components:

| Component / Concept | Role in This Project | Source Evidence in Repository |
| :--- | :--- | :--- |
| **FracAtlas Dataset** | Source X-ray classification dataset (`4,083` records in `FracAtlas/dataset.csv`, `4,082` cleaned images). | `project_config.json`, `Dataset/Original_Zip/FracAtlas.zip` |
| **ResNet50** | Residual CNN architecture evaluated with ImageNet transfer learning as a baseline and robust model. | `Models/ResNet50/`, `Results/Metrics/` |
| **DenseNet121** | Densely connected CNN evaluated and selected as the primary baseline model (`features.norm5` used for Grad-CAM). | `Models/DenseNet121/`, `Models/Best_Model/FINAL_MODEL_SELECTION.txt` |
| **EfficientNet-B0** | Compound-scaled lightweight CNN evaluated for clean and domain-shifted performance. | `Models/EfficientNetB0/`, `Results/Metrics/` |
| **Grad-CAM** | Gradient-weighted class activation mapping on the final convolutional normalization layer (`features.norm5`) for qualitative visual attribution. | `Results/GradCAM/GradCAM_Analysis_Report.md`, `app/gradcam.py` |
| **Calibration Metrics (ECE & Brier)** | Quantitative assessment of predicted probability reliability. | `Results/Calibration/calibration_comparison.csv` |

### 3.3 Missing Literature References to Be Added by the Author
To complete the formal M.E. thesis bibliography, the author should insert the exact 4–5 reviewed research papers (including the FracAtlas dataset paper, ResNet, DenseNet, EfficientNet, and Grad-CAM foundational papers, plus any domain-shift/fracture-classification studies reviewed during the proposal stage) into the **References** section once those PDFs/citations are compiled.

---

## Chapter 4: Research Gap

### 4.1 Identified Research Gap
While many deep learning studies report high clean-test accuracy on single-source X-ray datasets, three practical gaps limit academic understanding of model reliability:
1. **Clean Accuracy vs. Minority-Class Sensitivity:** On imbalanced datasets such as FracAtlas (`~17.6%` fractured), overall accuracy can appear high even when a model misses over a third of actual fractures.
2. **Vulnerability to Image Acquisition Shifts:** Models trained on unperturbed scans are rarely evaluated systematically across controlled degradation factors (exposure, noise, blur, resolution, compression, and combined shifts).
3. **Lack of Joint Reliability Assessment:** Accuracy metrics alone do not reveal whether probability estimates are calibrated or whether predictions rely on clinically plausible bone regions rather than metal hardware or image borders.

### 4.2 Why Domain Shift Matters
Clinical radiographs originate from diverse X-ray machines, operator exposure settings, and hospital PACS compression pipelines. Even modest changes in brightness, contrast, blur, or JPEG compression can alter pixel statistics enough to shift decision boundaries—reducing fracture precision or causing false negatives.

### 4.3 Need for Robustness, Calibration, and Explainability
- **Robustness Evaluation & Augmentation:** Reveals which architectures degrade catastrophically under specific corruptions (e.g., Gaussian noise) and whether augmentation during training helps or introduces clean-vs.-shifted trade-offs.
- **Calibration (ECE, Brier Score):** Measures how closely predicted probabilities match empirical accuracy, which is essential when thresholding or interpreting confidence scores.
- **Explainability (Grad-CAM):** Exposes qualitative failure modes—such as activation on orthopedic implants or borders in False Positives—that numerical metrics cannot detect.

### 4.4 Distinction from Designing a New Architecture
This project **does not propose a new deep learning architecture**. Its research contribution lies in the **systematic comparative evaluation of reliability** (class-imbalanced fracture metrics, seven domain-shift perturbations, robustness-augmented training trade-offs, calibration, Grad-CAM inspection, and error analysis) across three established CNN backbones (`ResNet50`, `DenseNet121`, `EfficientNet-B0`), culminating in an operational explainable prototype (**Bone Fracture Prediction**).

---

## Chapter 5: Proposed Methodology

The complete end-to-end research and deployment workflow follows a 14-stage pipeline, verified from the project's configuration, saved splits, checkpoints, and results:

```mermaid
flowchart TD
    A["1. Dataset Acquisition (FracAtlas.zip)"] --> B["2. Data Inspection (4,083 CSV rows)"]
    B --> C["3. Data Cleaning (4,082 usable RGB/L images)"]
    C --> D["4. Stratified Image-Level Split (70% / 15% / 15%, Seed 42)"]
    D --> E["5. Preprocessing (RGB, 224x224, ImageNet Mean/Std)"]
    E --> F["6. Transfer Learning Setup (ResNet50, DenseNet121, EfficientNet-B0)"]
    F --> G["7. Baseline Training (AdamW, Class-Weighted Loss, Early Stopping)"]
    F --> H["8. Robustness-Augmented Training"]
    G --> I["9. Clean Validation & Test Comparison (Threshold = 0.5)"]
    H --> I
    I --> J["10. 7-Condition Domain-Shift Evaluation"]
    I --> K["11. Calibration Analysis (ECE & Brier Score)"]
    I --> L["12. DenseNet121 Grad-CAM & Error Analysis"]
    J --> M["13. Final Model Selection (DenseNet121 Baseline)"]
    K --> M
    L --> M
    M --> N["14. Streamlit Prototype Deployment (Bone Fracture Prediction)"]
```

### Summary of Workflow Stages
1. **Dataset Acquisition & Inspection:** Extracted `FracAtlas/dataset.csv` (`4,083` records) from `Dataset/Original_Zip/FracAtlas.zip`.
2. **Data Cleaning & Manifest Generation:** Produced `Dataset/Original_Classification/classification_manifest.csv` containing `4,082` valid radiographic images (`IMG0002125.jpg` excluded).
3. **Stratified Splitting:** Partitioned the `4,082` images into `train.csv` (`2,857`), `validation.csv` (`612`), and `test.csv` (`613`) using image-level stratification (`seed = 42`).
4. **Preprocessing:** Converted images to 3-channel `RGB`, resized to `224 × 224`, scaled to `[0, 1]`, and normalized with ImageNet statistics (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`).
5. **Baseline & Robustness Training:** Trained `ResNet50`, `DenseNet121`, and `EfficientNet-B0` under both standard baseline and robustness-augmented regimes using `AdamW` (`lr = 0.0001`), class-weighted loss, `epochs_max = 20`, and `early_stopping_patience = 5`, selecting the checkpoint with best validation fracture F1-score.
6. **Multi-Faceted Evaluation:** Evaluated all six trained models on the clean test split and seven domain-shift test conditions (`brightness`, `contrast`, `noise`, `blur`, `resolution`, `compression`, `combined`), followed by calibration (ECE, Brier score), Grad-CAM (`features.norm5`), error analysis (`DenseNet121_test_errors.csv`), and final model selection (`DenseNet121 Baseline`).
7. **Web Deployment:** Integrated the unmodified `DenseNet121_selected_baseline.pth` checkpoint into a modular PyTorch + Streamlit web application (**Bone Fracture Prediction**).

---

## Chapter 6: Dataset Description

### 6.1 FracAtlas Dataset Overview
The project uses the **FracAtlas** musculoskeletal X-ray dataset (`Dataset/Original_Zip/FracAtlas.zip`). The source metadata file `FracAtlas/dataset.csv` contains **4,083** entries across multiple anatomical regions (`hand`, `leg`, `hip`, `shoulder`, `mixed`) and metadata flags (`hardware`, `multiscan`, `fractured`, `fracture_count`, `frontal`, `lateral`, `oblique`).

### 6.2 Cleaned Classification Records & Class Distribution
During dataset preparation, `IMG0002125.jpg` (labeled `fractured = 0` in `dataset.csv`) was excluded from `Dataset/Original_Classification/classification_manifest.csv`, yielding **4,082** verified image records stored in `Dataset/Original_Classification/images/`:

| Split / File | Total Images | Non-Fractured (`0`) | Fractured (`1`) | Fractured Share |
| :--- | :---: | :---: | :---: | :---: |
| **Cleaned Manifest** (`classification_manifest.csv`) | 4,082 | 3,363 | 719 | 17.61% |
| **Training Set** (`train.csv`, 70%) | 2,857 | 2,354 | 503 | 17.61% |
| **Validation Set** (`validation.csv`, 15%) | 612 | 504 | 108 | 17.65% |
| **Test Set** (`test.csv`, 15%) | 613 | 505 | 108 | 17.62% |

### 6.3 Image Characteristics
Direct inspection of all `4,082` JPEG images in `Dataset/Original_Classification/images/` revealed:
- **Color Modes:** `3,477` images in `RGB` mode (`85.18%`) and `605` images in `L` (single-channel grayscale) mode (`14.82%`).
- **Spatial Resolution Range:** Image widths span from `181 px` to `2,880 px`, and heights span from `214 px` to `2,880 px`, covering diverse aspect ratios and scanner resolutions.

### 6.4 Dataset Limitations
1. **Substantial Class Imbalance:** Approximately `82.4%` of samples are Non-fractured vs. `17.6%` Fractured (`~4.68 : 1` imbalance).
2. **Absence of Patient Identifiers:** `FracAtlas/dataset.csv` contains no patient or subject ID column (`multiscan` indicates multi-view studies exist), preventing patient-grouped splitting (`patient_level_split: false`).
3. **Confounding Visual Artifacts:** Radiographs include orthopedic hardware (`hardware` flag), varied anatomical views (`frontal`, `lateral`, `oblique`), and mixed resolutions.

---

## Chapter 7: Data Preprocessing and Experimental Setup

### 7.1 Verified Implementation Details vs. Unavailable Notebook Details
Because the original Google Colab `.ipynb` notebooks were not stored inside `Notebooks/`, all confirmed parameters below are cited strictly from `project_config.json`, the saved `.pth` checkpoint dictionaries, `Results/Metrics/*.json`, and `app/predict.py`. Parameters not recorded in those files (specifically **batch size** and exact **training/domain-shift augmentation hyper-parameters**) are explicitly noted as unavailable in the local workspace.

### 7.2 Preprocessing Pipeline
Verified by reproducing exact Colab test-set probabilities in `app/predict.py` against `Results/GradCAM/GradCAM_Summary.csv`:
1. **Image Decoding & EXIF Handling:** Open image with Pillow, apply EXIF orientation (`ImageOps.exif_transpose`), and convert all grayscale (`L`) or RGB images to 3-channel **RGB**.
2. **Resizing:** Resize directly to `224 × 224` (`transforms.Resize((224, 224))`).
3. **Tensor Conversion:** Scale pixel intensities to `[0.0, 1.0]` (`transforms.ToTensor()`).
4. **Normalization:** Apply standard ImageNet channel-wise normalization:
   - `Mean = [0.485, 0.456, 0.406]`
   - `Std = [0.229, 0.224, 0.225]`

### 7.3 Training Configuration (`project_config.json` & History JSONs)
- **Framework:** PyTorch
- **Random Seed:** `42`
- **Maximum Epochs (`epochs_max`):** `20`
- **Early Stopping Patience (`early_stopping_patience`):** `5`
- **Optimizer:** `AdamW`
- **Learning Rate:** `0.0001`
- **Loss Function (`class_weighted_loss`):** `true` (class-weighted cross-entropy to counter the `4.68:1` class imbalance; exact per-class weight formula not stored outside the Colab notebook).
- **Batch Size:** *Unavailable in saved workspace files (not recorded in `project_config.json` or `.pth` checkpoints).*
- **Data Augmentation:** Standard augmentation was applied during baseline training, and expanded corruption/domain-shift augmentation was applied in the `robust_aug` runs; *exact augmentation probabilities and severity bounds are unavailable without the Colab notebooks.*
- **Classification Threshold:** `0.5` applied to the class-1 (`Fractured`) softmax probability.

| Model & Regime | Epochs Run | Best Epoch | Best Val F1 (`fractured`) | Best Val Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **DenseNet121 (Baseline)** | 11 | 6 | `0.734300` | `91.01%` |
| **DenseNet121 (Robust Aug)** | 9 | 4 | `0.732394` | `90.69%` |
| **ResNet50 (Baseline)** | 14 | 9 | `0.726415` | `90.52%` |
| **ResNet50 (Robust Aug)** | 19 | 14 | `0.734694` | `91.50%` |
| **EfficientNet-B0 (Baseline)** | 15 | 10 | `0.727273` | `90.69%` |
| **EfficientNet-B0 (Robust Aug)** | 17 | 12 | `0.729064` | `91.01%` |

### 7.4 Validation, Test Evaluation, and Splitting Limitation
Models were checkpointed by highest validation fracture F1-score (`best_val_f1`) and evaluated once on the held-out `test.csv` (`613` images) at threshold `0.5`. As recorded in `project_config.json` (`patient_split_limitation`), because `FracAtlas/dataset.csv` lacks patient/group identifiers, **image-level stratified splitting** was used. If multiple radiographs from the same patient (`multiscan`) appear across train and test splits, clean test accuracy may be slightly optimistic compared to strict patient-grouped external evaluation.

---

## Chapter 8: Deep Learning Models

Three widely used ImageNet-pretrained CNN architectures from `torchvision.models` were adapted for binary fracture classification by replacing each model's final 1,000-class classification head with a **2-output linear layer** (`0 = Non-fractured`, `1 = Fractured`).

### 8.1 ResNet50
- **Basic Architecture:** A 50-layer deep residual network organized into bottleneck blocks with identity skip connections (`x + F(x)`), mitigating vanishing gradients in deep networks.
- **Transfer Learning:** Initialized with pretrained convolutional feature extractors and fine-tuned end-to-end with a 2-class linear classifier head.
- **Reason for Inclusion:** Serves as a classical, widely adopted medical imaging benchmark.
- **Advantages & Limitations:** Strong representation capacity and responsive to robustness augmentation (`+3.10%` test accuracy gain under `robust_aug`), but larger checkpoint footprint (`~94.4 MB` `.pth` file) and higher baseline false positives (`FP = 46`) than DenseNet121.

### 8.2 DenseNet121
- **Basic Architecture:** A 121-layer densely connected convolutional network where each layer inside a dense block receives feature maps from all preceding layers via channel concatenation, ending in `features.norm5` (`1024` channels, `7 × 7` spatial grid on `224 × 224` inputs), global average pooling, and a `Linear(1024, 2)` classifier.
- **Transfer Learning:** Adapted by replacing `classifier` (`1000 -> 2`) and fine-tuning all layers with `AdamW` and class-weighted loss.
- **Reason for Inclusion:** Known for strong feature reuse across fine-grained radiographic textures and parameter efficiency (`~28.4 MB` `.pth` file).
- **Advantages & Limitations:** Achieved the strongest baseline accuracy, fracture F1-score, precision, lowest FNR, and best baseline calibration; however, it still missed `40` of `108` fractured test images (`FNR = 37.04%`).

### 8.3 EfficientNet-B0
- **Basic Architecture:** A mobile-sized CNN constructed using compound scaling of network depth, width, and input resolution, featuring inverted residual blocks (MBConv) with squeeze-and-excitation attention.
- **Transfer Learning:** Final classifier replaced for 2-class fracture output and fine-tuned under identical split and optimizer settings.
- **Reason for Inclusion:** Evaluates whether a compact, parameter-efficient model (`~16.3 MB` `.pth` file) preserves diagnostic reliability under domain shifts.
- **Advantages & Limitations:** Highest clean baseline ROC-AUC (`86.69%`), yet exhibited severe vulnerability to Gaussian noise (`F1 = 24.54%`) and high compression false positives (`FP = 238`).

---

## Chapter 9: Baseline Experimental Results

All values below are taken directly from `Results/Metrics/baseline_test_comparison.csv` (evaluated on the `613`-image test set at classification threshold `0.5`):

| Model | Accuracy | Precision (Frac.) | Recall (Frac.) | F1-Score (Frac.) | ROC-AUC | FNR | TP / FP / FN / TN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DenseNet121** | **90.21%** (`0.902121`) | **77.27%** (`0.772727`) | **62.96%** (`0.629630`) | **69.39%** (`0.693878`) | 84.97% (`0.849743`) | **37.04%** (`0.370370`) | 68 / 20 / 40 / 485 |
| **EfficientNet-B0** | 86.46% (`0.864600`) | 62.63% (`0.626263`) | 57.41% (`0.574074`) | 59.90% (`0.599034`) | **86.69%** (`0.866923`) | 42.59% (`0.425926`) | 62 / 37 / 46 / 468 |
| **ResNet50** | 85.81% (`0.858075`) | 59.29% (`0.592920`) | 62.04% (`0.620370`) | 60.63% (`0.606335`) | 84.66% (`0.846645`) | 37.96% (`0.379630`) | 67 / 46 / 41 / 459 |

### Interpretation of Baseline Results
- **Strongest Baseline Model:** **DenseNet121** outperformed both `ResNet50` and `EfficientNet-B0` on baseline test accuracy (`+3.75` percentage points over EfficientNet-B0, `+4.40` points over ResNet50), fracture precision (`+14.64` points over EfficientNet-B0), fracture recall (`62.96%`), fracture F1-score (`+8.76` points over ResNet50), and false negative rate (`37.04%`).
- **Confusion Matrix Contrast:** Saved confusion matrices (`Results/Confusion_Matrices/*_baseline_test.png`) show that DenseNet121 reduced False Positives to `20` (vs. `37` for EfficientNet-B0 and `46` for ResNet50) while detecting the highest number of True Positives (`68 / 108`).
- **ROC-AUC Nuance:** EfficientNet-B0 achieved slightly higher threshold-free ranking (`ROC-AUC = 86.69%`), indicating better separation across varying thresholds, but underperformed at the fixed `0.5` operating point (`F1 = 59.90%`).

---

## Chapter 10: Robustness Training Results

### 10.1 Purpose & Strategy
Robustness training (`robust_aug`) was conducted as a secondary experiment to evaluate whether exposing models to image-perturbation augmentations during training improves stability on corrupted test data without degrading clean-image performance.

### 10.2 Comparison Against Baseline (`Results/Metrics/robust_training_test_comparison.csv`)

| Model | Baseline Acc → Robust Acc | Baseline Prec → Robust Prec | Baseline Rec → Robust Rec | Baseline F1 → Robust F1 | Baseline FNR → Robust FNR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ResNet50** | 85.81% → **88.91%** | 59.29% → **73.26%** | **62.04%** → 58.33% | 60.63% → **64.95%** | **37.96%** → 41.67% |
| **DenseNet121** | **90.21%** → 88.74% | **77.27%** → 70.53% | **62.96%** → 62.04% | **69.39%** → 66.01% | **37.04%** → 37.96% |
| **EfficientNet-B0** | 86.46% → **87.44%** | 62.63% → **64.49%** | 57.41% → **63.89%** | 59.90% → **64.19%** | 42.59% → **36.11%** |

### 10.3 Key Findings
- **Improvements:** `ResNet50` gained `+4.32` F1 points (`60.63% → 64.95%`) and `+3.10` accuracy points (`85.81% → 88.91%`), driven by halving False Positives (`46 → 23`). `EfficientNet-B0` improved across every clean metric (`F1: 59.90% → 64.19%`, `FNR: 42.59% → 36.11%`).
- **Trade-offs on DenseNet121:** DenseNet121's clean test accuracy (`90.21% → 88.74%`), precision (`77.27% → 70.53%`), and fracture F1 (`69.39% → 66.01%`) decreased under robustness training. Heavy training perturbations act as strong regularization that can blur subtle cortical hairline cues on clean scans when an architecture already fits clean features tightly.

---

## Chapter 11: Domain Shift Evaluation

All three baseline and robustness-trained models were evaluated offline across seven controlled perturbations applied to the `613`-image test set (`Results/Domain_Shift/baseline_domain_shift_results.csv` and `robust_training_domain_shift_results.csv`):

1. **Brightness:** Exposure intensity shifts.
2. **Contrast:** Bone-to-tissue contrast shifts.
3. **Gaussian Noise:** Electronic/low-dose detector grain.
4. **Blur:** Optical softness or patient motion blur.
5. **Resolution Reduction:** Downscaled/low-resolution scans.
6. **Compression:** Lossy JPEG storage/transfer artifacts.
7. **Combined Shift:** Simultaneous application of multiple image shifts.

### 11.1 Baseline vs. Robustness-Trained Fracture F1-Score (%) Under Domain Shift

| Condition | DenseNet121 (Base / Robust) | ResNet50 (Base / Robust) | EfficientNet-B0 (Base / Robust) |
| :--- | :---: | :---: | :---: |
| **Clean Test Set** | **69.39%** / 66.01% | 60.63% / 64.95% | 59.90% / 64.19% |
| **Brightness** | 59.57% / **64.00%** | 56.79% / 63.00% | 59.43% / 60.00% |
| **Contrast** | 63.21% / **64.45%** | 59.23% / 63.27% | **64.96%** / 63.21% |
| **Gaussian Noise** | **58.33%** / 49.11% | 49.67% / 56.69% | 24.54% / 24.35% |
| **Blur** | 64.91% / 64.04% | 59.00% / **65.37%** | 55.90% / 61.21% |
| **Resolution Reduction** | **63.93%** / 60.80% | 52.37% / 63.29% | 57.37% / 58.73% |
| **Compression** | 56.54% / **64.41%** | 45.08% / 62.50% | 43.08% / 57.68% |
| **Combined Shift** | 62.50% / **65.09%** | 58.87% / 64.32% | 59.56% / 61.32% |
| **Mean Shifted F1** | 61.29% / 61.70% | 54.43% / **62.63%** | 52.12% / 55.21% |

### 11.2 Domain-Shift Analysis
- **Baseline Degradation:** Every baseline model lost F1-score under domain shifts (`DenseNet121: 69.39% → 61.29% mean shifted F1`; `ResNet50: 60.63% → 54.43%`; `EfficientNet-B0: 59.90% → 52.12%`).
- **Severe Vulnerabilities:**
  - **Gaussian Noise** caused `EfficientNet-B0` baseline F1 to collapse to `24.54%` (`ROC-AUC = 52.34%`, near random chance), and robustness training did not rescue it (`24.35%`).
  - **Compression** triggered massive false positive spikes in baseline `EfficientNet-B0` (`FP = 238`, accuracy `59.05%`) and `ResNet50` (`FP = 191`, accuracy `65.42%`).
- **Effect of Robustness Training:** Robustness training substantially stabilized `ResNet50` (`mean shifted F1: 54.43% → 62.63%`, `mean shifted accuracy: 78.42% → 86.74%`) and `EfficientNet-B0` under compression (`43.08% → 57.68%`). For `DenseNet121`, robustness training improved compression (`56.54% → 64.41%`), brightness (`59.57% → 64.00%`), and combined shift (`62.50% → 65.09%`), but degraded Gaussian noise (`58.33% → 49.11%`) and clean F1 (`69.39% → 66.01%`).

---

## Chapter 12: Calibration Analysis

### 12.1 What Calibration Means
A model is **well-calibrated** when its predicted confidence probabilities match observed empirical correctness (e.g., among predictions assigned `0.80` fracture probability, roughly `80%` are truly fractured). Two proper scoring/calibration metrics were computed (`Results/Calibration/calibration_comparison.csv`):
- **Expected Calibration Error (ECE):** Weighted average gap between predicted confidence and empirical accuracy across probability bins (lower is better).
- **Brier Score:** Mean squared error between predicted probabilities and binary ground-truth labels (lower is better).

### 12.2 Baseline Calibration Comparison

| Model | ECE (lower is better) | Brier Score (lower is better) |
| :--- | :---: | :---: |
| **DenseNet121** | **0.087518** (`0.087517668`) | **0.094230** (`0.094229982`) |
| **EfficientNet-B0** | 0.098331 (`0.098331205`) | 0.113925 (`0.113925412`) |
| **ResNet50** | 0.110406 (`0.110406015`) | 0.123114 (`0.123113840`) |

### 12.3 Significance
DenseNet121 achieved both the lowest ECE (`0.087518`) and lowest Brier Score (`0.094230`). Nevertheless, an ECE of `~0.088` indicates residual miscalibration (such as confident errors observed in Chapter 14), confirming that raw softmax scores should not be interpreted as guaranteed clinical certainty.

---

## Chapter 13: Explainability Using Grad-CAM

### 13.1 Grad-CAM Methodology & Target Layer
Grad-CAM computes the gradient of a target class logit with respect to the feature maps of the final convolutional normalization layer—in DenseNet121, **`features.norm5`** (producing `1024 × 7 × 7` spatial feature maps for `224 × 224` input). Global average pooling of those gradients yields channel weights, whose ReLU-filtered linear combination is bilinearly upsampled to `224 × 224`, normalized to `[0, 1]`, and overlaid onto the original RGB radiograph. In `app/gradcam.py`, the classifier head runs with non-inplace ReLU (`F.relu(..., inplace=False)`) to avoid PyTorch autograd backward-hook conflicts while keeping model weights and predictions identical.

### 13.2 Qualitative Grad-CAM Findings (`Results/GradCAM/GradCAM_Analysis_Report.md` & `GradCAM_Summary.csv`)
Nine representative test cases (`3 TP`, `3 FN`, `3 FP`) were inspected offline:

| Category | Image IDs & Fracture Probabilities | Saved Qualitative Observation |
| :--- | :--- | :--- |
| **True Positives (TP)** | `IMG0002527.jpg` (`0.999991`), `IMG0002384.jpg` (`0.999991`), `IMG0002456.jpg` (`0.985404`) | Some heatmaps focus on bone regions, while others also activate around **metal hardware** and nearby areas. |
| **False Negatives (FN)** | `IMG0002424.jpg` (`0.000568`), `IMG0000319.jpg` (`0.022497`), `IMG0003586.jpg` (`0.096442`) | Missed actual fractures; highlighted regions do not consistently correspond to clear fracture locations. |
| **False Positives (FP)** | `IMG0001254.jpg` (`0.998263`), `IMG0002219.jpg` (`0.994640`), `IMG0002242.jpg` (`0.626416`) | Non-fractured scans predicted as fractured; heatmaps sometimes activate around surrounding structures, **image boundaries**, and other non-fracture regions. |

### 13.3 Interpretation & Caution
Grad-CAM provides **qualitative visual attribution** showing which image regions influenced the network's score—it does **not** prove medical correctness, localize fracture lines reliably, or serve as a diagnostic annotation.

---

## Chapter 14: Error Analysis

Analysis of `Results/Error_Analysis/DenseNet121_test_errors.csv` across all `613` test images (`threshold = 0.5`):

| Outcome Category | Count | Share of Test Set | Fracture Probability Range | Mean Probability |
| :--- | :---: | :---: | :---: | :---: |
| **True Negatives (TN)** | 485 | 79.12% | `0.000009` – `0.495...` | — |
| **True Positives (TP)** | 68 | 11.09% | `0.50...` – `0.999991` | — |
| **Correct Total (TN + TP)** | 553 | 90.21% | `0.000009` – `0.999991` | `0.1319` |
| **False Negatives (FN)** | **40** | **6.53%** (`37.04%` of 108 fractured) | `0.000211` – `0.361967` | `0.0418` |
| **False Positives (FP)** | **20** | **3.26%** (`3.96%` of 505 non-fractured) | `0.544259` – `0.999985` | `0.9102` |

### Key Error Patterns
1. **High-Confidence Errors:** Several False Negatives received near-zero fracture probability (e.g., `IMG0002424.jpg` at `0.000568`, `IMG0002438.jpg` at `0.000244`, `IMG0002307.jpg` at `0.000472`; mean FN probability `0.0418`), and several False Positives received near-`1.0` fracture probability (e.g., `IMG0001254.jpg` at `0.998263`, `IMG0001002.jpg` at `0.998216`, `IMG0002219.jpg` at `0.994640`; mean FP probability `0.9102`).
2. **Clinical Risk of False Negatives:** In medical triage, False Negatives (`40 / 108 = 37.04%`) are more critical than False Positives because missed fractures risk delayed immobilization or untreated injury. Grad-CAM inspection suggests confounding hardware, subtle fractures, and boundary artifacts contribute to these errors.

---

## Chapter 15: Final Model Selection

Per `Models/Best_Model/FINAL_MODEL_SELECTION.txt`, **DenseNet121 Baseline** (`Models/Best_Model/DenseNet121_selected_baseline.pth`) was selected as the primary prototype model over `ResNet50` and `EfficientNet-B0` (both baseline and robustness-trained variants) for the following evidence-based reasons:

1. **Highest Clean Test Accuracy:** `90.21%` (vs. `86.46%` EfficientNet-B0 baseline, `85.81%` ResNet50 baseline, `88.91%` ResNet50 robust).
2. **Highest Fracture F1-Score:** `69.39%` (highest across all six trained models, outperforming DenseNet121 robust `66.01%` and ResNet50 robust `64.95%`).
3. **Highest Fracture Precision:** `77.27%` (only `20` False Positives).
4. **Lowest Baseline False Negative Rate:** `37.04%` (`40` FN vs. `41` for ResNet50 baseline and `46` for EfficientNet-B0 baseline).
5. **Best Baseline Calibration:** Lowest ECE (`0.087518`) and lowest Brier Score (`0.094230`).
6. **Strongest Baseline Domain-Shift Resilience:** Highest baseline mean shifted F1 (`61.29%` vs. `54.43%` ResNet50 and `52.12%` EfficientNet-B0), without collapsing under Gaussian noise (`58.33%` vs. EfficientNet-B0's `24.54%`).

### Trade-Offs & Honest Limitations
While `ResNet50 (robust_aug)` achieved slightly higher mean shifted F1 (`62.63%`) across the seven corruptions, it trailed `DenseNet121 Baseline` on clean fracture F1 (`64.95%` vs. `69.39%`), clean accuracy (`88.91%` vs. `90.21%`), and FNR (`41.67%` vs. `37.04%`). Selecting **DenseNet121 Baseline** prioritizes clean fracture F1, precision, and calibration while acknowledging its major limitation: **missing 40 out of 108 fractured test scans (`37.04%` FNR)** makes it strictly a research prototype.

---

## Chapter 16: Streamlit Application (**Bone Fracture Prediction**)

### 16.1 Overview & Technology Stack
The selected `DenseNet121_selected_baseline.pth` checkpoint is deployed in a responsive local web application named **Bone Fracture Prediction** (`AI-Powered Bone Fracture Classification and Explainability`), built with:
- **Streamlit (`1.68.0`)** for interactive multi-page UI
- **PyTorch (`2.10.0+cpu`) & Torchvision (`0.25.0+cpu`)** for model loading, inference, and Grad-CAM
- **Pillow (`13.0.0`) & NumPy (`2.5.5`)** for image validation, RGB conversion, and Jet overlays
- **Matplotlib (`3.11.2`) & Pandas (`2.3.3`)** for charts and saved CSV dashboards

### 16.2 Application Architecture & Workflow
- **Model Integration (`app/model_loader.py`):** Validates checkpoint dictionary keys, architecture (`DenseNet121`), and `1024 -> 2` classifier shape; caches loaded model once per session via `@st.cache_resource`.
- **X-Ray Upload & Validation (`app/predict.py`, `app/components.py`):** Accepts `JPG`, `JPEG`, and `PNG` images; converts to `RGB` and checks dimensions immediately upon upload without auto-running prediction; catches invalid/corrupted payloads gracefully via `InvalidImageError`.
- **Prediction Workflow:** On clicking **Run Prediction & Grad-CAM**, preprocesses the image (`224 × 224`, ImageNet normalization), evaluates softmax probabilities at threshold `0.5`, and displays separate Fractured / Non-fractured probability cards alongside a horizontal probability bar chart.
- **Grad-CAM Visualization (`app/gradcam.py`):** Generates the `224 × 224` normalized `[0, 1]` heatmap from `features.norm5` (matching the predicted class) and displays three aligned panels: `1. Original X-Ray (RGB)`, `2. Grad-CAM Heatmap`, and `3. Grad-CAM Overlay`.
- **Research & Domain-Shift Dashboards:** Dynamically load `Results/Metrics/*.csv`, `Results/Calibration/calibration_comparison.csv`, and `Results/Domain_Shift/*.csv` to present all offline comparisons interactively.

---

## Chapter 17: Limitations and Future Scope

### 17.1 Current Limitations
1. **High False Negative Rate:** `40 / 108` (`37.04%`) fractured test images were missed by DenseNet121 Baseline.
2. **Class Imbalance:** Only `17.61%` of FracAtlas images represent fractured cases.
3. **Image-Level Split Limitation:** Lack of patient IDs in `FracAtlas/dataset.csv` prevented patient-grouped splitting (`patient_level_split: false`).
4. **Domain-Shift Sensitivity:** Clean F1 (`69.39%`) dropped to `61.29%` mean F1 across seven shifts, and Gaussian noise/compression caused sharp drops in competing architectures.
5. **Artifact Confounding:** Grad-CAM revealed sensitivity to metal hardware and image borders in selected TP/FP cases.
6. **No Clinical Validation:** Evaluated only on retrospective public FracAtlas images; not tested in prospective clinical workflows.

### 17.2 Future Scope
1. **Multi-Center External Validation:** Evaluate on independent hospital X-ray datasets with verified patient-level grouping.
2. **Threshold Tuning & Cost-Sensitive Calibration:** Optimize operating thresholds (e.g., prioritizing recall/sensitivity for triage) alongside post-hoc temperature scaling.
3. **Artifact & Hardware Suppression:** Incorporate metadata stratification (`hardware`, `multiscan`, anatomical site) or segmentation-guided attention to reduce spurious border/implant focus.
4. **Targeted Noise/Compression Robustness:** Combine noise-preserving augmentation with feature-consistency losses to improve domain-shift resilience without sacrificing clean F1-score.

---

## Chapter 18: Conclusion

This M.E. research project investigated the reliability, calibration, domain-shift robustness, and explainability of three transfer-learning CNN architectures (`ResNet50`, `DenseNet121`, `EfficientNet-B0`) on `4,082` cleaned FracAtlas X-ray images. Across baseline experiments, **DenseNet121 Baseline** demonstrated the highest test accuracy (`90.21%`), highest fracture F1-score (`69.39%`), highest precision (`77.27%`), lowest baseline FNR (`37.04%`), and best calibration (`ECE = 0.087518`, `Brier Score = 0.094230`), leading to its selection as the primary prototype model. Domain-shift experiments across seven image corruptions exposed substantial degradation—most severely under Gaussian noise and JPEG compression—and showed that while robustness-augmented training markedly improved `ResNet50` (`54.43% → 62.63%` mean shifted F1), it involved clean-vs.-shifted trade-offs on `DenseNet121`. Qualitative Grad-CAM inspection (`features.norm5`) and test error analysis (`40` FN, `20` FP) highlighted both relevant bone attention and hardware/boundary confounding. Finally, the selected model was integrated into a verified PyTorch + Streamlit web application (**Bone Fracture Prediction**) for reproducible demonstration and educational inspection.

---

## References

*Note: Per Section 15 and Part 6 academic accuracy rules, only references directly evidenced by files present inside `D:\Bone_Fracture_Research_Project` are listed below. External journal/conference papers (4–5 literature review papers) were not stored in the project folder and should be inserted manually by the author.*

1. **Project Configuration Metadata:** `project_config.json` — *Reliable and Explainable Deep Learning for Bone Fracture Classification Under Domain Shift* (FracAtlas dataset specification, training hyperparameters, split ratios, and domain-shift definitions).
2. **FracAtlas Dataset Archive & Manifest:** `Dataset/Original_Zip/FracAtlas.zip` (`FracAtlas/dataset.csv`, 4,083 records) and `Dataset/Original_Classification/classification_manifest.csv` (4,082 cleaned classification records).
3. **Final Model Selection Record:** `Models/Best_Model/FINAL_MODEL_SELECTION.txt` and `Models/Best_Model/DenseNet121_selected_baseline.pth`.
4. **Offline Experimental Evaluation Outputs:** `Results/Metrics/baseline_test_comparison.csv`, `Results/Metrics/robust_training_test_comparison.csv`, `Results/Metrics/final_model_comparison.csv`, `Results/Calibration/calibration_comparison.csv`, `Results/Domain_Shift/baseline_domain_shift_results.csv`, `Results/Domain_Shift/robust_training_domain_shift_results.csv`, and `Results/Error_Analysis/DenseNet121_test_errors.csv`.
5. **Explainability Analysis Report:** `Results/GradCAM/GradCAM_Analysis_Report.md` and `Results/GradCAM/GradCAM_Summary.csv`.
6. **Software Stack Installed in Project Environment:** PyTorch (`2.10.0+cpu`), Torchvision (`0.25.0+cpu`), Streamlit (`1.68.0`), Pillow (`13.0.0`), NumPy (`2.5.5`), Matplotlib (`3.11.2`), and Pandas (`2.3.3`).

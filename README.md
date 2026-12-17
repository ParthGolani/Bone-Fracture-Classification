# Bone Fracture Prediction

**Academic Research Title:** *Reliable and Explainable Deep Learning for Bone Fracture Classification Under Domain Shift*  
**Application Subtitle:** *AI-Powered Bone Fracture Classification and Explainability*

An academic medical AI research web application built with **PyTorch** and **Streamlit** for binary bone fracture classification (`Non-fractured` vs. `Fractured`) and **Grad-CAM** visual explainability on the **FracAtlas** radiographic dataset, comparing **ResNet50**, **DenseNet121**, and **EfficientNet-B0** under clean and domain-shifted conditions.

> **Research Notice:** This application is an academic research prototype developed for bone fracture classification using deep learning. It is not a certified medical device and must not be used as a substitute for professional medical diagnosis.

---

## Project Folder Structure

```text
Bone_Fracture_Research_Project/
├── .streamlit/
│   └── config.toml
├── app/
│   ├── __init__.py
│   ├── model_loader.py      # DenseNet121 checkpoint validation and loading
│   ├── predict.py           # RGB preprocessing and 0.5-threshold prediction
│   ├── gradcam.py           # Grad-CAM on features.norm5 (non-inplace ReLU safe)
│   ├── components.py        # Streamlit UI sections, CSV loaders, Matplotlib charts
│   └── main.py              # Streamlit application entry point
├── Dataset/
│   ├── Classification_Splits/
│   ├── Original_Classification/
│   └── Original_Zip/
├── Models/
│   ├── Best_Model/
│   │   ├── DenseNet121_selected_baseline.pth
│   │   └── FINAL_MODEL_SELECTION.txt
│   ├── DenseNet121/
│   ├── EfficientNetB0/
│   └── ResNet50/
├── Reports/
│   ├── 5_Minute_Project_Explanation.md
│   ├── Final_Presentation_Content.md
│   ├── Final_Research_Report.md
│   └── Results_and_Figures_Index.md
├── Results/
│   ├── Calibration/
│   ├── Confusion_Matrices/
│   ├── Domain_Shift/
│   ├── Error_Analysis/
│   ├── GradCAM/
│   └── Metrics/
├── tests/
│   └── test_backend.py      # Automated backend verification suite
├── ANTIGRAVITY_PROMPT_1_REPORT.md
├── ANTIGRAVITY_PROMPT_2_REPORT.md
├── FINAL_ACADEMIC_DOCUMENTATION_REPORT.md
├── FINAL_PROJECT_COMPLETION_REPORT.md
├── project_config.json
├── README.md
├── requirements.txt
└── UI_REDESIGN_COMPLETION_REPORT.md
```

---

## Technologies Used

- **Python** (`3.14.7`)
- **Streamlit** (`1.68.0`) — interactive web interface
- **PyTorch** (`2.10.0+cpu`) & **Torchvision** (`0.25.0+cpu`) — model architecture, checkpoint loading, inference, and Grad-CAM hooks
- **Pillow** (`13.0.0`) — image decoding, EXIF orientation, RGB conversion, and overlays
- **NumPy** (`2.5.5`) — heatmap normalization and Jet colormapping
- **Matplotlib** (`3.11.2`) — probability, model comparison, Grad-CAM, and domain-shift charts
- **Pandas** (`2.3.3`) — loading saved offline CSV evaluation results

---

## Dataset Information

- **Dataset:** FracAtlas (`4,083` rows in `FracAtlas/dataset.csv`; `4,082` cleaned classification images in `classification_manifest.csv`: `3,363` Non-fractured, `719` Fractured)
- **Split:** `70%` Train (`2,857`) / `15%` Validation (`612`) / `15%` Test (`613`) in `Dataset/Classification_Splits/` (image-level stratified split; no patient ID in CSV)
- **Models Evaluated:** `ResNet50`, `DenseNet121`, `EfficientNet-B0` (Baseline & Robustness-Trained variants)
- **Classes:**
  - `0` = `Non-fractured`
  - `1` = `Fractured`

---

## Selected Model Information

- **Selected Primary Model:** `DenseNet121` (`baseline`)
- **Checkpoint Location:** `Models/Best_Model/DenseNet121_selected_baseline.pth`
- **Classifier Head:** `Linear(in_features=1024, out_features=2)`
- **Input Image Size:** `224 × 224` (RGB)
- **ImageNet Normalization:**
  - `Mean = [0.485, 0.456, 0.406]`
  - `Standard deviation = [0.229, 0.224, 0.225]`
- **Classification Threshold:** `0.5`
- **Grad-CAM Target Layer:** `features.norm5`
- **Selection Rationale (`Models/Best_Model/FINAL_MODEL_SELECTION.txt`):** Highest baseline test accuracy (`90.21%`), highest fracture F1-score (`69.39%`), highest fracture precision (`77.27%`), lowest baseline FNR (`37.04%`), and best baseline calibration metrics among `ResNet50`, `DenseNet121`, and `EfficientNet-B0`. (Limitation: missed `40` of `108` fractured test images.)

---

## Features of the Streamlit Application

1. **Home:** Hero branding (**Bone Fracture Prediction**), 4 project objective cards, 3 architecture cards (`DenseNet121`, `ResNet50`, `EfficientNet-B0`), and the **DenseNet121 Baseline — Selected Model** summary.
2. **X-Ray Analysis:** File uploader (`JPG`, `JPEG`, `PNG`), automatic RGB/dimension validation, manual `Run Prediction & Grad-CAM` trigger, separate Fractured/Non-fractured probability cards, class probability bar chart, and 3-panel Grad-CAM explanation.
3. **Performance Dashboard:** Offline DenseNet121 Baseline test metrics (`90.21%` accuracy, `77.27%` precision, `62.96%` recall, `69.39%` F1-score, `84.97%` ROC-AUC, `37.04%` FNR, `0.087518` ECE, `0.094230` Brier score), baseline and robustness-trained architecture comparison charts, and calibration chart/table.
4. **Domain Shift Research:** Explanations and offline CSV comparisons across `brightness`, `contrast`, `noise`, `blur`, `resolution`, `compression`, and `combined` shifts.
5. **Model Information:** Four technical specification cards covering architecture, dataset, preprocessing (`224 × 224`, ImageNet normalization), `0.5` threshold, and Grad-CAM (`features.norm5`).

---

## Installation Instructions (Windows)

From `D:\Bone_Fracture_Research_Project`:

```powershell
python -m pip install torch==2.10.0+cpu torchvision==0.25.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install pandas==2.3.3 streamlit matplotlib numpy Pillow
```

---

## Exact Commands to Run the Application & Tests

- **Run the Streamlit web application:**
  ```powershell
  python -m streamlit run app/main.py
  ```
  Then open `http://localhost:8501` in your browser.

- **Run the backend unit tests:**
  ```powershell
  python -m unittest discover -s tests -v
  ```

---

## How to Upload an X-Ray, Obtain a Prediction, and View Grad-CAM

1. Start the application and open **X-Ray Analysis** in the left sidebar.
2. Upload a `.jpg`, `.jpeg`, or `.png` bone X-ray image. The app validates the file and displays its preview and original pixel dimensions without running inference automatically.
3. Click **Run Prediction & Grad-CAM**.
4. View the predicted classification (`Fractured` or `Non-fractured` at threshold `0.5`), softmax probabilities, probability bar chart, and the three side-by-side Grad-CAM panels:
   - `1. Original X-Ray (RGB)`
   - `2. Grad-CAM Heatmap` (`224 × 224`, normalized to `[0, 1]`)
   - `3. Grad-CAM Overlay`

---

## Research Metrics & Saved Results File Locations

- **Baseline Model Comparison:** `Results/Metrics/baseline_test_comparison.csv`
- **Robustness-Trained Comparison:** `Results/Metrics/robust_training_test_comparison.csv`
- **Calibration Comparison:** `Results/Calibration/calibration_comparison.csv`
- **Domain Shift Results:** `Results/Domain_Shift/baseline_domain_shift_results.csv`, `Results/Domain_Shift/robust_training_domain_shift_results.csv`
- **Model Selection Summary:** `Models/Best_Model/FINAL_MODEL_SELECTION.txt`
- **Grad-CAM Qualitative Analysis:** `Results/GradCAM/GradCAM_Analysis_Report.md`, `Results/GradCAM/GradCAM_Summary.csv`
- **Error Analysis:** `Results/Error_Analysis/DenseNet121_test_errors.csv`
- **M.E. Academic Documentation:** `Reports/Final_Research_Report.md`, `Reports/Results_and_Figures_Index.md`, `Reports/Final_Presentation_Content.md`, `Reports/5_Minute_Project_Explanation.md`

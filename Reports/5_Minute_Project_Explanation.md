# Five-Minute Project Explanation Script

**Research Title:** Reliable and Explainable Deep Learning for Bone Fracture Classification Under Domain Shift  
**Application Name:** Bone Fracture Prediction  
**Total Speaking Time:** ~5 minutes (300 seconds)

---

### 1. Project Introduction & Problem Statement *(0:00 – 0:45)*
Good morning/afternoon everyone. My M.E. research project is titled **"Reliable and Explainable Deep Learning for Bone Fracture Classification Under Domain Shift"**, and I have also built a web prototype around it called **Bone Fracture Prediction**.

In emergency and orthopedic care, X-ray imaging is the main tool used to check for bone fractures. Deep learning models can help classify X-rays into **Non-fractured** or **Fractured**, which can assist busy clinicians as a research decision-support concept. However, standard deep learning models often face a big problem: they are usually tested only on clean images from a single dataset. In real hospitals, X-rays come from different scanners with different brightness, contrast, sensor noise, blur, resolution, and JPEG compression. Also, medical datasets are heavily imbalanced, so a model with high accuracy might still miss many actual fractures.

### 2. Research Motivation *(0:45 – 1:10)*
That is why our motivation was not to invent a brand-new neural network architecture, but to carefully test how **reliable, calibrated, and explainable** existing deep learning models really are. Specifically, we wanted to measure missed fractures, check how badly performance drops under image-quality shifts, test whether robustness augmentation helps, check probability calibration, and visualize where the model looks using Grad-CAM.

### 3. Dataset *(1:10 – 1:40)*
We used the **FracAtlas** musculoskeletal X-ray dataset, which has **4,083** rows in its source metadata and **4,082** cleaned classification images—**3,363 Non-fractured** and **719 Fractured**, meaning only about **17.6%** of scans contain fractures. We split these into **70% training (2,857 images)**, **15% validation (612 images)**, and **15% test (613 images)** using stratified sampling. One honest limitation we documented is that the dataset CSV does not contain patient IDs, so we had to use image-level splitting rather than patient-level splitting.

### 4. Three Deep Learning Models & Methodology *(1:40 – 2:25)*
We compared three standard ImageNet-pretrained CNN architectures using PyTorch transfer learning: **ResNet50**, **DenseNet121**, and **EfficientNet-B0**. Every image is converted to RGB, resized to **224 by 224**, and normalized with standard ImageNet mean and standard deviation. To handle the class imbalance, we trained with class-weighted loss, the **AdamW** optimizer at a learning rate of **0.0001**, and early stopping based on validation fracture F1-score. All final classifications use a fixed **0.5** probability threshold.

### 5. Baseline Results *(2:25 – 2:55)*
On the clean 613-image test set, **DenseNet121 Baseline** performed best overall. It achieved **90.21% accuracy**, **77.27% fracture precision**, **62.96% fracture recall**, **69.39% fracture F1-score**, **84.97% ROC-AUC**, and the lowest baseline false negative rate at **37.04%**. In comparison, EfficientNet-B0 reached **59.90% F1** and ResNet50 reached **60.63% F1**.

### 6. Domain-Shift & Robustness Experiments *(2:55 – 3:35)*
Next, we tested all models under **seven simulated domain shifts**: brightness, contrast, Gaussian noise, blur, resolution reduction, JPEG compression, and combined shifts. Every baseline model dropped in F1-score—for example, EfficientNet-B0 collapsed to **24.54% F1** on Gaussian noise and produced **238 false positives** under compression. When we retrained the models using **robustness augmentation**, ResNet50 improved strongly—jumping from **54.43% to 62.63%** mean shifted F1. On DenseNet121, robustness training improved compression and brightness shifts, but slightly lowered clean test F1 from **69.39% to 66.01%** and Gaussian noise F1 from **58.33% to 49.11%**.

### 7. Calibration & Grad-CAM Explainability *(3:35 – 4:05)*
We also measured probability calibration using Expected Calibration Error and Brier Score, where **DenseNet121** again scored best with an **ECE of 0.087518** and a **Brier score of 0.094230**. Using **Grad-CAM** on DenseNet121's **`features.norm5`** layer, we inspected True Positive, False Negative, and False Positive test cases. This showed that while the model often highlights relevant bone regions, it can also focus on metal hardware or image borders—reminding us that Grad-CAM is a qualitative explanation tool, not proof of medical localization.

### 8. Why DenseNet121 Was Selected & Application Demo *(4:05 – 4:35)*
Based on having the highest clean accuracy, fracture F1-score, precision, lowest baseline FNR, best calibration, and strongest baseline domain-shift average (**61.29% F1**), we selected **DenseNet121 Baseline** as our primary model and deployed it in our Streamlit web application, **Bone Fracture Prediction**. In the app, a user can upload a JPG or PNG X-ray, validate it, click **Run Prediction & Grad-CAM** to see the predicted class, softmax probabilities, and the three-panel Grad-CAM explanation, and explore all saved benchmark and domain-shift charts.

### 9. Limitations & Conclusion *(4:35 – 5:00)*
Finally, I want to be honest about our limitations: DenseNet121 Baseline missed **40 out of 108 fractured test images** (`37.04%` FNR), the splits are image-level rather than patient-level, and the system has not been clinically validated—so it is strictly an academic research prototype, not a diagnostic device. In future work, external multi-center patient-grouped validation and threshold optimization could reduce missed fractures. Thank you!

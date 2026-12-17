
# Grad-CAM Explainability Analysis

## Objective
To understand which image regions influence DenseNet121 predictions.

## True Positives (TP)
The model correctly predicted fractured images.
Some heatmaps focus on bone regions, while others also activate
around metal hardware and nearby areas.

## False Negatives (FN)
The model missed actual fractures.
The highlighted regions do not consistently correspond to
clear fracture locations.

## False Positives (FP)
The model incorrectly predicted fractures in non-fractured images.
Some heatmaps activate around surrounding structures,
image boundaries, and other regions.

## Key Findings
1. The model sometimes focuses on relevant bone regions.
2. Hardware and image artifacts may influence predictions.
3. Incorrect predictions require further investigation.
4. Grad-CAM provides qualitative explanations, not proof
   of fracture localization.

## Limitation
This analysis uses nine selected examples (3 TP, 3 FN, 3 FP).
It is qualitative and does not establish clinical reliability.

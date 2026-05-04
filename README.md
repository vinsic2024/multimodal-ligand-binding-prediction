# Multimodal Ligand Binding Affinity Prediction

## Overview
This project implements a multimodal machine learning pipeline to predict ligand–protein binding affinity using:
This work is motivated by applications in computational drug discovery, where accurate binding affinity prediction is critical for lead optimization.
- 2D molecular fingerprints  
- 3D conformational descriptors  
- Multimodal fusion strategies  

The goal is to evaluate whether combining multiple molecular representations improves predictive performance.

---

## Methodology

### Data Processing
- Dataset filtered for single-target binding affinity  
- Train/validation/test split applied  

### Feature Generation
- 2D fingerprints (2048 features)  
- 3D descriptors (7 features)  
- Combined feature vectors for multimodal learning  

### Models
- 2D-only Random Forest  
- 3D-only Random Forest  
- Early Fusion (feature concatenation)  
- Late Fusion (prediction-level fusion)  

---

## Results

All models were evaluated on a held-out test set using MAE, RMSE, and R² metrics.

| Model | MAE | RMSE | R² |
|------|------|------|------|
| 2D-only RF | 0.951 | 1.200 | -0.239 |
| 3D-only RF | 0.992 | 1.229 | -0.300 |
| Early Fusion RF | **0.943** | **1.170** | **-0.177** |
| Late Fusion RF | 0.947 | 1.182 | -0.203 |

Best Model: Early Fusion Random Forest

---

## Visualizations
- RMSE comparison  
- MAE comparison  
- R² comparison  
- Actual vs predicted scatter plot  

---

## Project Structure

```
data_filtering.py
feature_generation.py
baseline_models.py
multimodal_fusion.py
evaluation.py
visualization.py
main.py
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Run the Pipeline

```bash
python main.py  # runs the full pipeline end-to-end
```

---

## Outputs
- evaluation_results.csv  
- fusion_results.csv  
- rmse_comparison.png  
- mae_comparison.png  
- r2_comparison.png  
- actual_vs_predicted.png  

---

## Key Insight
Multimodal learning improves predictive performance compared to single-modal approaches, demonstrating the value of combining structural and descriptor-based molecular features.

---

## Author
Vincent Sichula, PhD  
Professor of Chemistry and Data Science

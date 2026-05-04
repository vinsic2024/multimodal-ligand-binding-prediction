# ============================================================
# visualization.py 
# ============================================================

import numpy as np
import pandas as pd

# IMPORTANT: prevents VS Code from freezing on plots
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

print("=== STARTING VISUALIZATION ===")

# ============================================================
# Load evaluation results
# ============================================================

df = pd.read_csv("evaluation_results.csv")

print("\nLoaded evaluation results:")
print(df)

sns.set(style="whitegrid")

# Color palette (different colors for each model)
palette = sns.color_palette("Set2", n_colors=len(df))

# ============================================================
# RMSE Plot
# ============================================================

plt.figure(figsize=(8,5))
sns.barplot(x="Model", y="RMSE", data=df, palette=palette)
plt.title("Model Comparison - RMSE")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("rmse_comparison.png", dpi=300)
plt.close()

print("Saved: rmse_comparison.png")

# ============================================================
# R2 Plot
# ============================================================

plt.figure(figsize=(8,5))
sns.barplot(x="Model", y="R2", data=df, palette=palette)
plt.title("Model Comparison - R² Score")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("r2_comparison.png", dpi=300)
plt.close()

print("Saved: r2_comparison.png")

# ============================================================
# MAE Plot
# ============================================================

plt.figure(figsize=(8,5))
sns.barplot(x="Model", y="MAE", data=df, palette=palette)
plt.title("Model Comparison - MAE")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("mae_comparison.png", dpi=300)
plt.close()

print("Saved: mae_comparison.png")

# ============================================================
# Actual vs Predicted (Early Fusion)
# ============================================================

print("\nGenerating Actual vs Predicted plot...")

y_test = np.load("y_test.npy")
pred = np.load("pred_early_rf.npy")

plt.figure(figsize=(6,6))
plt.scatter(y_test, pred, color="blue", alpha=0.7, label="Predictions")

# Ideal diagonal line
min_val = min(y_test.min(), pred.min())
max_val = max(y_test.max(), pred.max())

plt.plot(
    [min_val, max_val],
    [min_val, max_val],
    'r--',
    label="Ideal"
)

plt.xlabel("Actual Binding Affinity")
plt.ylabel("Predicted Binding Affinity")
plt.title("Actual vs Predicted (Early Fusion RF)")
plt.legend()

plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=300)
plt.close()

print("Saved: actual_vs_predicted.png")

print("\nVisualization COMPLETE")
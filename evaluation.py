# ============================================================
# evaluation.py
# ============================================================

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr, spearmanr

print("=== STARTING EVALUATION ===")

# Load data
y_test = np.load("y_test.npy")

pred_2d = np.load("pred_2d_rf.npy")
pred_3d = np.load("pred_3d_rf.npy")
pred_early = np.load("pred_early_rf.npy")
pred_late = np.load("pred_late_rf.npy")

print("Data loaded successfully!")

models = {
    "2D-only RF": pred_2d,
    "3D-only RF": pred_3d,
    "Early Fusion RF": pred_early,
    "Late Fusion RF": pred_late
}

results = []

for name, preds in models.items():
    print(f"\nEvaluating {name}...")

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    pearson_corr, _ = pearsonr(y_test, preds)
    spearman_corr, _ = spearmanr(y_test, preds)

    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2: {r2:.4f}")

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Pearson": pearson_corr,
        "Spearman": spearman_corr
    })

# Convert to DataFrame
results_df = pd.DataFrame(results)

print("\n=== FINAL RESULTS ===")
print(results_df)

# Best model
best_model = results_df.loc[results_df["RMSE"].idxmin()]

print("\n=== BEST MODEL ===")
print(best_model)

# Save results
results_df.to_csv("evaluation_results.csv", index=False)

print("\nEvaluation complete. File saved: evaluation_results.csv")
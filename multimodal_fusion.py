# ============================================================
# multimodal_fusion.py
# Implementation of different fusion strategies
# ============================================================

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("Loading data...")

X_train_2d = np.load("X_train_2d.npy")
X_test_2d = np.load("X_test_2d.npy")

X_train_3d = np.load("X_train_3d.npy")
X_test_3d = np.load("X_test_3d.npy")

X_train_combined = np.load("X_train_combined.npy")
X_test_combined = np.load("X_test_combined.npy")

y_train = np.load("y_train.npy")
y_test = np.load("y_test.npy")

print("Data loaded successfully!")


def evaluate_model(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    print(f"\n{name}")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")

    return {
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


results = []


# ============================================================
# Single-modal models for comparison
# ============================================================

print("\nTraining 2D-only Random Forest...")
rf_2d = RandomForestRegressor(n_estimators=200, random_state=42)
rf_2d.fit(X_train_2d, y_train)
pred_2d = rf_2d.predict(X_test_2d)
results.append(evaluate_model("2D-only Random Forest", y_test, pred_2d))


print("\nTraining 3D-only Random Forest...")
rf_3d = RandomForestRegressor(n_estimators=200, random_state=42)
rf_3d.fit(X_train_3d, y_train)
pred_3d = rf_3d.predict(X_test_3d)
results.append(evaluate_model("3D-only Random Forest", y_test, pred_3d))


# ============================================================
# Early Fusion
# ============================================================

print("\nTraining Early Fusion Random Forest...")
rf_early = RandomForestRegressor(n_estimators=200, random_state=42)
rf_early.fit(X_train_combined, y_train)
pred_early = rf_early.predict(X_test_combined)
results.append(evaluate_model("Early Fusion Random Forest", y_test, pred_early))


# ============================================================
# Late Fusion
# ============================================================

print("\nRunning Late Fusion...")
pred_late = 0.5 * pred_2d + 0.5 * pred_3d
results.append(evaluate_model("Late Fusion Random Forest", y_test, pred_late))


# ============================================================
# Save predictions and results
# ============================================================

np.save("pred_2d_rf.npy", pred_2d)
np.save("pred_3d_rf.npy", pred_3d)
np.save("pred_early_rf.npy", pred_early)
np.save("pred_late_rf.npy", pred_late)

import pandas as pd
results_df = pd.DataFrame(results)
results_df.to_csv("fusion_results.csv", index=False)

print("\nFusion results table:")
print(results_df)

print("\nMultimodal fusion complete!")
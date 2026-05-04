# ============================================================
# baseline_models.py
# Single-modal baseline implementations
# ============================================================

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# ============================================================
# Load data
# ============================================================

print("Loading feature data...")

X_train_2d = np.load("X_train_2d.npy")
X_valid_2d = np.load("X_valid_2d.npy")
X_test_2d  = np.load("X_test_2d.npy")

X_train_3d = np.load("X_train_3d.npy")
X_valid_3d = np.load("X_valid_3d.npy")
X_test_3d  = np.load("X_test_3d.npy")

y_train = np.load("y_train.npy")
y_valid = np.load("y_valid.npy")
y_test  = np.load("y_test.npy")

print("Data loaded successfully!")

# ============================================================
# Helper function
# ============================================================

def evaluate_model(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    print(f"\n{name} Results:")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")

# ============================================================
# 2D MODEL
# ============================================================

print("\nTraining 2D model...")

model_2d = RandomForestRegressor(n_estimators=100, random_state=42)
model_2d.fit(X_train_2d, y_train)

y_pred_2d = model_2d.predict(X_test_2d)

evaluate_model("2D Model", y_test, y_pred_2d)

# ============================================================
# 3D MODEL
# ============================================================

print("\nTraining 3D model...")

model_3d = RandomForestRegressor(n_estimators=100, random_state=42)
model_3d.fit(X_train_3d, y_train)

y_pred_3d = model_3d.predict(X_test_3d)

evaluate_model("3D Model", y_test, y_pred_3d)

print("\nBaseline models complete!")
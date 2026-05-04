# ============================================================
# main.py
# Complete pipeline execution script
# ============================================================

import subprocess

scripts = [
    "data_filtering.py",
    "feature_generation.py",
    "baseline_models.py",
    "multimodal_fusion.py",
    "evaluation.py",
    "visualization.py"
]

print("=== STARTING COMPLETE PIPELINE ===")

for script in scripts:
    print(f"\nRunning {script}...")
    subprocess.run(["python", script], check=True)
    print(f"Finished {script}")

print("\n=== COMPLETE PIPELINE FINISHED SUCCESSFULLY ===")
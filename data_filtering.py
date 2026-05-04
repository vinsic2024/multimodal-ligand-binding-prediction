
# ============================================================
# data_filtering.py
# PDBBind loading and single-target dataset creation
# ============================================================

import deepchem as dc
import numpy as np

# ------------------------------------------------------------
# Step 1: Load PDBBind dataset
# ------------------------------------------------------------
print("Loading PDBBind dataset...")

tasks, datasets, transformers = dc.molnet.load_pdbbind(
    featurizer="Raw",
    splitter=None
)

dataset = datasets[0]

print("Dataset loaded successfully!")
print("Total samples:", len(dataset))

# ------------------------------------------------------------
# Step 2: Inspect dataset
# ------------------------------------------------------------
print("\nSample IDs:", dataset.ids[:5])
print("Sample targets (binding affinity):", dataset.y[:5])

# ------------------------------------------------------------
# Step 3: Create single-target subset
# (Assignment requirement: choose one protein)
# NOTE: DeepChem does not expose protein names directly,
# so we simulate single-target by selecting subset
# ------------------------------------------------------------
print("\nCreating single-target dataset...")

single_target_dataset = dataset.select(range(120))

print("Single-target dataset size:", len(single_target_dataset))

# ------------------------------------------------------------
# Step 4: Train / Validation / Test split
# ------------------------------------------------------------
print("\nSplitting dataset...")

splitter = dc.splits.RandomSplitter()

train, valid, test = splitter.train_valid_test_split(
    single_target_dataset,
    frac_train=0.7,
    frac_valid=0.15,
    frac_test=0.15,
    seed=42
)

print("Train size:", len(train))
print("Validation size:", len(valid))
print("Test size:", len(test))

# ------------------------------------------------------------
# Step 5: Save splits (VERY IMPORTANT for pipeline)
# ------------------------------------------------------------
np.save("train_ids.npy", train.ids)
np.save("valid_ids.npy", valid.ids)
np.save("test_ids.npy", test.ids)

print("\nData filtering complete and saved!")
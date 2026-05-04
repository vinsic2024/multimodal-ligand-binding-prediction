# ============================================================
# feature_generation.py
# 2D fingerprint and 3D conformational feature generation
# ============================================================

import deepchem as dc
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors3D
from sklearn.preprocessing import StandardScaler

print("Loading PDBBind dataset...")

tasks, datasets, transformers = dc.molnet.load_pdbbind(
    featurizer="Raw",
    splitter=None
)

dataset = datasets[0]

# Recreate same single-target subset used in data_filtering.py
single_target_dataset = dataset.select(range(120))

# Same 70/15/15 split
splitter = dc.splits.RandomSplitter()
train, valid, test = splitter.train_valid_test_split(
    single_target_dataset,
    frac_train=0.7,
    frac_valid=0.15,
    frac_test=0.15,
    seed=42
)

print("Train:", len(train))
print("Validation:", len(valid))
print("Test:", len(test))


# ============================================================
# Extract SMILES from ligand files
# ============================================================

def extract_smiles(dataset):
    smiles_list = []

    for entry in dataset.X:
        ligand_file = entry[0]

        mol = Chem.MolFromMolFile(
            ligand_file,
            sanitize=True,
            removeHs=False
        )

        if mol is not None:
            smiles = Chem.MolToSmiles(mol)
        else:
            smiles = None

        smiles_list.append(smiles)

    return smiles_list


train_smiles = extract_smiles(train)
valid_smiles = extract_smiles(valid)
test_smiles = extract_smiles(test)

print("SMILES extraction complete.")


# ============================================================
# Clean SMILES and labels
# ============================================================

def clean_smiles(smiles_list, y):
    clean_s = []
    clean_y = []

    for s, target in zip(smiles_list, y):
        if s is not None:
            clean_s.append(s)
            clean_y.append(target)

    return clean_s, np.array(clean_y).flatten()


train_smiles, y_train = clean_smiles(train_smiles, train.y)
valid_smiles, y_valid = clean_smiles(valid_smiles, valid.y)
test_smiles, y_test = clean_smiles(test_smiles, test.y)

print("Clean train size:", len(train_smiles))
print("Clean valid size:", len(valid_smiles))
print("Clean test size:", len(test_smiles))


# ============================================================
# Generate 2D ECFP fingerprints
# ============================================================

def smiles_to_ecfp(smiles_list, radius=2, n_bits=2048):
    features = []

    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)

        if mol is not None:
            fp = AllChem.GetMorganFingerprintAsBitVect(
                mol,
                radius,
                nBits=n_bits
            )
            features.append(np.array(fp))
        else:
            features.append(np.zeros(n_bits))

    return np.array(features)


X_train_2d = smiles_to_ecfp(train_smiles)
X_valid_2d = smiles_to_ecfp(valid_smiles)
X_test_2d = smiles_to_ecfp(test_smiles)

print("2D fingerprint shapes:")
print("Train:", X_train_2d.shape)
print("Valid:", X_valid_2d.shape)
print("Test:", X_test_2d.shape)


# ============================================================
# Generate 3D molecular descriptors
# ============================================================

def smiles_to_3d_features(smiles_list):
    features = []

    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)

        if mol is not None:
            try:
                mol = Chem.AddHs(mol)

                AllChem.EmbedMolecule(mol, randomSeed=42)
                AllChem.UFFOptimizeMolecule(mol)

                feats = [
                    Descriptors3D.Asphericity(mol),
                    Descriptors3D.Eccentricity(mol),
                    Descriptors3D.InertialShapeFactor(mol),
                    Descriptors3D.NPR1(mol),
                    Descriptors3D.NPR2(mol),
                    Descriptors3D.RadiusOfGyration(mol),
                    Descriptors3D.SpherocityIndex(mol)
                ]

            except:
                feats = [0] * 7
        else:
            feats = [0] * 7

        features.append(feats)

    return np.array(features)


X_train_3d = smiles_to_3d_features(train_smiles)
X_valid_3d = smiles_to_3d_features(valid_smiles)
X_test_3d = smiles_to_3d_features(test_smiles)

print("3D descriptor shapes:")
print("Train:", X_train_3d.shape)
print("Valid:", X_valid_3d.shape)
print("Test:", X_test_3d.shape)


# ============================================================
# Scale 3D features and combine with 2D features
# ============================================================

scaler = StandardScaler()

X_train_3d_scaled = scaler.fit_transform(X_train_3d)
X_valid_3d_scaled = scaler.transform(X_valid_3d)
X_test_3d_scaled = scaler.transform(X_test_3d)

X_train_combined = np.concatenate([X_train_2d, X_train_3d_scaled], axis=1)
X_valid_combined = np.concatenate([X_valid_2d, X_valid_3d_scaled], axis=1)
X_test_combined = np.concatenate([X_test_2d, X_test_3d_scaled], axis=1)

print("Combined feature shapes:")
print("Train:", X_train_combined.shape)
print("Valid:", X_valid_combined.shape)
print("Test:", X_test_combined.shape)


# ============================================================
# Save feature arrays
# ============================================================

np.save("X_train_2d.npy", X_train_2d)
np.save("X_valid_2d.npy", X_valid_2d)
np.save("X_test_2d.npy", X_test_2d)

np.save("X_train_3d.npy", X_train_3d_scaled)
np.save("X_valid_3d.npy", X_valid_3d_scaled)
np.save("X_test_3d.npy", X_test_3d_scaled)

np.save("X_train_combined.npy", X_train_combined)
np.save("X_valid_combined.npy", X_valid_combined)
np.save("X_test_combined.npy", X_test_combined)

np.save("y_train.npy", y_train)
np.save("y_valid.npy", y_valid)
np.save("y_test.npy", y_test)

print("Feature generation complete and saved!")
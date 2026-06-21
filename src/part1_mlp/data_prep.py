"""
=============================================================================
SmartEnergy AI — Partie 1 : MLP
Fichier  : src/part1_mlp/data_prep.py
Rôle     : Chargement, nettoyage, encodage, séparation, normalisation et
            conversion en tenseurs PyTorch du dataset grid_stability.csv.
=============================================================================
"""

import os
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------------------------
# Chemin du fichier CSV relatif à l'emplacement de ce script
# ---------------------------------------------------------------------------
_CSV_PATH = os.path.join(os.path.dirname(__file__), "../../data/raw/grid_stability.csv")


def load_and_prep_data(csv_path: str = _CSV_PATH):
    """
    Charge et prépare le dataset grid_stability pour l'entraînement d'un MLP.

    Étapes réalisées :
        1. Chargement du CSV avec pandas.
        2. Nettoyage : suppression de 'stab' (fuite de données) et isolation de 'stabf' (cible).
        3. Encodage de 'stabf' en entiers (0 / 1) via LabelEncoder.
        4. Séparation Train 70 % / Val 15 % / Test 15 % (random_state=42).
        5. Normalisation par StandardScaler fitté uniquement sur le train.
        6. Conversion en tenseurs PyTorch de type float32.

    Args:
        csv_path (str): Chemin vers le fichier grid_stability.csv.

    Returns:
        tuple: (X_train_t, y_train_t, X_val_t, y_val_t, X_test_t, y_test_t)
               Chaque tenseur de features a la forme  (n_samples, n_features).
               Chaque tenseur cible    a la forme  (n_samples, 1).
    """

    # -------------------------------------------------------------------------
    # Étape 1 — Chargement
    # -------------------------------------------------------------------------
    df = pd.read_csv(csv_path)
    print(f"[1] Dataset chargé : {df.shape[0]} lignes × {df.shape[1]} colonnes")

    # -------------------------------------------------------------------------
    # Étape 2 — Nettoyage
    #   - 'stab'  → variable de régression continue : supprimée (fuite de données)
    #   - 'stabf' → variable cible de classification : isolée dans y
    # -------------------------------------------------------------------------
    # Isoler la cible AVANT de supprimer les colonnes
    y_raw = df["stabf"].copy()

    # Supprimer à la fois la cible et la variable de régression associée
    X = df.drop(columns=["stab", "stabf"])
    print(f"[2] Features retenues : {list(X.columns)}")

    # -------------------------------------------------------------------------
    # Étape 3 — Encodage de la cible
    #   LabelEncoder transforme {'stable', 'unstable'} → {0, 1}
    # -------------------------------------------------------------------------
    le = LabelEncoder()
    y = le.fit_transform(y_raw)          # numpy array d'entiers
    print(f"[3] Classes encodées : {dict(zip(le.classes_, le.transform(le.classes_)))}")

    # -------------------------------------------------------------------------
    # Étape 4 — Séparation Train / Val / Test
    #   70 % train | 15 % val | 15 % test
    # -------------------------------------------------------------------------
    # Première coupe : 70 % train — 30 % temp
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    # Deuxième coupe : 50 % val — 50 % test (soit 15 % / 15 % du total)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )
    print(
        f"[4] Répartition — Train : {len(X_train)} | "
        f"Val : {len(X_val)} | Test : {len(X_test)}"
    )

    # -------------------------------------------------------------------------
    # Étape 5 — Normalisation (StandardScaler)
    #   IMPORTANT : fit uniquement sur X_train pour éviter toute fuite de données
    # -------------------------------------------------------------------------
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)   # fit + transform
    X_val_scaled   = scaler.transform(X_val)          # transform uniquement
    X_test_scaled  = scaler.transform(X_test)         # transform uniquement
    print("[5] Normalisation appliquée (fit sur train uniquement)")

    # -------------------------------------------------------------------------
    # Étape 6 — Conversion en tenseurs PyTorch (float32)
    #   Les tenseurs cibles sont mis en forme (batch_size, 1) via unsqueeze(1)
    # -------------------------------------------------------------------------
    X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
    X_val_t   = torch.tensor(X_val_scaled,   dtype=torch.float32)
    X_test_t  = torch.tensor(X_test_scaled,  dtype=torch.float32)

    y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    y_val_t   = torch.tensor(y_val,   dtype=torch.float32).unsqueeze(1)
    y_test_t  = torch.tensor(y_test,  dtype=torch.float32).unsqueeze(1)

    print("[6] Conversion en tenseurs PyTorch effectuée")

    return X_train_t, y_train_t, X_val_t, y_val_t, X_test_t, y_test_t


# =============================================================================
# Bloc de validation — exécuté uniquement en tant que script principal
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("  SmartEnergy AI — Validation de la préparation des données")
    print("=" * 60)

    X_train_t, y_train_t, X_val_t, y_val_t, X_test_t, y_test_t = load_and_prep_data()

    print("\n" + "-" * 60)
    print("  Dimensions et types des tenseurs finaux")
    print("-" * 60)

    tensors = {
        "X_train": X_train_t,
        "y_train": y_train_t,
        "X_val  ": X_val_t,
        "y_val  ": y_val_t,
        "X_test ": X_test_t,
        "y_test ": y_test_t,
    }

    for name, tensor in tensors.items():
        print(f"  {name} | shape : {str(tensor.shape):<20} | dtype : {tensor.dtype}")

    print("-" * 60)
    print("  [OK] Preparation des donnees validee avec succes !")
    print("=" * 60)

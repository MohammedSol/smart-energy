"""
=============================================================================
SmartEnergy AI — Partie 1 : MLP
Fichier  : src/part1_mlp/evaluate.py
Role     : Evaluation finale du meilleur modele MLP sur le jeu de test.
           Calcul des metriques de classification et generation de la
           matrice de confusion.
=============================================================================
"""

import os
import sys

import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# ---------------------------------------------------------------------------
# Imports locaux
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(__file__))
from data_prep import load_and_prep_data
from model import SmartEnergyMLP

# ---------------------------------------------------------------------------
# Chemins
# ---------------------------------------------------------------------------
_BASE_DIR    = os.path.join(os.path.dirname(__file__), "../..")
_MODEL_PATH  = os.path.join(_BASE_DIR, "src/part1_mlp/best_model.pth")
_CM_PATH     = os.path.join(_BASE_DIR, "notebooks/confusion_matrix_mlp.png")


# =============================================================================
# Chargement du modele
# =============================================================================

def load_model(model_path: str = _MODEL_PATH,
               input_dim: int = 12,
               hidden1: int = 64,
               hidden2: int = 32) -> nn.Module:
    """
    Instancie SmartEnergyMLP et charge les poids sauvegardes.

    Args:
        model_path (str): Chemin vers le fichier .pth.
        input_dim  (int): Nombre de features (defaut : 12).
        hidden1    (int): Neurones couche cachee 1 (defaut : 64).
        hidden2    (int): Neurones couche cachee 2 (defaut : 32).

    Returns:
        nn.Module: Le modele charge et en mode evaluation.
    """
    model = SmartEnergyMLP(input_dim=input_dim, hidden1=hidden1, hidden2=hidden2)
    state_dict = torch.load(model_path, map_location=torch.device("cpu"),
                            weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"  Modele charge depuis : {model_path}")
    return model


# =============================================================================
# Prediction sur le jeu de test
# =============================================================================

def predict(model: nn.Module,
            X_test: torch.Tensor,
            threshold: float = 0.5):
    """
    Effectue les predictions sur X_test.

    Pipeline :
        logits -> Sigmoid -> probabilites -> seuil -> classes binaires (0 / 1)

    Args:
        model     (nn.Module)  : Modele en mode eval.
        X_test    (Tensor)     : Features du jeu de test.
        threshold (float)      : Seuil de classification (defaut : 0.5).

    Returns:
        tuple: (y_proba, y_pred)
            - y_proba (np.ndarray) : Probabilites de la classe positive.
            - y_pred  (np.ndarray) : Classes predites (0 ou 1).
    """
    sigmoid = nn.Sigmoid()

    with torch.no_grad():
        logits  = model(X_test)            # Forward pass
        y_proba = sigmoid(logits)          # Probabilites [0, 1]
        y_pred  = (y_proba >= threshold).float()

    # Conversion en tableaux numpy 1D pour sklearn
    y_proba_np = y_proba.cpu().numpy().flatten()
    y_pred_np  = y_pred.cpu().numpy().flatten().astype(int)

    return y_proba_np, y_pred_np


# =============================================================================
# Calcul et affichage des metriques
# =============================================================================

def compute_and_print_metrics(y_true: np.ndarray,
                               y_pred: np.ndarray) -> dict:
    """
    Calcule Accuracy, Precision, Recall et F1-score et les affiche proprement.

    Args:
        y_true (np.ndarray): Labels reels.
        y_pred (np.ndarray): Labels predits.

    Returns:
        dict: Dictionnaire des metriques calculees.
    """
    metrics = {
        "Accuracy" : accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall"   : recall_score(y_true, y_pred, zero_division=0),
        "F1-score" : f1_score(y_true, y_pred, zero_division=0),
    }

    print("\n" + "-" * 50)
    print("  Metriques de classification — Jeu de Test")
    print("-" * 50)
    for name, value in metrics.items():
        bar_len = int(value * 30)
        bar     = "#" * bar_len + "-" * (30 - bar_len)
        print(f"  {name:<12} : {value:.4f}  [{bar}]")
    print("-" * 50)

    return metrics


# =============================================================================
# Matrice de confusion
# =============================================================================

def plot_confusion_matrix(y_true: np.ndarray,
                           y_pred: np.ndarray,
                           save_path: str = _CM_PATH) -> None:
    """
    Dessine et sauvegarde la matrice de confusion avec seaborn.

    Args:
        y_true    (np.ndarray): Labels reels.
        y_pred    (np.ndarray): Labels predits.
        save_path (str)       : Chemin de sauvegarde du PNG.
    """
    cm     = confusion_matrix(y_true, y_pred)
    labels = ["Stable", "Instable"]

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor("#1A1A2E")
    ax.set_facecolor("#16213E")

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        linewidths=0.8,
        linecolor="#2A2A4A",
        ax=ax,
        annot_kws={"size": 16, "weight": "bold", "color": "white"},
    )

    # Titres et labels
    ax.set_title(
        "Matrice de Confusion — MLP (SmartEnergy AI)",
        color="white",
        fontsize=13,
        fontweight="bold",
        pad=18,
    )
    ax.set_xlabel("Classe predite",  color="#AAAAAA", fontsize=11, labelpad=10)
    ax.set_ylabel("Classe reelle",   color="#AAAAAA", fontsize=11, labelpad=10)
    ax.tick_params(colors="#CCCCCC", labelsize=11)

    # Colorbar
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(colors="#AAAAAA")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\n  Matrice de confusion sauvegardee : {save_path}")
    plt.close()


# =============================================================================
# Point d'entree principal
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  SmartEnergy AI — Phase 4 : Evaluation finale MLP")
    print("=" * 60)

    # --- 1. Chargement des donnees (on recupere uniquement le jeu de test) ---
    print("\n  Chargement des donnees...")
    (X_train_t, y_train_t,
     X_val_t,   y_val_t,
     X_test_t,  y_test_t) = load_and_prep_data()

    print(f"  Jeu de test : {X_test_t.shape[0]} exemples | {X_test_t.shape[1]} features")

    # --- 2. Chargement du modele ---
    print("\n  Chargement du meilleur modele...")
    model = load_model(_MODEL_PATH)

    # --- 3. Predictions ---
    print("\n  Inference en cours...")
    y_proba, y_pred = predict(model, X_test_t, threshold=0.5)

    # Cibles reelles en numpy 1D
    y_true = y_test_t.cpu().numpy().flatten().astype(int)

    print(f"  Exemples evalues : {len(y_true)}")
    print(f"  Distribution predite — Stable : {(y_pred == 0).sum()} | "
          f"Instable : {(y_pred == 1).sum()}")

    # --- 4. Metriques ---
    metrics = compute_and_print_metrics(y_true, y_pred)

    # --- 5. Matrice de confusion ---
    plot_confusion_matrix(y_true, y_pred, save_path=_CM_PATH)

    print("\n" + "=" * 60)
    print("  Evaluation terminee. Fichier produit :")
    print(f"    - Matrice de confusion : notebooks/confusion_matrix_mlp.png")
    print("=" * 60)

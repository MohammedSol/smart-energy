"""
=============================================================================
SmartEnergy AI — Partie 1 : MLP
Fichier  : src/part1_mlp/train.py
Role     : Boucle d'entrainement, comparaison de 3 strategies d'initialisation
           des poids, et visualisation des courbes de validation loss.
=============================================================================
"""

import os
import sys

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")          # Backend sans affichage (compatible serveur/CI)
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Imports locaux (data_prep et model sont dans le meme dossier)
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(__file__))
from data_prep import load_and_prep_data
from model import SmartEnergyMLP

# Chemin de sauvegarde du meilleur modele et du graphique
_BASE_DIR    = os.path.join(os.path.dirname(__file__), "../..")
_MODEL_PATH  = os.path.join(_BASE_DIR, "src/part1_mlp/best_model.pth")
_PLOT_PATH   = os.path.join(_BASE_DIR, "notebooks/init_comparison.png")


# =============================================================================
# Gestion du Device
# =============================================================================

def get_device() -> torch.device:
    """
    Detecte le meilleur device disponible dans l'ordre : CUDA > MPS > CPU.

    Returns:
        torch.device: Le device a utiliser pour les tenseurs et le modele.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"  Device utilise : {device}")
    return device


# =============================================================================
# Fonctions d'initialisation des poids
# =============================================================================

def init_gaussian(module: nn.Module) -> None:
    """
    Initialisation gaussienne (normale) des poids.
    Biais mis a zero.
    Appliquee via model.apply(init_gaussian).
    """
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.01)
        nn.init.zeros_(module.bias)


def init_constant(module: nn.Module) -> None:
    """
    Initialisation constante des poids a 0.1.
    Biais mis a zero.
    Appliquee via model.apply(init_constant).
    """
    if isinstance(module, nn.Linear):
        nn.init.constant_(module.weight, val=0.1)
        nn.init.zeros_(module.bias)


def init_xavier(module: nn.Module) -> None:
    """
    Initialisation Xavier uniforme des poids (recommandee pour ReLU/Tanh).
    Biais mis a zero.
    Appliquee via model.apply(init_xavier).
    """
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        nn.init.zeros_(module.bias)


# =============================================================================
# Boucle d'entrainement
# =============================================================================

def train_model(
    model:      nn.Module,
    X_train:    torch.Tensor,
    y_train:    torch.Tensor,
    X_val:      torch.Tensor,
    y_val:      torch.Tensor,
    init_func,
    init_name:  str,
    epochs:     int = 100,
) -> dict:
    """
    Entraine un SmartEnergyMLP avec la strategie d'initialisation donnee.

    Etapes par epoch :
        1. Forward pass sur le train.
        2. Calcul de la BCEWithLogitsLoss.
        3. Backward + step de l'optimiseur Adam.
        4. Calcul de la loss de validation (sans gradient).
        5. Sauvegarde du meilleur modele (val_loss minimale).

    Args:
        model      (nn.Module)    : Instance de SmartEnergyMLP.
        X_train    (Tensor)       : Features d'entrainement.
        y_train    (Tensor)       : Cibles d'entrainement.
        X_val      (Tensor)       : Features de validation.
        y_val      (Tensor)       : Cibles de validation.
        init_func  (callable)     : Fonction d'initialisation des poids.
        init_name  (str)          : Nom de la strategie (pour les logs).
        epochs     (int)          : Nombre d'epochs (defaut : 100).

    Returns:
        dict: {
            "train_losses": list[float],
            "val_losses"  : list[float],
        }
    """
    # --- Initialisation des poids ---
    model.apply(init_func)

    # --- Critere et optimiseur ---
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    train_losses = []
    val_losses   = []
    best_val_loss = float("inf")

    print(f"\n  [{init_name}] Debut de l'entrainement ({epochs} epochs)...")

    for epoch in range(1, epochs + 1):

        # ---- Phase d'entrainement ----------------------------------------
        model.train()
        optimizer.zero_grad()

        logits_train = model(X_train)                 # Forward pass
        loss_train   = criterion(logits_train, y_train)

        loss_train.backward()                          # Retropropagation
        optimizer.step()                               # Mise a jour des poids

        # ---- Phase de validation -----------------------------------------
        model.eval()
        with torch.no_grad():
            logits_val = model(X_val)
            loss_val   = criterion(logits_val, y_val)

        train_losses.append(loss_train.item())
        val_losses.append(loss_val.item())

        # ---- Sauvegarde du meilleur modele -------------------------------
        if loss_val.item() < best_val_loss:
            best_val_loss = loss_val.item()
            torch.save(model.state_dict(), _MODEL_PATH)

        # ---- Log tous les 10 epochs --------------------------------------
        if epoch % 10 == 0 or epoch == 1:
            print(
                f"    Epoch [{epoch:>3}/{epochs}] "
                f"| Train Loss : {loss_train.item():.4f} "
                f"| Val Loss : {loss_val.item():.4f}"
            )

    print(
        f"  [{init_name}] Termine — Meilleure Val Loss : {best_val_loss:.4f} "
        f"(modele sauvegarde dans best_model.pth)"
    )

    return {"train_losses": train_losses, "val_losses": val_losses}


# =============================================================================
# Visualisation — Comparaison des 3 courbes de validation loss
# =============================================================================

def plot_val_losses(histories: dict, save_path: str = _PLOT_PATH) -> None:
    """
    Trace et sauvegarde la comparaison des val_loss pour chaque initialisation.

    Args:
        histories (dict): {init_name: {"train_losses": [...], "val_losses": [...]}}.
        save_path (str) : Chemin de sauvegarde du fichier PNG.
    """
    # Palette de couleurs distinctes
    colors = ["#E63946", "#2A9D8F", "#E9C46A"]

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("#1A1A2E")
    ax.set_facecolor("#16213E")

    for (name, history), color in zip(histories.items(), colors):
        ax.plot(
            history["val_losses"],
            label=f"Val Loss — {name}",
            color=color,
            linewidth=2,
            alpha=0.9,
        )

    # Mise en forme
    ax.set_title(
        "Comparaison des Validation Losses\nselon la strategie d'initialisation",
        color="white",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    ax.set_xlabel("Epoch", color="#AAAAAA", fontsize=11)
    ax.set_ylabel("BCEWithLogitsLoss", color="#AAAAAA", fontsize=11)
    ax.tick_params(colors="#AAAAAA")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444444")

    legend = ax.legend(
        facecolor="#0F3460",
        edgecolor="#444444",
        labelcolor="white",
        fontsize=10,
    )

    ax.grid(True, color="#2A2A4A", linestyle="--", linewidth=0.6, alpha=0.7)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\n  Graphique sauvegarde : {save_path}")
    plt.close()


# =============================================================================
# Point d'entree principal
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  SmartEnergy AI — Phase 3 : Entrainement MLP")
    print("=" * 60)

    # --- 1. Detection du device -------------------------------------------
    device = get_device()

    # --- 2. Chargement et envoi des donnees sur le device -----------------
    print("\n  Chargement des donnees...")
    X_train, y_train, X_val, y_val, X_test, y_test = load_and_prep_data()

    X_train, y_train = X_train.to(device), y_train.to(device)
    X_val,   y_val   = X_val.to(device),   y_val.to(device)
    X_test,  y_test  = X_test.to(device),  y_test.to(device)

    print(
        f"  Train : {X_train.shape} | Val : {X_val.shape} | Test : {X_test.shape}"
    )

    # --- 3. Definition des 3 strategies d'initialisation ------------------
    init_strategies = {
        "Gaussienne" : init_gaussian,
        "Constante"  : init_constant,
        "Xavier"     : init_xavier,
    }

    # --- 4. Entrainement d'une instance par strategie ---------------------
    histories = {}

    for init_name, init_func in init_strategies.items():
        model = SmartEnergyMLP(input_dim=12, hidden1=64, hidden2=32).to(device)

        history = train_model(
            model     = model,
            X_train   = X_train,
            y_train   = y_train,
            X_val     = X_val,
            y_val     = y_val,
            init_func = init_func,
            init_name = init_name,
            epochs    = 100,
        )
        histories[init_name] = history

    # --- 5. Visualisation et sauvegarde du graphique ----------------------
    plot_val_losses(histories, save_path=_PLOT_PATH)

    print("\n" + "=" * 60)
    print("  Entrainement termine. Fichiers produits :")
    print(f"    - Meilleur modele : src/part1_mlp/best_model.pth")
    print(f"    - Graphique       : notebooks/init_comparison.png")
    print("=" * 60)

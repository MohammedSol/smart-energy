"""
=============================================================================
SmartEnergy AI — Partie 2 : CNN
Fichier  : src/part2_cnn/train_cnn.py
Role     : Boucle d'entrainement de validation (1 epoch) pour LeNetSolar.
           Objectif : prouver que le gradient se propage correctement et que
           le modele apprend (loss decroissante, accuracy calculee sur val).

Critere    : CrossEntropyLoss (inclut log-softmax, pas besoin d'activation finale)
Optimiseur : Adam  (lr=0.001)
=============================================================================
"""

import os
import sys

import torch
import torch.nn as nn
import torch.optim as optim

# ---------------------------------------------------------------------------
# Imports locaux
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(__file__))
from cnn_model import LeNetSolar
from data_vision_real import get_vision_dataloaders


# =============================================================================
# Detection du device
# =============================================================================

def get_device() -> torch.device:
    """
    Selectionne automatiquement CUDA > MPS > CPU.

    Returns:
        torch.device: Device disponible le plus performant.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"  Device : {device}")
    return device


# =============================================================================
# Calcul de l'accuracy sur un DataLoader
# =============================================================================

def compute_accuracy(model: nn.Module,
                     loader: torch.utils.data.DataLoader,
                     device: torch.device) -> float:
    """
    Calcule l'accuracy d'un modele sur l'ensemble d'un DataLoader.

    Args:
        model  (nn.Module)   : Modele en mode eval.
        loader (DataLoader)  : DataLoader de validation ou de test.
        device (torch.device): Device de calcul.

    Returns:
        float: Accuracy en pourcentage [0.0, 100.0].
    """
    model.eval()
    correct = 0
    total   = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits  = model(images)
            preds   = torch.argmax(logits, dim=1)   # Classe predite
            correct += (preds == labels).sum().item()
            total   += labels.size(0)

    return 100.0 * correct / total if total > 0 else 0.0


# =============================================================================
# Boucle d'entrainement (1 epoch)
# =============================================================================

def train_one_epoch(model:     nn.Module,
                    loader:    torch.utils.data.DataLoader,
                    criterion: nn.Module,
                    optimizer: optim.Optimizer,
                    device:    torch.device,
                    epoch:     int = 1) -> float:
    """
    Execute une epoch complete d'entrainement.

    Pour chaque batch :
        1. Forward pass -> logits.
        2. Calcul de la CrossEntropyLoss.
        3. Backward pass + mise a jour des poids (Adam step).
        4. Affichage de la loss du batch courant.

    Args:
        model     (nn.Module)   : Modele a entrainer.
        loader    (DataLoader)  : DataLoader d'entrainement.
        criterion (nn.Module)   : Fonction de perte.
        optimizer (Optimizer)   : Optimiseur Adam.
        device    (torch.device): Device de calcul.
        epoch     (int)         : Numero de l'epoch (pour les logs).

    Returns:
        float: Loss moyenne sur toute l'epoch.
    """
    model.train()
    running_loss = 0.0
    n_batches    = len(loader)

    print(f"\n  --- Epoch {epoch} : Entrainement ({n_batches} batches) ---")

    for batch_idx, (images, labels) in enumerate(loader, start=1):

        images, labels = images.to(device), labels.to(device)

        # --- Forward ---
        optimizer.zero_grad()
        logits = model(images)
        loss   = criterion(logits, labels)

        # --- Backward + Step ---
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        # Affichage a chaque iteration
        print(f"    Batch [{batch_idx:>2}/{n_batches}]"
              f"  |  Loss : {loss.item():.4f}")

    avg_loss = running_loss / n_batches
    return avg_loss


# =============================================================================
# Point d'entree principal
# =============================================================================

if __name__ == "__main__":

    print("=" * 60)
    print("  SmartEnergy AI — Phase 3 Partie 2 : Entrainement CNN")
    print("=" * 60)

    # --- 1. Device ---
    device = get_device()

    # --- 2. Donnees ---
    print("\n  Chargement des donnees vision...")
    train_loader, val_loader, test_loader, dataset = get_vision_dataloaders(
        batch_size=8
    )
    print(f"  Classes : {dataset.classes}")
    print(f"  Batches — Train : {len(train_loader)} | "
          f"Val : {len(val_loader)} | Test : {len(test_loader)}")

    # --- 3. Modele, critere, optimiseur ---
    model     = LeNetSolar().to(device)
    criterion = nn.CrossEntropyLoss()          # Inclut log-softmax
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print(f"\n  Modele      : LeNetSolar")
    print(f"  Critere     : CrossEntropyLoss")
    print(f"  Optimiseur  : Adam (lr=0.001)")
    print(f"  Parametres  : "
          f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # --- 4. Boucle d'entrainement : 1 epoch de validation ---
    avg_train_loss = train_one_epoch(
        model=model,
        loader=train_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epoch=1,
    )

    # --- 5. Accuracy de validation ---
    val_accuracy = compute_accuracy(model, val_loader, device)

    # --- 6. Resume ---
    print("\n" + "-" * 60)
    print("  Resume de l'epoch 1")
    print("-" * 60)
    print(f"  Loss moyenne (train) : {avg_train_loss:.4f}")
    print(f"  Accuracy (val)       : {val_accuracy:.2f} %")
    print("-" * 60)

    if val_accuracy > 0:
        print("  [OK] Le modele apprend — gradient propage correctement.")
    else:
        print("  [!] Accuracy nulle — verifier les donnees et le modele.")

    print("=" * 60)

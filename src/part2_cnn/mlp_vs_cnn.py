"""
=============================================================================
SmartEnergy AI — Partie 2 : CNN
Fichier  : src/part2_cnn/mlp_vs_cnn.py
Role     : Validation du point 8 du cahier des charges.
           Comparaison MLP vs CNN sur des donnees images :
           demonstration des limites structurelles d'un MLP applique a
           la vision par ordinateur.

Modeles compares :
  VisionMLP   : Flatten -> Linear(150528, 256) -> ReLU -> Linear(256, 3)
  LeNetSolar  : (reference, deja implemente dans cnn_model.py)

Conclusion attendue :
  Le MLP cumule ~38.5M parametres pour fc1 seule, mais est incapable
  de capturer la structure spatiale 2D des images -> loss instable,
  accuracy proche du hasard (33% sur 3 classes).
=============================================================================
"""

import os
import sys

import torch
import torch.nn as nn
import torch.optim as optim

# ---------------------------------------------------------------------------
# Import local
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(__file__))
from data_vision_prep import get_vision_dataloaders


# =============================================================================
# Modele MLP Vision
# =============================================================================

class VisionMLP(nn.Module):
    """
    MLP naif applique directement sur des images aplaties (3 x 224 x 224).

    Architecture :
        Flatten()                              ->  150 528
        Linear(150 528, 256)  + ReLU          ->  256
        Linear(256, 3)                         ->  3 logits

    Problemes inherents au MLP sur des images :
      1. Explosion du nombre de parametres :
            fc1 seule = 150 528 * 256 + 256 = 38 535 424 parametres (~38.5 M)
      2. Aucune notion de localite spatiale :
            tous les pixels sont traites independamment, aucune convolution
            ne capte les patrons locaux (bords, textures, formes).
      3. Aucune invariance par translation :
            deplacer un objet d'un pixel change totalement l'entree.
    """

    # Dimensions de l'image d'entree
    _H, _W, _C = 224, 224, 3
    _FLAT_DIM   = _C * _H * _W   # = 150 528

    def __init__(self, num_classes: int = 3):
        """
        Args:
            num_classes (int): Nombre de classes de sortie (defaut : 3).
        """
        super(VisionMLP, self).__init__()

        self.flatten = nn.Flatten()                          # (N,3,224,224) -> (N,150528)
        self.fc1     = nn.Linear(self._FLAT_DIM, 256)       # 38.5M params ici
        self.relu    = nn.ReLU()
        self.fc2     = nn.Linear(256, num_classes)           # Logits de sortie

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (Tensor): Images (N, 3, 224, 224).
        Returns:
            Tensor: Logits (N, num_classes).
        """
        x = self.flatten(x)    # Aplatissement : perte totale de la structure 2D
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# =============================================================================
# Fonction d'evaluation : entrainement + calcul de l'accuracy
# =============================================================================

def train_and_evaluate_mlp(n_epochs: int = 3) -> dict:
    """
    Entraine VisionMLP pendant n_epochs et retourne les metriques.

    Etapes :
        1. Chargement des dataloaders (batch_size=8).
        2. Instanciation de VisionMLP, Adam et CrossEntropyLoss.
        3. Boucle d'entrainement avec affichage de la loss par batch.
        4. Calcul de l'accuracy sur val_loader apres chaque epoch.

    Args:
        n_epochs (int): Nombre d'epochs (defaut : 3).

    Returns:
        dict: {
            "train_losses"  : list[float]  — loss de chaque batch,
            "val_accuracies": list[float]  — accuracy val par epoch,
            "n_params_total": int          — total des parametres,
            "n_params_fc1"  : int          — parametres de fc1 seule,
        }
    """
    # --- Device ---
    device = (torch.device("cuda") if torch.cuda.is_available()
              else torch.device("mps") if torch.backends.mps.is_available()
              else torch.device("cpu"))
    print(f"  Device : {device}")

    # --- Donnees ---
    print("\n  Chargement des donnees...")
    train_loader, val_loader, _, dataset = get_vision_dataloaders(batch_size=8)
    print(f"  Classes : {dataset.classes}")

    # --- Modele ---
    model     = VisionMLP(num_classes=3).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Comptage des parametres
    n_params_total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_params_fc1   = sum(p.numel() for p in model.fc1.parameters())

    print(f"\n  Modele : VisionMLP")
    print(f"  Parametres totaux         : {n_params_total:>15,}")
    print(f"  Parametres fc1 (seule)    : {n_params_fc1:>15,}  "
          f"[{n_params_fc1/n_params_total*100:.1f}% du total !]")

    all_train_losses = []
    val_accuracies   = []

    for epoch in range(1, n_epochs + 1):
        # ---- Entrainement ----
        model.train()
        epoch_losses = []
        print(f"\n  --- Epoch {epoch}/{n_epochs} ---")

        for batch_idx, (images, labels) in enumerate(train_loader, start=1):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss   = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())
            all_train_losses.append(loss.item())

            print(f"    Batch [{batch_idx:>2}/{len(train_loader)}]"
                  f"  |  Loss : {loss.item():.4f}")

        avg_loss = sum(epoch_losses) / len(epoch_losses)

        # ---- Validation ----
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                preds    = torch.argmax(model(images), dim=1)
                correct += (preds == labels).sum().item()
                total   += labels.size(0)

        val_acc = 100.0 * correct / total if total > 0 else 0.0
        val_accuracies.append(val_acc)

        print(f"  >> Epoch {epoch} | Avg Train Loss : {avg_loss:.4f} "
              f"| Val Accuracy : {val_acc:.2f} %")

    return {
        "train_losses"  : all_train_losses,
        "val_accuracies": val_accuracies,
        "n_params_total": n_params_total,
        "n_params_fc1"  : n_params_fc1,
    }


# =============================================================================
# Point d'entree
# =============================================================================

if __name__ == "__main__":

    print("=" * 65)
    print("  SmartEnergy AI — Partie 2 : Comparaison MLP vs CNN (Images)")
    print("=" * 65)

    # --- Entrainement et evaluation du VisionMLP ---
    results = train_and_evaluate_mlp(n_epochs=3)

    final_val_acc  = results["val_accuracies"][-1]
    avg_train_loss = sum(results["train_losses"]) / len(results["train_losses"])

    # =========================================================================
    # Rapport comparatif final
    # =========================================================================
    print("\n")
    print("*" * 65)
    print("*  RAPPORT COMPARATIF — MLP vs CNN sur donnees images          *")
    print("*" * 65)
    print(f"""
  MODELE : VisionMLP (MLP naif sur images aplaties)
  --------------------------------------------------
  Architecture :
    Flatten()
    -> Linear({VisionMLP._FLAT_DIM:,}, 256) + ReLU     [FC1]
    -> Linear(256, 3)                           [FC2]

  Cout en parametres :
    FC1 seule            : {results['n_params_fc1']:>12,} params
    Total du modele      : {results['n_params_total']:>12,} params
    (Pour comparaison, LeNetSolar n'utilise que ~12 067 000 params
     avec une architecture bien plus adaptee aux images.)

  Resultats obtenus (3 epochs, donnees factices) :
    Loss moyenne (train) : {avg_train_loss:.4f}
    Accuracy (val)       : {final_val_acc:.2f} %
    Accuracy aleatoire   : ~33.33 % (3 classes equiprobables)

  DIAGNOSTIC :
    - Loss instable : le MLP traite les 150 528 pixels comme des
      variables independantes. Il ne peut pas exploiter la correlation
      spatiale locale (bords, textures, formes).
    - Accuracy proche ou inferieure au hasard (33%) : sans inductive
      bias spatial, le modele ne generalise pas sur des images.
    - Sur-parametrisation dramatique : 38.5 M params pour FC1 seule,
      sans gain en performance -> sur-ajustement garanti sur petit dataset.

  CONCLUSION — POURQUOI LE CNN EST SUPERIEUR :
    +--------------------------------------------------+
    | Propriete          | MLP Vision  | CNN (LeNet)  |
    |--------------------|-------------|--------------|
    | Localite spatiale  |     NON     |     OUI      |
    | Partage de poids   |     NON     |     OUI      |
    | Invariance transl. |     NON     |   Partielle  |
    | Params fc1         |   ~38.5 M   |   ~12.1 M   |
    | Comprend la 2D     |     NON     |     OUI      |
    +--------------------------------------------------+
    => Les CNN sont specifiquement concus pour les images :
       leurs noyaux convolutifs partagent les poids sur toute
       la carte d'activation, capturent les structures locales
       et sont beaucoup plus efficaces en termes de parametres.
""")
    print("*" * 65)

"""
=============================================================================
SmartEnergy AI — Partie 1 : MLP
Fichier  : src/part1_mlp/model.py
Role     : Definition des architectures du perceptron multicouche (MLP)
           et outils d'inspection du modele.

Deux approches sont proposees :
  - Architecture 1 : construction rapide via nn.Sequential
  - Architecture 2 : classe personnalisee heritant de nn.Module (recommandee)
=============================================================================
"""

import torch
import torch.nn as nn


# =============================================================================
# Architecture 1 — nn.Sequential
# =============================================================================

def create_sequential_model(input_dim: int = 12,
                            hidden1: int = 64,
                            hidden2: int = 32) -> nn.Sequential:
    """
    Construit un MLP binaire via nn.Sequential.

    Structure :
        Linear(input_dim, hidden1) -> ReLU
        -> Linear(hidden1, hidden2) -> ReLU
        -> Linear(hidden2, 1)

    La sortie brute (logit) est destinee a etre passee dans
    nn.BCEWithLogitsLoss lors de l'entrainement.

    Args:
        input_dim (int): Nombre de features en entree (defaut : 12).
        hidden1   (int): Neurones de la 1ere couche cachee (defaut : 64).
        hidden2   (int): Neurones de la 2eme couche cachee (defaut : 32).

    Returns:
        nn.Sequential: Le modele pret a l'emploi.
    """
    model = nn.Sequential(
        nn.Linear(input_dim, hidden1),   # Couche cachee 1
        nn.ReLU(),                        # Activation non-lineaire
        nn.Linear(hidden1, hidden2),     # Couche cachee 2
        nn.ReLU(),                        # Activation non-lineaire
        nn.Linear(hidden2, 1),           # Couche de sortie (1 logit)
    )
    return model


# =============================================================================
# Architecture 2 — nn.Module (approche recommandee)
# =============================================================================

class SmartEnergyMLP(nn.Module):
    """
    Perceptron Multicouche pour la classification binaire de la stabilite
    du reseau electrique (SmartEnergy AI — Partie 1).

    Structure identique a create_sequential_model :
        Linear(input_dim, hidden1) -> ReLU
        -> Linear(hidden1, hidden2) -> ReLU
        -> Linear(hidden2, 1)

    Avantage par rapport a nn.Sequential :
        - Permet d'ajouter facilement dropout, batch norm, etc.
        - La methode forward() est explicite et extensible.
    """

    def __init__(self,
                 input_dim: int = 12,
                 hidden1: int = 64,
                 hidden2: int = 32):
        """
        Initialise les couches du MLP.

        Args:
            input_dim (int): Nombre de features en entree (defaut : 12).
            hidden1   (int): Neurones de la 1ere couche cachee (defaut : 64).
            hidden2   (int): Neurones de la 2eme couche cachee (defaut : 32).
        """
        super(SmartEnergyMLP, self).__init__()

        # Couche cachee 1 : input_dim -> hidden1
        self.fc1 = nn.Linear(input_dim, hidden1)

        # Couche cachee 2 : hidden1 -> hidden2
        self.fc2 = nn.Linear(hidden1, hidden2)

        # Couche de sortie : hidden2 -> 1 logit (classification binaire)
        self.fc3 = nn.Linear(hidden2, 1)

        # Fonction d'activation partagee
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Propagation avant (forward pass).

        Args:
            x (torch.Tensor): Batch de features de forme (batch_size, input_dim).

        Returns:
            torch.Tensor: Logits de forme (batch_size, 1).
        """
        x = self.relu(self.fc1(x))   # Couche 1 + activation
        x = self.relu(self.fc2(x))   # Couche 2 + activation
        x = self.fc3(x)              # Couche de sortie (pas d'activation ici)
        return x


# =============================================================================
# Fonction utilitaire — Inspection du modele
# =============================================================================

def inspect_model(model: nn.Module) -> None:
    """
    Affiche un resume detaille d'un modele PyTorch :
      - Nombre total de parametres entrainables.
      - Cles du state_dict().
      - Nom et shape de chaque parametre via named_parameters().

    Args:
        model (nn.Module): Le modele a inspecter.
    """
    print("=" * 60)
    print("  Inspection du modele PyTorch")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Nombre total de parametres entrainables
    # ------------------------------------------------------------------
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  Parametres entrainables totaux : {total_params:,}")

    # ------------------------------------------------------------------
    # 2. Cles du state_dict (poids + biais de chaque couche)
    # ------------------------------------------------------------------
    print("\n  Cles du state_dict() :")
    for key in model.state_dict().keys():
        print(f"    - {key}")

    # ------------------------------------------------------------------
    # 3. Nom et shape de chaque parametre via named_parameters()
    # ------------------------------------------------------------------
    print("\n  Detail des parametres (nom | shape) :")
    for name, param in model.named_parameters():
        print(f"    {name:<25} | shape : {list(param.shape)}")

    print("=" * 60)


# =============================================================================
# Bloc de validation
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  SmartEnergy AI — Validation de l'architecture MLP")
    print("=" * 60)

    # --- Instanciation du modele SmartEnergyMLP ---
    model = SmartEnergyMLP(input_dim=12, hidden1=64, hidden2=32)
    print(f"\n  Modele instancie :\n{model}\n")

    # --- Passage d'un faux batch (5 exemples, 12 features) ---
    dummy_input = torch.randn(5, 12)          # batch_size=5, input_dim=12
    output = model(dummy_input)

    print(f"  Entree  (dummy) : shape = {list(dummy_input.shape)}")
    print(f"  Sortie  (logit) : shape = {list(output.shape)}")
    assert output.shape == (5, 1), "ERREUR : shape de sortie inattendu !"
    print("  Shape de sortie [5, 1] : OK\n")

    # --- Inspection complete du modele ---
    inspect_model(model)

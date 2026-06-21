"""
=============================================================================
SmartEnergy AI — Partie 2 : CNN
Fichier  : src/part2_cnn/cnn_model.py
Role     : Architecture LeNet adaptee a la classification d'images de
           panneaux solaires en 3 classes (Intact / Fissure / Poussiereux).

Architecture LeNetSolar (entree : 3 x 224 x 224) :

  Bloc convolutif 1 :
    conv1  : Conv2d(3,  16, kernel=5, stride=1, padding=2)  -> 16 x 224 x 224
    relu   : ReLU()
    pool1  : MaxPool2d(kernel=2, stride=2)                  -> 16 x 112 x 112

  Bloc convolutif 2 :
    conv2  : Conv2d(16, 32, kernel=5, stride=1, padding=2)  -> 32 x 112 x 112
    relu   : ReLU()
    pool2  : MaxPool2d(kernel=2, stride=2)                  -> 32 x  56 x  56

  Aplatissement : torch.flatten(x, 1)                       -> 32 * 56 * 56 = 100 352

  Couches denses :
    fc1    : Linear(100_352, 120)   + ReLU
    fc2    : Linear(120, 84)        + ReLU
    fc3    : Linear(84, 3)          (logits bruts — pas d'activation finale)

Note : le cahier des charges mentionnait 325656 pour fc1, ce qui correspond
       a la concatenation typographique de « 32 56 56 » = 32×56×56 = 100 352.
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LeNetSolar(nn.Module):
    """
    Architecture CNN inspiree de LeNet-5, adaptee a la classification
    d'images 3x224x224 en 3 categories de panneaux solaires.

    Attributes:
        conv1 (Conv2d) : Premiere couche convolutive.
        conv2 (Conv2d) : Deuxieme couche convolutive.
        pool  (MaxPool2d): Couche de max pooling partagee (stride=2, kernel=2).
        fc1   (Linear) : Premiere couche dense (100352 -> 120).
        fc2   (Linear) : Deuxieme couche dense (120 -> 84).
        fc3   (Linear) : Couche de sortie (84 -> 3 classes).
    """

    # Dimension de la feature map apres les deux blocs conv+pool
    # Input: 3x32x32 -> pool1: 16x16x16 -> pool2: 32x8x8
    _FLAT_DIM = 32 * 8 * 8   # = 2048

    def __init__(self, num_classes=10):
        super(LeNetSolar, self).__init__()

        # -------------------------------------------------------------------
        # Bloc convolutif 1
        # padding=2 conserve les dimensions spatiales avec kernel=5
        # -------------------------------------------------------------------
        self.conv1 = nn.Conv2d(in_channels=3,  out_channels=16,
                               kernel_size=5, stride=1, padding=2)

        # -------------------------------------------------------------------
        # Bloc convolutif 2
        # -------------------------------------------------------------------
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32,
                               kernel_size=5, stride=1, padding=2)

        # Max Pooling partage entre les deux blocs
        self.pool  = nn.MaxPool2d(kernel_size=2, stride=2)

        # -------------------------------------------------------------------
        # Couches denses
        # -------------------------------------------------------------------
        self.fc1 = nn.Linear(self._FLAT_DIM, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)       # num_classes classes de sortie (logits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Propagation avant (forward pass).

        Args:
            x (Tensor): Batch d'images de forme (N, 3, 224, 224).

        Returns:
            Tensor: Logits de forme (N, 3). A utiliser avec CrossEntropyLoss.
        """
        # --- Bloc 1 : conv -> ReLU -> MaxPool ---
        x = self.pool(F.relu(self.conv1(x)))    # (N, 16, 112, 112)

        # --- Bloc 2 : conv -> ReLU -> MaxPool ---
        x = self.pool(F.relu(self.conv2(x)))    # (N, 32,  56,  56)

        # --- Aplatissement ---
        x = torch.flatten(x, 1)                 # (N, 100352)

        # --- Couches denses avec ReLU (sauf la derniere) ---
        x = F.relu(self.fc1(x))                 # (N, 120)
        x = F.relu(self.fc2(x))                 # (N, 84)
        x = self.fc3(x)                         # (N, 3)  — logits bruts

        return x


# =============================================================================
# Validation de l'architecture
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  SmartEnergy AI — Validation de LeNetSolar")
    print("=" * 60)

    model = LeNetSolar()
    print(f"\n  Architecture :\n{model}")
    print(f"\n  Parametres totaux : "
          f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # Batch fictif : 2 images RGB 32x32
    dummy = torch.randn(2, 3, 32, 32)
    output = model(dummy)

    print(f"\n  Entree  : {list(dummy.shape)}")
    print(f"  Sortie  : {list(output.shape)}")

    assert output.shape == (2, 10), \
        f"Shape inattendu : {output.shape} (attendu : [2, 10])"

    print("\n  Shape de sortie [2, 10] : OK")
    print("=" * 60)

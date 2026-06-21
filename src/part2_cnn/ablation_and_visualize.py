"""
=============================================================================
SmartEnergy AI — Partie 2 : CNN
Fichier  : src/part2_cnn/ablation_and_visualize.py
Role     : Etude d'ablation architecturale (4 configurations) et
           visualisation des Feature Maps de la premiere couche convolutive.

Sorties generees :
  - notebooks/ablation_study.png   : Courbes de loss comparees
  - notebooks/feature_maps.png     : Grille des 4 premieres feature maps
=============================================================================
"""

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ---------------------------------------------------------------------------
# Imports locaux
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(__file__))
from data_vision_prep import get_vision_dataloaders

# ---------------------------------------------------------------------------
# Chemins de sauvegarde
# ---------------------------------------------------------------------------
_BASE_DIR     = os.path.normpath(os.path.join(os.path.dirname(__file__), "../.."))
_ABLATION_PNG = os.path.join(_BASE_DIR, "notebooks", "ablation_study.png")
_FEATMAP_PNG  = os.path.join(_BASE_DIR, "notebooks", "feature_maps.png")


# =============================================================================
# Modele dynamique : LeNetAblation
# =============================================================================

class LeNetAblation(nn.Module):
    """
    Architecture CNN configurable pour etude d'ablation.

    Parametres variant selon la configuration :
      - padding_val  : padding de conv1 (0 ou 2).
      - stride_val   : stride de conv1 (1 ou 2).
      - use_1x1      : ajoute une conv 1x1 apres pool2 si True.

    Stabilisation spatiale :
      nn.AdaptiveAvgPool2d((7, 7)) garantit une sortie 32x7x7 quelle que
      soit la configuration, ce qui rend fc1 independant des hyper-parametres.

    fc1 : Linear(32 * 7 * 7 = 1568, 120)
    """

    _FLAT_DIM = 32 * 7 * 7   # = 1568, stable grace a AdaptiveAvgPool2d

    def __init__(self,
                 padding_val: int  = 2,
                 stride_val:  int  = 1,
                 use_1x1:     bool = False,
                 num_classes:  int  = 3):
        """
        Args:
            padding_val (int)  : Zero-padding de conv1 (defaut : 2).
            stride_val  (int)  : Stride de conv1 (defaut : 1).
            use_1x1     (bool) : Active la conv 1x1 apres pool2 (defaut : False).
            num_classes (int)  : Nombre de classes de sortie (defaut : 3).
        """
        super(LeNetAblation, self).__init__()

        self.use_1x1 = use_1x1

        # --- Bloc 1 ---
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16,
                               kernel_size=5,
                               stride=stride_val,
                               padding=padding_val)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # --- Bloc 2 ---
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32,
                               kernel_size=5, stride=1, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # --- Conv 1x1 optionnelle (reduction de complexite / compression) ---
        self.conv_1x1 = nn.Conv2d(in_channels=32, out_channels=32,
                                  kernel_size=1) if use_1x1 else None

        # --- Pooling adaptatif : stabilise la sortie a (32, 7, 7) ---
        self.adaptive_pool = nn.AdaptiveAvgPool2d((7, 7))

        # --- Couches denses ---
        self.fc1 = nn.Linear(self._FLAT_DIM, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Propagation avant.

        Args:
            x (Tensor): Images de forme (N, 3, H, W).

        Returns:
            Tensor: Logits de forme (N, num_classes).
        """
        # Bloc 1
        x = self.pool1(F.relu(self.conv1(x)))

        # Bloc 2
        x = self.pool2(F.relu(self.conv2(x)))

        # Conv 1x1 optionnelle
        if self.use_1x1 and self.conv_1x1 is not None:
            x = F.relu(self.conv_1x1(x))

        # Stabilisation spatiale -> (N, 32, 7, 7)
        x = self.adaptive_pool(x)

        # Aplatissement et couches denses
        x = torch.flatten(x, 1)        # (N, 1568)
        x = F.relu(self.fc1(x))        # (N, 120)
        x = F.relu(self.fc2(x))        # (N, 84)
        x = self.fc3(x)                # (N, 3)  logits bruts
        return x


# =============================================================================
# Boucle d'entrainement generique (N epochs)
# =============================================================================

def _train_epochs(model:       nn.Module,
                  train_loader: torch.utils.data.DataLoader,
                  n_epochs:    int,
                  device:      torch.device,
                  config_name: str) -> list:
    """
    Entraine un modele pendant n_epochs et retourne l'historique
    des losses par batch (liste de floats).

    Args:
        model        : Modele a entrainer.
        train_loader : DataLoader d'entrainement.
        n_epochs     : Nombre d'epochs.
        device       : Device de calcul.
        config_name  : Nom de la configuration (pour les logs).

    Returns:
        list[float]: Loss a chaque batch, toutes epochs confondues.
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    model.train()

    all_losses = []

    for epoch in range(1, n_epochs + 1):
        epoch_losses = []
        for batch_idx, (images, labels) in enumerate(train_loader, start=1):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss   = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())
            all_losses.append(loss.item())

        avg = sum(epoch_losses) / len(epoch_losses)
        print(f"    [{config_name}] Epoch {epoch}/{n_epochs} "
              f"| Avg Loss : {avg:.4f}")

    return all_losses


# =============================================================================
# Etude d'ablation — 4 configurations
# =============================================================================

def run_ablation_experiments() -> None:
    """
    Enraine 4 variantes de LeNetAblation sur 2 epochs chacune et
    genere un graphique comparatif des courbes de loss.

    Configurations :
        "Base"          : padding=2, stride=1, conv_1x1=False
        "No Padding"    : padding=0, stride=1, conv_1x1=False
        "Stride 2"      : padding=2, stride=2, conv_1x1=False
        "Avec Conv 1x1" : padding=2, stride=1, conv_1x1=True
    """
    print("\n" + "=" * 60)
    print("  Etude d'ablation — 4 configurations (2 epochs chacune)")
    print("=" * 60)

    # --- Device ---
    device = (torch.device("cuda") if torch.cuda.is_available()
              else torch.device("mps") if torch.backends.mps.is_available()
              else torch.device("cpu"))
    print(f"  Device : {device}")

    # --- Donnees ---
    print("\n  Chargement des donnees...")
    train_loader, val_loader, test_loader, dataset = get_vision_dataloaders(
        batch_size=8
    )

    # --- Configurations d'ablation ---
    configs = {
        "Base"          : dict(padding_val=2, stride_val=1, use_1x1=False),
        "No Padding"    : dict(padding_val=0, stride_val=1, use_1x1=False),
        "Stride 2"      : dict(padding_val=2, stride_val=2, use_1x1=False),
        "Avec Conv 1x1" : dict(padding_val=2, stride_val=1, use_1x1=True),
    }

    # Palette de couleurs
    colors = ["#E63946", "#2A9D8F", "#E9C46A", "#A8DADC"]
    histories = {}

    for (name, cfg), color in zip(configs.items(), colors):
        print(f"\n  -- Configuration : {name} --")
        params_str = ", ".join(f"{k}={v}" for k, v in cfg.items())
        print(f"     Params : {params_str}")

        model = LeNetAblation(**cfg).to(device)
        losses = _train_epochs(model, train_loader,
                               n_epochs=2, device=device, config_name=name)
        histories[name] = {"losses": losses, "color": color}

    # --- Graphique ---
    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor("#1A1A2E")
    ax.set_facecolor("#16213E")

    for name, hist in histories.items():
        ax.plot(hist["losses"],
                label=name,
                color=hist["color"],
                linewidth=2,
                alpha=0.9)

    # Separateur entre epoch 1 et epoch 2
    ep1_end = len(train_loader)
    ax.axvline(x=ep1_end - 0.5,
               color="white", linestyle="--", linewidth=1, alpha=0.4,
               label="Fin Epoch 1")

    ax.set_title("Ablation Study — Comparaison des Loss (2 epochs)",
                 color="white", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Batch (toutes epochs)", color="#AAAAAA", fontsize=11)
    ax.set_ylabel("CrossEntropyLoss",      color="#AAAAAA", fontsize=11)
    ax.tick_params(colors="#AAAAAA")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444444")

    ax.legend(facecolor="#0F3460", edgecolor="#444444",
              labelcolor="white", fontsize=10)
    ax.grid(True, color="#2A2A4A", linestyle="--", linewidth=0.6, alpha=0.7)

    plt.tight_layout()
    os.makedirs(os.path.dirname(_ABLATION_PNG), exist_ok=True)
    plt.savefig(_ABLATION_PNG, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  Graphique sauvegarde : {_ABLATION_PNG}")


# =============================================================================
# Visualisation des Feature Maps (conv1)
# =============================================================================

def visualize_feature_maps() -> None:
    """
    Extrait et visualise les 4 premieres feature maps produites par conv1
    sur la premiere image du test_loader.

    Pipeline :
        image (3x224x224) -> conv1 (16 filtres) -> relu -> 16 feature maps
        On affiche les 4 premieres dans une grille 2x2.
    """
    print("\n" + "=" * 60)
    print("  Visualisation des Feature Maps — conv1 (4 premiers filtres)")
    print("=" * 60)

    device = torch.device("cpu")   # CPU suffisant pour la visualisation

    # --- Chargement d'un batch de test ---
    _, _, test_loader, _ = get_vision_dataloaders(batch_size=8)
    images, labels = next(iter(test_loader))
    img = images[0:1].to(device)   # Premiere image : (1, 3, 224, 224)

    print(f"  Image source : shape = {list(img.shape)}")

    # --- Modele de base, extraction conv1 uniquement ---
    model = LeNetAblation(padding_val=2, stride_val=1, use_1x1=False).to(device)
    model.eval()

    with torch.no_grad():
        # Forward partiel : uniquement conv1 + ReLU
        feature_maps = F.relu(model.conv1(img))    # (1, 16, 224, 224)

    feature_maps = feature_maps.detach()           # Detachement du graphe
    print(f"  Feature maps conv1 : shape = {list(feature_maps.shape)}")
    print(f"  (1 image, 16 filtres, {feature_maps.shape[2]}x{feature_maps.shape[3]} pixels)")

    # --- Grille 2x2 : 4 premieres feature maps ---
    n_maps = 4
    fig = plt.figure(figsize=(10, 9))
    fig.patch.set_facecolor("#1A1A2E")

    gs     = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.25)
    titles = [f"Filtre {i+1}" for i in range(n_maps)]
    cmaps  = ["viridis", "plasma", "inferno", "magma"]

    for i in range(n_maps):
        ax  = fig.add_subplot(gs[i // 2, i % 2])
        fmap = feature_maps[0, i].cpu().numpy()   # (224, 224)

        im = ax.imshow(fmap, cmap=cmaps[i], aspect="auto")
        ax.set_title(titles[i], color="white", fontsize=11, fontweight="bold")
        ax.axis("off")

        # Mini-colorbar par filtre
        cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.04)
        cbar.ax.tick_params(colors="#AAAAAA", labelsize=8)

    fig.suptitle(
        "Feature Maps — Couche conv1 de LeNetAblation\n"
        "(activation ReLU appliquee — image test aleatoire)",
        color="white", fontsize=13, fontweight="bold", y=1.01
    )

    plt.tight_layout()
    os.makedirs(os.path.dirname(_FEATMAP_PNG), exist_ok=True)
    plt.savefig(_FEATMAP_PNG, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Feature maps sauvegardees : {_FEATMAP_PNG}")


# =============================================================================
# Point d'entree
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  SmartEnergy AI — Phase 4 Partie 2 : Ablation & Feature Maps")
    print("=" * 60)

    # 1. Etude d'ablation (4 configurations, 2 epochs chacune)
    run_ablation_experiments()

    # 2. Visualisation des feature maps de conv1
    visualize_feature_maps()

    print("\n" + "=" * 60)
    print("  Fichiers produits :")
    print(f"    - Ablation study   : notebooks/ablation_study.png")
    print(f"    - Feature maps     : notebooks/feature_maps.png")
    print("=" * 60)

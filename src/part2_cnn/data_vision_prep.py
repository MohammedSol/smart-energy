"""
=============================================================================
SmartEnergy AI — Partie 2 : CNN
Fichier  : src/part2_cnn/data_vision_prep.py
Role     : Pipeline de preparation des donnees images pour la classification
           de panneaux solaires (Intact / Fissure / Poussiereux).

Etapes couvertes :
  1. Generation de donnees factices (images JPEG aleatoires 300x300)
     si le dataset reel n'est pas encore disponible.
  2. Pipeline de transformations torchvision (resize, normalize ImageNet).
  3. Chargement via ImageFolder + split Train/Val/Test.
  4. Creation des DataLoaders prets a l'emploi.
=============================================================================
"""

import os
import sys
import numpy as np
from PIL import Image

import torch
from torch.utils.data import DataLoader, random_split
import torchvision.transforms as T
from torchvision.datasets import ImageFolder


# ---------------------------------------------------------------------------
# Chemin racine du dataset (relatif a l'emplacement de ce script)
# ---------------------------------------------------------------------------
_BASE_DIR    = os.path.dirname(__file__)
_DATASET_DIR = os.path.normpath(os.path.join(_BASE_DIR, "../../data/raw/solar_panels"))

# Classes du probleme de classification
_CLASSES = ["Intact", "Fissure", "Poussiereux"]

# Nombre d'images factices generees par classe
_N_DUMMY_IMAGES = 20   # Assez pour un split 70/15/15 significatif


# =============================================================================
# 1. Generateur de donnees factices
# =============================================================================

def create_dummy_images(base_dir: str = _DATASET_DIR,
                        n_images: int = _N_DUMMY_IMAGES) -> str:
    """
    Cree un dataset factice de panneaux solaires si le dossier n'existe pas
    ou est vide. Genere des images JPEG aleatoires 300x300 par classe.

    Structure generee :
        base_dir/
          Intact/         image_00.jpg ... image_{n-1}.jpg
          Fissure/        ...
          Poussiereux/    ...

    Args:
        base_dir (str): Chemin racine du dataset (cree s'il n'existe pas).
        n_images (int): Nombre d'images a generer par classe.

    Returns:
        str: Chemin absolu du dossier racine du dataset.
    """
    base_dir = os.path.normpath(base_dir)

    # Verification : le dataset existe-t-il deja et est-il peuple ?
    already_exists = all(
        os.path.isdir(os.path.join(base_dir, cls))
        and len(os.listdir(os.path.join(base_dir, cls))) > 0
        for cls in _CLASSES
    )

    if already_exists:
        print(f"  [Dataset] Dossier existant detecte : {base_dir}")
        print(f"  [Dataset] Generation de donnees factices ignoree.")
        return base_dir

    print(f"  [Dataset] Creation du dataset factice dans : {base_dir}")

    for cls in _CLASSES:
        cls_dir = os.path.join(base_dir, cls)
        os.makedirs(cls_dir, exist_ok=True)

        for idx in range(n_images):
            # Image RGB aleatoire 300x300
            random_array = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
            img = Image.fromarray(random_array, mode="RGB")

            filepath = os.path.join(cls_dir, f"image_{idx:03d}.jpg")
            img.save(filepath, format="JPEG", quality=90)

        print(f"    - {cls:<15} : {n_images} images generees")

    print(f"  [Dataset] Generation terminee.")
    return base_dir


# =============================================================================
# 2. Pipeline de Transformation (standard ImageNet)
# =============================================================================

# Statistiques de normalisation ImageNet (references standard pour CNN pretraines)
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]

transform_pipeline = T.Compose([
    T.Resize((224, 224)),           # Redimensionnement uniforme
    T.ToTensor(),                   # PIL Image [0,255] -> Tensor float [0.0, 1.0]
    T.Normalize(                    # Normalisation ImageNet : (x - mean) / std
        mean=_IMAGENET_MEAN,
        std=_IMAGENET_STD,
    ),
])


# =============================================================================
# 3. Chargement, Split et DataLoaders
# =============================================================================

def get_vision_dataloaders(
    batch_size: int = 32,
    dataset_dir: str = _DATASET_DIR,
    num_workers: int = 0,
    seed: int = 42,
) -> tuple:
    """
    Prepare les DataLoaders pour l'entrainement, la validation et le test.

    Pipeline complet :
        create_dummy_images()
        -> ImageFolder (+ transform_pipeline)
        -> random_split  70% / 15% / 15%
        -> DataLoader x3

    Args:
        batch_size   (int): Taille du batch (defaut : 32).
        dataset_dir  (str): Chemin du dossier racine du dataset.
        num_workers  (int): Processus de chargement parallele (defaut : 0).
        seed         (int): Graine pour la reproductibilite du split.

    Returns:
        tuple:
            train_loader (DataLoader): Loader d'entrainement.
            val_loader   (DataLoader): Loader de validation.
            test_loader  (DataLoader): Loader de test.
            dataset      (ImageFolder): Dataset complet (pour .classes, etc.).
    """
    # --- Etape 1 : Creation du dataset factice si necessaire ---
    dataset_dir = create_dummy_images(base_dir=dataset_dir)

    # --- Etape 2 : Chargement avec ImageFolder + transformations ---
    dataset = ImageFolder(root=dataset_dir, transform=transform_pipeline)

    n_total = len(dataset)
    n_train = int(0.70 * n_total)
    n_val   = int(0.15 * n_total)
    n_test  = n_total - n_train - n_val    # Reste pour eviter les arrondis

    print(f"\n  [Split] Total : {n_total} images | "
          f"Train : {n_train} | Val : {n_val} | Test : {n_test}")

    # --- Etape 3 : Separation reproducible ---
    generator = torch.Generator().manual_seed(seed)
    train_set, val_set, test_set = random_split(
        dataset, [n_train, n_val, n_test], generator=generator
    )

    # --- Etape 4 : Construction des DataLoaders ---
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return train_loader, val_loader, test_loader, dataset


# =============================================================================
# Validation
# =============================================================================

if __name__ == "__main__":
    print("=" * 65)
    print("  SmartEnergy AI — Partie 2 : Vision Data Pipeline")
    print("=" * 65)

    np.random.seed(0)   # Reproductibilite des images factices

    # --- 1. Construction des DataLoaders ---
    print("\n  Chargement du pipeline...")
    train_loader, val_loader, test_loader, dataset = get_vision_dataloaders(
        batch_size=4
    )

    # --- 2. Classes detectees par ImageFolder ---
    print(f"\n  Classes detectees par ImageFolder : {dataset.classes}")
    print(f"  Correspondance index->classe      : {dataset.class_to_idx}")

    # --- 3. Inspection d'un batch ---
    images, labels = next(iter(train_loader))

    print("\n" + "-" * 65)
    print("  Inspection du premier batch (train_loader)")
    print("-" * 65)
    print(f"  Type                : {type(images)}")
    print(f"  Shape tenseur images: {images.shape}")
    print(f"    -> (batch, canaux, hauteur, largeur) = "
          f"({images.shape[0]}, {images.shape[1]}, "
          f"{images.shape[2]}, {images.shape[3]})")
    print(f"  Shape tenseur labels: {labels.shape}")
    print(f"  Labels du batch     : {labels.tolist()}")
    print(f"  dtype images        : {images.dtype}")
    print(f"  Min / Max pixel     : {images.min():.4f} / {images.max():.4f}")

    # --- 4. Verification des DataLoaders ---
    print("\n" + "-" * 65)
    print("  Recapitulatif des DataLoaders")
    print("-" * 65)
    print(f"  train_loader : {len(train_loader)} batches "
          f"(batch_size={train_loader.batch_size})")
    print(f"  val_loader   : {len(val_loader)} batches")
    print(f"  test_loader  : {len(test_loader)} batches")

    print("\n" + "=" * 65)
    print("  [OK] Pipeline de donnees vision valide !")
    print("=" * 65)

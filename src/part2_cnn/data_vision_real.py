"""
=============================================================================
SmartEnergy AI — Partie 2 : CNN (Donnees reelles)
Fichier  : src/part2_cnn/data_vision_real.py
Role     : Pipeline de preparation pour le dataset reel CIFAR-10.
           Remplace le pipeline de donnees factices.

Images 32x32 avec 10 classes.
=============================================================================
"""

import os
import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, random_split

_BASE_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "../.."))
_DATA_DIR = os.path.join(_BASE_DIR, "data", "real")

def get_vision_dataloaders(batch_size=32):
    """
    Charge CIFAR-10, applique les transformations, split 80/20 et retourne
    les DataLoaders.
    """
    os.makedirs(_DATA_DIR, exist_ok=True)
    
    transform = T.Compose([
        T.Resize((32, 32)),
        T.ToTensor(),
        T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    # Telechargement / Chargement CIFAR-10
    train_dataset = torchvision.datasets.CIFAR10(
        root=_DATA_DIR, train=True, download=True, transform=transform
    )
    
    test_dataset = torchvision.datasets.CIFAR10(
        root=_DATA_DIR, train=False, download=True, transform=transform
    )
    
    # Split 80/20 du set d'entrainement
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    
    train_subset, val_subset = random_split(
        train_dataset, [train_size, val_size], 
        generator=torch.Generator().manual_seed(42)
    )
    
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader, train_dataset


if __name__ == '__main__':
    print("=" * 60)
    print("  SmartEnergy AI — Validation pipeline CIFAR-10")
    print("=" * 60)
    
    train_loader, val_loader, test_loader, dataset = get_vision_dataloaders(batch_size=32)
    
    print("\n  [Split]")
    print(f"  Train : {len(train_loader.dataset)} images")
    print(f"  Val   : {len(val_loader.dataset)} images")
    print(f"  Test  : {len(test_loader.dataset)} images")
    
    images, labels = next(iter(train_loader))
    
    print("\n  [Inspection]")
    print(f"  Shape d'un batch : {list(images.shape)} -> [Batch, Canaux, H, W]")
    print(f"  Classes CIFAR-10 : {dataset.classes}")
    print("=" * 60)

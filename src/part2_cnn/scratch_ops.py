"""
=============================================================================
SmartEnergy AI — Partie 2 : CNN
Fichier  : src/part2_cnn/scratch_ops.py
Role     : Implementation 'from scratch' des operations convolutives
           fondamentales via boucles explicites et manipulation d'indices,
           sans recourir aux fonctions natives de convolution/pooling PyTorch.

Operations implementees :
  - Correlation croisee 2D         : manual_conv2d()
  - Max pooling 2D                  : manual_max_pool2d()
  - Average pooling 2D              : manual_avg_pool2d()

Validation : comparaison exacte avec torch.nn.functional (torch.allclose).
=============================================================================
"""

import torch
import torch.nn.functional as F
import math


# =============================================================================
# 1. Correlation croisee 2D manuelle
# =============================================================================

def manual_conv2d(image: torch.Tensor,
                  kernel: torch.Tensor,
                  stride: int = 1,
                  padding: int = 0) -> torch.Tensor:
    """
    Calcule la correlation croisee 2D entre une image et un noyau.

    Note theorique : PyTorch nomme l'operation 'convolution' mais calcule
    en realite une correlation croisee (le noyau n'est pas retourne).
    C'est la convention standard en Deep Learning.

    Formule :
        output[i, j] = sum_{m,n} image[i*s+m, j*s+n] * kernel[m, n]
        avec i, j les positions dans la sortie et s le stride.

    Args:
        image   (Tensor, 2D): Image d'entree de forme (H, W).
        kernel  (Tensor, 2D): Noyau de forme (kH, kW).
        stride  (int)       : Pas de deplacement (defaut : 1).
        padding (int)       : Zero-padding ajoute sur chaque bord (defaut : 0).

    Returns:
        Tensor 2D : Carte de caracteristiques de forme (H_out, W_out).
            H_out = floor((H + 2*padding - kH) / stride) + 1
            W_out = floor((W + 2*padding - kW) / stride) + 1
    """
    H, W   = image.shape
    kH, kW = kernel.shape

    # --- Application du zero-padding ---
    if padding > 0:
        image = F.pad(image, (padding, padding, padding, padding), value=0.0)
        H_pad, W_pad = image.shape
    else:
        H_pad, W_pad = H, W

    # --- Dimensions de la sortie ---
    H_out = math.floor((H_pad - kH) / stride) + 1
    W_out = math.floor((W_pad - kW) / stride) + 1

    output = torch.zeros(H_out, W_out, dtype=image.dtype)

    # --- Boucles explicites de correlation croisee ---
    for i in range(H_out):
        for j in range(W_out):
            # Extraction de la fenetre de reception
            row_start = i * stride
            col_start = j * stride
            patch = image[row_start: row_start + kH,
                          col_start: col_start + kW]   # (kH, kW)

            # Produit element-wise puis somme scalaire
            output[i, j] = torch.sum(patch * kernel)

    return output


# =============================================================================
# 2. Max Pooling 2D manuel
# =============================================================================

def manual_max_pool2d(image: torch.Tensor,
                      kernel_size: int,
                      stride: int) -> torch.Tensor:
    """
    Calcule le max pooling 2D : retient la valeur maximale dans chaque fenetre.

    Args:
        image       (Tensor, 2D): Image d'entree de forme (H, W).
        kernel_size (int)       : Taille de la fenetre carree (kH = kW).
        stride      (int)       : Pas de deplacement de la fenetre.

    Returns:
        Tensor 2D de forme (H_out, W_out).
            H_out = floor((H - kernel_size) / stride) + 1
            W_out = floor((W - kernel_size) / stride) + 1
    """
    H, W = image.shape
    k    = kernel_size

    H_out = math.floor((H - k) / stride) + 1
    W_out = math.floor((W - k) / stride) + 1

    output = torch.zeros(H_out, W_out, dtype=image.dtype)

    for i in range(H_out):
        for j in range(W_out):
            row_start = i * stride
            col_start = j * stride
            patch = image[row_start: row_start + k,
                          col_start: col_start + k]

            output[i, j] = torch.max(patch)   # Maximum de la fenetre

    return output


# =============================================================================
# 3. Average Pooling 2D manuel
# =============================================================================

def manual_avg_pool2d(image: torch.Tensor,
                      kernel_size: int,
                      stride: int) -> torch.Tensor:
    """
    Calcule l'average pooling 2D : retient la valeur moyenne de chaque fenetre.

    Args:
        image       (Tensor, 2D): Image d'entree de forme (H, W).
        kernel_size (int)       : Taille de la fenetre carree (kH = kW).
        stride      (int)       : Pas de deplacement de la fenetre.

    Returns:
        Tensor 2D de forme (H_out, W_out).
    """
    H, W = image.shape
    k    = kernel_size

    H_out = math.floor((H - k) / stride) + 1
    W_out = math.floor((W - k) / stride) + 1

    output = torch.zeros(H_out, W_out, dtype=image.dtype)

    for i in range(H_out):
        for j in range(W_out):
            row_start = i * stride
            col_start = j * stride
            patch = image[row_start: row_start + k,
                          col_start: col_start + k]

            output[i, j] = torch.mean(patch)  # Moyenne de la fenetre

    return output


# =============================================================================
# Validation — comparaison exacte avec torch.nn.functional
# =============================================================================

if __name__ == "__main__":

    torch.manual_seed(0)   # Reproductibilite

    # =========================================================================
    # Parametres communs
    # =========================================================================
    STRIDE      = 1
    PADDING     = 0
    KERNEL_SIZE = 3         # Taille du noyau de convolution ET de pooling

    print("=" * 65)
    print("  SmartEnergy AI — Partie 2 : Validation des ops 'from scratch'")
    print("=" * 65)

    # =========================================================================
    # Donnees d'entree : image 5x5, kernel 3x3
    # =========================================================================
    image_2d  = torch.randint(0, 10, (5, 5), dtype=torch.float32)
    kernel_2d = torch.randint(0, 5,  (3, 3), dtype=torch.float32)

    print("\n  Image d'entree (5x5) :")
    print(image_2d)
    print("\n  Noyau / Kernel (3x3) :")
    print(kernel_2d)

    # =========================================================================
    # --- CONVOLUTION / CORRELATION CROISEE ---
    # =========================================================================
    print("\n" + "-" * 65)
    print("  [1] Correlation croisee 2D")
    print("-" * 65)

    # Implementation manuelle
    out_manual_conv = manual_conv2d(image_2d, kernel_2d,
                                    stride=STRIDE, padding=PADDING)

    # Reference PyTorch (format attendu : (N, C_in, H, W) et (C_out, C_in, kH, kW))
    image_pt  = image_2d.unsqueeze(0).unsqueeze(0)    # (1, 1, 5, 5)
    kernel_pt = kernel_2d.unsqueeze(0).unsqueeze(0)   # (1, 1, 3, 3)

    out_pytorch_conv = F.conv2d(image_pt, kernel_pt,
                                stride=STRIDE, padding=PADDING)
    out_pytorch_conv = out_pytorch_conv.squeeze()      # Retour a (H_out, W_out)

    print("\n  Resultat manuel :")
    print(out_manual_conv)
    print("\n  Resultat PyTorch (F.conv2d) :")
    print(out_pytorch_conv)

    match_conv = torch.allclose(out_manual_conv, out_pytorch_conv, atol=1e-5)
    print(f"\n  torch.allclose => {match_conv}  "
          f"({'[OK] Resultats identiques' if match_conv else '[ERREUR] Ecart detecte'})")

    # =========================================================================
    # --- MAX POOLING ---
    # =========================================================================
    print("\n" + "-" * 65)
    print("  [2] Max Pooling 2D")
    print("-" * 65)

    # Implementation manuelle (sur la carte de features issue de la conv)
    out_manual_maxpool = manual_max_pool2d(image_2d,
                                           kernel_size=KERNEL_SIZE,
                                           stride=STRIDE)

    # Reference PyTorch
    image_pt_pool = image_2d.unsqueeze(0).unsqueeze(0)  # (1, 1, 5, 5)
    out_pytorch_maxpool = F.max_pool2d(image_pt_pool,
                                       kernel_size=KERNEL_SIZE,
                                       stride=STRIDE)
    out_pytorch_maxpool = out_pytorch_maxpool.squeeze()

    print("\n  Resultat manuel :")
    print(out_manual_maxpool)
    print("\n  Resultat PyTorch (F.max_pool2d) :")
    print(out_pytorch_maxpool)

    match_max = torch.allclose(out_manual_maxpool, out_pytorch_maxpool, atol=1e-5)
    print(f"\n  torch.allclose => {match_max}  "
          f"({'[OK] Resultats identiques' if match_max else '[ERREUR] Ecart detecte'})")

    # =========================================================================
    # --- AVERAGE POOLING ---
    # =========================================================================
    print("\n" + "-" * 65)
    print("  [3] Average Pooling 2D")
    print("-" * 65)

    # Implementation manuelle
    out_manual_avgpool = manual_avg_pool2d(image_2d,
                                           kernel_size=KERNEL_SIZE,
                                           stride=STRIDE)

    # Reference PyTorch
    out_pytorch_avgpool = F.avg_pool2d(image_pt_pool,
                                       kernel_size=KERNEL_SIZE,
                                       stride=STRIDE)
    out_pytorch_avgpool = out_pytorch_avgpool.squeeze()

    print("\n  Resultat manuel :")
    print(out_manual_avgpool)
    print("\n  Resultat PyTorch (F.avg_pool2d) :")
    print(out_pytorch_avgpool)

    match_avg = torch.allclose(out_manual_avgpool, out_pytorch_avgpool, atol=1e-5)
    print(f"\n  torch.allclose => {match_avg}  "
          f"({'[OK] Resultats identiques' if match_avg else '[ERREUR] Ecart detecte'})")

    # =========================================================================
    # --- Bilan ---
    # =========================================================================
    print("\n" + "=" * 65)
    print("  Bilan de la validation")
    print("=" * 65)
    results = {
        "Correlation croisee (Conv2D)": match_conv,
        "Max Pooling 2D"              : match_max,
        "Average Pooling 2D"          : match_avg,
    }
    all_passed = True
    for name, passed in results.items():
        status = "[OK]     " if passed else "[ECHEC]  "
        print(f"  {status} {name}")
        if not passed:
            all_passed = False

    print("-" * 65)
    if all_passed:
        print("  Toutes les operations 'from scratch' sont valides !")
    else:
        print("  Certaines operations presentent des ecarts — verifier le code.")
    print("=" * 65)

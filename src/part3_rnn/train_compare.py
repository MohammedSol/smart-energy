"""
=============================================================================
SmartEnergy AI — Partie 3 : RNN
Fichier  : src/part3_rnn/train_compare.py
Role     : Entraînement et comparaison de 3 architectures Seq2Seq :
           RNN vanilla, LSTM et GRU sur le corpus Tatoeba fra-eng.

Points techniques cles :
  - CrossEntropyLoss(ignore_index=0) : le token <PAD> n'est pas penalise.
  - Gradient Clipping (max_norm=1.0) : indispensable en BPTT pour eviter
    l'explosion du gradient, particulierement critique pour le RNN vanilla.
  - Teacher Forcing (ratio=0.5) durant l'entrainement.
  - 2 epochs par modele pour comparer la convergence.

Sortie : notebooks/rnn_comparison.png
=============================================================================
"""

import os
import sys
import time

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Imports locaux
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(__file__))
from data_text_prep  import get_nlp_dataloaders
from seq2seq_models  import build_seq2seq

# ---------------------------------------------------------------------------
# Chemins
# ---------------------------------------------------------------------------
_BASE_DIR    = os.path.normpath(os.path.join(os.path.dirname(__file__), "../.."))
_PLOT_PATH   = os.path.join(_BASE_DIR, "notebooks", "rnn_comparison.png")

# ---------------------------------------------------------------------------
# Hyper-parametres globaux
# ---------------------------------------------------------------------------
EMBED_SIZE   = 64
HIDDEN_SIZE  = 128
BATCH_SIZE   = 32
N_EPOCHS     = 2
LR           = 0.001
CLIP         = 1.0              # max_norm pour gradient clipping
TF_RATIO     = 0.5             # Teacher Forcing ratio
LOG_EVERY    = 200              # Affichage tous les N batches
MAX_BATCHES  = 300             # None = toutes les donnees | int = mode rapide (demo CPU)


# =============================================================================
# Detection du device
# =============================================================================

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# =============================================================================
# Boucle d'entrainement — une epoch
# =============================================================================

def _train_epoch(model:       nn.Module,
                 loader:      torch.utils.data.DataLoader,
                 optimizer:   optim.Optimizer,
                 criterion:   nn.Module,
                 device:      torch.device,
                 epoch:       int,
                 cell_type:   str,
                 max_batches: int = None) -> list:
    """
    Effectue une epoch complete d'entrainement.

    Etapes par batch :
        1. Forward Seq2Seq (avec Teacher Forcing).
        2. Reshape des logits pour CrossEntropyLoss :
             outputs  : (trg_len-1, batch, vocab) -> (batch*(trg_len-1), vocab)
             targets  : (batch, trg_len-1)         -> (batch*(trg_len-1),)
        3. Calcul de la loss (ignore PAD).
        4. Backward.
        5. Gradient Clipping : torch.nn.utils.clip_grad_norm_(max_norm=CLIP).
        6. Optimizer step.

    Args:
        model       : Seq2Seq sur device.
        loader      : DataLoader d'entrainement.
        optimizer   : Adam.
        criterion   : CrossEntropyLoss(ignore_index=0).
        device      : CPU/CUDA/MPS.
        epoch       : Numero d'epoch (pour les logs).
        cell_type   : Nom de la cellule (pour les logs).
        max_batches : Limite le nombre de batches (None = tout).

    Returns:
        list[float]: Loss de chaque batch de l'epoch.
    """
    model.train()
    batch_losses = []
    n_batches    = len(loader) if max_batches is None else min(len(loader), max_batches)

    for batch_idx, (src, trg) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        src, trg = src.to(device), trg.to(device)

        optimizer.zero_grad()

        # --- Forward ---
        # outputs : (trg_len-1, batch, vocab)
        outputs = model(src, trg, teacher_forcing_ratio=TF_RATIO)

        trg_len_minus1 = outputs.shape[0]
        vocab_size     = outputs.shape[2]

        # --- Reshape pour CrossEntropyLoss ---
        # CrossEntropyLoss attend : (N, C) et (N,)
        outputs_flat = outputs.permute(1, 0, 2).reshape(-1, vocab_size)
        targets_flat = trg[:, 1:trg_len_minus1 + 1].reshape(-1)

        loss = criterion(outputs_flat, targets_flat)

        # --- Backward ---
        loss.backward()

        # --- Gradient Clipping (critique pour BPTT / RNN vanilla) ---
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=CLIP)

        optimizer.step()

        batch_losses.append(loss.item())

        # Log periodique
        if (batch_idx + 1) % LOG_EVERY == 0 or (batch_idx + 1) == n_batches:
            avg_so_far = sum(batch_losses) / len(batch_losses)
            print(f"    [{cell_type}] Epoch {epoch}/{N_EPOCHS} | "
                  f"Batch {batch_idx+1:>4}/{n_batches} | "
                  f"Loss : {loss.item():.4f} | Avg : {avg_so_far:.4f}")

    return batch_losses


# =============================================================================
# Entrainement complet d'une architecture (N epochs)
# =============================================================================

def train_model(cell_type: str) -> dict:
    """
    Entraîne un modele Seq2Seq avec la cellule specifiee pendant N_EPOCHS.

    Args:
        cell_type (str): 'RNN', 'LSTM' ou 'GRU'.

    Returns:
        dict: {
            "cell_type"     : str,
            "all_losses"    : list[float]   — loss par batch (toutes epochs),
            "epoch_avg"     : list[float]   — loss moyenne par epoch,
            "duration_s"    : float         — temps total en secondes,
        }
    """
    print(f"\n{'='*60}")
    print(f"  Entrainement : {cell_type}")
    print(f"{'='*60}")

    device = get_device()
    print(f"  Device : {device}")

    # --- Donnees ---
    print("  Chargement des donnees...")
    train_loader, val_loader, src_vocab, tgt_vocab, _ = \
        get_nlp_dataloaders(batch_size=BATCH_SIZE)

    # --- Modele ---
    model = build_seq2seq(
        src_vocab_size=src_vocab.size,
        tgt_vocab_size=tgt_vocab.size,
        embed_size=EMBED_SIZE,
        hidden_size=HIDDEN_SIZE,
        cell_type=cell_type,
        device=device,
    )

    # --- Critere et optimiseur ---
    # ignore_index=0 : le token <PAD> ne contribue pas a la loss
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # --- Boucle d'entrainement ---
    all_losses = []
    epoch_avgs = []
    t_start    = time.time()

    for epoch in range(1, N_EPOCHS + 1):
        epoch_losses = _train_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            epoch=epoch,
            cell_type=cell_type,
            max_batches=MAX_BATCHES,
        )
        avg = sum(epoch_losses) / len(epoch_losses)
        epoch_avgs.append(avg)
        all_losses.extend(epoch_losses)

        print(f"  >> [{cell_type}] Epoch {epoch}/{N_EPOCHS} terminee "
              f"| Loss moyenne : {avg:.4f}")

    duration = time.time() - t_start
    print(f"  [{cell_type}] Termine en {duration:.1f}s")

    return {
        "cell_type"  : cell_type,
        "all_losses" : all_losses,
        "epoch_avg"  : epoch_avgs,
        "duration_s" : duration,
    }


# =============================================================================
# Visualisation comparative
# =============================================================================

def plot_comparison(results: list, save_path: str = _PLOT_PATH) -> None:
    """
    Trace et sauvegarde les courbes de loss pour les 3 architectures.

    Args:
        results   (list[dict]): Sorties de train_model() pour chaque cell_type.
        save_path (str)       : Chemin PNG de sauvegarde.
    """
    colors     = {"RNN": "#E63946", "LSTM": "#2A9D8F", "GRU": "#E9C46A"}
    linestyles = {"RNN": "-",       "LSTM": "--",       "GRU": "-."}

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.patch.set_facecolor("#1A1A2E")

    # --- Sous-graphe gauche : Loss par batch (courbe complete) ---
    ax1 = axes[0]
    ax1.set_facecolor("#16213E")

    for res in results:
        ct     = res["cell_type"]
        losses = res["all_losses"]
        # Lissage : moyenne glissante sur 30 batches pour lisibilite
        smooth = [sum(losses[max(0, i-30):i+1]) /
                  len(losses[max(0, i-30):i+1])
                  for i in range(len(losses))]
        ax1.plot(smooth,
                 label=f"{ct} (moy. {res['epoch_avg'][-1]:.3f})",
                 color=colors[ct],
                 linestyle=linestyles[ct],
                 linewidth=2,
                 alpha=0.9)

    # Separateur fin epoch 1
    ep1 = len(results[0]["all_losses"]) // N_EPOCHS
    ax1.axvline(x=ep1, color="white", linestyle=":", alpha=0.4, label="Fin Epoch 1")

    ax1.set_title("Loss par batch (lissee sur 30 batches)",
                  color="white", fontsize=12, fontweight="bold", pad=12)
    ax1.set_xlabel("Batch (toutes epochs)", color="#AAAAAA", fontsize=10)
    ax1.set_ylabel("CrossEntropyLoss",      color="#AAAAAA", fontsize=10)
    ax1.tick_params(colors="#AAAAAA")
    for sp in ax1.spines.values(): sp.set_edgecolor("#444444")
    ax1.legend(facecolor="#0F3460", edgecolor="#444444",
               labelcolor="white", fontsize=10)
    ax1.grid(True, color="#2A2A4A", linestyle="--", linewidth=0.6, alpha=0.6)

    # --- Sous-graphe droit : Loss moyenne par epoch ---
    ax2 = axes[1]
    ax2.set_facecolor("#16213E")

    x_epochs = list(range(1, N_EPOCHS + 1))
    for res in results:
        ct = res["cell_type"]
        ax2.plot(x_epochs, res["epoch_avg"],
                 label=f"{ct}  ({res['duration_s']:.0f}s)",
                 color=colors[ct],
                 linestyle=linestyles[ct],
                 marker="o",
                 markersize=7,
                 linewidth=2.5)

    ax2.set_title("Loss moyenne par epoch",
                  color="white", fontsize=12, fontweight="bold", pad=12)
    ax2.set_xlabel("Epoch", color="#AAAAAA", fontsize=10)
    ax2.set_ylabel("Loss moyenne",  color="#AAAAAA", fontsize=10)
    ax2.set_xticks(x_epochs)
    ax2.tick_params(colors="#AAAAAA")
    for sp in ax2.spines.values(): sp.set_edgecolor("#444444")
    ax2.legend(facecolor="#0F3460", edgecolor="#444444",
               labelcolor="white", fontsize=10, title="Architecture (duree)",
               title_fontsize=9)
    ax2.grid(True, color="#2A2A4A", linestyle="--", linewidth=0.6, alpha=0.6)

    # Titre global
    fig.suptitle(
        "Comparaison RNN vs LSTM vs GRU — Seq2Seq Tatoeba fra-eng",
        color="white", fontsize=14, fontweight="bold", y=1.02
    )

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  Graphique sauvegarde : {save_path}")


# =============================================================================
# Point d'entree
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  SmartEnergy AI — Partie 3 : Comparaison RNN / LSTM / GRU")
    print("=" * 60)
    print(f"  Config : embed={EMBED_SIZE}, hidden={HIDDEN_SIZE}, "
          f"batch={BATCH_SIZE}, epochs={N_EPOCHS}, clip={CLIP}")
    if MAX_BATCHES:
        print(f"  [MODE RAPIDE] max_batches={MAX_BATCHES} par epoch")

    all_results = []

    # --- Entrainement successif des 3 architectures ---
    for cell_type in ["RNN", "LSTM", "GRU"]:
        result = train_model(cell_type)
        all_results.append(result)

    # --- Resume des loss moyennes ---
    print("\n" + "=" * 60)
    print("  Resume comparatif")
    print("=" * 60)
    print(f"  {'Architecture':<14} | {'Epoch 1':>10} | {'Epoch 2':>10} | {'Duree':>8}")
    print(f"  {'-'*14}-+-{'-'*10}-+-{'-'*10}-+-{'-'*8}")
    for res in all_results:
        avgs = res["epoch_avg"]
        ep2  = f"{avgs[1]:.4f}" if len(avgs) > 1 else "  N/A"
        print(f"  {res['cell_type']:<14} | {avgs[0]:>10.4f} | {ep2:>10} | "
              f"{res['duration_s']:>6.1f}s")

    # --- Graphique ---
    plot_comparison(all_results, save_path=_PLOT_PATH)

    print("\n" + "=" * 60)
    print("  Fichier produit : notebooks/rnn_comparison.png")
    print("=" * 60)

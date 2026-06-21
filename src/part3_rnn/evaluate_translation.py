"""
=============================================================================
SmartEnergy AI — Partie 3 : RNN
Fichier  : src/part3_rnn/evaluate_translation.py
Role     : Validation des strategies de decodage (Greedy vs Beam Search)
           et evaluation globale de la traduction (Perplexite).

Methodes de decodage :
  - Greedy Decoding : selectionne le token le plus probable a chaque etape.
  - Beam Search     : explore les K meilleures sequences simultanement pour
                      eviter les impasses locales.

Evaluation :
  - Perplexite (PPL) : exponentielle de la CrossEntropyLoss sur le jeu
                       de validation.
=============================================================================
"""

import os
import sys
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Imports locaux
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(__file__))
from data_text_prep  import get_nlp_dataloaders, SOS_IDX, EOS_IDX
from seq2seq_models  import build_seq2seq

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------
EMBED_SIZE  = 64
HIDDEN_SIZE = 128
MAX_LEN     = 15


# =============================================================================
# Strategies de Decodage
# =============================================================================

def greedy_decode(model:     nn.Module,
                  sentence:  str,
                  src_vocab,
                  tgt_vocab,
                  device:    torch.device,
                  max_len:   int = MAX_LEN) -> str:
    """
    Decodage glouton : choisit toujours le token ayant la plus forte
    probabilite a l'instant t.

    Args:
        model     : Modele Seq2Seq entraine.
        sentence  : Phrase source en anglais (chaine de caracteres).
        src_vocab : Vocabulaire source.
        tgt_vocab : Vocabulaire cible.
        device    : Device de calcul.
        max_len   : Longueur maximale de la traduction.

    Returns:
        str: Phrase traduite en francais.
    """
    model.eval()
    with torch.no_grad():
        # 1. Encodage de la sequence source
        src_tokens = [SOS_IDX] + src_vocab.encode(sentence) + [EOS_IDX]
        src_tensor = torch.tensor(src_tokens, dtype=torch.long, device=device).unsqueeze(0)  # (1, src_len)

        # 2. Passage dans l'Encodeur
        _, hidden = model.encoder(src_tensor)

        # 3. Initialisation du Decodeur
        decoder_input = torch.tensor([SOS_IDX], dtype=torch.long, device=device)
        decoded_words = []

        # 4. Boucle de generation
        for _ in range(max_len):
            prediction, hidden = model.decoder(decoder_input, hidden)
            
            # Selection du token le plus probable
            top1 = prediction.argmax(dim=1)
            token_idx = top1.item()

            if token_idx == EOS_IDX:
                break

            decoded_words.append(tgt_vocab.idx2word.get(token_idx, "<UNK>"))
            decoder_input = top1  # Le token predit devient l'entree suivante

    return " ".join(decoded_words)


def beam_search_decode(model:      nn.Module,
                       sentence:   str,
                       src_vocab,
                       tgt_vocab,
                       device:     torch.device,
                       beam_width: int = 3,
                       max_len:    int = MAX_LEN) -> str:
    """
    Decodage par Faisceau (Beam Search) : conserve les `beam_width` meilleures
    sequences partielles a chaque etape pour maximiser la probabilite globale.

    Args:
        model      : Modele Seq2Seq entraine.
        sentence   : Phrase source en anglais.
        src_vocab  : Vocabulaire source.
        tgt_vocab  : Vocabulaire cible.
        device     : Device de calcul.
        beam_width : Taille du faisceau (K).
        max_len    : Longueur maximale de la traduction.

    Returns:
        str: Phrase traduite en francais.
    """
    model.eval()
    with torch.no_grad():
        # 1. Encodage
        src_tokens = [SOS_IDX] + src_vocab.encode(sentence) + [EOS_IDX]
        src_tensor = torch.tensor(src_tokens, dtype=torch.long, device=device).unsqueeze(0)
        _, hidden_init = model.encoder(src_tensor)

        # 2. Initialisation du faisceau
        # Structure : (score_cumule, sequence_indices, etat_cache_courant)
        beams = [(0.0, [SOS_IDX], hidden_init)]

        # 3. Boucle de generation
        for _ in range(max_len):
            new_beams = []
            all_finished = True

            for score, seq, hidden in beams:
                # Si la sequence est terminee, on la conserve telle quelle
                if seq[-1] == EOS_IDX:
                    new_beams.append((score, seq, hidden))
                    continue

                all_finished = False
                decoder_input = torch.tensor([seq[-1]], dtype=torch.long, device=device)
                
                # Prevision du prochain token
                prediction, next_hidden = model.decoder(decoder_input, hidden)
                log_probs = F.log_softmax(prediction, dim=1).squeeze(0)  # (vocab_size,)

                # Recuperation des K meilleurs tokens
                topk_log_probs, topk_indices = torch.topk(log_probs, beam_width)

                for i in range(beam_width):
                    new_score = score + topk_log_probs[i].item()
                    new_seq   = seq + [topk_indices[i].item()]
                    # Pour LSTM, hidden est un tuple (h, c). Il faut cloner pour ne pas ecraser
                    if isinstance(next_hidden, tuple):
                        h_clone = (next_hidden[0].clone(), next_hidden[1].clone())
                    else:
                        h_clone = next_hidden.clone()

                    new_beams.append((new_score, new_seq, h_clone))

            # Si toutes les hypotheses sont terminees (<EOS>), on arrete
            if all_finished:
                break

            # Selection des `beam_width` meilleures hypotheses
            beams = sorted(new_beams, key=lambda x: x[0], reverse=True)[:beam_width]

        # 4. Recuperation de la meilleure sequence (la premiere apres le tri final)
        best_seq = beams[0][1]
        
        # Filtrer <SOS> et <EOS>
        decoded_words = [
            tgt_vocab.idx2word.get(idx, "<UNK>") 
            for idx in best_seq 
            if idx not in (SOS_IDX, EOS_IDX)
        ]

    return " ".join(decoded_words)


# =============================================================================
# Evaluation (Perplexite)
# =============================================================================

def calculate_perplexity(model:     nn.Module,
                         loader:    torch.utils.data.DataLoader,
                         criterion: nn.Module,
                         device:    torch.device) -> float:
    """
    Calcule la Perplexite du modele sur un dataset.
    PPL = exp(CrossEntropyLoss)

    Le Teacher Forcing est desactive (ratio=0.0) car on evalue le modele
    en conditions reelles (auto-regressives).

    Args:
        model     : Modele Seq2Seq.
        loader    : DataLoader (validation ou test).
        criterion : Fonction de perte (CrossEntropyLoss).
        device    : Device de calcul.

    Returns:
        float: Valeur de la perplexite.
    """
    model.eval()
    total_loss = 0.0
    n_batches  = len(loader)

    with torch.no_grad():
        for src, trg in loader:
            src, trg = src.to(device), trg.to(device)

            # TF_RATIO = 0.0 -> Le modele doit utiliser ses propres predictions
            outputs = model(src, trg, teacher_forcing_ratio=0.0)

            trg_len_minus1 = outputs.shape[0]
            vocab_size     = outputs.shape[2]

            outputs_flat = outputs.permute(1, 0, 2).reshape(-1, vocab_size)
            targets_flat = trg[:, 1:trg_len_minus1 + 1].reshape(-1)

            loss = criterion(outputs_flat, targets_flat)
            total_loss += loss.item()

    avg_loss = total_loss / n_batches
    perplexity = math.exp(avg_loss)
    
    return perplexity


# =============================================================================
# Demonstration
# =============================================================================

if __name__ == "__main__":
    print("=" * 65)
    print("  SmartEnergy AI — Partie 3 : Decodage & Evaluation (LSTM)")
    print("=" * 65)

    device = torch.device("cuda" if torch.cuda.is_available() else 
                         "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"  Device : {device}")

    # --- 1. Chargement des donnees ---
    print("  Chargement des dataloaders...")
    train_loader, val_loader, src_vocab, tgt_vocab, pairs = get_nlp_dataloaders(batch_size=32)

    # --- 2. Initialisation du modele LSTM ---
    # Normalement, on chargerait les poids sauvegardes avec torch.load().
    # Ici, nous creons le modele avec une initialisation aleatoire pour
    # demontrer que le code de decodage fonctionne techniquement.
    print("\n  Instanciation du modele LSTM (pret au chargement de poids)...")
    model = build_seq2seq(
        src_vocab_size=src_vocab.size,
        tgt_vocab_size=tgt_vocab.size,
        embed_size=EMBED_SIZE,
        hidden_size=HIDDEN_SIZE,
        cell_type="LSTM",
        device=device,
    )

    # --- 3. Perplexite ---
    print("\n  Calcul de la perplexite sur le jeu de validation...")
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    ppl = calculate_perplexity(model, val_loader, criterion, device)
    
    print("-" * 65)
    print(f"  Perplexite globale (Val) : {ppl:.2f}")
    print(f"  (Note: Le modele n'etant pas entraine ici, la PPL initiale")
    print(f"   est d'environ la taille du vocabulaire cible : {tgt_vocab.size})")
    print("-" * 65)

    # --- 4. Exemples de traduction ---
    print("\n  Comparaison Greedy vs Beam Search (3 phrases aleatoires) :")
    
    # On choisit 3 phrases de validation
    val_subset = val_loader.dataset
    val_subset_size = len(val_subset)
    test_indices = [val_subset_size // 4, val_subset_size // 2, (val_subset_size * 3) // 4]
    
    for i, idx in enumerate(test_indices, 1):
        # On recupere la paire originale via l'indice du Subset
        original_idx = val_subset.indices[idx]
        src_sentence, true_trg = val_subset.dataset.pairs[original_idx]
        
        print(f"\n  Exemple {i} :")
        print(f"    Source (EN)      : {src_sentence}")
        print(f"    Reference (FR)   : {true_trg}")
        
        # Greedy
        greedy_res = greedy_decode(model, src_sentence, src_vocab, tgt_vocab, device)
        print(f"    [Greedy]         : {greedy_res}")
        
        # Beam Search
        beam_res = beam_search_decode(model, src_sentence, src_vocab, tgt_vocab, device, beam_width=3)
        print(f"    [Beam Search k=3]: {beam_res}")

    print("\n" + "=" * 65)
    print("  Validation des strategies de decodage terminee avec succes !")
    print("=" * 65)

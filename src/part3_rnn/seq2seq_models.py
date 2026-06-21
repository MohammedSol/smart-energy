"""
=============================================================================
SmartEnergy AI — Partie 3 : RNN
Fichier  : src/part3_rnn/seq2seq_models.py
Role     : Architecture Sequence-to-Sequence (Seq2Seq) avec cellule
           recurrente configurable : RNN / LSTM / GRU.

Composants :
  Encoder  -> encode la sequence source (anglais) en vecteur de contexte.
  Decoder  -> genere la sequence cible (francais) token par token.
  Seq2Seq  -> combine Encoder + Decoder avec Teacher Forcing.
=============================================================================
"""

import random
import torch
import torch.nn as nn


# =============================================================================
# Encoder
# =============================================================================

class Encoder(nn.Module):
    """
    Encode une sequence source en un vecteur de contexte (hidden state final).

    Pipeline :
        indices (batch, src_len)
        -> Embedding (batch, src_len, embed_size)
        -> Couche recurrente [RNN | LSTM | GRU]
        -> hidden : (1, batch, hidden_size)
           (+ cell si LSTM)

    Args:
        vocab_size  (int): Taille du vocabulaire source.
        embed_size  (int): Dimension des embeddings.
        hidden_size (int): Dimension des etats caches.
        cell_type   (str): 'RNN', 'LSTM' ou 'GRU'.
        dropout     (float): Taux de dropout (applique sur l'embedding).
    """

    _VALID_CELLS = {"RNN", "LSTM", "GRU"}

    def __init__(self,
                 vocab_size:  int,
                 embed_size:  int,
                 hidden_size: int,
                 cell_type:   str = "LSTM",
                 dropout:     float = 0.1):
        super(Encoder, self).__init__()

        if cell_type not in self._VALID_CELLS:
            raise ValueError(f"cell_type doit etre parmi {self._VALID_CELLS}")

        self.cell_type  = cell_type
        self.hidden_size = hidden_size

        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        self.dropout   = nn.Dropout(dropout)

        # Couche recurrente (batch_first=True : entree/sortie en (batch, seq, dim))
        rnn_cls = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[cell_type]
        self.rnn = rnn_cls(
            input_size=embed_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )

    def forward(self, src: torch.Tensor):
        """
        Args:
            src (Tensor): Indices source de forme (batch, src_len).

        Returns:
            tuple:
              - outputs (Tensor) : (batch, src_len, hidden_size) — sorties a chaque pas.
              - hidden           : hidden state final.
                                   * RNN/GRU : Tensor (1, batch, hidden_size)
                                   * LSTM    : tuple((1,batch,hidden), (1,batch,hidden))
        """
        embedded = self.dropout(self.embedding(src))  # (batch, src_len, embed_size)
        outputs, hidden = self.rnn(embedded)           # hidden : vecteur de contexte
        return outputs, hidden


# =============================================================================
# Decoder
# =============================================================================

class Decoder(nn.Module):
    """
    Genere la sequence cible token par token a partir du contexte encode.

    A chaque pas de temps :
        token_in (batch, 1)
        -> Embedding (batch, 1, embed_size)
        -> Couche recurrente [RNN | LSTM | GRU]
        -> Linear (batch, 1, output_vocab_size)
        -> prediction token suivant

    Args:
        vocab_size        (int): Taille vocabulaire source (pour l'embedding).
        embed_size        (int): Dimension des embeddings.
        hidden_size       (int): Dimension des etats caches.
        output_vocab_size (int): Taille du vocabulaire cible (sortie).
        cell_type         (str): 'RNN', 'LSTM' ou 'GRU'.
        dropout         (float): Taux de dropout.
    """

    def __init__(self,
                 vocab_size:        int,
                 embed_size:        int,
                 hidden_size:       int,
                 output_vocab_size: int,
                 cell_type:         str   = "LSTM",
                 dropout:           float = 0.1):
        super(Decoder, self).__init__()

        self.cell_type  = cell_type
        self.hidden_size = hidden_size

        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        self.dropout   = nn.Dropout(dropout)

        rnn_cls = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[cell_type]
        self.rnn = rnn_cls(
            input_size=embed_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )

        # Projection vers le vocabulaire cible
        self.fc_out = nn.Linear(hidden_size, output_vocab_size)

    def forward(self, token_in: torch.Tensor, hidden):
        """
        Effectue un seul pas de decodage.

        Args:
            token_in (Tensor): Token d'entree (batch,) — indices entiers.
            hidden           : Etat cache courant (compatible RNN/LSTM/GRU).

        Returns:
            tuple:
              - prediction (Tensor) : Logits (batch, output_vocab_size).
              - hidden              : Etat cache mis a jour.
        """
        # Ajout de la dimension temporelle : (batch,) -> (batch, 1)
        token_in = token_in.unsqueeze(1)

        embedded = self.dropout(self.embedding(token_in))  # (batch, 1, embed)
        output, hidden = self.rnn(embedded, hidden)         # output : (batch, 1, hidden)

        # Projection vers vocabulaire : (batch, output_vocab_size)
        prediction = self.fc_out(output.squeeze(1))

        return prediction, hidden


# =============================================================================
# Seq2Seq
# =============================================================================

class Seq2Seq(nn.Module):
    """
    Modele Sequence-to-Sequence combinant un Encoder et un Decoder.

    Caracteristiques :
      - Fonctionne avec RNN, LSTM et GRU sans modification.
      - Teacher Forcing : pendant l'entrainement, le vrai token cible
        est utilise comme entree du Decoder avec probabilite
        teacher_forcing_ratio, sinon la prediction precedente est utilisee.
      - La separation hidden/cell est geree automatiquement pour le LSTM.

    Args:
        encoder (Encoder): Module d'encodage.
        decoder (Decoder): Module de decodage.
        device  (torch.device): Device de calcul.
    """

    def __init__(self,
                 encoder: Encoder,
                 decoder: Decoder,
                 device:  torch.device):
        super(Seq2Seq, self).__init__()

        self.encoder = encoder
        self.decoder = decoder
        self.device  = device

        assert encoder.hidden_size == decoder.hidden_size, \
            "Encoder et Decoder doivent avoir le meme hidden_size."
        assert encoder.cell_type   == decoder.cell_type, \
            "Encoder et Decoder doivent utiliser le meme type de cellule."

    def forward(self,
                src:                  torch.Tensor,
                trg:                  torch.Tensor,
                teacher_forcing_ratio: float = 0.5) -> torch.Tensor:
        """
        Passe un batch source -> sequence cible.

        Args:
            src (Tensor): Sequences source (batch, src_len).
            trg (Tensor): Sequences cible  (batch, trg_len).
            teacher_forcing_ratio (float): Probabilite d'utiliser le vrai
                token cible comme entree suivante (defaut : 0.5).

        Returns:
            Tensor: Logits (trg_len - 1, batch, output_vocab_size).
                    (on ne predit pas le token <SOS>, d'ou trg_len-1 pas).
        """
        batch_size    = src.shape[0]
        trg_len       = trg.shape[1]
        output_vocab  = self.decoder.fc_out.out_features

        # Tenseur de sortie : on stocke les logits a chaque pas
        outputs = torch.zeros(trg_len - 1, batch_size, output_vocab,
                              device=self.device)

        # --- Encodage de la sequence source ---
        _, hidden = self.encoder(src)

        # --- Premier token d'entree : <SOS> (colonne 0 de trg) ---
        decoder_input = trg[:, 0]   # (batch,)

        # --- Boucle de decodage : genere trg_len - 1 tokens ---
        for t in range(trg_len - 1):

            # Un pas de decodage
            prediction, hidden = self.decoder(decoder_input, hidden)
            outputs[t] = prediction   # (batch, output_vocab_size)

            # Teacher Forcing : vrai token (trg[:, t+1]) ou prediction ?
            use_teacher = random.random() < teacher_forcing_ratio
            top1         = prediction.argmax(dim=1)               # (batch,)
            decoder_input = trg[:, t + 1] if use_teacher else top1

        return outputs   # (trg_len-1, batch, output_vocab_size)


# =============================================================================
# Fonction helper : construction d'un Seq2Seq complet
# =============================================================================

def build_seq2seq(src_vocab_size: int,
                  tgt_vocab_size: int,
                  embed_size:     int,
                  hidden_size:    int,
                  cell_type:      str,
                  device:         torch.device) -> Seq2Seq:
    """
    Instancie et retourne un Seq2Seq complet pret a l'emploi.

    Args:
        src_vocab_size (int): Taille vocabulaire source.
        tgt_vocab_size (int): Taille vocabulaire cible.
        embed_size     (int): Dimension des embeddings.
        hidden_size    (int): Dimension des etats caches.
        cell_type      (str): 'RNN', 'LSTM' ou 'GRU'.
        device         (torch.device): Device de calcul.

    Returns:
        Seq2Seq: Modele initialise et envoye sur device.
    """
    encoder = Encoder(src_vocab_size, embed_size, hidden_size, cell_type)
    decoder = Decoder(tgt_vocab_size, embed_size, hidden_size,
                      tgt_vocab_size, cell_type)

    model = Seq2Seq(encoder, decoder, device).to(device)

    # Initialisation de Xavier sur les poids (stabilite)
    for name, param in model.named_parameters():
        if param.dim() > 1:
            nn.init.xavier_uniform_(param)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  [{cell_type}] Modele construit — {n_params:,} parametres")

    return model


# =============================================================================
# Validation rapide de l'architecture
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  SmartEnergy AI — Validation Seq2Seq")
    print("=" * 60)

    device = torch.device("cpu")

    for cell in ["RNN", "LSTM", "GRU"]:
        model = build_seq2seq(
            src_vocab_size=3290,
            tgt_vocab_size=5945,
            embed_size=64,
            hidden_size=128,
            cell_type=cell,
            device=device,
        )

        # Batch fictif : 4 sequences de longueur 8
        src_dummy = torch.randint(1, 3290, (4, 8))
        trg_dummy = torch.randint(1, 5945, (4, 8))

        out = model(src_dummy, trg_dummy, teacher_forcing_ratio=0.5)
        print(f"  [{cell}] Output shape : {list(out.shape)}"
              f"  -> (trg_len-1={out.shape[0]}, batch=4, vocab={out.shape[2]})")

    print("\n  [OK] Les 3 architectures Seq2Seq sont valides.")
    print("=" * 60)

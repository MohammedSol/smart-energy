"""
=============================================================================
SmartEnergy AI — Partie 3 : RNN
Fichier  : src/part3_rnn/data_text_prep.py
Role     : Pipeline complet de preparation des donnees textuelles pour
           une tache de traduction Anglais -> Francais.
           Corpus reel : Tatoeba fra-eng (manythings.org).

Etapes couvertes :
  1. Telechargement et extraction automatiques de fra-eng.zip.
  2. Nettoyage / normalisation Unicode des paires de phrases.
  3. Filtrage (< 10 mots) et selection des 20 000 premieres paires.
  4. Construction des vocabulaires Anglais et Francais (Vocab).
  5. SeqDataset + collate_fn avec padding dynamique par batch.
  6. DataLoaders Train (80%) / Val (20%) prets a l'emploi.
=============================================================================
"""

import os
import sys
import re
import unicodedata
import zipfile
from collections import Counter

try:
    import requests as _requests
    _HAS_REQUESTS = True
except ImportError:
    import urllib.request as _urllib_req
    _HAS_REQUESTS = False

import torch
from torch.utils.data import Dataset, DataLoader, random_split
import torch.nn.utils.rnn as rnn_utils


# ---------------------------------------------------------------------------
# Chemins
# ---------------------------------------------------------------------------
_BASE_DIR    = os.path.normpath(os.path.join(os.path.dirname(__file__), "../.."))
_RAW_DIR     = os.path.join(_BASE_DIR, "data", "raw", "tatoeba")
_TATOEBA_URL = "https://www.manythings.org/anki/fra-eng.zip"
_ZIP_PATH    = os.path.join(_RAW_DIR, "fra-eng.zip")
_TXT_PATH    = os.path.join(_RAW_DIR, "fra.txt")

# Tokens speciaux
PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2
UNK_IDX = 3


# =============================================================================
# 1. Telechargement et extraction du corpus Tatoeba
# =============================================================================

def download_tatoeba(raw_dir: str = _RAW_DIR,
                     url:     str = _TATOEBA_URL,
                     txt_out: str = _TXT_PATH) -> str:
    """
    Telecharge l'archive fra-eng.zip depuis manythings.org, l'extrait
    et retourne le chemin vers fra.txt.

    Si fra.txt est deja present, le telechargement est ignore.

    Args:
        raw_dir (str): Dossier de destination (cree si absent).
        url     (str): URL de l'archive ZIP.
        txt_out (str): Chemin attendu de fra.txt apres extraction.

    Returns:
        str: Chemin absolu vers fra.txt.
    """
    os.makedirs(raw_dir, exist_ok=True)

    if os.path.isfile(txt_out):
        print(f"  [Tatoeba] Corpus deja present : {txt_out}")
        return txt_out

    print(f"  [Tatoeba] Telechargement depuis : {url}")

    _HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/125.0 Safari/537.36"
        )
    }

    if _HAS_REQUESTS:
        resp = _requests.get(url, headers=_HEADERS, stream=True, timeout=60)
        resp.raise_for_status()
        with open(_ZIP_PATH, "wb") as fout:
            for chunk in resp.iter_content(chunk_size=8192):
                fout.write(chunk)
    else:
        req = _urllib_req.Request(url, headers=_HEADERS)
        with _urllib_req.urlopen(req, timeout=60) as src, \
             open(_ZIP_PATH, "wb") as fout:
            fout.write(src.read())
    print(f"  [Tatoeba] Archive sauvegardee   : {_ZIP_PATH}")

    with zipfile.ZipFile(_ZIP_PATH, "r") as zf:
        zf.extractall(raw_dir)
    print(f"  [Tatoeba] Extraction terminee   : {raw_dir}")

    # Nettoyage de l'archive
    if os.path.isfile(_ZIP_PATH):
        os.remove(_ZIP_PATH)

    if not os.path.isfile(txt_out):
        raise FileNotFoundError(
            f"fra.txt introuvable apres extraction dans {raw_dir}"
        )
    return txt_out


# =============================================================================
# 2. Normalisation du texte
# =============================================================================

def unicode_to_ascii(s: str) -> str:
    """
    Convertit une chaine Unicode en ASCII en decomposant les caracteres
    accentues (NFD) puis en supprimant les diacritiques (Mn).

    Exemple : 'é' -> 'e',  'ç' -> 'c'

    Args:
        s (str): Chaine Unicode d'entree.

    Returns:
        str: Chaine ASCII sans accents.
    """
    return "".join(
        c for c in unicodedata.normalize("NFD", s)
        if unicodedata.category(c) != "Mn"
    )


def normalize_string(s: str) -> str:
    """
    Normalise une phrase pour le traitement NLP :
      1. Conversion Unicode -> ASCII.
      2. Passage en minuscules.
      3. Suppression des caracteres non alphabetiques (sauf . ! ?).
      4. Insertion d'un espace avant la ponctuation de fin (.!?)
         pour que tokenize() la traite comme un token distinct.

    Args:
        s (str): Phrase brute.

    Returns:
        str: Phrase normalisee.
    """
    s = unicode_to_ascii(s.lower().strip())
    s = re.sub(r"([.!?])", r" \1", s)          # Espace avant ponctuation
    s = re.sub(r"[^a-z.!?]+", r" ", s)         # Suppression caracteres non alpha
    return s.strip()


# =============================================================================
# 3. Lecture et filtrage des paires
# =============================================================================

def read_langs(txt_path: str = _TXT_PATH,
               max_len:  int = 10,
               max_pairs: int = 20_000) -> list:
    """
    Lit fra.txt et retourne des paires (anglais, francais) filtrees.

    Format de fra.txt : chaque ligne = "EN\tFR\t[attribution]"
    (separateur tabulation, col 0 = anglais, col 1 = francais).

    Filtrage applique :
      - Les deux phrases doivent avoir strictement moins de max_len mots.
      - On retient uniquement les max_pairs premieres paires valides.

    Args:
        txt_path  (str): Chemin vers fra.txt.
        max_len   (int): Longueur maximale en mots (defaut : 10).
        max_pairs (int): Nombre maximal de paires a conserver (defaut : 20 000).

    Returns:
        list[tuple[str, str]]: Liste de (phrase_en, phrase_fr) normalisees.
    """
    pairs = []
    with open(txt_path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue

            en = normalize_string(parts[0])
            fr = normalize_string(parts[1])

            # Filtrage longueur
            if len(en.split()) < max_len and len(fr.split()) < max_len:
                pairs.append((en, fr))

            if len(pairs) >= max_pairs:
                break

    print(f"  [read_langs] {len(pairs):,} paires conservees "
          f"(max_len={max_len}, max_pairs={max_pairs:,})")
    return pairs


# =============================================================================
# 4. Vocabulaire
# =============================================================================

class Vocab:
    """
    Vocabulaire pour une langue, avec tokens speciaux :
      <PAD> = 0  — rembourrage
      <SOS> = 1  — debut de sequence (Start Of Sentence)
      <EOS> = 2  — fin de sequence   (End Of Sentence)
      <UNK> = 3  — token inconnu

    Attributes:
        name    (str)          : Nom de la langue.
        word2idx (dict)        : Mot -> indice entier.
        idx2word (dict)        : Indice -> mot.
        size    (int, property): Taille totale du vocabulaire.
    """

    SPECIAL_TOKENS = ["<PAD>", "<SOS>", "<EOS>", "<UNK>"]

    def __init__(self, name: str):
        self.name    = name
        self.word2idx = {tok: idx for idx, tok in enumerate(self.SPECIAL_TOKENS)}
        self.idx2word = {idx: tok for tok, idx in self.word2idx.items()}

    @property
    def size(self) -> int:
        """Nombre total de tokens (speciaux + mots du corpus)."""
        return len(self.word2idx)

    def build_from_sentences(self, sentences: list, min_freq: int = 1) -> None:
        """
        Peuple le vocabulaire a partir d'une liste de phrases.

        Args:
            sentences (list[str]): Phrases normalisees.
            min_freq  (int)      : Frequence minimale pour inclure un mot.
        """
        counter = Counter()
        for sent in sentences:
            counter.update(sent.split())

        for word, freq in counter.items():
            if freq >= min_freq and word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx]  = word

    def encode(self, sentence: str) -> list:
        """
        Convertit une phrase en liste d'indices entiers.
        Les mots inconnus sont remplaces par <UNK>.

        Args:
            sentence (str): Phrase normalisee.

        Returns:
            list[int]: Sequence d'indices.
        """
        return [
            self.word2idx.get(w, UNK_IDX) for w in sentence.split()
        ]


# =============================================================================
# 5. Dataset et padding
# =============================================================================

class SeqDataset(Dataset):
    """
    Dataset PyTorch pour paires de sequences (source, target).

    Chaque sequence est encadree par <SOS> et <EOS>.
    """

    def __init__(self,
                 pairs:     list,
                 src_vocab: Vocab,
                 tgt_vocab: Vocab):
        """
        Args:
            pairs     (list[tuple])  : Paires (en, fr) normalisees.
            src_vocab (Vocab)        : Vocabulaire source (anglais).
            tgt_vocab (Vocab)        : Vocabulaire cible (francais).
        """
        self.pairs     = pairs
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        """
        Retourne (src_tensor, tgt_tensor) avec tokens SOS/EOS encadreurs.

        Returns:
            tuple[Tensor, Tensor]: Tenseurs 1D d'indices longs.
        """
        en, fr = self.pairs[idx]

        src_ids = [SOS_IDX] + self.src_vocab.encode(en) + [EOS_IDX]
        tgt_ids = [SOS_IDX] + self.tgt_vocab.encode(fr) + [EOS_IDX]

        return (torch.tensor(src_ids, dtype=torch.long),
                torch.tensor(tgt_ids, dtype=torch.long))


def collate_fn(batch: list):
    """
    Fonction de collation pour DataLoader.

    Padde les sequences au sein d'un batch a la longueur maximale
    du batch avec PAD_IDX (= 0), via pad_sequence.

    Args:
        batch (list[tuple[Tensor, Tensor]]): Liste de (src, tgt) du batch.

    Returns:
        tuple[Tensor, Tensor]:
            src_padded : (batch_size, max_src_len)
            tgt_padded : (batch_size, max_tgt_len)
    """
    src_seqs, tgt_seqs = zip(*batch)

    # pad_sequence attend (max_len, batch) -> on transpose ensuite
    src_padded = rnn_utils.pad_sequence(
        src_seqs, batch_first=True, padding_value=PAD_IDX
    )
    tgt_padded = rnn_utils.pad_sequence(
        tgt_seqs, batch_first=True, padding_value=PAD_IDX
    )

    return src_padded, tgt_padded


# =============================================================================
# 6. Pipeline global : get_nlp_dataloaders()
# =============================================================================

def get_nlp_dataloaders(batch_size:  int = 32,
                        val_ratio:   float = 0.20,
                        max_len:     int = 10,
                        max_pairs:   int = 20_000,
                        num_workers: int = 0,
                        seed:        int = 42):
    """
    Execute le pipeline complet de preparation NLP et retourne les
    DataLoaders et vocabulaires prets a l'emploi.

    Pipeline :
        download_tatoeba()
        -> read_langs()       (normalisation + filtrage)
        -> Vocab.build()      (anglais + francais)
        -> SeqDataset         (tokenisation + SOS/EOS)
        -> random_split       (80% train / 20% val)
        -> DataLoader x2      (avec collate_fn de padding)

    Args:
        batch_size  (int)  : Taille du batch (defaut : 32).
        val_ratio   (float): Proportion de validation (defaut : 0.20).
        max_len     (int)  : Longueur max des phrases en mots.
        max_pairs   (int)  : Nombre maximal de paires.
        num_workers (int)  : Processus de chargement parallele.
        seed        (int)  : Graine aleatoire pour le split.

    Returns:
        tuple:
            train_loader (DataLoader)
            val_loader   (DataLoader)
            src_vocab    (Vocab)   — anglais
            tgt_vocab    (Vocab)   — francais
            pairs        (list)    — paires nettoyees
    """
    # --- 1. Telechargement ---
    txt_path = download_tatoeba()

    # --- 2. Lecture et filtrage ---
    pairs = read_langs(txt_path, max_len=max_len, max_pairs=max_pairs)

    # --- 3. Construction des vocabulaires ---
    src_vocab = Vocab("english")
    tgt_vocab = Vocab("french")

    src_vocab.build_from_sentences([p[0] for p in pairs])
    tgt_vocab.build_from_sentences([p[1] for p in pairs])

    print(f"  Vocabulaire anglais  : {src_vocab.size:,} tokens")
    print(f"  Vocabulaire francais : {tgt_vocab.size:,} tokens")

    # --- 4. Dataset ---
    dataset = SeqDataset(pairs, src_vocab, tgt_vocab)

    # --- 5. Split ---
    n_val   = int(len(dataset) * val_ratio)
    n_train = len(dataset) - n_val

    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(dataset, [n_train, n_val],
                                      generator=generator)

    print(f"  Split — Train : {n_train:,} | Val : {n_val:,}")

    # --- 6. DataLoaders ---
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
    )

    return train_loader, val_loader, src_vocab, tgt_vocab, pairs


# =============================================================================
# Validation
# =============================================================================

if __name__ == "__main__":
    print("=" * 65)
    print("  SmartEnergy AI — Partie 3 : NLP Data Pipeline (Tatoeba)")
    print("=" * 65)

    train_loader, val_loader, src_vocab, tgt_vocab, pairs = \
        get_nlp_dataloaders(batch_size=4)

    # --- Taille des vocabulaires ---
    print("\n" + "-" * 65)
    print("  Vocabulaires construits")
    print("-" * 65)
    print(f"  Anglais  : {src_vocab.size:,} tokens")
    print(f"  Francais : {tgt_vocab.size:,} tokens")
    print(f"  Tokens speciaux : <PAD>=0, <SOS>=1, <EOS>=2, <UNK>=3")

    # --- Exemple de paire nettoyee ---
    print("\n" + "-" * 65)
    print("  Exemples de paires normalisees")
    print("-" * 65)
    for i, (en, fr) in enumerate(pairs[:5]):
        print(f"  [{i+1}] EN : {en}")
        print(f"       FR : {fr}")

    # --- Inspection d'un batch ---
    src_batch, tgt_batch = next(iter(train_loader))

    print("\n" + "-" * 65)
    print("  Inspection du premier batch (train_loader)")
    print("-" * 65)
    print(f"  Shape tenseur source (anglais)  : {src_batch.shape}")
    print(f"    -> (batch_size, max_src_len) = "
          f"({src_batch.shape[0]}, {src_batch.shape[1]})")
    print(f"  Shape tenseur target (francais) : {tgt_batch.shape}")
    print(f"    -> (batch_size, max_tgt_len) = "
          f"({tgt_batch.shape[0]}, {tgt_batch.shape[1]})")
    print(f"  dtype : {src_batch.dtype}")
    print(f"\n  Exemple sequence source (indices) :\n    {src_batch[0].tolist()}")
    print(f"  Decode : {[src_vocab.idx2word[i.item()] for i in src_batch[0]]}")

    print("\n" + "-" * 65)
    print(f"  train_loader : {len(train_loader)} batches")
    print(f"  val_loader   : {len(val_loader)} batches")
    print("-" * 65)
    print("  [OK] Pipeline NLP valide !")
    print("=" * 65)

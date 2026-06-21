# 🔋 SmartEnergy AI : Adaptation des architectures neuronales à la topologie des données

<div align="center">

[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![CIFAR-10](https://img.shields.io/badge/Dataset-CIFAR--10-blue?style=for-the-badge)](https://www.cs.toronto.edu/~kriz/cifar.html)
[![Tatoeba](https://img.shields.io/badge/Corpus-Tatoeba%20fra--eng-green?style=for-the-badge)](https://tatoeba.org/)
[![EMSI](https://img.shields.io/badge/Institution-EMSI-red?style=for-the-badge)](https://www.emsi.ma/)

</div>

---

## 📌 Résumé Scientifique

Ce projet de fin de module démontre expérimentalement l'importance du **biais inductif** (*inductive bias*) en Deep Learning :

> **Thèse centrale :** Il n'existe pas d'architecture universelle. La performance d'un réseau de neurones est conditionnée par l'adéquation entre sa structure et la topologie intrinsèque des données.

Trois architectures canoniques sont implémentées, évaluées et comparées sur des données de nature radicalement différente :

| Topologie | Nature des données | Architecture optimale | Biais inductif exploité |
|-----------|-------------------|----------------------|------------------------|
| **Tabulaire** | Indépendance des features | MLP | Aucun (baseline universel) |
| **Spatiale** | Localité & invariance translation | CNN | Partage de poids, convolution |
| **Séquentielle** | Ordre temporel & dépendances longues | RNN/LSTM/GRU | Mémoire récurrente, BPTT |

---

## 🗂️ Structure du Projet

```
smart-energy-ai/
│
├── 📓 main_demo.ipynb          ← MASTER NOTEBOOK (point d'entrée unique pour l'évaluation)
├── 🔧 build_notebook.py        ← Script de génération du notebook via nbformat
├── requirements.txt
├── .gitignore
├── README.md
│
├── data/                       ← [ignoré par .gitignore — téléchargement automatique]
│   ├── raw/
│   │   ├── grid_stability.csv  ← Dataset MLP (fourni manuellement)
│   │   └── tatoeba/fra.txt     ← Corpus NLP (téléchargé automatiquement)
│   └── real/                   ← CIFAR-10 (téléchargé automatiquement via torchvision)
│
├── notebooks/                  ← Graphiques générés automatiquement
│   ├── ablation_study.png      ← Courbes de loss (4 configs LeNet)
│   ├── feature_maps.png        ← Visualisation des activations conv1
│   └── rnn_comparison.png      ← Comparaison RNN vs LSTM vs GRU
│
└── src/
    ├── part1_mlp/
    │   ├── data_prep.py        ← Chargement, encodage, split, normalisation
    │   ├── model.py            ← SmartEnergyMLP (nn.Module) + nn.Sequential
    │   ├── train.py            ← Entraînement + comparaison des 3 initialisations
    │   └── evaluate.py         ← Métriques finales + matrice de confusion
    │
    ├── part2_cnn/
    │   ├── scratch_ops.py      ← Convolution & pooling manuels (from scratch)
    │   ├── data_vision_real.py ← Pipeline CIFAR-10 (torchvision)
    │   ├── cnn_model.py        ← Architecture LeNetSolar (32×32, 10 classes)
    │   ├── train_cnn.py        ← Entraînement LeNet sur CIFAR-10
    │   ├── ablation_and_visualize.py ← Étude d'ablation + Feature Maps
    │   └── mlp_vs_cnn.py       ← Benchmark comparatif
    │
    └── part3_rnn/
        ├── data_text_prep.py   ← Pipeline NLP : Tatoeba, Vocab, padding
        ├── seq2seq_models.py   ← Encoder / Decoder / Seq2Seq (RNN|LSTM|GRU)
        ├── train_compare.py    ← Entraînement comparatif + gradient clipping
        └── evaluate_translation.py ← Greedy Decode, Beam Search, Perplexité
```

---

## 🧠 Partie I — MLP sur Données Tabulaires

### Problème
Classification binaire de la **stabilité d'un réseau électrique** (`grid_stability.csv`) :
- **12 features** physiques continues (τ, puissance, réactions)
- **1 label** binaire : `stable` / `unstable`

### Architecture
```
Linear(12, 64) → ReLU → Linear(64, 32) → ReLU → Linear(32, 1)
Critère : BCEWithLogitsLoss | Optimiseur : Adam
```

### Expérimentation : Impact des stratégies d'initialisation des poids
| Stratégie | Description | Convergence observée |
|-----------|-------------|----------------------|
| **Xavier Uniforme** | Variance calibrée sur fan_in/fan_out | ✅ Meilleure et plus stable |
| **Gaussienne** | `Normal(0, 0.01)` | Convergence lente |
| **Constante** | Tous les poids = 0.1 | Symmetry breaking — sous-optimal |

> **Résultat :** Xavier confirme le principe de *proper weight initialization* pour des réseaux profonds.

---

## 🖼️ Partie II — CNN & Vision par Ordinateur (CIFAR-10)

### Dataset
**CIFAR-10** — 60 000 images couleur `3×32×32` réparties en **10 classes** (avion, voiture, oiseau, chat, cerf, chien, grenouille, cheval, bateau, camion).

### Phase 1 : Convolution from Scratch
Implémentation manuelle de la corrélation croisée 2D, max-pooling et average-pooling via NumPy, validée par comparaison avec `torch.nn.functional`.

### Phase 2 : Architecture LeNetSolar
Adaptation de LeNet-5 pour CIFAR-10 :
```
Conv2d(3→16, k=5, pad=2) → ReLU → MaxPool(2)   [16×16×16]
Conv2d(16→32, k=5, pad=2) → ReLU → MaxPool(2)  [32×8×8]
Flatten → Linear(2048, 120) → ReLU
Linear(120, 84) → ReLU → Linear(84, 10)
```

### Phase 3 : Étude d'Ablation Architecturale
Quatre variantes de `LeNetAblation` entraînées (2 epochs chacune) :

| Configuration | padding | stride | Conv 1×1 | Loss Ep.2 |
|---|---|---|---|---|
| **Base** | 2 | 1 | ✗ | **1.1098** ✅ |
| No Padding | 0 | 1 | ✗ | 1.1684 |
| Stride 2 | 2 | 2 | ✗ | 1.3008 ⚠️ |
| Avec Conv 1×1 | 2 | 1 | ✓ | **1.1242** ✅ |

> **Insight :** Le stride=2 dégrade les performances sur 32×32 : sous-échantillonner dès la 1ʳᵉ couche sur de petites images sacrifie trop d'information spatiale.

### Phase 4 : Benchmark MLP vs CNN

| Propriété | VisionMLP | LeNetSolar |
|---|---|---|
| Paramètres fc1 | **786 432** (3072×256) | ~10 000 |
| Paramètres totaux | ~787 000 | **~169 000** |
| Localité spatiale | ❌ | ✅ |
| Invariance translation | ❌ | Partielle ✅ |
| Loss après 3 epochs | Instable + sur-ajustement | Convergence stable |

---

## 📝 Partie III — RNN / Seq2Seq & Traduction Automatique

### Dataset
**Tatoeba fra-eng** — 20 000 paires de phrases filtrées (< 10 mots) :
- **Vocabulaire anglais :** 3 290 tokens
- **Vocabulaire français :** 5 945 tokens
- **Split :** 16 000 train / 4 000 val

### Architecture Seq2Seq
```
Encoder : Embedding → [RNN | LSTM | GRU] → hidden_state
Decoder : Embedding → [RNN | LSTM | GRU] → Linear(128, |V_fr|)
Teacher Forcing ratio : 0.5 | Gradient Clipping : max_norm=1.0
```

### Comparaison des cellules récurrentes (2 epochs, 300 batches)

| Architecture | Params | Epoch 1 Loss | Epoch 2 Loss | Durée CPU |
|---|---|---|---|---|
| **RNN vanilla** | 1 407 609 | 4.793 | **4.130** | 28s ✅ |
| **LSTM** | 1 556 601 | 4.904 | 4.155 | 43s |
| **GRU** | 1 506 937 | 4.885 | **4.122** | 43s |

> **Insight :** Le **GRU** offre un excellent compromis vitesse/performance. Le **LSTM** est le plus robuste pour les dépendances longues grâce à son cell state séparé.

### Stratégies de Décodage
| Stratégie | Principe | Avantage |
|---|---|---|
| **Greedy** | `argmax` à chaque pas | Rapide, O(1) |
| **Beam Search (k=3)** | Explore k hypothèses en parallèle | Meilleure séquence globale |

**Évaluation :** Perplexité sur `val_loader` (Teacher Forcing désactivé — mode auto-régressif réel).

---

## ⚙️ Installation et Exécution

### Prérequis
- Python ≥ 3.11
- Git

### 1. Cloner le dépôt
```bash
git clone https://github.com/MohammedSol/smart-energy.git
cd smart-energy-ai
```

### 2. Créer et activer l'environnement virtuel
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python -m venv .venv
source .venv/bin/activate
```

### 3. Installer les dépendances
```bash
pip install -r requirements.txt
```

> **Note :** `torchvision` (CIFAR-10) et `requests` (Tatoeba) sont inclus. Les datasets se téléchargent **automatiquement** au premier lancement.

### 4. ▶️ Lancer le Notebook principal

```bash
jupyter notebook main_demo.ipynb
```

Puis cliquer sur **"Run All"** (`Kernel > Restart & Run All`).

Le notebook exécute séquentiellement les 3 parties et affiche tous les graphiques inline.

> **Pour les évaluateurs :** Toute l'évaluation du projet se fait via `main_demo.ipynb`. Aucune autre manipulation n'est nécessaire.

### 5. Exécution unitaire (scripts individuels)
```bash
# Partie I — MLP
python -m src.part1_mlp.train
python -m src.part1_mlp.evaluate

# Partie II — CNN
python -m src.part2_cnn.ablation_and_visualize
python -m src.part2_cnn.mlp_vs_cnn

# Partie III — RNN
python -m src.part3_rnn.train_compare
python -m src.part3_rnn.evaluate_translation
```

---

## 📦 Dépendances principales

```
torch>=2.2.0
torchvision>=0.17.0
numpy>=1.26.0
pandas>=2.1.0
scikit-learn>=1.4.0
matplotlib>=3.8.0
seaborn>=0.13.0
requests>=2.31.0
nbformat>=5.9.0
```

---

## 📊 Graphiques générés

Tous les graphiques sont sauvegardés automatiquement dans `notebooks/` :

| Fichier | Contenu | Produit par |
|---|---|---|
| `ablation_study.png` | Courbes de loss (4 configs LeNet sur CIFAR-10) | `ablation_and_visualize.py` |
| `feature_maps.png` | Activations ReLU de conv1 (image CIFAR-10 réelle) | `ablation_and_visualize.py` |
| `rnn_comparison.png` | Loss par batch + Loss par epoch : RNN / LSTM / GRU | `train_compare.py` |

---

## 👤 Auteur & Crédits

| Champ | Détail |
|---|---|
| **Auteur** | Mohammed Solimani |
| **Module** | Deep Learning — EMSI |
| **Dépôt** | [github.com/MohammedSol/smart-energy](https://github.com/MohammedSol/smart-energy) |

---

<div align="center">

*Projet académique réalisé dans le cadre du cursus ingénierie à l'EMSI.*

</div>

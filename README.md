# ⚡ SmartEnergy AI

> Projet de Deep Learning sous **PyTorch** pour l'analyse et la prédiction de consommation énergétique intelligente.

---

## 📁 Structure du Projet

```
smart-energy-ai/
├── data/
│   ├── raw/            # Données brutes (non modifiées)
│   └── processed/      # Données nettoyées et transformées
├── notebooks/          # Notebooks Jupyter d'exploration & expérimentation
├── src/
│   ├── part1_mlp/      # Partie 1 — Perceptron Multicouche (MLP)
│   ├── part2_cnn/      # Partie 2 — Réseau de Neurones Convolutif (CNN)
│   └── part3_rnn/      # Partie 3 — Réseau Récurrent / LSTM (RNN)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🚀 Installation

```bash
# Cloner le dépôt
git clone <url-du-repo>
cd smart-energy-ai

# Créer un environnement virtuel
python -m venv venv
.\venv\Scripts\activate   # Windows

# Installer les dépendances
pip install -r requirements.txt
```

---

## 🧠 Parties du Projet

| Partie | Architecture | Objectif |
|--------|-------------|----------|
| **Part 1** | MLP (Multi-Layer Perceptron) | Régression/classification sur données tabulaires |
| **Part 2** | CNN (Convolutional Neural Network) | Extraction de motifs spatiaux |
| **Part 3** | RNN / LSTM | Prédiction de séries temporelles énergétiques |

---

## 🛠️ Technologies

- **Framework** : PyTorch ≥ 2.2
- **Langage** : Python ≥ 3.10
- **Visualisation** : Matplotlib, Seaborn, Plotly
- **Suivi** : TensorBoard

---

## 👤 Auteur

Projet réalisé dans le cadre du cours **Deep Learning — EMSI**.

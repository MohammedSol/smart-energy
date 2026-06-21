"""
build_notebook.py
=================
Script de construction du notebook principal main_demo.ipynb.
Executer depuis la racine du projet :

    python build_notebook.py

Necessite : pip install nbformat
"""

import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

# =============================================================================
# Construction des cellules
# =============================================================================

cells = []

# ---- Cellule 1 : Titre principal ----
cells.append(new_markdown_cell(
    "# Projet de Fin de Module : Deep Learning\n\n"
    "Ce notebook est le point d'entrée principal du projet. "
    "Il permet d'exécuter l'intégralité des pipelines d'entraînement "
    "et d'évaluation pour les données tabulaires (MLP), "
    "les images (CNN) et les séquences textuelles (RNN)."
))

# ---- Cellule 2 : En-tête Partie I ----
cells.append(new_markdown_cell(
    "## Partie I : MLP et Données Tabulaires\n"
    "Exécution du modèle Perceptron Multicouche sur le dataset `grid_stability.csv`.\n"
    "Pipeline : chargement, entraînement (3 initialisations), évaluation finale."
))

# ---- Cellule 3 : Lancement Partie I ----
cells.append(new_code_cell(
    "# NOTE : Verifiez que 'train' est bien le nom du script principal de la Partie I.\n"
    "# Les fichiers disponibles dans src/part1_mlp/ sont :\n"
    "#   - data_prep.py  (preparation des donnees)\n"
    "#   - model.py      (architecture MLP)\n"
    "#   - train.py      (entrainement + comparaison initialisations)\n"
    "#   - evaluate.py   (evaluation finale sur le jeu de test)\n"
    "# Decommenter la ligne souhaitee et l'executer :\n\n"
    "!python -m src.part1_mlp.train\n"
    "# !python -m src.part1_mlp.evaluate"
))

# ---- Cellule 4 : En-tête Partie II ----
cells.append(new_markdown_cell(
    "## Partie II : CNN, Vision par Ordinateur (CIFAR-10) et Ablation\n"
    "Exécution de l'étude d'ablation architecturale, extraction des feature maps "
    "et benchmark final MLP vs CNN sur le dataset réel CIFAR-10 (10 classes)."
))

# ---- Cellule 5 : Ablation ----
cells.append(new_code_cell(
    "# Etude d'ablation : compare 4 configurations de LeNetAblation (2 epochs chacune)\n"
    "# Produit : notebooks/ablation_study.png et notebooks/feature_maps.png\n\n"
    "!python -m src.part2_cnn.ablation_and_visualize"
))

# ---- Cellule 6 : MLP vs CNN ----
cells.append(new_code_cell(
    "# Benchmark MLP naif vs CNN : demonstre la superiorite des CNN sur les images\n"
    "# Rapport comparatif imprime directement dans la sortie de la cellule\n\n"
    "!python -m src.part2_cnn.mlp_vs_cnn"
))

# ---- Cellule 7 : Affichage visuels Partie II ----
cells.append(new_code_cell(
    "from IPython.display import Image, display\n"
    "\n"
    "print(\"--- Étude d'Ablation : Comparaison des 4 configurations ---\")\n"
    "display(Image(filename='notebooks/ablation_study.png'))\n"
    "\n"
    "print(\"--- Cartes de Caractéristiques (Feature Maps) — couche conv1 ---\")\n"
    "display(Image(filename='notebooks/feature_maps.png'))"
))

# ---- Cellule 8 : En-tête Partie III ----
cells.append(new_markdown_cell(
    "## Partie III : Modélisation Séquentielle (RNN, LSTM, GRU) et Seq2Seq\n"
    "Entraînement et comparaison des 3 architectures récurrentes (RNN vanilla, LSTM, GRU) "
    "sur le dataset réel **Tatoeba fra-eng** (20 000 paires de phrases Anglais → Français).\n\n"
    "Évaluation du décodage avec deux stratégies : **Greedy** et **Beam Search**."
))

# ---- Cellule 9 : Entraînement comparatif RNN/LSTM/GRU ----
cells.append(new_code_cell(
    "# Entrainement comparatif RNN / LSTM / GRU (2 epochs, gradient clipping)\n"
    "# Produit : notebooks/rnn_comparison.png\n\n"
    "!python -m src.part3_rnn.train_compare"
))

# ---- Cellule 10 : Affichage graphique comparaison RNN ----
cells.append(new_code_cell(
    "from IPython.display import Image, display\n"
    "\n"
    "print(\"--- Comparaison des Architectures Récurrentes (Loss par epoch) ---\")\n"
    "display(Image(filename='notebooks/rnn_comparison.png'))"
))

# ---- Cellule 11 : Évaluation traduction (Greedy + Beam Search + Perplexité) ----
cells.append(new_code_cell(
    "# Evaluation finale : Greedy Decode vs Beam Search + Perplexite sur val_loader\n\n"
    "!python -m src.part3_rnn.evaluate_translation"
))

# =============================================================================
# Assemblage et sauvegarde du notebook
# =============================================================================

nb = new_notebook(cells=cells)

# Metadonnees du kernel Python 3
nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3"
    },
    "language_info": {
        "name": "python",
        "version": "3.11.0"
    }
}

OUTPUT_PATH = "main_demo.ipynb"

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    nbformat.write(nb, f)

print(f"[OK] Notebook genere : {OUTPUT_PATH}")
print(f"     Cellules : {len(cells)} ({sum(1 for c in cells if c['cell_type'] == 'code')} code, "
      f"{sum(1 for c in cells if c['cell_type'] == 'markdown')} markdown)")

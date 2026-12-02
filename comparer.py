# -*- coding: utf-8 -*-
"""
Projet 2 - Comparer les modèles entraînés (lstm, attention, transformer).

Chaque entraînement Kaggle (une « Version ») produit un dossier sorties/<modele>/ avec
scores_test.json et journal.csv. Télécharge-les depuis l'onglet Output de chaque version et
range-les dans data_p2/sorties/ (sur ton PC) :  data_p2/sorties/lstm/, .../attention/, .../transformer/

Lancer dans Spyder : il affiche le tableau des scores du test et trace les courbes d'apprentissage.
Sorties : data_p2/sorties/comparaison.csv et courbes.png
"""
import json
import os

import matplotlib.pyplot as plt
import pandas as pd

import config2

MODELES = {"lstm": "CNN + LSTM", "attention": "CNN + LSTM + attention", "transformer": "CNN + Transformer",
           "transformer_v2": "CNN + Transformer v2",
           "attention_resnet": "ResNet-50 pré-entraîné + attention (repère)"}

# %% Tableau des scores du test
lignes = []
for m, nom in MODELES.items():
    f = os.path.join(config2.SORTIES, m, "scores_test.json")
    if os.path.exists(f):
        s = json.load(open(f))
        lignes.append({"modèle": nom, "BLEU-1": s["BLEU-1"], "BLEU-4": s["BLEU-4"], "CIDEr": s["CIDEr"],
                       "% « quality issues »": s["part_quality_issues"], "paramètres (M)": s["parametres"] / 1e6})
    else:
        print("Pas encore de résultats pour", m)
tableau = pd.DataFrame(lignes).round(1)
print(tableau.to_string(index=False))
tableau.to_csv(os.path.join(config2.SORTIES, "comparaison.csv"), index=False)

# %% Comparaison HONNÊTE : photos normales, décodage hybride (fichiers analyse_beam.csv d'analyser_beam.py)
# Le score global en greedy/beam est gonflé par la phrase « quality issues » : on compare ici sans elle.
lignes = []
for m, nom in MODELES.items():
    f = os.path.join(config2.SORTIES, m, "analyse_beam.csv")
    if os.path.exists(f):
        a = pd.read_csv(f)
        r = a[a["photos"].str.startswith("normales") & (a["décodage"] == "hybride")].iloc[0]
        lignes.append({"modèle": nom, "BLEU-1": r["BLEU-1"], "BLEU-4": r["BLEU-4"], "CIDEr": r["CIDEr"],
                       "% « quality issues »": r["% quality issues"]})
    else:
        print("Pas encore d'analyse_beam.csv pour", m, "(lancer evaluer.py puis analyser_beam.py)")
if lignes:
    honnete = pd.DataFrame(lignes).round(1).sort_values("CIDEr", ascending=False)
    print("\nPhotos normales, décodage hybride :\n", honnete.to_string(index=False))
    honnete.to_csv(os.path.join(config2.SORTIES, "comparaison_normales_hybride.csv"), index=False)

# %% Courbes d'apprentissage (une ligne par époque)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for m, nom in MODELES.items():
    f = os.path.join(config2.SORTIES, m, "journal.csv")
    if os.path.exists(f):
        j = pd.read_csv(f)
        axes[0].plot(j.epoque, j.perte_train, marker="o", label=nom)
        axes[1].plot(j.epoque, j.CIDEr, marker="o", label=nom)
axes[0].set(title="Perte d'entraînement", xlabel="époque", ylabel="cross-entropy")
axes[1].set(title="CIDEr sur la validation", xlabel="époque", ylabel="CIDEr")
for ax in axes:
    ax.legend()
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(config2.SORTIES, "courbes.png"), dpi=150)
plt.show()

# %% Les mêmes photos du test, légendées par chaque modèle
preds = {}
for m, nom in MODELES.items():
    f = os.path.join(config2.SORTIES, m, "predictions_test.csv")
    if os.path.exists(f):
        preds[nom] = pd.read_csv(f).set_index("image").prediction
if preds:
    ex = pd.DataFrame(preds)
    ex["une référence humaine"] = pd.read_csv(f).set_index("image").references.str.split(" \\| ").str[0]
    pd.set_option("display.max_colwidth", 60)
    print(ex.sample(8, random_state=0).to_string())

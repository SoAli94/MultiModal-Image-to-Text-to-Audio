# -*- coding: utf-8 -*-
"""
analyser_beam.py : analyse rapide (quelques secondes) de predictions_test_beam.csv, SANS regénérer.

Problème vu avec evaluer.py : le beam search choisit la phrase toute faite
« quality issues are too severe to recognize visual content » pour 66 % des photos (les humains : ~12 %).
C'est une phrase très probable mot après mot, donc le beam la préfère. Elle fait exploser le CIDEr sur les photos
où les 5 humains ont écrit la même phrase, mais ruine les photos normales.

Ce script compare 3 décodages :
  - greedy
  - beam
  - hybride : beam, SAUF si le beam dit « quality issues » alors que le greedy décrit quelque chose -> on garde le greedy
sur 2 groupes de photos :
  - toutes les photos du test
  - les photos « normales » : moins de la moitié des humains ont mis la phrase toute faite

Lancement (Anaconda Prompt, dossier du repo) :  python analyser_beam.py --modele transformer
"""
import argparse
import os

import numpy as np
import pandas as pd
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider

import config2
import donnees

p = argparse.ArgumentParser()
p.add_argument("--modele", default="transformer", help="nom du dossier dans sorties/")
args = p.parse_args()
DOSSIER = os.path.join(config2.SORTIES, args.modele)

df = pd.read_csv(os.path.join(DOSSIER, "predictions_test_beam.csv"), keep_default_na=False)
TOUTE_FAITE = " ".join(donnees.decouper("Quality issues are too severe to recognize visual content."))

refs = {r.image: [" ".join(donnees.decouper(x)) for x in r.references.split(" | ")] for r in df.itertuples()}
df["hybride"] = np.where((df.beam == TOUTE_FAITE) & (df.greedy != TOUTE_FAITE), df.greedy, df.beam)
# photo « normale » : moins de la moitié des légendes humaines sont la phrase toute faite
part_tf = {n: np.mean([x == TOUTE_FAITE for x in r]) for n, r in refs.items()}
normales = [n for n in df.image if part_tf[n] < 0.5]


def noter(noms, col):
    pred = dict(zip(df.image, df[col]))
    gts = {n: refs[n] for n in noms}
    res = {n: [pred[n] if pred[n] else "a"] for n in noms}
    b, _ = Bleu(4).compute_score(gts, res, verbose=0)
    c, _ = Cider().compute_score(gts, res)
    return {"BLEU-1": 100 * float(b[0]), "BLEU-4": 100 * float(b[3]), "CIDEr": 100 * float(c),
            "% quality issues": 100 * np.mean([pred[n] == TOUTE_FAITE for n in noms])}


lignes = []
for groupe, noms in [("toutes", list(df.image)), ("normales", normales)]:
    for col in ["greedy", "beam", "hybride"]:
        lignes.append({"photos": f"{groupe} ({len(noms)})", "décodage": col, **noter(noms, col)})
tableau = pd.DataFrame(lignes).round(1)
print(f"\nHumains : {100 * np.mean([v >= 0.5 for v in part_tf.values()]):.1f} % des photos ont la phrase "
      f"toute faite en majorité\n")
print(tableau.to_string(index=False))
tableau.to_csv(os.path.join(DOSSIER, "analyse_beam.csv"), index=False)
df.to_csv(os.path.join(DOSSIER, "predictions_test_beam.csv"), index=False)   # ajoute la colonne hybride
print("\nÉcrit :", os.path.join(DOSSIER, "analyse_beam.csv"))

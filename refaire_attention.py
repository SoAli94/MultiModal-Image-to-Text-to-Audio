# -*- coding: utf-8 -*-
"""
refaire_attention.py : refaire la figure d'attention sur une photo où le modèle RÉUSSIT.

evaluer.py avait choisi la photo au meilleur CIDEr, qui était une photo « Quality issues… »
(le modèle copiait la phrase toute faite des humains). Ici on choisit une vraie description :
  - le modèle ne dit pas « quality issues »,
  - la majorité des humains non plus,
  - la phrase fait au moins 6 mots,
  - parmi celles-là, la photo au meilleur CIDEr.

Prérequis : avoir lancé evaluer.py sur ce modèle (il crée predictions_test_beam.csv).
Lancement (Anaconda Prompt, dossier du repo) :
    python refaire_attention.py --modele attention            -> la meilleure photo
    python refaire_attention.py --modele attention --rang 2   -> la 3e meilleure, si la 1re ne te plaît pas
    python refaire_attention.py --modele attention --image VizWiz_test_00001234.jpg
Sortie : sorties/<modele>/attention_reussie.png
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import config2
import donnees
from modeles import ModeleLegende

p = argparse.ArgumentParser()
p.add_argument("--modele", default="attention", help="un modèle à attention : attention ou attention_resnet")
p.add_argument("--rang", type=int, default=0, help="0 = la meilleure photo, 1 = la 2e, etc.")
p.add_argument("--image", default=None, help="forcer une photo précise du test")
args = p.parse_args()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DOSSIER = os.path.join(config2.SORTIES, args.modele)
TF = " ".join(donnees.decouper("Quality issues are too severe to recognize visual content."))

# ---------------------------------------------------------------- choix de la photo
df = pd.read_csv(os.path.join(DOSSIER, "predictions_test_beam.csv"), keep_default_na=False)
part_tf = df.references.apply(lambda r: np.mean([" ".join(donnees.decouper(x)) == TF for x in r.split(" | ")]))
ok = df[(df.beam != TF) & (part_tf < 0.5) & (df.beam.str.split().str.len() >= 6)]
ok = ok.sort_values("cider_beam", ascending=False)
print("10 meilleures photos candidates :")
for i, r in enumerate(ok.head(10).itertuples()):
    print(f"  rang {i} | {r.image} | CIDEr {r.cider_beam:.0f} | modèle : {r.beam}")
nom = args.image or ok.iloc[args.rang].image
print("\nPhoto choisie :", nom)

# ---------------------------------------------------------------- modèle et légende
vocab = donnees.Vocabulaire.charger()
sauve = torch.load(os.path.join(DOSSIER, "meilleur.pt"), map_location=DEVICE)
modele = ModeleLegende(sauve["type"], len(vocab), sauve.get("encodeur", "cnn")).to(DEVICE)
modele.load_state_dict(sauve["modele"])
modele.eval()

photo = donnees.ouvrir("test", nom)
x = donnees.TRANSFO_EVAL(photo).unsqueeze(0).to(DEVICE)
with torch.no_grad():
    ids, al = modele.beam(x, k=3, max_len=config2.MAX_MOTS + 2)
if al is None:
    raise SystemExit("Ce modèle n'a pas d'attention : utilise --modele attention ou attention_resnet.")
phrase = vocab.decoder(ids)
mots = phrase.split()
print("Légende :", phrase)
humain = df.set_index("image").references[nom].split(" | ")[0] if nom in set(df.image) else ""

# ---------------------------------------------------------------- figure
redim, recadre = donnees.TRANSFO_EVAL.transforms[:2]          # la photo exactement comme le modèle la voit
img = np.asarray(recadre(redim(photo)))
al = al[:len(mots)].cpu().numpy().reshape(-1, 7, 7)
n = len(mots) + 1                                               # + la photo seule en premier
cols = min(n, 6)
lignes = int(np.ceil(n / cols))
fig, axes = plt.subplots(lignes, cols, figsize=(3 * cols, 3.3 * lignes), squeeze=False)
for k, ax in enumerate(axes.flat):
    ax.axis("off")
    if k == 0:
        ax.imshow(img)
        ax.set_title("photo", fontsize=12)
    elif k < n:
        ax.imshow(img)
        carte = torch.nn.functional.interpolate(torch.tensor(al[k - 1])[None, None], size=img.shape[:2],
                                                mode="bicubic")[0, 0]   # grille 7x7 -> 224x224, lissée
        ax.imshow(carte, cmap="jet", alpha=0.45)
        ax.set_title(mots[k - 1], fontsize=13)
plt.suptitle(f"Modèle : « {phrase} »" + (f"\nHumain : « {humain} »" if humain else ""), fontsize=12)
plt.tight_layout()
sortie = os.path.join(DOSSIER, "attention_reussie.png")
plt.savefig(sortie, dpi=120)
plt.show()
print("Écrit :", sortie)

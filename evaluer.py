# -*- coding: utf-8 -*-
"""
Projet 2 - Évaluer un modèle DÉJÀ entraîné, sans réentraîner (sur ton PC, GPU RTX 2050 ou CPU).

Prérequis sur le PC (une fois) :
  - data_p2\\images\\{train,val,test}   (images_256.zip dézippé)
  - data_p2\\legendes.csv et data_p2\\vocabulaire.json   (copiés depuis le Drive)
  - data_p2\\sorties\\<modele>\\meilleur.pt               (onglet Output de la version Kaggle)

Lancer depuis l'Anaconda Prompt, dans le dossier du dépôt :
    python evaluer.py --modele attention --beam 3

Ce que ça fait :
  1. Légendes du test en greedy ET en beam search (k = --beam) -> BLEU / CIDEr des deux.
  2. Analyse des erreurs : CIDEr moyen selon le défaut de la photo (floue, sombre, mal cadrée...).
  3. Figure de 8 photos du test : légende du modèle + une légende humaine.
  4. Modèle « attention » seulement : cartes d'attention (où le modèle regarde à chaque mot).
Tout est écrit dans data_p2\\sorties\\<modele>\\.
"""
import argparse
import json
import os
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import config2
import donnees
from modeles import ModeleLegende

try:
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
except ImportError:
    os.system("pip install -q pycocoevalcap")
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider

p = argparse.ArgumentParser()
p.add_argument("--modele", default="attention", help="nom du dossier dans sorties/ : lstm, attention, transformer, attention_resnet...")
p.add_argument("--beam", type=int, default=3)
p.add_argument("--max_photos", type=int, default=None, help="limiter le nombre de photos du test (test rapide)")
args = p.parse_args()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DOSSIER = os.path.join(config2.SORTIES, args.modele)
print("Appareil :", DEVICE, "| dossier :", DOSSIER)

vocab, _, _, ch_test, _, ds_test = donnees.preparer(batch_size=32, num_workers=0)
sauve = torch.load(os.path.join(DOSSIER, "meilleur.pt"), map_location=DEVICE)
modele = ModeleLegende(sauve["type"], len(vocab), sauve.get("encodeur", "cnn")).to(DEVICE)
modele.load_state_dict(sauve["modele"])
modele.eval()

photos = ds_test.images[:args.max_photos] if args.max_photos else ds_test.images
refs = ds_test.references
MAX = config2.MAX_MOTS + 2


def scores(pred):
    """Scores globaux + CIDEr de chaque photo."""
    noms = list(pred)
    gts = {n: [" ".join(donnees.decouper(r)) for r in refs[n]] for n in noms}
    res = {n: [pred[n] if pred[n] else "a"] for n in noms}
    b, _ = Bleu(4).compute_score(gts, res, verbose=0)
    c, par_photo = Cider().compute_score(gts, res)
    return ({"BLEU-1": 100 * float(b[0]), "BLEU-4": 100 * float(b[3]), "CIDEr": 100 * float(c)},
            dict(zip(gts.keys(), 100 * np.asarray(par_photo))))


# %% 1. Greedy contre beam search
print(f"\nLégendes de {len(photos)} photos du test (greedy, puis beam {args.beam})…")
greedy, beam, alphas = {}, {}, {}
for i, nom in enumerate(photos):
    x = donnees.TRANSFO_EVAL(donnees.ouvrir("test", nom)).unsqueeze(0).to(DEVICE)
    ids, _ = modele.generer(x, max_len=MAX)
    greedy[nom] = vocab.decoder(ids[0])
    ids, al = modele.beam(x, k=args.beam, max_len=MAX)
    beam[nom] = vocab.decoder(ids)
    if al is not None:
        alphas[nom] = al.cpu()
    if i % 1000 == 0:
        print(f"  {i}/{len(photos)}", flush=True)

s_greedy, _ = scores(greedy)
s_beam, cider_photo = scores(beam)
toute_faite = " ".join(donnees.decouper("Quality issues are too severe to recognize visual content."))
tableau = pd.DataFrame({"greedy": s_greedy, f"beam {args.beam}": s_beam}).T
tableau["% quality issues"] = [100 * np.mean([v == toute_faite for v in d.values()]) for d in (greedy, beam)]
tableau["mots différents utilisés"] = [len({m for v in d.values() for m in v.split()}) for d in (greedy, beam)]
print("\n", tableau.round(1))
tableau.round(2).to_csv(os.path.join(DOSSIER, "greedy_vs_beam.csv"))
pd.DataFrame({"image": photos, "greedy": [greedy[n] for n in photos], "beam": [beam[n] for n in photos],
              "cider_beam": [cider_photo[n] for n in photos],
              "references": [" | ".join(refs[n]) for n in photos]}).to_csv(
    os.path.join(DOSSIER, "predictions_test_beam.csv"), index=False)

# %% 2. Analyse des erreurs selon les défauts de la photo
df = pd.read_csv(config2.CSV_LEGENDES)
df = df[(df.split == "test") & df.image.isin(photos)]
DEFAUTS = ["flou", "trop_sombre", "trop_clair", "mal_cadre", "obstrue", "tourne", "texte_visible", "aucun_defaut"]
DEFAUTS = [d for d in DEFAUTS if d in df]
if DEFAUTS:
    # une photo « a » un défaut si au moins la moitié des annotateurs l'ont coché
    par_photo = df.groupby("image")[DEFAUTS].mean() >= 0.5
    par_photo["cider"] = pd.Series(cider_photo)
    lignes = [{"défaut": d, "photos": int(par_photo[d].sum()),
               "CIDEr avec": par_photo.cider[par_photo[d]].mean(),
               "CIDEr sans": par_photo.cider[~par_photo[d]].mean()} for d in DEFAUTS]
    analyse = pd.DataFrame(lignes).round(1)
    print("\nCIDEr (beam) selon le défaut de la photo :\n", analyse.to_string(index=False))
    analyse.to_csv(os.path.join(DOSSIER, "analyse_defauts.csv"), index=False)

# %% 3. Figure : 8 photos du test avec la légende du modèle
rng = np.random.default_rng(0)
choix = list(rng.choice(photos, size=min(8, len(photos)), replace=False))
fig, axes = plt.subplots(2, 4, figsize=(18, 10))
for ax, nom in zip(axes.flat, choix):
    ax.imshow(donnees.ouvrir("test", nom))
    ax.set_title(textwrap.fill("Modèle : " + beam[nom], 40) + "\n" + textwrap.fill("Humain : " + refs[nom][0], 40),
                 fontsize=9, loc="left")
    ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(DOSSIER, "exemples_test.png"), dpi=120)
plt.show()

# %% 4. Cartes d'attention (modèle « attention » seulement)
if alphas:
    nom = max(choix, key=lambda n: cider_photo[n])          # la photo la mieux légendée parmi les 8
    redim, recadre = donnees.TRANSFO_EVAL.transforms[:2]                # la photo exactement comme le modèle la voit
    img = np.asarray(recadre(redim(donnees.ouvrir("test", nom))))
    mots = beam[nom].split()
    al = alphas[nom][:len(mots)].numpy().reshape(-1, 7, 7)
    n = len(mots)
    cols = min(n, 6)
    lignes_fig = int(np.ceil(n / cols))
    fig, axes = plt.subplots(lignes_fig, cols, figsize=(3 * cols, 3.2 * lignes_fig), squeeze=False)
    for k, ax in enumerate(axes.flat):
        ax.axis("off")
        if k < n:
            ax.imshow(img)
            carte = torch.nn.functional.interpolate(torch.tensor(al[k])[None, None], size=img.shape[:2],
                                                    mode="bicubic")[0, 0]   # 7x7 -> 224x224, lissé
            ax.imshow(carte, cmap="jet", alpha=0.45)
            ax.set_title(mots[k], fontsize=12)
    plt.suptitle(f"Où regarde le modèle à chaque mot : « {beam[nom]} »", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(DOSSIER, "attention.png"), dpi=120)
    plt.show()

with open(os.path.join(DOSSIER, "scores_test_beam.json"), "w") as f:
    json.dump({"greedy": s_greedy, f"beam{args.beam}": s_beam}, f, indent=1)
print("\nFichiers écrits dans", DOSSIER)

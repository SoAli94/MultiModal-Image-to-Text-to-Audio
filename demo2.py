# -*- coding: utf-8 -*-
"""
Projet 2 - DÉMONSTRATION : photo -> légende (notre modèle from scratch) -> lecture à voix haute.

C'est l'usage réel visé : une personne aveugle prend une photo, le téléphone lui dit ce qu'il y a dessus.
La voix vient de pyttsx3 (synthèse vocale du système, Windows) : ce n'est PAS notre modèle, juste la
sortie audio. Installation une fois dans l'Anaconda Prompt :  pip install pyttsx3

Prérequis (comme evaluer.py) : data_p2\\images\\test, data_p2\\legendes.csv, data_p2\\vocabulaire.json,
data_p2\\sorties\\<MODELE>\\meilleur.pt

Dans Spyder, cellule par cellule (Ctrl+Entrée) :
  1. « Préparation » une fois ;
  2. demo_hasard()                       -> une photo du TEST au hasard (jamais vue à l'entraînement)
     demo_perso(r"C:\\...\\photo.jpg")     -> ta propre photo (ou un lien internet direct vers une image)
"""

# %% Préparation (une seule fois)
import os
import random
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

import config2
import donnees
from modeles import ModeleLegende

MODELE = "transformer_v2"   # meilleur modèle FROM SCRATCH (CIDEr 33.3 photos normales). Repère pré-entraîné : "attention_resnet"
BEAM = 3

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
vocab = donnees.Vocabulaire.charger()
sauve = torch.load(os.path.join(config2.SORTIES, MODELE, "meilleur.pt"), map_location=DEVICE)
modele = ModeleLegende(sauve["type"], len(vocab), sauve.get("encodeur", "cnn")).to(DEVICE)
modele.load_state_dict(sauve["modele"])
modele.eval()
print(f"Modèle « {MODELE} » chargé sur {DEVICE}")

import pandas as pd
_df = pd.read_csv(config2.CSV_LEGENDES)
_test = _df[_df.split == "test"]
REFS = _test.groupby("image").legende.apply(list).to_dict()
PHOTOS_TEST = [p for p in REFS if os.path.exists(os.path.join(config2.IMAGES, "test", p))]

# Voix : pyttsx3 (Windows). Bug connu de pyttsx3 dans Spyder : le même moteur ne parle qu'une fois.
# -> on crée un moteur NEUF à chaque phrase.
try:
    import pyttsx3
    VOIX_OK = True
except ImportError:
    VOIX_OK = False
    print("Pas de voix : pip install pyttsx3")


def _voix_anglaise(moteur):
    for v in moteur.getProperty("voices"):
        if any(k in (v.name + v.id).lower() for k in ("english", "en-us", "en_us", "en-gb", "zira", "david")):
            return v
    return None


def dire(phrase):
    if not VOIX_OK:
        return
    moteur = pyttsx3.init()
    moteur.setProperty("rate", 160)
    v = _voix_anglaise(moteur)
    if v is not None:
        moteur.setProperty("voice", v.id)
    moteur.say(phrase)
    moteur.runAndWait()
    moteur.stop()
    del moteur


def legender(photo):
    """Photo PIL -> (légende, alphas ou None)."""
    x = donnees.TRANSFO_EVAL(photo.convert("RGB")).unsqueeze(0).to(DEVICE)
    ids, alphas = modele.beam(x, k=BEAM, max_len=config2.MAX_MOTS + 2)
    return vocab.decoder(ids), alphas


def afficher(photo, legende, alphas=None, references=None):
    mots = legende.split()
    avec_att = alphas is not None and len(mots) > 0
    fig = plt.figure(figsize=(14, 6) if avec_att else (7, 7))
    ax = fig.add_subplot(1, 2, 1) if avec_att else fig.add_subplot(1, 1, 1)
    ax.imshow(photo)
    ax.axis("off")
    titre = textwrap.fill("Modèle : " + legende, 60)
    if references:
        titre += "\n\n" + textwrap.fill("Humain : " + references[0], 60)   # retour à la ligne entre les deux
    ax.set_title(titre, fontsize=11, loc="left")
    if avec_att:   # petite grille : où le modèle regarde pour les 6 premiers mots
        redim, recadre = donnees.TRANSFO_EVAL.transforms[:2]
        img = np.asarray(recadre(redim(photo.convert("RGB"))))
        al = alphas[:len(mots)].cpu().numpy().reshape(-1, 7, 7)
        for k in range(min(6, len(mots))):
            a = fig.add_subplot(2, 6, 4 + k + (k // 3) * 3)
            a.imshow(img)
            carte = torch.nn.functional.interpolate(torch.tensor(al[k])[None, None], size=img.shape[:2],
                                                    mode="bicubic")[0, 0]   # 7x7 -> 224x224, lissé
            a.imshow(carte, cmap="jet", alpha=0.45)
            a.set_title(mots[k], fontsize=10)
            a.axis("off")
    plt.tight_layout()
    plt.show(block=False)   # n'attend pas qu'on ferme la fenêtre : l'audio part pendant l'affichage
    plt.pause(0.5)          # laisse le temps à la fenêtre de se dessiner avant la voix
    print("Légende :", legende)
    if references:
        print("Légendes humaines :")
        for r in references:
            print("   -", r)


# %% Démo
def demo_hasard(graine=None):
    """Une photo du TEST au hasard, légendée puis lue à voix haute."""
    nom = random.Random(graine).choice(PHOTOS_TEST)
    photo = donnees.ouvrir("test", nom)
    print("Photo :", os.path.join(config2.IMAGES, "test", nom))   # chemin à réutiliser dans demo_perso(r"...")
    legende, alphas = legender(photo)
    afficher(photo, legende, alphas, REFS[nom])
    dire(legende)


def demo_perso(photo_ou_lien):
    """Ta propre photo : chemin sur le PC, ou lien internet direct vers une image (.jpg / .png)."""
    if str(photo_ou_lien).startswith("http"):
        import io
        import urllib.request
        req = urllib.request.Request(photo_ou_lien, headers={"User-Agent": "Mozilla/5.0"})
        photo = Image.open(io.BytesIO(urllib.request.urlopen(req, timeout=20).read())).convert("RGB")
    elif os.path.exists(photo_ou_lien):
        photo = Image.open(photo_ou_lien).convert("RGB")
    else:
        print("Image introuvable :", photo_ou_lien)
        return
    legende, alphas = legender(photo)
    afficher(photo, legende, alphas)
    dire(legende)


demo_hasard()
 # demo_perso(r"C:\Users\salah\Documents\data_p2\images\test\VizWiz_test_00007305.jpg")


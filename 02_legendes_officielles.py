# -*- coding: utf-8 -*-
"""
Projet 2 - Étape 1 bis : construire legendes.csv avec le BON découpage.

Constat (01_explorer_legendes.py + vérification dans Colab) :
  - le gros CSV « project_all_metadata » numérote le val autrement que le dossier d'images
    (VizWiz_val_000000028000.jpg contre VizWiz_val_00000000.jpg) : 0 photo du val en commun ;
  - les annotations OFFICIELLES du challenge (annotations.zip : train.json, val.json) collent
    parfaitement aux dossiers : 23 431 photos train et 7 750 photos val, toutes présentes ;
  - test.json n'a PAS de légendes (le challenge les cachait) ; mais le gros CSV, lui, a les
    légendes des 8 000 photos du test, avec les bons noms.

Donc :  train + val  <- train.json / val.json (officiels)
        test         <- les lignes « test » du legendes.csv fait par 01_explorer_legendes.py

À lancer dans Colab (après la cellule de démarrage) :  !python 02_legendes_officielles.py
"""
import json
import os
import shutil

import pandas as pd

import config2

ANCIEN = os.path.join(config2.DONNEES, "legendes_metadata.csv")   # sauvegarde de la version d'avant
if not os.path.exists(ANCIEN):
    shutil.copy(config2.CSV_LEGENDES, ANCIEN)
ancien = pd.read_csv(ANCIEN)

morceaux = []
for split in ["train", "val"]:
    with open(os.path.join(config2.ANNOTATIONS, split + ".json"), encoding="utf-8") as f:
        j = json.load(f)
    noms = {im["id"]: im["file_name"] for im in j["images"]}
    a = pd.DataFrame(j["annotations"])
    print(f"{split} : {len(noms)} photos, {len(a)} légendes, dont rejetées : {int(a.get('is_rejected', pd.Series(0)).sum())}")
    if "is_rejected" in a:
        a = a[~a.is_rejected.astype(bool)]
    morceaux.append(pd.DataFrame({
        "image": a.image_id.map(noms),
        "legende": a.caption.str.replace(r"[\r\n]+", " ", regex=True).str.strip(),
        "split": split,
        "toute_faite": a.is_precanned.astype(int) if "is_precanned" in a else 0,
        "texte_visible": a.text_detected.astype(int) if "text_detected" in a else pd.NA,
    }))

test = ancien[ancien.split == "test"]
print(f"test : {test.image.nunique()} photos, {len(test)} légendes (depuis le gros CSV)")
morceaux.append(test)

df = pd.concat(morceaux, ignore_index=True)
df = df[df.legende.fillna("") != ""]
df.to_csv(config2.CSV_LEGENDES, index=False)
print("\n", df.groupby("split").agg(photos=("image", "nunique"), legendes=("legende", "size")))
print("\nSauvegardé :", config2.CSV_LEGENDES, "(ancienne version :", ANCIEN, ")")

# le vocabulaire dépend du train : on l'efface pour qu'il soit reconstruit avec le nouveau train
if os.path.exists(config2.VOCAB):
    os.remove(config2.VOCAB)
    print("Ancien vocabulaire supprimé : il sera reconstruit au prochain lancement de donnees.py")

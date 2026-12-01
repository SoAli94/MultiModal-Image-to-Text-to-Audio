# -*- coding: utf-8 -*-
"""
Projet 2 - Étape 1 : explorer les légendes VizWiz et en faire un fichier propre.

Le fichier brut (VizWiz_captions_project_all_metadata.csv, 80 Mo) a UNE LIGNE PAR LÉGENDE :
une image apparaît ~5 fois (5 annotateurs). Il contient aussi beaucoup d'infos dont on n'a
pas besoin (temps de travail, identifiants des annotateurs...).

On garde : IMG (nom de la photo), IMG_CAPTION_SPELLCHECKED (la légende, orthographe corrigée),
TRAIN_VAL_TEST (le split), et les défauts de la photo (flou, sombre, mal cadré...) pour
l'analyse. On retire les légendes rejetées (IS_REJECTED = 1).

Sortie : data_p2/legendes.csv  (image, legende, split, + colonnes de défauts)
À lancer dans Spyder (cellule par cellule) ; ensuite copier legendes.csv dans MyDrive/data_p2/.
"""

# %% Lecture
import io
import re
from collections import Counter

import pandas as pd

import config2

# Le fichier mélange deux encodages : surtout de l'UTF-8, mais quelques lignes en Windows-1252
# (par ex. l'apostrophe « ´ »). On décode donc ligne par ligne : UTF-8 si possible, sinon cp1252.
def lire_ligne(octets):
    try:
        return octets.decode("utf-8")
    except UnicodeDecodeError:
        return octets.decode("cp1252", errors="replace")

with open(config2.CSV_BRUT, "rb") as f:
    texte = "".join(lire_ligne(l) for l in f)
brut = pd.read_csv(io.StringIO(texte), dtype=str)
print("Fichier brut :", brut.shape[0], "lignes,", brut.shape[1], "colonnes")
print(brut[["IMG", "IMG_CAPTION_SPELLCHECKED", "TRAIN_VAL_TEST", "IS_REJECTED"]].head())

# %% Nettoyage
DEFAUTS = {"Q_ISSUE_BLR": "flou", "Q_ISSUE_BRT": "trop_clair", "Q_ISSUE_DRK": "trop_sombre",
           "Q_ISSUE_OBS": "obstrue", "Q_ISSUE_FRM": "mal_cadre", "Q_ISSUE_ROT": "tourne",
           "Q_ISSUE_OTH": "autre_defaut", "Q_ISSUE_NONE": "aucun_defaut", "TEXT_DETECT": "texte_visible"}

df = brut[brut.IS_REJECTED.fillna("0") == "0"]
df = df[["IMG", "IMG_CAPTION_SPELLCHECKED", "TRAIN_VAL_TEST", *DEFAUTS]].rename(
    columns={"IMG": "image", "IMG_CAPTION_SPELLCHECKED": "legende", "TRAIN_VAL_TEST": "split", **DEFAUTS})
# ATTENTION : la colonne TRAIN_VAL_TEST de ce fichier ne suit PAS le découpage officiel
# (elle donne 26 941 images au train alors que train.zip n'en contient que 23 954).
# Le vrai split est dans le nom de la photo : VizWiz_train_..., VizWiz_val_..., VizWiz_test_...
# C'est aussi comme ça que les dossiers d'images sont rangés, donc on prend celui-là.
print("Colonne TRAIN_VAL_TEST du fichier :", df.split.str.lower().value_counts().to_dict())
df["split"] = df.image.str.extract(r"VizWiz_(train|val|test)_", expand=False)
print("Split d'après le nom des photos  :", df.split.value_counts().to_dict())
print("Photos dont le nom ne donne pas le split :", df.split.isna().sum(), "légendes, ex. :",
      df.image[df.split.isna()].unique()[:5].tolist())
# La page VizWiz prévient : certaines légendes contiennent un caractère "\r" parasite
df["legende"] = df.legende.fillna("").str.replace(r"[\r\n]+", " ", regex=True).str.strip()
df = df[df.legende != ""]
for c in DEFAUTS.values():
    df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)

print("\nAprès retrait des légendes rejetées :", len(df), "légendes")
print("Rejetées :", len(brut) - len(df))

# %% Chiffres clés par split
resume = df.groupby("split").agg(images=("image", "nunique"), legendes=("legende", "size"))
resume["legendes_par_image"] = (resume.legendes / resume.images).round(2)
print("\n", resume)

# %% Les légendes « toutes faites »
# Quand la photo est inutilisable, l'annotateur choisit une phrase fixe.
# Important : si elle est trop fréquente, le modèle apprendra à la répéter.
TOUTE_FAITE = "Quality issues are too severe to recognize visual content."
df["toute_faite"] = (df.legende == TOUTE_FAITE).astype(int)
print("\nLégendes « Quality issues are too severe... » :",
      df.toute_faite.sum(), f"({100 * df.toute_faite.mean():.1f} %)")
print("Les 10 légendes les plus fréquentes :")
print(df.legende.value_counts().head(10))

# %% Longueur des légendes (en mots) -> sert à choisir la longueur max du décodeur
def mots(phrase):
    return re.findall(r"[a-z0-9']+", phrase.lower())

df["nb_mots"] = df.legende.map(lambda s: len(mots(s)))
print("\nLongueur (mots) :")
print(df.nb_mots.describe(percentiles=[0.5, 0.9, 0.95, 0.99]).round(1))

# %% Vocabulaire (sur le train seulement : le modèle ne doit rien savoir du val/test)
compte = Counter(m for s in df[df.split == "train"].legende for m in mots(s))
print("\nMots différents dans le train :", len(compte))
for seuil in [1, 3, 5, 10]:
    print(f"  mots vus au moins {seuil:>2} fois : {sum(1 for c in compte.values() if c >= seuil)}")
print("Les 20 mots les plus fréquents :", [m for m, _ in compte.most_common(20)])

# %% Défauts des photos (part des légendes où l'annotateur a coché le défaut)
print("\nDéfauts signalés (% des légendes) :")
print((100 * df[list(DEFAUTS.values())].mean()).round(1).sort_values(ascending=False))

# %% Sauvegarde du fichier propre
df.drop(columns="nb_mots").to_csv(config2.CSV_LEGENDES, index=False)
print("\nSauvegardé :", config2.CSV_LEGENDES)
print("-> copie-le dans MyDrive/data_p2/ sur Google Drive pour Colab.")

# -*- coding: utf-8 -*-
"""Projet 2 - VizWiz captioning : chemins et réglages communs.
Le même fichier marche sur ton PC (Spyder), dans Colab et dans Kaggle : il détecte où il tourne."""
import os

SUR_KAGGLE = os.path.exists("/kaggle/working")
SUR_COLAB = os.path.exists("/content") and not SUR_KAGGLE

if SUR_KAGGLE:
    DONNEES = "/kaggle/working/data_p2"             # legendes.csv + vocabulaire.json + sorties (sauvés)
    IMAGES = "/tmp/images"                          # images : hors de /kaggle/working pour ne pas les sauvegarder
elif SUR_COLAB:
    DONNEES = "/content/drive/MyDrive/data_p2"     # Google Drive
    IMAGES = "/content/images"                      # images dézippées sur le disque de Colab
else:
    DONNEES = r"C:\Users\salah\Documents\data_p2"   # ton PC
    IMAGES = os.path.join(DONNEES, "images")        # (pas utilisé sur le PC pour l'instant)

ANNOTATIONS = os.path.join(DONNEES, "annotations")
CSV_BRUT = os.path.join(ANNOTATIONS, "VizWiz_captions_project_all_metadata.csv")
CSV_LEGENDES = os.path.join(DONNEES, "legendes.csv")   # version propre : image, légende, split
SORTIES = os.path.join(DONNEES, "sorties")

# --- Réglages fixés à partir de 01_explorer_legendes.py ---
SEUIL_VOCAB = 5        # un mot entre dans le vocabulaire s'il apparaît >= 5 fois dans le train (~7 600 mots)
MAX_MOTS = 22          # on coupe les légendes à 22 mots (97 % des légendes font moins)
TAILLE_IMAGE = 224     # taille des images données au CNN
VOCAB = os.path.join(DONNEES, "vocabulaire.json")

# -*- coding: utf-8 -*-
"""
Projet 2 - Les données : vocabulaire + chargement (image, légende) pour PyTorch.

1) Vocabulaire : chaque mot fréquent du TRAIN reçoit un numéro. Le modèle ne manipule que des
   numéros ; 4 « mots » spéciaux :
     <pad> = 0  (remplissage pour que toutes les phrases d'un batch aient la même longueur)
     <debut> = 1, <fin> = 2  (le décodeur commence à <debut> et s'arrête quand il produit <fin>)
     <inconnu> = 3  (mot trop rare pour être dans le vocabulaire)
2) Dataset :
   - train : un exemple = UNE légende (et sa photo). Une photo apparaît donc ~5 fois par époque,
     avec 5 phrases différentes : le modèle apprend qu'il y a plusieurs bonnes descriptions.
   - val / test : un exemple = UNE photo, avec ses ~5 légendes de référence (pour BLEU, CIDEr...).
3) Transformations des images :
   - train : recadrage aléatoire + variations de couleur (data augmentation, cours CNN) ;
     PAS de miroir horizontal : beaucoup de photos contiennent du texte, qui serait inversé.
   - val / test : redimensionnement + recadrage au centre, toujours pareil.
"""
import json
import os
import re
from collections import Counter

import pandas as pd
import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import config2

PAD, DEBUT, FIN, INCONNU = 0, 1, 2, 3
SPECIAUX = ["<pad>", "<debut>", "<fin>", "<inconnu>"]


def decouper(phrase):
    """'A can of soup, on a table.' -> ['a', 'can', 'of', 'soup', 'on', 'a', 'table']"""
    return re.findall(r"[a-z0-9']+", str(phrase).lower())


# ---------------------------------------------------------------- vocabulaire
class Vocabulaire:
    def __init__(self, mots):
        self.mots = list(mots)                                    # numéro -> mot
        self.index = {m: i for i, m in enumerate(self.mots)}      # mot -> numéro

    def __len__(self):
        return len(self.mots)

    @classmethod
    def construire(cls, phrases, seuil=config2.SEUIL_VOCAB):
        compte = Counter(m for p in phrases for m in decouper(p))
        gardes = sorted([m for m, c in compte.items() if c >= seuil], key=lambda m: -compte[m])
        return cls(SPECIAUX + gardes)

    def encoder(self, phrase, max_mots=config2.MAX_MOTS):
        ids = [self.index.get(m, INCONNU) for m in decouper(phrase)[:max_mots]]
        return [DEBUT] + ids + [FIN]

    def decoder(self, ids):
        mots = []
        for i in ids:
            i = int(i)
            if i == FIN:
                break
            if i not in (PAD, DEBUT):
                mots.append(self.mots[i])
        return " ".join(mots)

    def sauver(self, chemin=config2.VOCAB):
        with open(chemin, "w", encoding="utf-8") as f:
            json.dump(self.mots, f)

    @classmethod
    def charger(cls, chemin=config2.VOCAB):
        with open(chemin, encoding="utf-8") as f:
            return cls(json.load(f))


# ---------------------------------------------------------------- images
MOY, ECT = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]   # simple mise à l'échelle des pixels (pas de poids pré-entraînés)
T = config2.TAILLE_IMAGE

TRANSFO_TRAIN = transforms.Compose([
    transforms.RandomResizedCrop(T, scale=(0.7, 1.0)),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize(MOY, ECT),
])
# v2 : augmentation un peu plus forte, proche des défauts réels des photos VizWiz (flou de bougé, lumière)
TRANSFO_TRAIN_V2 = transforms.Compose([
    transforms.RandomResizedCrop(T, scale=(0.7, 1.0)),
    transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.3),   # flou léger, 1 photo sur 3
    transforms.ColorJitter(0.3, 0.3, 0.3),
    transforms.ToTensor(),
    transforms.Normalize(MOY, ECT),
])
TRANSFO_EVAL = transforms.Compose([
    transforms.Resize(T),
    transforms.CenterCrop(T),
    transforms.ToTensor(),
    transforms.Normalize(MOY, ECT),
])


def ouvrir(split, nom):
    return Image.open(os.path.join(config2.IMAGES, split, nom)).convert("RGB")


# ---------------------------------------------------------------- datasets
class LegendesTrain(Dataset):
    """Un exemple = (photo, une légende encodée)."""
    def __init__(self, df, vocab, transfo=None):
        self.transfo = transfo or TRANSFO_TRAIN
        self.images = df.image.tolist()
        self.legendes = [torch.tensor(vocab.encoder(p)) for p in df.legende]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transfo(ouvrir("train", self.images[i])), self.legendes[i]


class PhotosEval(Dataset):
    """Un exemple = (photo, nom de la photo) ; les légendes de référence sont dans self.references."""
    def __init__(self, df, split):
        self.split = split
        self.references = df.groupby("image").legende.apply(list).to_dict()
        self.images = sorted(self.references)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return TRANSFO_EVAL(ouvrir(self.split, self.images[i])), self.images[i]


def assembler_train(batch):
    """Met les légendes d'un batch à la même longueur avec <pad>."""
    images, legendes = zip(*batch)
    return torch.stack(images), pad_sequence(legendes, batch_first=True, padding_value=PAD)


def assembler_eval(batch):
    images, noms = zip(*batch)
    return torch.stack(images), list(noms)


# ---------------------------------------------------------------- tout en un
TOUTE_FAITE = "Quality issues are too severe to recognize visual content."


def preparer(batch_size=64, num_workers=2, verifier_images=True, v2=False):
    """Renvoie vocab, chargeur train, chargeur val, chargeur test (+ datasets d'éval pour les références)."""
    df = pd.read_csv(config2.CSV_LEGENDES)
    sans_split = df.split.isna()
    if sans_split.any():   # photos dont le nom ne dit pas train / val / test : on les écarte
        print(f"Légendes sans split (écartées) : {sans_split.sum()}, ex. : {df.image[sans_split].unique()[:3].tolist()}")
        df = df[~sans_split]
    if verifier_images:   # on ne garde que les photos réellement présentes dans le dossier
        dossiers = {s: os.path.join(config2.IMAGES, s) for s in ["train", "val", "test"]}
        presentes = {s: set(os.listdir(d)) if os.path.isdir(d) else set() for s, d in dossiers.items()}  # dossier absent (ex. PC avec seulement test) = 0 photo
        avant = len(df)
        df = df[[im in presentes[s] for im, s in zip(df.image, df.split)]]
        print(f"Légendes dont la photo est présente : {len(df)} / {avant}")

    if os.path.exists(config2.VOCAB):
        vocab = Vocabulaire.charger()
    else:
        vocab = Vocabulaire.construire(df[df.split == "train"].legende)
        vocab.sauver()
    print("Taille du vocabulaire :", len(vocab))

    train = df[df.split == "train"]
    if v2:   # v2 : on retire la phrase toute faite des légendes d'entraînement (pas de val/test, qui restent intacts)
        tf = " ".join(decouper(TOUTE_FAITE))
        garder = [" ".join(decouper(l)) != tf for l in train.legende]
        print(f"v2 : {len(train) - sum(garder)} légendes « quality issues » retirées du train")
        train = train[garder]
    ds_train = LegendesTrain(train, vocab, TRANSFO_TRAIN_V2 if v2 else TRANSFO_TRAIN)
    ds_val = PhotosEval(df[df.split == "val"], "val")
    ds_test = PhotosEval(df[df.split == "test"], "test")
    print(f"Train : {len(ds_train)} légendes | Val : {len(ds_val)} photos | Test : {len(ds_test)} photos")

    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    ch_train = DataLoader(ds_train, shuffle=len(ds_train) > 0, collate_fn=assembler_train, drop_last=True, **kw)
    ch_val = DataLoader(ds_val, shuffle=False, collate_fn=assembler_eval, **kw)
    ch_test = DataLoader(ds_test, shuffle=False, collate_fn=assembler_eval, **kw)
    return vocab, ch_train, ch_val, ch_test, ds_val, ds_test


# ---------------------------------------------------------------- vérification (Colab)
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    vocab, ch_train, ch_val, ch_test, ds_val, ds_test = preparer()

    phrase = "A can of tomato soup on a kitchen counter."
    ids = vocab.encoder(phrase)
    print("\nExemple d'encodage :", phrase, "->", ids, "->", vocab.decoder(ids))

    images, legendes = next(iter(ch_train))
    print("Un batch de train : images", tuple(images.shape), "| légendes", tuple(legendes.shape))

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, im, lg in zip(axes.flat, images, legendes):
        im = im.permute(1, 2, 0) * torch.tensor(ECT) + torch.tensor(MOY)
        ax.imshow(im.clamp(0, 1))
        ax.set_title(vocab.decoder(lg), fontsize=8, wrap=True)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("exemples_batch.png")
    plt.show()

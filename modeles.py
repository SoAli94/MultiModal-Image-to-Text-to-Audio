# -*- coding: utf-8 -*-
"""
Projet 2 - Les modèles de légende, construits et entraînés FROM SCRATCH (aucun poids pré-entraîné).

Tous suivent le même schéma « encodeur -> décodeur » :
    photo (3x224x224) -> CNN encodeur -> 7x7 = 49 zones, chacune décrite par 512 nombres
                                       -> décodeur -> un mot à la fois, jusqu'à <fin>

Encodeur (cours CNN / Advanced CNN) : 5 blocs [conv 3x3 -> BatchNorm -> ReLU] x2 + MaxPool,
    224 -> 112 -> 56 -> 28 -> 14 -> 7. Chaque bloc double le nombre de canaux (32 ... 512).

Trois décodeurs (c'est la comparaison du projet) :
  1. "lstm"        : Show and Tell (Vinyals 2015). Le LSTM ne voit la photo qu'au départ (moyenne des
                     49 zones -> état initial), puis écrit seul.            (cours RNN)
  2. "attention"   : Show, Attend and Tell (Xu 2015). À CHAQUE mot, le LSTM regarde les 49 zones et
                     choisit où porter son attention (poids alpha, somme = 1). On peut afficher alpha
                     sur la photo pour voir « où regarde le modèle ».        (cours RNN + attention)
  3. "transformer" : décodeur Transformer (self-attention masquée sur les mots déjà écrits +
                     cross-attention sur les 49 zones).                     (cours Transformers)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from donnees import DEBUT, FIN, PAD


# ------------------------------------------------------------------ encodeur
def bloc(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2))


class EncodeurCNN(nn.Module):
    def __init__(self, canaux=(32, 64, 128, 256, 512), dropout=0.1):
        super().__init__()
        couches, c = [], 3
        for c_out in canaux:
            couches.append(bloc(c, c_out))
            c = c_out
        self.cnn = nn.Sequential(*couches)
        self.drop = nn.Dropout2d(dropout)
        self.dim = c

    def forward(self, images):                      # (B, 3, 224, 224)
        f = self.drop(self.cnn(images))             # (B, 512, 7, 7)
        return f.flatten(2).transpose(1, 2)         # (B, 49, 512) : 49 zones


# ------------------------------------------------------------------ décodeur 1 : LSTM simple
class DecodeurLSTM(nn.Module):
    def __init__(self, taille_vocab, dim_img=512, dim_mot=256, dim_cache=512, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(taille_vocab, dim_mot, padding_idx=PAD)
        self.init_h, self.init_c = nn.Linear(dim_img, dim_cache), nn.Linear(dim_img, dim_cache)
        self.lstm = nn.LSTMCell(dim_mot, dim_cache)
        self.drop = nn.Dropout(dropout)
        self.sortie = nn.Linear(dim_cache, taille_vocab)

    def etat_initial(self, zones):
        moy = zones.mean(1)
        return torch.tanh(self.init_h(moy)), torch.tanh(self.init_c(moy))

    def pas(self, mot, etat, zones):
        """Un mot -> scores du mot suivant."""
        h, c = self.lstm(self.drop(self.emb(mot)), etat)
        return self.sortie(self.drop(h)), (h, c), None

    def forward(self, zones, legendes):
        """Teacher forcing : on donne le VRAI mot précédent à chaque pas."""
        etat, scores = self.etat_initial(zones), []
        for t in range(legendes.size(1) - 1):
            s, etat, _ = self.pas(legendes[:, t], etat, zones)
            scores.append(s)
        return torch.stack(scores, 1)               # (B, T-1, vocab)


# ------------------------------------------------------------------ décodeur 2 : LSTM + attention
class Attention(nn.Module):
    """Attention additive (Bahdanau) : score(zone) = v . tanh(W_z zone + W_h h)."""
    def __init__(self, dim_img, dim_cache, dim_att=256):
        super().__init__()
        self.wz, self.wh, self.v = nn.Linear(dim_img, dim_att), nn.Linear(dim_cache, dim_att), nn.Linear(dim_att, 1)

    def forward(self, zones, h):
        alpha = F.softmax(self.v(torch.tanh(self.wz(zones) + self.wh(h).unsqueeze(1))).squeeze(2), dim=1)
        return (alpha.unsqueeze(2) * zones).sum(1), alpha          # contexte (B, 512), alpha (B, 49)


class DecodeurAttention(DecodeurLSTM):
    def __init__(self, taille_vocab, dim_img=512, dim_mot=256, dim_cache=512, dropout=0.3):
        super().__init__(taille_vocab, dim_img, dim_mot, dim_cache, dropout)
        self.lstm = nn.LSTMCell(dim_mot + dim_img, dim_cache)       # entrée = mot + contexte visuel
        self.att = Attention(dim_img, dim_cache)
        self.porte = nn.Linear(dim_cache, dim_img)                   # « gating » de Xu et al.

    def pas(self, mot, etat, zones):
        contexte, alpha = self.att(zones, etat[0])
        contexte = torch.sigmoid(self.porte(etat[0])) * contexte
        h, c = self.lstm(torch.cat([self.drop(self.emb(mot)), contexte], 1), etat)
        return self.sortie(self.drop(h)), (h, c), alpha


# ------------------------------------------------------------------ décodeur 3 : Transformer
class DecodeurTransformer(nn.Module):
    def __init__(self, taille_vocab, dim_img=512, d=512, tetes=8, couches=3, dropout=0.1, max_len=64):
        super().__init__()
        self.emb = nn.Embedding(taille_vocab, d, padding_idx=PAD)
        self.pos_mot = nn.Parameter(torch.zeros(1, max_len, d))      # position des mots (apprise)
        self.pos_zone = nn.Parameter(torch.zeros(1, 49, d))          # position des 49 zones (apprise)
        self.proj = nn.Linear(dim_img, d)
        couche = nn.TransformerDecoderLayer(d, tetes, 4 * d, dropout, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(couche, couches)
        self.norm = nn.LayerNorm(d)
        self.sortie = nn.Linear(d, taille_vocab)
        self.d = d
        nn.init.normal_(self.pos_mot, std=0.02)
        nn.init.normal_(self.pos_zone, std=0.02)

    def scores(self, zones, mots):
        T = mots.size(1)
        x = self.emb(mots) * math.sqrt(self.d) + self.pos_mot[:, :T]
        memoire = self.proj(zones) + self.pos_zone
        masque = torch.triu(torch.ones(T, T, dtype=torch.bool, device=mots.device), 1)  # True = interdit : ne pas voir le futur
        h = self.dec(x, memoire, tgt_mask=masque, tgt_is_causal=True, tgt_key_padding_mask=(mots == PAD))
        return self.sortie(self.norm(h))

    def forward(self, zones, legendes):
        return self.scores(zones, legendes[:, :-1])


# ------------------------------------------------------------------ modèle complet
class ModeleLegende(nn.Module):
    def __init__(self, type_decodeur, taille_vocab):
        super().__init__()
        self.type = type_decodeur
        self.encodeur = EncodeurCNN()
        D = {"lstm": DecodeurLSTM, "attention": DecodeurAttention, "transformer": DecodeurTransformer}
        self.decodeur = D[type_decodeur](taille_vocab)

    def forward(self, images, legendes):
        return self.decodeur(self.encodeur(images), legendes)

    @torch.no_grad()
    def generer(self, images, max_len=24):
        """Écrit une légende mot par mot en prenant à chaque fois le mot le plus probable (greedy).
        Renvoie les numéros des mots (B, max_len) et, pour le modèle à attention, les alphas (B, max_len, 49)."""
        zones = self.encodeur(images)
        B = images.size(0)
        mots = torch.full((B, 1), DEBUT, dtype=torch.long, device=images.device)
        alphas = []
        if self.type == "transformer":
            for _ in range(max_len):
                suivant = self.decodeur.scores(zones, mots)[:, -1].argmax(1, keepdim=True)
                mots = torch.cat([mots, suivant], 1)
                if (mots == FIN).any(1).all():
                    break
        else:
            etat = self.decodeur.etat_initial(zones)
            for _ in range(max_len):
                s, etat, a = self.decodeur.pas(mots[:, -1], etat, zones)
                mots = torch.cat([mots, s.argmax(1, keepdim=True)], 1)
                if a is not None:
                    alphas.append(a)
                if (mots == FIN).any(1).all():
                    break
        return mots[:, 1:], (torch.stack(alphas, 1) if alphas else None)


def nb_parametres(modele):
    return sum(p.numel() for p in modele.parameters() if p.requires_grad)

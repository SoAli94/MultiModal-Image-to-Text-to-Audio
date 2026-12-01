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


class EncodeurResNet(nn.Module):
    """Point de repère SEULEMENT (pas from scratch) : ResNet-50 pré-entraîné sur ImageNet, GELÉ,
    comme au projet 1. Sa carte 7x7x2048 est projetée en 7x7x512 (seule cette projection apprend),
    pour que les décodeurs restent identiques. Sert à répondre : « que coûte le from scratch ? »."""
    def __init__(self, pre_entraine=True):
        super().__init__()
        from torchvision.models import ResNet50_Weights, resnet50
        r = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pre_entraine else None)
        self.cnn = nn.Sequential(*list(r.children())[:-2])          # sans la moyenne finale ni la couche de classes
        for prm in self.cnn.parameters():
            prm.requires_grad = False
        self.proj = nn.Sequential(nn.Linear(2048, 512), nn.ReLU(), nn.Dropout(0.1))
        self.dim = 512

    def train(self, mode=True):           # le ResNet reste en mode évaluation (BatchNorm figées)
        super().train(mode)
        self.cnn.eval()
        return self

    def forward(self, images):
        with torch.no_grad():
            f = self.cnn(images)                                     # (B, 2048, 7, 7)
        return self.proj(f.flatten(2).transpose(1, 2))               # (B, 49, 512)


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
    def __init__(self, type_decodeur, taille_vocab, encodeur="cnn"):
        super().__init__()
        self.type = type_decodeur
        self.encodeur = EncodeurCNN() if encodeur == "cnn" else EncodeurResNet()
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


    @torch.no_grad()
    def beam(self, image, k=3, max_len=24, penalite=0.7):
        """Beam search sur UNE image (1, 3, H, W) : on garde les k phrases les plus probables à chaque pas,
        au lieu du seul mot le plus probable (greedy). Score = somme des log-probabilités / longueur^penalite
        (sans cette normalisation, le beam préférerait toujours les phrases courtes).
        Renvoie (numéros des mots, alphas (T, 49) ou None)."""
        zones = self.encodeur(image)                                   # (1, 49, 512)
        V = self.decodeur.sortie.out_features
        seqs = torch.full((1, 1), DEBUT, dtype=torch.long, device=image.device)
        scores = torch.zeros(1, device=image.device)
        alphas = [[]]
        etat = None if self.type == "transformer" else self.decodeur.etat_initial(zones)
        finis = []
        for t in range(max_len):
            n = seqs.size(0)
            z = zones.expand(n, -1, -1)
            if self.type == "transformer":
                logp = F.log_softmax(self.decodeur.scores(z, seqs)[:, -1].float(), 1)
                a = None
            else:
                s, etat_suiv, a = self.decodeur.pas(seqs[:, -1], etat, z)
                logp = F.log_softmax(s.float(), 1)
            total = (scores[:, None] + logp).view(-1)
            top, idx = total.topk(k)
            h, w = idx // V, idx % V
            seqs = torch.cat([seqs[h], w[:, None]], 1)
            alphas = [alphas[i] + ([a[i]] if a is not None else []) for i in h.tolist()]
            if etat is not None:
                etat = (etat_suiv[0][h], etat_suiv[1][h])
            garder = []
            for j in range(k):
                if w[j].item() == FIN:
                    finis.append((top[j].item() / (t + 1) ** penalite, seqs[j], alphas[j]))
                else:
                    garder.append(j)
            if len(finis) >= k or not garder:
                break
            g = torch.tensor(garder, device=image.device)
            seqs, scores, alphas = seqs[g], top[g], [alphas[j] for j in garder]
            if etat is not None:
                etat = (etat[0][g], etat[1][g])
        if not finis:   # aucune phrase terminée : on prend la meilleure en cours
            finis = [(scores[0].item() / max_len ** penalite, seqs[0], alphas[0])]
        _, meilleure, al = max(finis, key=lambda f: f[0])
        return meilleure[1:], (torch.stack(al) if al else None)


def nb_parametres(modele):
    return sum(p.numel() for p in modele.parameters() if p.requires_grad)

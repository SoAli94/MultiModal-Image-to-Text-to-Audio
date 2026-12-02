# -*- coding: utf-8 -*-
"""
Projet 2 - Entraîner un modèle de légende from scratch, puis l'évaluer sur le test.

Dans Colab (GPU T4) :   !python entrainer.py --modele lstm
                        !python entrainer.py --modele attention
                        !python entrainer.py --modele transformer

Ce que fait le script :
  - perte = cross-entropy sur le mot suivant (on ignore le <pad>), teacher forcing ;
  - AdamW + gradient clipping (évite l'explosion des gradients des RNN, cours RNN) ;
  - précision mixte (AMP) : calcul en float16 sur le GPU, ~2x plus rapide ;
  - après chaque époque : légendes générées sur la validation, scores BLEU-4 et CIDEr ;
    on garde le modèle qui a le meilleur CIDEr (la mesure de référence en captioning) ;
  - early stopping : arrêt si le CIDEr ne progresse plus pendant --patience époques ;
  - sauvegarde à chaque époque sur le Drive : si Colab coupe, on relance la même commande
    et l'entraînement REPREND où il s'était arrêté ;
  - à la fin : légendes du test, scores, fichiers dans data_p2/sorties/<modele>/.
"""
import argparse
import json
import os
import time

import pandas as pd
import torch
import torch.nn as nn

import config2
import donnees
from modeles import ModeleLegende, nb_parametres

try:
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
except ImportError:
    os.system("pip install -q pycocoevalcap")
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider

p = argparse.ArgumentParser()
p.add_argument("--modele", default="lstm", choices=["lstm", "attention", "transformer"])
p.add_argument("--encodeur", default="cnn", choices=["cnn", "resnet"],
               help="cnn = from scratch (le projet) ; resnet = ResNet-50 pré-entraîné gelé (point de repère)")
p.add_argument("--epoques", type=int, default=30)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--patience", type=int, default=5)
p.add_argument("--workers", type=int, default=2)
p.add_argument("--v2", action="store_true",
               help="v2 : sans les légendes « quality issues » au train + label smoothing 0.1 + flou/couleurs")
p.add_argument("--essai", action="store_true", help="test rapide : 20 batchs par époque, 2 époques")
args = p.parse_args()

torch.manual_seed(0)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NOM = args.modele + ("_resnet" if args.encodeur == "resnet" else "") + ("_v2" if args.v2 else "")
DOSSIER = os.path.join(config2.SORTIES, NOM + ("_essai" if args.essai else ""))
os.makedirs(DOSSIER, exist_ok=True)
print("Appareil :", DEVICE, "| sorties :", DOSSIER)

vocab, ch_train, ch_val, ch_test, ds_val, ds_test = donnees.preparer(args.batch, args.workers, v2=args.v2)
modele = ModeleLegende(args.modele, len(vocab), args.encodeur).to(DEVICE)
print(f"Modèle {NOM} : {nb_parametres(modele) / 1e6:.1f} M paramètres entraînables")

# v2 : label smoothing 0.1 (Szegedy 2016, Müller 2019) : la cible n'est plus 100 % sur le mot humain,
# 10 % sont répartis sur le reste du vocabulaire -> modèle moins sûr de lui, moins de phrases « par cœur »
perte_fn = nn.CrossEntropyLoss(ignore_index=donnees.PAD, label_smoothing=0.1 if args.v2 else 0.0)
optim = torch.optim.AdamW([q for q in modele.parameters() if q.requires_grad], lr=args.lr, weight_decay=1e-4)
planif = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode="max", factor=0.5, patience=2)
scaler = torch.amp.GradScaler(enabled=(DEVICE == "cuda"))


def legender(chargeur, max_batchs=None):
    """Génère une légende pour chaque photo du chargeur -> {nom_photo: "légende"}."""
    modele.eval()
    res = {}
    for k, (images, noms) in enumerate(chargeur):
        if max_batchs and k >= max_batchs:
            break
        ids, _ = modele.generer(images.to(DEVICE), max_len=config2.MAX_MOTS + 2)
        res.update({n: vocab.decoder(i) for n, i in zip(noms, ids.cpu())})
    return res


def scores(predictions, references):
    """BLEU-1..4 et CIDEr (pycocoevalcap), sur des phrases déjà découpées en mots minuscules."""
    gts = {n: [" ".join(donnees.decouper(r)) for r in references[n]] for n in predictions}
    res = {n: [p if p else "a"] for n, p in predictions.items()}
    b, _ = Bleu(4).compute_score(gts, res, verbose=0)
    c, _ = Cider().compute_score(gts, res)
    return {"BLEU-1": 100 * float(b[0]), "BLEU-4": 100 * float(b[3]), "CIDEr": 100 * float(c)}


# ------------------------------------------------------------------ reprise éventuelle
DERNIER, MEILLEUR = os.path.join(DOSSIER, "dernier.pt"), os.path.join(DOSSIER, "meilleur.pt")
JOURNAL = os.path.join(DOSSIER, "journal.csv")
debut, meilleur_cider, sans_progres, journal = 1, -1.0, 0, []
if os.path.exists(DERNIER):
    sauve = torch.load(DERNIER, map_location=DEVICE)
    modele.load_state_dict(sauve["modele"]); optim.load_state_dict(sauve["optim"])
    planif.load_state_dict(sauve["planif"]); scaler.load_state_dict(sauve["scaler"])
    debut, meilleur_cider, sans_progres = sauve["epoque"] + 1, sauve["meilleur_cider"], sauve["sans_progres"]
    journal = pd.read_csv(JOURNAL).to_dict("records") if os.path.exists(JOURNAL) else []
    print(f"Reprise à l'époque {debut} (meilleur CIDEr val : {meilleur_cider:.1f})")

# ------------------------------------------------------------------ entraînement
nb_epoques = 2 if args.essai else args.epoques
for epoque in range(debut, nb_epoques + 1):
    if sans_progres >= args.patience:
        print("Early stopping : plus de progrès sur la validation.")
        break
    modele.train()
    t0, total, n = time.time(), 0.0, 0
    for k, (images, legendes) in enumerate(ch_train):
        if args.essai and k >= 20:
            break
        images, legendes = images.to(DEVICE, non_blocking=True), legendes.to(DEVICE, non_blocking=True)
        with torch.autocast(DEVICE, dtype=torch.float16, enabled=(DEVICE == "cuda")):
            sortie = modele(images, legendes)                                   # (B, T-1, vocab)
            perte = perte_fn(sortie.reshape(-1, sortie.size(-1)).float(), legendes[:, 1:].reshape(-1))
        optim.zero_grad(set_to_none=True)
        scaler.scale(perte).backward()
        scaler.unscale_(optim)
        nn.utils.clip_grad_norm_(modele.parameters(), 5.0)
        scaler.step(optim); scaler.update()
        total, n = total + perte.item(), n + 1
        if k % 200 == 0:
            print(f"  époque {epoque} batch {k}/{len(ch_train)} perte {perte.item():.3f}", flush=True)

    pred_val = legender(ch_val, max_batchs=3 if args.essai else None)
    s = scores(pred_val, ds_val.references)
    planif.step(s["CIDEr"])
    ligne = {"epoque": epoque, "perte_train": total / n, **{k: round(v, 2) for k, v in s.items()},
             "lr": optim.param_groups[0]["lr"], "minutes": round((time.time() - t0) / 60, 1)}
    journal.append(ligne)
    pd.DataFrame(journal).to_csv(JOURNAL, index=False)
    exemples = list(pred_val.items())[:3]
    print(f"Époque {epoque} : perte {ligne['perte_train']:.3f} | val BLEU-4 {s['BLEU-4']:.1f} "
          f"CIDEr {s['CIDEr']:.1f} | {ligne['minutes']} min")
    for nom, phrase in exemples:
        print(f"    {nom} -> {phrase}")

    if s["CIDEr"] > meilleur_cider:
        meilleur_cider, sans_progres = s["CIDEr"], 0
        torch.save({"modele": modele.state_dict(), "type": args.modele, "encodeur": args.encodeur, "v2": args.v2,
                    "vocab": vocab.mots}, MEILLEUR)
        print("    -> nouveau meilleur modèle sauvegardé")
    else:
        sans_progres += 1
    torch.save({"modele": modele.state_dict(), "optim": optim.state_dict(), "planif": planif.state_dict(),
                "scaler": scaler.state_dict(), "epoque": epoque, "meilleur_cider": meilleur_cider,
                "sans_progres": sans_progres}, DERNIER)

# ------------------------------------------------------------------ test final
print("\nÉvaluation sur le TEST avec le meilleur modèle…")
modele.load_state_dict(torch.load(MEILLEUR, map_location=DEVICE)["modele"])
pred_test = legender(ch_test, max_batchs=3 if args.essai else None)
s = scores(pred_test, ds_test.references)
print("TEST :", {k: round(v, 1) for k, v in s.items()})
toute_faite = " ".join(donnees.decouper("Quality issues are too severe to recognize visual content."))
part = 100 * sum(p == toute_faite for p in pred_test.values()) / len(pred_test)
print(f"Part des légendes « quality issues… » générées : {part:.1f} %")
pd.DataFrame({"image": list(pred_test), "prediction": list(pred_test.values()),
              "references": [" | ".join(ds_test.references[n]) for n in pred_test]}).to_csv(
    os.path.join(DOSSIER, "predictions_test.csv"), index=False)
with open(os.path.join(DOSSIER, "scores_test.json"), "w") as f:
    json.dump({**s, "part_quality_issues": part, "parametres": nb_parametres(modele)}, f, indent=1)
print("Fichiers dans", DOSSIER)

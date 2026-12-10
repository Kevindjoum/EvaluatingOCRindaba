"""Traitements communs à GOT et TrOCR : badge CamScanner et répétitions.

- masquer_filigrane() agit sur l'image, avant la lecture ;
- nettoyer() agit sur le texte produit, après la lecture.
"""
import re

import numpy as np
from PIL import ImageDraw

# Badge CamScanner relevé sur les pages de développement : coin bas-droit,
# environ x de 84 à 98 % de la largeur et y de 95 à 99 % de la hauteur.
# L'écriture la plus basse observée s'arrête vers 92 % de la hauteur.
ZONE_FILIGRANE = (0.82, 0.945)
FILIGRANE = re.compile(r"(?i)scanned\s+with|\b[a-z]*ca?m\s*scanner\b")
HORAIRE_COLLE = re.compile(r"(?i)\b(\d{1,2}\.\d{2})(am|pm)\b")


def couleur_du_fond(pixels, x0, y0, marge_x, marge_y):
    """Couleur médiane d'une bande en L juste au-dessus et à gauche de la zone.

    La bande ne contient pas le badge : c'est du papier blanc sur un scan, et la
    teinte réelle du papier ou de la table sur une photo.
    """
    dessus = pixels[max(0, y0 - marge_y):y0, max(0, x0 - marge_x):]
    gauche = pixels[y0:, max(0, x0 - marge_x):x0]
    bande = np.concatenate([dessus.reshape(-1, 3), gauche.reshape(-1, 3)])
    return tuple(int(v) for v in np.median(bande, axis=0)) if len(bande) else (255, 255, 255)


def masquer_filigrane(page):
    """Recouvre le coin bas-droit, où CamScanner appose son badge, avec la couleur du fond.

    Un rectangle blanc sur une photo au fond grisé crée un bord net que le
    découpage prend pour un trait d'encre ; la couleur du fond n'en crée pas.
    """
    page = page.convert("RGB").copy()
    largeur, hauteur = page.size
    x0, y0 = int(ZONE_FILIGRANE[0] * largeur), int(ZONE_FILIGRANE[1] * hauteur)
    fond = couleur_du_fond(np.asarray(page), x0, y0, largeur // 12, hauteur // 25)
    ImageDraw.Draw(page).rectangle((x0, y0, largeur, hauteur), fill=fond)
    return page


def retirer_boucles(texte, periode_max=40, repetitions=4):
    """Garde une seule copie d'un bloc de 1 à 40 mots répété au moins 4 fois de suite.

    Sur GNHK, GOT a répété un bloc d'environ 30 mots d'une lettre : une période
    de 10 mots ne suffisait pas. Un vrai texte ne répète jamais 4 fois de suite
    un même bloc de 40 mots.

    Les séparateurs (espaces, sauts de ligne) sont conservés avec chaque mot.
    Un mot fait d'un même caractère répété au moins 10 fois est supprimé.
    """
    morceaux = [m for m in re.findall(r"\S+\s*", texte) if not re.fullmatch(r"(\S)\1{9,}\s*", m)]
    mots = [m.strip() for m in morceaux]
    garde, i = [], 0
    while i < len(mots):
        saut = 0
        for k in range(1, periode_max + 1):
            motif = mots[i:i+k]
            if len(motif) < k:
                break
            r = 1
            while mots[i + r*k:i + (r+1)*k] == motif:
                r += 1
            if r >= repetitions:
                garde.extend(morceaux[i:i+k])
                saut = k * r
                break
        if saut:
            i += saut
        else:
            garde.append(morceaux[i])
            i += 1
    return "".join(garde)


def retirer_boucles_internes(texte):
    """Réduit un motif répété à l'intérieur d'un mot à une seule occurrence.

    « 18911902190219021902 » devient « 18911902 ». Un motif de 2 à 8 caractères
    doit apparaître au moins 4 fois de suite ; un caractère seul au moins 6 fois,
    pour ne pas toucher à un nombre comme « 10000 ».
    """
    texte = re.sub(r"(\S{2,8}?)\1{3,}", r"\1", texte)
    return re.sub(r"(\S)\1{5,}", r"\1", texte)


def nettoyer(texte):
    """Retire le texte du filigrane, sépare les horaires collés et supprime les répétitions."""
    texte = FILIGRANE.sub(" ", texte)
    texte = HORAIRE_COLLE.sub(r"\1 \2", texte)
    texte = retirer_boucles_internes(texte)
    texte = retirer_boucles(texte)
    lignes = (re.sub(r"[ \t]+", " ", ligne).strip() for ligne in texte.splitlines())
    return "\n".join(ligne for ligne in lignes if ligne)

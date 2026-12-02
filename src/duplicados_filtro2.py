# -*- coding: utf-8 -*-
"""Segundo filtro de casi duplicados en BRACOL (D-28).

pHash de 256 bits sobre el recorte de la hoja, mínimo sobre 8 orientaciones.
Corte (fijado antes de calcular): distancia < mínima de 5.000 pares al azar de BRACOL (semilla 20261110).
El par exacto 813-1022 entra siempre.

Uso: python -I duplicados_filtro2.py <raiz_proyecto>
Salidas en datos/procesados/duplicados/: filtro2_pares.csv (los 1.923 candidatos con su distancia fina),
filtro2_referencia.csv (distancias de los pares al azar), filtro2_revision.csv (los que pasan a revisión visual).
"""
import os
import sys

import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

RAIZ = sys.argv[1]
D = lambda *p: os.path.join(RAIZ, *p)
IMG = D("datos", "data_original", "coffee-datasets", "leaf", "images")
SAL = D("datos", "procesados", "duplicados")
SEMILLA, N_REF = 20261110, 5000


def recorte_hoja(im):
    """Rectángulo de los píxeles que no son fondo blanco (saturación o brillo); margen de 2 %."""
    a = np.asarray(im.convert("HSV"), dtype=np.float32) / 255.0
    hoja = (a[..., 1] > 0.15) | (a[..., 2] < 0.60)
    filas = np.where(hoja.mean(axis=1) > 0.01)[0]
    cols = np.where(hoja.mean(axis=0) > 0.01)[0]
    if len(filas) < 10 or len(cols) < 10:
        return im  # sin hoja detectable: se usa la imagen completa
    h, w = hoja.shape
    m_f, m_c = int(0.02 * h), int(0.02 * w)
    return im.crop((max(cols[0] - m_c, 0), max(filas[0] - m_f, 0), min(cols[-1] + m_c, w), min(filas[-1] + m_f, h)))


def huellas(id_):
    with Image.open(os.path.join(IMG, f"{id_}.jpg")) as im:
        im.draft("RGB", (1024, 512))
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((1024, 1024))
        c = recorte_hoja(im)
        hs = []
        for k in range(4):
            g = c.rotate(90 * k, expand=True)
            for o in (g, ImageOps.mirror(g)):
                hs.append(np.array(imagehash.phash(o, hash_size=16).hash, dtype=bool).ravel())
    return np.stack(hs)  # (8, 256)


pares = pd.read_csv(os.path.join(SAL, "pares_bracol.csv"), dtype={"clave_a": str, "clave_b": str})
eti = pd.read_csv(D("datos", "data_original", "coffee-datasets", "leaf", "dataset.csv"))
ids = [str(i) for i in eti.loc[eti["predominant_stress"] != 5, "id"]]

cache = {}
def H(i):
    if i not in cache:
        cache[i] = huellas(i)
    return cache[i]


def dist(a, b):
    return int((H(a) != H(b)[0][None, :]).sum(axis=1).min())


# referencia: pares al azar (fijados por la semilla)
rng = np.random.default_rng(SEMILLA)
ref = []
while len(ref) < N_REF:
    a, b = rng.choice(ids, 2, replace=False)
    ref.append((a, b, dist(a, b)))
ref = pd.DataFrame(ref, columns=["clave_a", "clave_b", "distancia256"])
ref.to_csv(os.path.join(SAL, "filtro2_referencia.csv"), index=False)
corte = int(ref["distancia256"].min())

pares["distancia256"] = [dist(a, b) for a, b in zip(pares["clave_a"], pares["clave_b"])]
pares.to_csv(os.path.join(SAL, "filtro2_pares.csv"), index=False)
exacto = (pares["clave_a"].isin(["813", "1022"]) & pares["clave_b"].isin(["813", "1022"]))
rev = pares[(pares["distancia256"] < corte) | exacto].sort_values("distancia256")
rev.to_csv(os.path.join(SAL, "filtro2_revision.csv"), index=False)

print(f"huellas calculadas: {len(cache)}")
print(f"referencia ({N_REF} pares al azar): min={corte}, percentiles 0.1/1/50 =",
      np.percentile(ref["distancia256"], [0.1, 1, 50]).round(1).tolist())
print("candidatos de D-27, distancia fina: percentiles 0/1/5/50 =",
      np.percentile(pares["distancia256"], [0, 1, 5, 50]).round(1).tolist())
print(f"pasan a revisión visual (distancia < {corte} o exacto): {len(rev)}")
print(rev.to_string(index=False))

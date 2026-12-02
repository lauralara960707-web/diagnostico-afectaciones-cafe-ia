# -*- coding: utf-8 -*-
"""Duplicados exactos y casi duplicados (OE1, D-26, D-27).

- Población de BRACOL: 1.685 hojas (sin predominant_stress = 5).
- Exactos: SHA-256 del archivo, dentro de BRACOL y entre las tres bases.
- Casi duplicados: pHash de 64 bits; para cada foto se guardan las 8 orientaciones (4 giros x espejo).
  Distancia de un par = mínimo, sobre las 8 orientaciones de una de las fotos, de los bits distintos.
  Candidato si distancia <= UMBRAL (8 bits, fijado antes de mirar).
- Comparaciones: BRACOL contra BRACOL, y BRACOL contra RoCoLe y contra Huila (sin mirar fotos externas).

Uso: python -I duplicados.py <raiz_proyecto>
Salidas en datos/procesados/duplicados/: huellas.csv, pares_bracol.csv, pares_entre_bases.csv, exactos.csv
"""
import hashlib
import os
import sys

import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

RAIZ = sys.argv[1]
UMBRAL = 8
D = lambda *p: os.path.join(RAIZ, *p)
BRACOL = D("datos", "data_original", "coffee-datasets", "leaf")
ROCOLE = D("datos", "data_original", "rocole", "Photos")
HUILA = D("datos", "procesados", "huila", "Dataset")
SALIDA = D("datos", "procesados", "duplicados")
os.makedirs(SALIDA, exist_ok=True)

# ---------------------------------------------------------------- inventario
eti = pd.read_csv(os.path.join(BRACOL, "dataset.csv"))
pob = eti[eti["predominant_stress"] != 5]
assert len(pob) == 1685, len(pob)
filas = [("bracol", str(i), os.path.join(BRACOL, "images", f"{i}.jpg")) for i in pob["id"]]
filas += [("rocole", f, os.path.join(ROCOLE, f)) for f in sorted(os.listdir(ROCOLE))]
for clase in ("NoRust", "Rust"):
    for f in sorted(os.listdir(os.path.join(HUILA, clase))):
        if f.upper().endswith(".JPG") and not (clase == "Rust" and f == "2360.JPG"):  # dañada (D-25)
            filas.append(("huila", f"{clase}/{f}", os.path.join(HUILA, clase, f)))
inv = pd.DataFrame(filas, columns=["base", "clave", "ruta"])
assert inv["base"].value_counts().to_dict() == {"bracol": 1685, "rocole": 1560, "huila": 1120}, inv["base"].value_counts()


def orientaciones(im):
    for k in range(4):
        g = im.rotate(90 * k, expand=True)
        yield g
        yield ImageOps.mirror(g)


def a_entero(h):
    return int(str(h), 16)


registros = []
for n, (base, clave, ruta) in enumerate(inv.itertuples(index=False), 1):
    with open(ruta, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    with Image.open(ruta) as im:
        im.draft("RGB", (512, 512))  # decodificación reducida de JPEG: el pHash trabaja a 32x32
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((512, 512))
        hs = [a_entero(imagehash.phash(o)) for o in orientaciones(im)]
    registros.append([base, clave, sha] + hs)
    if n % 500 == 0:
        print(f"{n}/{len(inv)}", flush=True)
cols = ["base", "clave", "sha256"] + [f"ph{k}" for k in range(8)]
hu = pd.DataFrame(registros, columns=cols)
hu.to_csv(os.path.join(SALIDA, "huellas.csv"), index=False)

# ---------------------------------------------------------------- exactos
rep = hu[hu.duplicated("sha256", keep=False)].sort_values("sha256")
rep[["base", "clave", "sha256"]].to_csv(os.path.join(SALIDA, "exactos.csv"), index=False)

# ---------------------------------------------------------------- casi duplicados
def popcount(x):
    x = x.astype(np.uint64)
    c = np.zeros(x.shape, dtype=np.uint8)
    for b in range(64):
        c += ((x >> np.uint64(b)) & np.uint64(1)).astype(np.uint8)
    return c


def comparar(A, B, misma):
    """A: tabla con 8 huellas; B: tabla (se usa solo la orientación 0). Devuelve pares con distancia <= UMBRAL."""
    a8 = A[[f"ph{k}" for k in range(8)]].to_numpy(dtype=np.uint64)  # (nA, 8)
    b0 = B["ph0"].to_numpy(dtype=np.uint64)  # (nB,)
    pares = []
    for i in range(len(A)):
        dist = popcount(a8[i][:, None] ^ b0[None, :])  # (8, nB)
        dmin, ori = dist.min(axis=0), dist.argmin(axis=0)
        js = np.where(dmin <= UMBRAL)[0]
        for j in js:
            if misma and j <= i:
                continue
            pares.append((A["clave"].iat[i], B["clave"].iat[j], int(dmin[j]), int(ori[j])))
    return pd.DataFrame(pares, columns=["clave_a", "clave_b", "distancia", "orientacion"])


br = hu[hu["base"] == "bracol"].reset_index(drop=True)
p_br = comparar(br, br, misma=True)
p_br.to_csv(os.path.join(SALIDA, "pares_bracol.csv"), index=False)
ext = []
for b in ("rocole", "huila"):
    pe = comparar(br, hu[hu["base"] == b].reset_index(drop=True), misma=False)
    pe.insert(1, "base_b", b)
    ext.append(pe)
p_ext = pd.concat(ext, ignore_index=True)
p_ext.to_csv(os.path.join(SALIDA, "pares_entre_bases.csv"), index=False)

# distribución de distancias de referencia (pares al azar de BRACOL), para ver dónde cae el umbral
rng = np.random.default_rng(20261110)
ii, jj = rng.integers(0, len(br), 5000), rng.integers(0, len(br), 5000)
ok = ii != jj
ref = popcount(br["ph0"].to_numpy(np.uint64)[ii[ok]] ^ br["ph0"].to_numpy(np.uint64)[jj[ok]])

print("huellas:", hu["base"].value_counts().to_dict())
print("exactos (archivos en grupos repetidos):", len(rep), rep.groupby("sha256")["base"].apply(lambda s: "+".join(sorted(s))).value_counts().to_dict())
print(f"pares candidatos dentro de BRACOL (<= {UMBRAL} bits):", len(p_br), "| por distancia:", p_br["distancia"].value_counts().sort_index().to_dict())
print("pares candidatos BRACOL-externas:", len(p_ext), p_ext.groupby("base_b").size().to_dict() if len(p_ext) else {})
print("referencia, pares al azar en BRACOL: percentiles 1/5/50 =", np.percentile(ref, [1, 5, 50]).tolist(), "| minimo:", int(ref.min()))

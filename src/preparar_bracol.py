# -*- coding: utf-8 -*-
"""Preparación de BRACOL en dos condiciones (D-32, D-35, D-37). Aplica un procedimiento fijo a las 1.685 hojas
(la prueba también se prepara con el mismo procedimiento, pero no se mira).

- Máscara v2 a 1024x512.
- "hoja": fondo -> negro, recorte al rectángulo de la hoja (margen 2 %), lado mayor a 224 px, relleno negro a 224x224.
- "original": foto completa, lado mayor a 224 px, relleno negro a 224x224 (sin recorte ni negro en el fondo).
- Máscaras en la geometría de cada condición (para R1 y para el control "solo fondo").

Uso (desde la raíz del proyecto): python -I preparar_bracol.py
Salida: datos/procesados/imagenes_224/bracol.npz (ids, particion, clase, X_hoja, M_hoja, X_orig, M_orig, P_orig)
"""
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

sys.path.insert(0, os.path.join(".trabajo", "scripts"))
from mascara_bracol_v2 import mascara_v2  # noqa: E402
from mascara_bracol import BASE, TAM  # noqa: E402

LADO = 224
SAL = os.path.join("datos", "procesados", "imagenes_224")
os.makedirs(SAL, exist_ok=True)


def a_cuadro(img, masc):
    """img PIL RGB, masc bool (mismo tamaño) -> arrays 224x224 con relleno negro centrado; también la zona válida."""
    w, h = img.size
    esc = LADO / max(w, h)
    nw, nh = max(1, round(w * esc)), max(1, round(h * esc))
    im = np.asarray(img.resize((nw, nh), Image.LANCZOS))
    mk = np.asarray(Image.fromarray(masc.astype(np.uint8) * 255).resize((nw, nh), Image.NEAREST)) > 127
    X = np.zeros((LADO, LADO, 3), np.uint8); M = np.zeros((LADO, LADO), bool); P = np.zeros((LADO, LADO), bool)
    y0, x0 = (LADO - nh) // 2, (LADO - nw) // 2
    X[y0:y0 + nh, x0:x0 + nw] = im; M[y0:y0 + nh, x0:x0 + nw] = mk; P[y0:y0 + nh, x0:x0 + nw] = True
    return X, M, P


part = pd.read_csv(os.path.join("datos", "procesados", "particion", "particion_bracol.csv"))
assert len(part) == 1685
n = len(part)
X_hoja = np.zeros((n, LADO, LADO, 3), np.uint8); M_hoja = np.zeros((n, LADO, LADO), bool)
X_orig = np.zeros((n, LADO, LADO, 3), np.uint8); M_orig = np.zeros((n, LADO, LADO), bool)
P_orig = np.zeros((n, LADO, LADO), bool)
frac = np.zeros(n)
for k, i in enumerate(part["id"]):
    with Image.open(os.path.join(BASE, "leaf", "images", f"{i}.jpg")) as im:
        im = ImageOps.exif_transpose(im).convert("RGB").resize(TAM, Image.BILINEAR)
    m = mascara_v2(im)
    frac[k] = m.mean()
    # condición original
    X_orig[k], M_orig[k], P_orig[k] = a_cuadro(im, m)
    # condición hoja
    arr = np.asarray(im).copy(); arr[~m] = 0
    fil, col = np.where(m.any(axis=1))[0], np.where(m.any(axis=0))[0]
    h, w = m.shape
    mf, mc = int(0.02 * h), int(0.02 * w)
    caja = (max(col[0] - mc, 0), max(fil[0] - mf, 0), min(col[-1] + mc + 1, w), min(fil[-1] + mf + 1, h))
    X_hoja[k], M_hoja[k], _ = a_cuadro(Image.fromarray(arr).crop(caja), m[caja[1]:caja[3], caja[0]:caja[2]])
    X_hoja[k][~M_hoja[k]] = 0  # la interpolación deja un halo de 1 px fuera de la máscara reducida
    if (k + 1) % 300 == 0:
        print(f"{k + 1}/{n}", flush=True)

assert (M_hoja.sum(axis=(1, 2)) > 1000).all(), "alguna hoja quedó casi vacía"
assert not X_hoja[~M_hoja].any(), "hay píxeles fuera de la hoja que no son negros en la condición hoja"
np.savez(os.path.join(SAL, "bracol.npz"), ids=part["id"].to_numpy(), particion=part["particion"].to_numpy(),
         clase=part["clase"].to_numpy(), X_hoja=X_hoja, M_hoja=M_hoja, X_orig=X_orig, M_orig=M_orig, P_orig=P_orig)
print("guardado | fracción de hoja en la máscara (1024x512): min/mediana/max =",
      np.round([frac.min(), np.median(frac), frac.max()], 3).tolist(),
      "| píxeles de hoja a 224 (mediana):", int(np.median(M_hoja.sum(axis=(1, 2)))))

# -*- coding: utf-8 -*-
"""R1: características de color y textura SOLO dentro de la hoja (D-38), sobre la condición "hoja" a 224 px.
También el control "solo fondo" (D-35): color y brillo fuera de la hoja, en cada condición.

Uso (desde la raíz del proyecto): python -I extraer_r1.py <npz_entrada> <csv_salida_r1> <csv_salida_fondo>
"""
import sys

import numpy as np
import pandas as pd
from skimage.color import rgb2hsv, rgb2lab
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

ENT, SAL_R1, SAL_FONDO = sys.argv[1], sys.argv[2], sys.argv[3]
d = np.load(ENT, allow_pickle=True)
ids = d["ids"]


def r1(img, m):
    a = img.astype(np.float32) / 255.0
    hsv, lab = rgb2hsv(a), rgb2lab(a)
    f = {}
    for nombre, arr in (("H", hsv[..., 0]), ("S", hsv[..., 1]), ("V", hsv[..., 2]),
                        ("L", lab[..., 0]), ("A", lab[..., 1]), ("B", lab[..., 2])):
        x = arr[m]
        f[f"col_{nombre}_media"], f[f"col_{nombre}_desv"] = x.mean(), x.std()
        f[f"col_{nombre}_p10"], f[f"col_{nombre}_p90"] = np.percentile(x, 10), np.percentile(x, 90)
    h, s, v = hsv[..., 0][m], hsv[..., 1][m], hsv[..., 2][m]
    for j, c in enumerate(np.histogram(h, bins=12, range=(0, 1))[0] / h.size):
        f[f"hist_H{j:02d}"] = c
    for j, c in enumerate(np.histogram(s, bins=8, range=(0, 1))[0] / s.size):
        f[f"hist_S{j}"] = c
    f["sint_verde"] = ((h >= 70 / 360) & (h < 170 / 360) & (s > 0.2)).mean()
    f["sint_amarillo_naranja"] = ((h >= 15 / 360) & (h < 65 / 360) & (s > 0.35) & (v > 0.45)).mean()
    f["sint_marron"] = ((h < 40 / 360) & (v <= 0.45) & (s > 0.2)).mean()
    f["sint_oscuro"] = (v < 0.25).mean()
    f["sint_palido"] = ((s < 0.15) & (v > 0.6)).mean()
    gris = a @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    g = gris.copy(); g[~m] = gris[m].mean()
    q = np.clip((g * 63).round(), 0, 63).astype(np.uint8)
    glcm = graycomatrix(q, distances=[1, 3], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=64,
                        symmetric=True, normed=True)
    for p in ("contrast", "homogeneity", "energy", "correlation", "dissimilarity", "ASM"):
        val = graycoprops(glcm, p)  # (distancias, ángulos)
        f[f"glcm_{p}_d1"], f[f"glcm_{p}_d3"] = val[0].mean(), val[1].mean()
    g8 = (gris * 255).astype(np.uint8)
    for r in (1, 2):
        lbp = local_binary_pattern(g8, P=8, R=r, method="uniform")
        hist = np.histogram(lbp[m], bins=10, range=(0, 10))[0] / m.sum()
        for j, c in enumerate(hist):
            f[f"lbp_r{r}_{j}"] = c
    return f


def fondo(img, m, valido):
    a = img.astype(np.float32) / 255.0
    z = valido & ~m
    v = rgb2hsv(a)[..., 2]
    f = {}
    for j, c in enumerate("RGB"):
        f[f"fondo_{c}_media"], f[f"fondo_{c}_desv"] = a[..., j][z].mean(), a[..., j][z].std()
    f["fondo_V_media"], f["fondo_V_desv"] = v[z].mean(), v[z].std()
    return f


R1 = pd.DataFrame([r1(x, m) for x, m in zip(d["X_hoja"], d["M_hoja"])])
R1.insert(0, "id", ids)
assert R1.notna().all().all() and R1.shape[1] - 1 == 81, R1.shape
R1.to_csv(SAL_R1, index=False)

todo = np.ones(d["M_hoja"].shape[1:], bool)
F_orig = pd.DataFrame([fondo(x, m, p) for x, m, p in zip(d["X_orig"], d["M_orig"], d["P_orig"])]).add_prefix("orig_")
F_hoja = pd.DataFrame([fondo(x, m, todo) for x, m in zip(d["X_hoja"], d["M_hoja"])]).add_prefix("hoja_")
F = pd.concat([pd.DataFrame({"id": ids}), F_orig, F_hoja], axis=1)
assert F.notna().all().all()
F.to_csv(SAL_FONDO, index=False)
print("R1:", R1.shape, "| fondo:", F.shape, "| desviación del fondo en condición hoja (debe ser 0):",
      float(F.filter(like="hoja_fondo").std().max()))

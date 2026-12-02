# -*- coding: utf-8 -*-
"""Funciones de preparación y de características compartidas por BRACOL y las bases externas.
- a_cuadro: copia literal de preparar_bracol.py.
- r1: copia literal de extraer_r1.py (R1 de los modelos congelados: GLCM con relleno gris, D-38).
- r1_interior: copia de extraer_r1_interior.py (GLCM solo dentro de la máscara, D-47).
- mascara_interior: disco de 6 px sobre la silueta rellena, intersecada con la máscara (D-45; sección 11 del plan v2.1).
No se modifican: cualquier cambio rompería la equivalencia con lo que vieron los modelos al entrenar.
"""
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes
from skimage.color import rgb2hsv, rgb2lab
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.morphology import binary_erosion, disk

LADO = 224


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


def recortar_hoja(arr, m, margen=0.02):
    """Recorte al rectángulo de la máscara con margen del 2 % (como preparar_bracol.py). arr: uint8 HxWx3 con fondo ya en negro."""
    fil, col = np.where(m.any(axis=1))[0], np.where(m.any(axis=0))[0]
    h, w = m.shape
    mf, mc = int(margen * h), int(margen * w)
    caja = (max(col[0] - mc, 0), max(fil[0] - mf, 0), min(col[-1] + mc + 1, w), min(fil[-1] + mf + 1, h))
    X, M, _ = a_cuadro(Image.fromarray(arr).crop(caja), m[caja[1]:caja[3], caja[0]:caja[2]])
    X[~M] = 0
    return X, M


def mascara_interior(M, radio=6):
    """Silueta rellena erosionada con un disco, intersecada con la máscara (no agranda huecos interiores)."""
    return binary_erosion(binary_fill_holes(M), disk(radio)) & M


def _color_hist_sint(a, m, f):
    hsv, lab = rgb2hsv(a), rgb2lab(a)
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


def _glcm_lbp(gris, glcm, m, f):
    for p in ("contrast", "homogeneity", "energy", "correlation", "dissimilarity", "ASM"):
        val = graycoprops(glcm, p)
        f[f"glcm_{p}_d1"], f[f"glcm_{p}_d3"] = val[0].mean(), val[1].mean()
    g8 = (gris * 255).astype(np.uint8)
    for r in (1, 2):
        lbp = local_binary_pattern(g8, P=8, R=r, method="uniform")
        hist = np.histogram(lbp[m], bins=10, range=(0, 10))[0] / m.sum()
        for j, c in enumerate(hist):
            f[f"lbp_r{r}_{j}"] = c


DIST, ANG = [1, 3], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]


def r1(img, m):
    """R1 tal como en extraer_r1.py (orden de columnas idéntico)."""
    a = img.astype(np.float32) / 255.0
    f = {}
    _color_hist_sint(a, m, f)
    gris = a @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    g = gris.copy(); g[~m] = gris[m].mean()
    q = np.clip((g * 63).round(), 0, 63).astype(np.uint8)
    glcm = graycomatrix(q, distances=DIST, angles=ANG, levels=64, symmetric=True, normed=True)
    _glcm_lbp(gris, glcm, m, f)
    return f


def r1_interior(img, m):
    """R1 con GLCM solo dentro de la máscara (D-47), tal como en extraer_r1_interior.py."""
    a = img.astype(np.float32) / 255.0
    f = {}
    _color_hist_sint(a, m, f)
    gris = a @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    q = np.clip((gris * 63).round(), 0, 63).astype(np.uint8)
    q[~m] = 64
    glcm = graycomatrix(q, distances=DIST, angles=ANG, levels=65, symmetric=True, normed=False)[:64, :64].astype(np.float64)
    glcm /= glcm.sum(axis=(0, 1), keepdims=True)
    _glcm_lbp(gris, glcm, m, f)
    return f

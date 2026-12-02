# -*- coding: utf-8 -*-
"""Apoyo objetivo para la revisión visual de casi duplicados (D-30): puntos ORB + RANSAC.

Para cada par: hojas recortadas (criterio D-28) en gris de 512 px de lado mayor; la foto a en la orientación
de menor distancia pHash-256. Se detectan 800 puntos ORB, se emparejan (prueba de razón 0,8) y se cuenta
cuántos emparejamientos son coherentes con una sola transformación de similitud (RANSAC). Más inliers = más
probable que sea la misma hoja.
Calibración con los 48 pares de D-28 (4 duplicados, 44 hojas distintas).

Uso (desde la raíz del proyecto): python -I duplicados_orb.py
Salidas: datos/procesados/duplicados/orb_calibracion.csv, filtro3_revision_orb.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from skimage.feature import ORB, match_descriptors
from skimage.measure import ransac
from skimage.transform import SimilarityTransform

sys.path.insert(0, os.path.join(".trabajo", "scripts"))
from duplicados_filtro2_lib import H, IMG, recorte_hoja  # noqa: E402

SAL = os.path.join("datos", "procesados", "duplicados")
_cache = {}


def gris(i, ori):
    clave = (i, ori)
    if clave not in _cache:
        with Image.open(os.path.join(IMG, f"{i}.jpg")) as im:
            im.draft("RGB", (1024, 512))
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((1024, 1024))
            c = recorte_hoja(im)
        k, espejo = divmod(ori, 2)
        c = c.rotate(90 * k, expand=True)
        if espejo:
            c = ImageOps.mirror(c)
        c.thumbnail((512, 512))
        _cache[clave] = np.asarray(c.convert("L"), dtype=np.float32) / 255.0
    return _cache[clave]


def puntos(img):
    d = ORB(n_keypoints=800, fast_threshold=0.05)
    d.detect_and_extract(img)
    return d.keypoints, d.descriptors


def inliers(a, b):
    ori = int((H(a) != H(b)[0][None, :]).sum(axis=1).argmin())
    ka, da = puntos(gris(a, ori))
    kb, db = puntos(gris(b, 0))
    m = match_descriptors(da, db, cross_check=True, max_ratio=0.8)
    if len(m) < 4:
        return 0, len(m)
    src, dst = ka[m[:, 0]][:, ::-1], kb[m[:, 1]][:, ::-1]
    rng = np.random.default_rng(0)
    _, inl = ransac((src, dst), SimilarityTransform, min_samples=3, residual_threshold=4, max_trials=2000, rng=rng)
    return int(inl.sum()) if inl is not None else 0, len(m)


cal = pd.read_csv(os.path.join(SAL, "filtro2_revision.csv"), dtype={"clave_a": str, "clave_b": str})
dup = {frozenset(p) for p in [("813", "1022"), ("758", "759"), ("1352", "1356"), ("760", "764")]}
cal["duplicado_confirmado"] = [frozenset((a, b)) in dup for a, b in zip(cal["clave_a"], cal["clave_b"])]
r = [inliers(a, b) for a, b in zip(cal["clave_a"], cal["clave_b"])]
cal["inliers"], cal["emparejados"] = [x[0] for x in r], [x[1] for x in r]
cal.to_csv(os.path.join(SAL, "orb_calibracion.csv"), index=False)
print("Calibración ORB (pares de D-28):")
print(cal.groupby("duplicado_confirmado")["inliers"].describe()[["count", "min", "50%", "max"]])
print(cal.sort_values("inliers", ascending=False).head(8)[["clave_a", "clave_b", "duplicado_confirmado", "inliers", "emparejados"]].to_string(index=False))

rev = pd.read_csv(os.path.join(SAL, "filtro3_revision_ssim.csv"), dtype={"clave_a": str, "clave_b": str})
r = [inliers(a, b) for a, b in zip(rev["clave_a"], rev["clave_b"])]
rev["inliers"], rev["emparejados"] = [x[0] for x in r], [x[1] for x in r]
rev = rev.sort_values("inliers", ascending=False).reset_index(drop=True)
rev.to_csv(os.path.join(SAL, "filtro3_revision_orb.csv"), index=False)
print(f"\nPares de id cercano ({len(rev)}): inliers percentiles 50/90/99/max =",
      np.percentile(rev["inliers"], [50, 90, 99, 100]).tolist())
print(rev.head(20)[["clave_a", "clave_b", "distancia256", "ssim", "inliers", "emparejados"]].round(3).to_string(index=False))

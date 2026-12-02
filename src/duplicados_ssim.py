# -*- coding: utf-8 -*-
"""SSIM de apoyo para la revisión visual de casi duplicados (D-30).

Para cada par: recorte de la hoja (mismo criterio que D-28), la foto a se lleva a la orientación de menor
distancia pHash-256 respecto de b, ambas se pasan a gris 256x128 y se calcula SSIM.
Calibración: pares ya revisados en D-28 (4 duplicados confirmados, 44 hojas distintas).

Uso (desde la raíz del proyecto): python -I duplicados_ssim.py
Salidas: datos/procesados/duplicados/ssim_calibracion.csv, filtro3_revision_ssim.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from skimage.metrics import structural_similarity

sys.path.insert(0, os.path.join(".trabajo", "scripts"))
from duplicados_filtro2_lib import H, IMG, recorte_hoja  # noqa: E402

SAL = os.path.join("datos", "procesados", "duplicados")
TAM = (256, 128)


def hoja(i, ori=0):
    with Image.open(os.path.join(IMG, f"{i}.jpg")) as im:
        im.draft("RGB", (1024, 512))
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((1024, 1024))
        c = recorte_hoja(im)
    k, espejo = divmod(ori, 2)
    c = c.rotate(90 * k, expand=True)
    if espejo:
        c = ImageOps.mirror(c)
    return np.asarray(c.convert("L").resize(TAM, Image.BILINEAR), dtype=np.float32) / 255.0


def ssim_par(a, b):
    ori = int((H(a) != H(b)[0][None, :]).sum(axis=1).argmin())
    return float(structural_similarity(hoja(a, ori), hoja(b, 0), data_range=1.0)), ori


# calibración con los pares de D-28
cal = pd.read_csv(os.path.join(SAL, "filtro2_revision.csv"), dtype={"clave_a": str, "clave_b": str})
dup = {frozenset(p) for p in [("813", "1022"), ("758", "759"), ("1352", "1356"), ("760", "764")]}
cal["duplicado_confirmado"] = [frozenset((a, b)) in dup for a, b in zip(cal["clave_a"], cal["clave_b"])]
cal["ssim"] = [ssim_par(a, b)[0] for a, b in zip(cal["clave_a"], cal["clave_b"])]
cal.to_csv(os.path.join(SAL, "ssim_calibracion.csv"), index=False)
print("Calibración (pares de D-28):")
print(cal.groupby("duplicado_confirmado")["ssim"].describe()[["count", "min", "50%", "max"]].round(3))
print(cal[cal["duplicado_confirmado"]][["clave_a", "clave_b", "distancia256", "ssim"]].round(3).to_string(index=False))

# pares de D-29/D-30
rev = pd.read_csv(os.path.join(SAL, "filtro3_revision.csv"), dtype={"clave_a": str, "clave_b": str})
res = [ssim_par(a, b) for a, b in zip(rev["clave_a"], rev["clave_b"])]
rev["ssim"] = [r[0] for r in res]
rev["orientacion"] = [r[1] for r in res]
rev = rev.sort_values("ssim", ascending=False).reset_index(drop=True)
rev.to_csv(os.path.join(SAL, "filtro3_revision_ssim.csv"), index=False)
print(f"\nPares de id cercano ({len(rev)}): SSIM percentiles 50/90/99/max =",
      np.percentile(rev["ssim"], [50, 90, 99, 100]).round(3).tolist())
print(rev.head(25).round(3).to_string(index=False))

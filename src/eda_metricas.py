# -*- coding: utf-8 -*-
"""Exploración (fase 2): métricas por imagen SOLO del entrenamiento de BRACOL (D-31).

Por imagen: EXIF (marca, modelo, fecha), peso del archivo, máscara preliminar de la hoja (saturación/brillo +
región más grande + relleno de huecos; se valida formalmente en la fase de preprocesamiento), fracción de hoja,
color del fondo, color dentro de la hoja (HSV, fracciones verde / amarillo-naranja / marrón) y textura GLCM.

Uso (desde la raíz del proyecto): python -I eda_metricas.py
Salida: datos/procesados/eda/metricas_entrenamiento.csv
"""
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy import ndimage
from skimage.color import rgb2hsv
from skimage.feature import graycomatrix, graycoprops

IMG = os.path.join("datos", "data_original", "coffee-datasets", "leaf", "images")
SAL = os.path.join("datos", "procesados", "eda")
os.makedirs(SAL, exist_ok=True)

part = pd.read_csv(os.path.join("datos", "procesados", "particion", "particion_bracol.csv"))
eti = pd.read_csv(os.path.join("datos", "data_original", "coffee-datasets", "leaf", "dataset.csv"))
ent = part[part["particion"] == "entrenamiento"].merge(eti, on="id")
assert len(ent) == 1176 and set(ent["particion"]) == {"entrenamiento"}

EXIF = {271: "marca", 272: "modelo", 306: "fecha"}


def mascara(arr):
    hsv = rgb2hsv(arr)
    hoja = (hsv[..., 1] > 0.15) | (hsv[..., 2] < 0.60)
    etiq, n = ndimage.label(hoja)
    if n == 0:
        return hoja, hsv
    tam = ndimage.sum(hoja, etiq, range(1, n + 1))
    hoja = etiq == (1 + int(np.argmax(tam)))
    return ndimage.binary_fill_holes(hoja), hsv


filas = []
for n, r in enumerate(ent.itertuples(index=False), 1):
    ruta = os.path.join(IMG, f"{r.id}.jpg")
    f = {"id": r.id, "peso_kb": os.path.getsize(ruta) / 1024}
    with Image.open(ruta) as im:
        ex = im.getexif()
        for k, nombre in EXIF.items():
            f[nombre] = str(ex.get(k, "")).strip("\x00 ") or None
        im = ImageOps.exif_transpose(im).convert("RGB")
        f["ancho"], f["alto"] = im.size
        im.thumbnail((512, 512))
        arr = np.asarray(im, dtype=np.float32) / 255.0
    hoja, hsv = mascara(arr)
    f["frac_hoja"] = hoja.mean()
    fondo = ~hoja
    for j, c in enumerate("RGB"):
        f[f"fondo_{c}"] = arr[..., j][fondo].mean() if fondo.any() else np.nan
    f["fondo_brillo"] = hsv[..., 2][fondo].mean() if fondo.any() else np.nan
    h, s, v = hsv[..., 0][hoja], hsv[..., 1][hoja], hsv[..., 2][hoja]
    f["hoja_H"], f["hoja_S"], f["hoja_V"] = h.mean(), s.mean(), v.mean()
    f["frac_verde"] = ((h >= 70 / 360) & (h < 170 / 360) & (s > 0.2)).mean()
    f["frac_amarillo_naranja"] = ((h >= 15 / 360) & (h < 65 / 360) & (s > 0.35) & (v > 0.45)).mean()
    f["frac_marron"] = ((h < 40 / 360) & (v <= 0.45) & (s > 0.2)).mean()
    gris = arr @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    gris[~hoja] = gris[hoja].mean()
    g = (gris * 63).astype(np.uint8)
    glcm = graycomatrix(g, distances=[1, 3], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=64,
                        symmetric=True, normed=True)
    for p in ("contrast", "homogeneity", "energy", "correlation"):
        f[f"glcm_{p}"] = graycoprops(glcm, p).mean()
    filas.append(f)
    if n % 200 == 0:
        print(f"{n}/{len(ent)}", flush=True)

m = ent[["id", "clase", "severity", "miner", "rust", "phoma", "cercospora"]].merge(pd.DataFrame(filas), on="id")
m.to_csv(os.path.join(SAL, "metricas_entrenamiento.csv"), index=False)
print("guardado:", len(m), "filas")
print("EXIF modelo:", m["modelo"].value_counts(dropna=False).to_dict())
print("EXIF marca:", m["marca"].value_counts(dropna=False).to_dict())
print("con fecha EXIF:", m["fecha"].notna().sum())
print("tamaños:", m.groupby(["ancho", "alto"]).size().to_dict())

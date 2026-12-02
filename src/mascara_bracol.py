# -*- coding: utf-8 -*-
"""Máscara automática de BRACOL (D-36) y su validación contra las máscaras manuales del ENTRENAMIENTO.

Método: saturación HSV, umbral de Otsu por foto -> región conectada más grande -> relleno de huecos.
Se trabaja a 1024x512 (mitad de resolución); la máscara manual se reduce con vecino más cercano.
Primer plano manual = todo píxel distinto de negro (hoja [0,176,0] + síntoma [255,0,0]).

Uso (desde la raíz del proyecto): python -I mascara_bracol.py
Salida: datos/procesados/mascaras/validacion_iou_entrenamiento.csv y resumen en pantalla.
"""
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy import ndimage
from skimage.filters import threshold_otsu

BASE = os.path.join("datos", "data_original", "coffee-datasets")
SAL = os.path.join("datos", "procesados", "mascaras")
os.makedirs(SAL, exist_ok=True)
TAM = (1024, 512)


def mascara_hoja(im_rgb):
    """im_rgb: PIL RGB. Devuelve máscara booleana (True = hoja) del mismo tamaño."""
    s = np.asarray(im_rgb.convert("HSV"), dtype=np.float32)[..., 1] / 255.0
    hoja = s > threshold_otsu(s)
    etiq, n = ndimage.label(hoja)
    if n > 1:
        tam = ndimage.sum(hoja, etiq, range(1, n + 1))
        hoja = etiq == (1 + int(np.argmax(tam)))
    return ndimage.binary_fill_holes(hoja)


if __name__ == "__main__":
    part = pd.read_csv(os.path.join("datos", "procesados", "particion", "particion_bracol.csv"))
    ent = set(part.loc[part["particion"] == "entrenamiento", "id"])
    filas = []
    for sub in ("train", "val", "test"):  # subcarpetas de los autores; se filtra por NUESTRA partición
        d = os.path.join(BASE, "segmentation", "annotations", sub)
        for f in sorted(os.listdir(d)):
            i = int(f.split("_")[0])
            if i not in ent:
                continue
            with Image.open(os.path.join(BASE, "leaf", "images", f"{i}.jpg")) as im:
                im = ImageOps.exif_transpose(im).convert("RGB").resize(TAM, Image.BILINEAR)
            auto = mascara_hoja(im)
            man = np.asarray(Image.open(os.path.join(d, f)).convert("RGB").resize(TAM, Image.NEAREST)).any(axis=2)
            inter, union = (auto & man).sum(), (auto | man).sum()
            filas.append({"id": i, "iou": inter / union, "frac_auto": auto.mean(), "frac_manual": man.mean(),
                          "sobra": (auto & ~man).sum() / man.sum(), "falta": (man & ~auto).sum() / man.sum()})
    v = pd.DataFrame(filas).sort_values("iou")
    v.to_csv(os.path.join(SAL, "validacion_iou_entrenamiento.csv"), index=False)
    media, frac90 = v["iou"].mean(), (v["iou"] >= 0.90).mean()
    print(f"máscaras manuales del entrenamiento: {len(v)}")
    print(f"IoU promedio = {media:.4f} | hojas con IoU >= 0,90: {100 * frac90:.1f} % | mínimo = {v['iou'].min():.4f}")
    print("CRITERIO D-36:", "CUMPLE" if (media >= 0.95 and frac90 >= 0.95) else "NO CUMPLE")
    print("\nPeores 12 (sobra = fondo marcado como hoja; falta = hoja perdida; ambos relativos a la hoja manual):")
    print(v.head(12).round(4).to_string(index=False))

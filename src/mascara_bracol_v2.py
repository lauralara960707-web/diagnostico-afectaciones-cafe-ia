# -*- coding: utf-8 -*-
"""Máscara de BRACOL v2 (D-37) y comparación con v1 sobre las máscaras manuales del ENTRENAMIENTO.

v2: hoja si (saturación > Otsu) o (distancia cromática a*b* al color mediano del borde de la foto > Otsu);
luego región conectada más grande y relleno de huecos. La distancia usa solo a*b* (sin luminosidad) para que
el viñeteo (bordes más oscuros) no se confunda con hoja.
Regla de adopción (D-37): sube la IoU promedio, sube la de la sesión 1030-1130 y cumple D-36.

Uso (desde la raíz del proyecto): python -I mascara_bracol_v2.py
"""
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy import ndimage
from skimage.color import rgb2lab
from skimage.filters import threshold_otsu

sys.path.insert(0, os.path.join(".trabajo", "scripts"))
from mascara_bracol import BASE, SAL, TAM, mascara_hoja as mascara_v1  # noqa: E402


def _region_y_relleno(hoja):
    etiq, n = ndimage.label(hoja)
    if n > 1:
        tam = ndimage.sum(hoja, etiq, range(1, n + 1))
        hoja = etiq == (1 + int(np.argmax(tam)))
    return ndimage.binary_fill_holes(hoja)


def mascara_v2(im_rgb, borde=0.03):
    arr = np.asarray(im_rgb, dtype=np.float32) / 255.0
    s = np.asarray(im_rgb.convert("HSV"), dtype=np.float32)[..., 1] / 255.0
    lab = rgb2lab(arr)
    h, w = s.shape
    bh, bw = max(1, int(borde * h)), max(1, int(borde * w))
    marco = np.zeros((h, w), bool)
    marco[:bh, :] = marco[-bh:, :] = marco[:, :bw] = marco[:, -bw:] = True
    ab_fondo = np.median(lab[marco][:, 1:], axis=0)
    dist = np.linalg.norm(lab[..., 1:] - ab_fondo, axis=2)
    hoja = (s > threshold_otsu(s)) | (dist > threshold_otsu(dist))
    return _region_y_relleno(hoja)


if __name__ == "__main__":
    part = pd.read_csv(os.path.join("datos", "procesados", "particion", "particion_bracol.csv"))
    ent = set(part.loc[part["particion"] == "entrenamiento", "id"])
    filas = []
    for sub in ("train", "val", "test"):
        d = os.path.join(BASE, "segmentation", "annotations", sub)
        for f in sorted(os.listdir(d)):
            i = int(f.split("_")[0])
            if i not in ent:
                continue
            with Image.open(os.path.join(BASE, "leaf", "images", f"{i}.jpg")) as im:
                im = ImageOps.exif_transpose(im).convert("RGB").resize(TAM, Image.BILINEAR)
            man = np.asarray(Image.open(os.path.join(d, f)).convert("RGB").resize(TAM, Image.NEAREST)).any(axis=2)
            fila = {"id": i}
            for nombre, fn in (("v1", mascara_v1), ("v2", mascara_v2)):
                a = fn(im)
                fila[f"iou_{nombre}"] = (a & man).sum() / (a | man).sum()
                fila[f"sobra_{nombre}"] = (a & ~man).sum() / man.sum()
                fila[f"falta_{nombre}"] = (man & ~a).sum() / man.sum()
            filas.append(fila)
    v = pd.DataFrame(filas)
    v.to_csv(os.path.join(SAL, "validacion_iou_v1_v2_entrenamiento.csv"), index=False)
    ses = v["id"].between(1031, 1130)
    res = {}
    for n in ("v1", "v2"):
        res[n] = {"media": v[f"iou_{n}"].mean(), "pct90": (v[f"iou_{n}"] >= 0.90).mean() * 100,
                  "min": v[f"iou_{n}"].min(), "sesion_1031_1130": v.loc[ses, f"iou_{n}"].mean(),
                  "resto": v.loc[~ses, f"iou_{n}"].mean(), "sobra_media": v[f"sobra_{n}"].mean(),
                  "falta_media": v[f"falta_{n}"].mean()}
    print(pd.DataFrame(res).round(4))
    a = res["v2"]["media"] > res["v1"]["media"]
    b = res["v2"]["sesion_1031_1130"] > res["v1"]["sesion_1031_1130"]
    c = res["v2"]["media"] >= 0.95 and res["v2"]["pct90"] >= 95
    print(f"\nRegla D-37: (a) sube media={a} | (b) sube sesión={b} | (c) cumple D-36={c} -> "
          f"{'SE ADOPTA v2' if (a and b and c) else 'SE QUEDA v1'}")
    print("\nPeores 10 con v2:")
    print(v.sort_values("iou_v2").head(10)[["id", "iou_v1", "iou_v2", "sobra_v2", "falta_v2"]].round(4).to_string(index=False))

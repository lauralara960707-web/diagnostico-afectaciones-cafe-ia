# -*- coding: utf-8 -*-
"""Hojas de contacto de los 487 pares de id cercano (D-30), ordenados por inliers ORB, sin etiquetas.

Uso (desde la raíz del proyecto): python -I hojas_contacto_filtro3.py
Salida: .trabajo/revision_duplicados/f3_XX.png (8 pares por hoja).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageOps

IMG = os.path.join("datos", "data_original", "coffee-datasets", "leaf", "images")
rev = pd.read_csv(os.path.join("datos", "procesados", "duplicados", "filtro3_revision_orb.csv"),
                  dtype={"clave_a": str, "clave_b": str})
SAL = os.path.join(".trabajo", "revision_duplicados")
os.makedirs(SAL, exist_ok=True)


def cargar(i):
    with Image.open(os.path.join(IMG, f"{i}.jpg")) as im:
        im.draft("RGB", (512, 256))
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((512, 512))
    return im


POR_HOJA = 8
for h in range(0, len(rev), POR_HOJA):
    sub = rev.iloc[h:h + POR_HOJA]
    fig, axes = plt.subplots(len(sub), 2, figsize=(8, 2.1 * len(sub)), squeeze=False)
    for fila, (k, r) in zip(axes, sub.iterrows()):
        for ax, i in zip(fila, (r["clave_a"], r["clave_b"])):
            ax.imshow(cargar(i)); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"id {i}", fontsize=8)
        fila[0].set_ylabel(f"#{k}\ninl={r['inliers']}\nd={r['distancia256']}", fontsize=8)
    plt.tight_layout()
    fig.savefig(os.path.join(SAL, f"f3_{h // POR_HOJA + 1:02d}.png"), dpi=72)
    plt.close(fig)
print("hojas:", (len(rev) + POR_HOJA - 1) // POR_HOJA)

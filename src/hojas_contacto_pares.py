# -*- coding: utf-8 -*-
"""Hojas de contacto de los pares candidatos a casi duplicado (D-28), sin etiquetas, para revisión visual.

Uso: python -I hojas_contacto_pares.py <raiz_proyecto>
Salida: .trabajo/revision_duplicados/pares_XX.png (8 pares por hoja).
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageOps

RAIZ = sys.argv[1]
IMG = os.path.join(RAIZ, "datos", "data_original", "coffee-datasets", "leaf", "images")
rev = pd.read_csv(os.path.join(RAIZ, "datos", "procesados", "duplicados", "filtro2_revision.csv"),
                  dtype={"clave_a": str, "clave_b": str}).reset_index(drop=True)
SAL = os.path.join(RAIZ, ".trabajo", "revision_duplicados")
os.makedirs(SAL, exist_ok=True)


def cargar(i, ori=0):
    with Image.open(os.path.join(IMG, f"{i}.jpg")) as im:
        im.draft("RGB", (512, 256))
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((512, 512))
    return im


POR_HOJA = 8
for h in range(0, len(rev), POR_HOJA):
    sub = rev.iloc[h:h + POR_HOJA]
    fig, axes = plt.subplots(len(sub), 2, figsize=(8, 2.1 * len(sub)))
    for fila, (k, r) in zip(axes if len(sub) > 1 else [axes], sub.iterrows()):
        for ax, i in zip(fila, (r["clave_a"], r["clave_b"])):
            ax.imshow(cargar(i)); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"id {i}", fontsize=8)
        fila[0].set_ylabel(f"par {k}\nd256={r['distancia256']}", fontsize=8)
    plt.tight_layout()
    fig.savefig(os.path.join(SAL, f"pares_{h // POR_HOJA + 1:02d}.png"), dpi=80)
    plt.close(fig)
print("hojas:", (len(rev) + POR_HOJA - 1) // POR_HOJA, "en", SAL)

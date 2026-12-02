# -*- coding: utf-8 -*-
"""Resolución de pares dudosos de la revisión visual (D-30): ORB + RANSAC probando las 8 orientaciones
de la foto a (máximo de inliers), con los mismos parámetros que duplicados_orb.py, más una vista alineada.

Uso (desde la raíz del proyecto): python -I duplicados_dudosos.py a-b [a-b ...]
Salida: tabla en pantalla y .trabajo/revision_duplicados/dudosos_XX.png (la foto a en su mejor orientación).
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from skimage.feature import ORB, match_descriptors
from skimage.measure import ransac
from skimage.transform import SimilarityTransform

sys.path.insert(0, os.path.join(".trabajo", "scripts"))
from duplicados_filtro2_lib import IMG, recorte_hoja  # noqa: E402


def color(i, ori, lado=512):
    with Image.open(os.path.join(IMG, f"{i}.jpg")) as im:
        im.draft("RGB", (1024, 512))
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((1024, 1024))
        c = recorte_hoja(im)
    k, espejo = divmod(ori, 2)
    c = c.rotate(90 * k, expand=True)
    if espejo:
        c = ImageOps.mirror(c)
    c.thumbnail((lado, lado))
    return c


def inliers(ga, gb):
    da, db = ORB(n_keypoints=800, fast_threshold=0.05), ORB(n_keypoints=800, fast_threshold=0.05)
    da.detect_and_extract(ga); db.detect_and_extract(gb)
    m = match_descriptors(da.descriptors, db.descriptors, cross_check=True, max_ratio=0.8)
    if len(m) < 4:
        return 0
    src, dst = da.keypoints[m[:, 0]][:, ::-1], db.keypoints[m[:, 1]][:, ::-1]
    _, inl = ransac((src, dst), SimilarityTransform, min_samples=3, residual_threshold=4, max_trials=2000,
                    rng=np.random.default_rng(0))
    return int(inl.sum()) if inl is not None else 0


pares = [tuple(p.split("-")) for p in sys.argv[1:]]
filas = []
for a, b in pares:
    gb = np.asarray(color(b, 0).convert("L"), dtype=np.float32) / 255
    por_ori = [inliers(np.asarray(color(a, o).convert("L"), dtype=np.float32) / 255, gb) for o in range(8)]
    filas.append((a, b, max(por_ori), int(np.argmax(por_ori)), por_ori))
    print(f"{a}-{b}: inliers máx = {max(por_ori)} (orientación {int(np.argmax(por_ori))}) | por orientación {por_ori}", flush=True)

SAL = os.path.join(".trabajo", "revision_duplicados")
for h in range(0, len(filas), 5):
    sub = filas[h:h + 5]
    fig, axes = plt.subplots(len(sub), 2, figsize=(11, 2.9 * len(sub)), squeeze=False)
    for fila, (a, b, mx, ori, _) in zip(axes, sub):
        for ax, img, t in zip(fila, (color(a, ori, 900), color(b, 0, 900)), (f"id {a} (orientación {ori})", f"id {b}")):
            ax.imshow(img); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(t, fontsize=9)
        fila[0].set_ylabel(f"inliers máx = {mx}", fontsize=9)
    plt.tight_layout()
    fig.savefig(os.path.join(SAL, f"dudosos_{h // 5 + 1:02d}.png"), dpi=80)
    plt.close(fig)

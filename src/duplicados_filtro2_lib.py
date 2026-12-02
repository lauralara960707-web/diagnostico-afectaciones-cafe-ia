# -*- coding: utf-8 -*-
"""Huella fina de BRACOL (D-28), idéntica a la de duplicados_filtro2.py, como funciones reutilizables.

pHash de 256 bits sobre el recorte de la hoja; distancia = mínimo sobre 8 orientaciones de la foto a.
Rutas relativas al directorio de trabajo (raíz del proyecto).
"""
import os

import imagehash
import numpy as np
from PIL import Image, ImageOps

IMG = os.path.join("datos", "data_original", "coffee-datasets", "leaf", "images")


def recorte_hoja(im):
    a = np.asarray(im.convert("HSV"), dtype=np.float32) / 255.0
    hoja = (a[..., 1] > 0.15) | (a[..., 2] < 0.60)
    filas = np.where(hoja.mean(axis=1) > 0.01)[0]
    cols = np.where(hoja.mean(axis=0) > 0.01)[0]
    if len(filas) < 10 or len(cols) < 10:
        return im
    h, w = hoja.shape
    m_f, m_c = int(0.02 * h), int(0.02 * w)
    return im.crop((max(cols[0] - m_c, 0), max(filas[0] - m_f, 0), min(cols[-1] + m_c, w), min(filas[-1] + m_f, h)))


def huellas(id_):
    with Image.open(os.path.join(IMG, f"{id_}.jpg")) as im:
        im.draft("RGB", (1024, 512))
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((1024, 1024))
        c = recorte_hoja(im)
        hs = []
        for k in range(4):
            g = c.rotate(90 * k, expand=True)
            for o in (g, ImageOps.mirror(g)):
                hs.append(np.array(imagehash.phash(o, hash_size=16).hash, dtype=bool).ravel())
    return np.stack(hs)


_cache = {}


def H(i):
    if i not in _cache:
        _cache[i] = huellas(i)
    return _cache[i]


def dist(a, b):
    return int((H(a) != H(b)[0][None, :]).sum(axis=1).min())

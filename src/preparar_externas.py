# -*- coding: utf-8 -*-
"""Preparación de RoCoLe y Huila (plan v2.1 §11, D-48, D-49, D-51). NO CARGA ETIQUETAS NI PREDICE NADA.

RoCoLe: una foto por huella sha256 (primera en orden alfabético); máscara = polígono COCO (solo se leen file_name, width,
height y segmentation; nunca category_id); sin exif_transpose (el COCO está en el cuadro sin rotar, D-51); ancho de trabajo
1.024 px; condición hoja (recorte con margen 2 %, 224 px, relleno negro) y condición original (foto completa a 224 px).
Huila: hoja = componente conexo más grande de max(R,G,B) > 10; huecos sin rellenar; margen negro 2 %; 224 px. Ids anónimos.
Controles técnicos y regla de fallos (> 5 % de una base -> se detiene).
Uso: python -I .trabajo\\scripts\\preparar_externas.py
Salidas en datos/procesados/imagenes_224/: rocole.npz, rocole_meta.csv, huila.npz, huila_meta.csv; y huila_mapa.csv (ruta,
solo para unir etiquetas al calcular métricas).
"""
import hashlib
import json
import os
import re
import sys
import warnings

import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.ndimage import binary_fill_holes, label

sys.path.insert(0, os.path.join(".trabajo", "scripts"))
from caracteristicas_comunes import a_cuadro, mascara_interior, recortar_hoja  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
sys.stdout.reconfigure(encoding="utf-8")
SAL = os.path.join("datos", "procesados", "imagenes_224")
ANCHO = 1024
LIMITE_FALLOS = 0.05


def interior_o_completa(M):
    mi = mascara_interior(M)
    return (mi, False) if mi.sum() > 500 else (M.copy(), True)


# ============================================================ RoCoLe
FOT = os.path.join("datos", "data_original", "rocole", "Photos")
coco = json.load(open(os.path.join("datos", "data_original", "rocole", "Annotations", "RoCoLE-coco.json"), encoding="utf-8"))
locales = sorted(f for f in os.listdir(FOT) if f.lower().endswith(".jpg"))
img_por_nombre = {}
for im in coco["images"]:
    n = [f for f in locales if im["file_name"].endswith(f)]
    assert len(n) == 1, im["file_name"]
    img_por_nombre[n[0]] = im
poligonos = {}
for an in coco["annotations"]:            # solo la geometría; category_id NO se lee
    poligonos.setdefault(an["image_id"], []).extend(an["segmentation"])

sha = {f: hashlib.sha256(open(os.path.join(FOT, f), "rb").read()).hexdigest() for f in locales}
vistos, unicas = set(), []
for f in locales:                         # orden alfabético: se conserva la primera de cada huella
    if sha[f] not in vistos:
        vistos.add(sha[f]); unicas.append(f)
print(f"RoCoLe: {len(locales)} fotos, {len(unicas)} únicas", flush=True)

n = len(unicas)
X_h = np.zeros((n, 224, 224, 3), np.uint8); M_h = np.zeros((n, 224, 224), bool); M_i = np.zeros((n, 224, 224), bool)
X_o = np.zeros((n, 224, 224, 3), np.uint8); M_o = np.zeros((n, 224, 224), bool); P_o = np.zeros((n, 224, 224), bool)
meta, ok = [], np.zeros(n, bool)
for k, f in enumerate(unicas):
    reg = {"id": k, "archivo": f, "sha256": sha[f]}
    mt = re.match(r"C(\d+)P(\d+)([EH])", f)
    reg["planta"] = f"C{mt.group(1)}P{mt.group(2)}" if mt else ""
    reg["cara"] = mt.group(3) if mt else ""
    try:
        info = img_por_nombre[f]
        with Image.open(os.path.join(FOT, f)) as im:
            im = im.convert("RGB")       # sin exif_transpose (D-51)
        w, h = im.size
        assert (w, h) == (info["width"], info["height"]), "tamaño distinto del COCO"
        esc = ANCHO / w
        imw = im.resize((ANCHO, round(h * esc)), Image.BILINEAR)
        lienzo = Image.new("L", imw.size, 0)
        fuera = 0
        for seg in poligonos[info["id"]]:
            xy = np.array(seg, float).reshape(-1, 2)
            fuera += int(((xy[:, 0] < -1) | (xy[:, 0] > w + 1) | (xy[:, 1] < -1) | (xy[:, 1] > h + 1)).sum())
            ImageDraw.Draw(lienzo).polygon([tuple(p) for p in xy * esc], fill=255)
        m = np.asarray(lienzo) > 127
        reg["puntos_fuera"] = fuera
        reg["frac_mascara"] = float(m.mean())
        assert fuera == 0, "polígono fuera de la imagen"
        assert 0.01 < m.mean() < 0.95, "fracción de máscara anómala"
        X_o[k], M_o[k], P_o[k] = a_cuadro(imw, m)
        arr = np.asarray(imw).copy(); arr[~m] = 0
        X_h[k], M_h[k] = recortar_hoja(arr, m)
        assert M_h[k].sum() > 500, "máscara casi vacía a 224"
        M_i[k], reg["interior_sin_erosion"] = interior_o_completa(M_h[k])
        reg["phash256"] = str(imagehash.phash(Image.fromarray(X_h[k]), hash_size=16))
        ok[k] = True
    except Exception as e:  # noqa: BLE001
        reg["fallo"] = str(e)
    meta.append(reg)
    if (k + 1) % 300 == 0:
        print(f"  RoCoLe {k + 1}/{n}", flush=True)
meta = pd.DataFrame(meta)
fallos = (~ok).mean()
print(f"RoCoLe: fallos técnicos {int((~ok).sum())} ({100 * fallos:.1f} %)", flush=True)
assert fallos <= LIMITE_FALLOS, "más del 5 % de fallos en RoCoLe: detenerse y declarar la desviación"

# unidades: plantas unidas por duplicados exactos (todas las fotos, no solo las únicas) y por casi duplicados (pHash ≤ 40)
padre = {}
def raiz(x):
    while padre.setdefault(x, x) != x:
        x = padre[x]
    return x
def unir(a, b):
    padre[raiz(a)] = raiz(b)
planta_de = lambda f: (lambda mt: f"C{mt.group(1)}P{mt.group(2)}" if mt else f)(re.match(r"C(\d+)P(\d+)", f))
for f in locales:
    raiz(planta_de(f))
por_huella = {}
for f in locales:
    por_huella.setdefault(sha[f], []).append(planta_de(f))
for pl in por_huella.values():
    for p in pl[1:]:
        unir(pl[0], p)
validas = meta[ok].reset_index(drop=True)
hs = [imagehash.hex_to_hash(x) for x in validas["phash256"]]
casi = 0
for i in range(len(hs)):
    for j in range(i + 1, len(hs)):
        if validas.loc[i, "planta"] != validas.loc[j, "planta"] and hs[i] - hs[j] <= 40:
            unir(validas.loc[i, "planta"], validas.loc[j, "planta"]); casi += 1
meta["unidad"] = [raiz(p) if p else "" for p in meta["planta"]]
tam = meta[ok].groupby("unidad")["planta"].nunique()
print(f"RoCoLe: pares casi duplicados entre plantas: {casi}; unidades: {tam.size}; mayor unidad: {tam.max()} plantas", flush=True)
meta["ok"] = ok
meta.to_csv(os.path.join(SAL, "rocole_meta.csv"), index=False)
np.savez(os.path.join(SAL, "rocole.npz"), ids=meta["id"].to_numpy(), ok=ok, X_hoja=X_h, M_hoja=M_h, M_interior=M_i,
         X_orig=X_o, M_orig=M_o, P_orig=P_o)

# ============================================================ Huila
HU = os.path.join("datos", "procesados", "huila", "Dataset")
rutas = sorted(os.path.join(c, f) for c in sorted(os.listdir(HU)) for f in os.listdir(os.path.join(HU, c))
               if f.upper().endswith(".JPG"))
rng = np.random.default_rng(20261110)
orden = rng.permutation(len(rutas))           # ids anónimos: el orden no revela la carpeta
n = len(rutas)
X_h = np.zeros((n, 224, 224, 3), np.uint8); M_h = np.zeros((n, 224, 224), bool); M_i = np.zeros((n, 224, 224), bool)
meta, mapa, ok = [], [], np.zeros(n, bool)
for k, idx in enumerate(orden):
    ruta = rutas[idx]
    hid = f"h{k + 1:04d}"
    mapa.append({"id": hid, "ruta": ruta})
    reg = {"id": hid}
    try:
        with Image.open(os.path.join(HU, ruta)) as im:
            im.load(); arr = np.asarray(im.convert("RGB")).copy()
        reg["ancho"], reg["alto"] = arr.shape[1], arr.shape[0]
        hoja = arr.max(axis=2) > 10
        lab, nl = label(hoja, structure=np.ones((3, 3)))
        assert nl > 0, "sin píxeles de hoja"
        m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
        relleno = binary_fill_holes(m)
        reg["frac_huecos"] = float((relleno & ~m).sum() / relleno.sum())
        arr[~m] = 0
        pf, pc = int(0.02 * arr.shape[0]) + 1, int(0.02 * arr.shape[1]) + 1
        arr = np.pad(arr, ((pf, pf), (pc, pc), (0, 0))); m = np.pad(m, ((pf, pf), (pc, pc)))
        X_h[k], M_h[k] = recortar_hoja(arr, m)
        assert M_h[k].sum() > 500, "máscara casi vacía a 224"
        M_i[k], reg["interior_sin_erosion"] = interior_o_completa(M_h[k])
        ok[k] = True
    except Exception as e:  # noqa: BLE001
        reg["fallo"] = str(e)
    meta.append(reg)
meta = pd.DataFrame(meta); meta["ok"] = ok
fallos = (~ok).mean()
print(f"Huila: {n} archivos JPG; fallos técnicos {int((~ok).sum())} ({100 * fallos:.1f} %); "
      f"fracción de huecos (mediana / p90): {meta['frac_huecos'].median():.3f} / {meta['frac_huecos'].quantile(0.9):.3f}", flush=True)
assert fallos <= LIMITE_FALLOS, "más del 5 % de fallos en Huila: detenerse y declarar la desviación"
meta.to_csv(os.path.join(SAL, "huila_meta.csv"), index=False)
pd.DataFrame(mapa).to_csv(os.path.join(SAL, "huila_mapa.csv"), index=False)
np.savez(os.path.join(SAL, "huila.npz"), ids=meta["id"].to_numpy(), ok=ok, X_hoja=X_h, M_hoja=M_h, M_interior=M_i)
print("RoCoLe: hojas con máscara interior sin erosionar:", int(pd.read_csv(os.path.join(SAL, "rocole_meta.csv"))["interior_sin_erosion"].fillna(False).sum()),
      "| Huila:", int(meta["interior_sin_erosion"].fillna(False).sum()))

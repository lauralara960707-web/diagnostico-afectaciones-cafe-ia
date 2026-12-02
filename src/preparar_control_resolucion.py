# -*- coding: utf-8 -*-
"""Control de resolución (plan v2.1 §8, D-25). Sin etiquetas ni predicciones.
1. Estima, con todas las fotos de Huila en conjunto (sin separar carpetas), la mediana y el percentil 10 del lado mayor y la
   calidad JPEG (comparando la tabla de cuantización de luminancia con la tabla estándar IJG escalada).
2. Prepara la PRUEBA INTERNA de BRACOL "como Huila": máscara v2 (1024x512), hoja sobre negro recortada al ras, lado mayor
   reducido al tamaño objetivo (bilineal), guardada en JPEG con la calidad estimada y reabierta; luego el mismo camino que Huila
   (máximo de canal > 10, componente mayor, margen 2 %, 224 px). Dos niveles: mediana y p10.
Uso: python -I .trabajo\\scripts\\preparar_control_resolucion.py
Salida: datos/procesados/imagenes_224/bracol_prueba_res_<nivel>.npz y control_resolucion_parametros.json
"""
import io
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.ndimage import label

sys.path.insert(0, os.path.join(".trabajo", "scripts"))
from caracteristicas_comunes import mascara_interior, recortar_hoja  # noqa: E402
from mascara_bracol import BASE, TAM  # noqa: E402
from mascara_bracol_v2 import mascara_v2  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
SAL = os.path.join("datos", "procesados", "imagenes_224")
HU = os.path.join("datos", "procesados", "huila", "Dataset")

# --- 1. parámetros de Huila (en conjunto)
IJG = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87,
                80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92,
                95, 98, 112, 100, 103, 99], float)


def tabla_ijg(q):
    s = 5000 / q if q < 50 else 200 - 2 * q
    return np.clip(np.floor((IJG * s + 50) / 100), 1, 255)


lados, calidades = [], []
for c in sorted(os.listdir(HU)):
    for f in os.listdir(os.path.join(HU, c)):
        if not f.upper().endswith(".JPG"):
            continue
        try:
            with Image.open(os.path.join(HU, c, f)) as im:
                lados.append(max(im.size))
                t = np.array(list(im.quantization[0]), float)   # tabla de luminancia
                calidades.append(min(range(1, 101), key=lambda q: np.abs(np.sort(tabla_ijg(q)) - np.sort(t)).sum()))
        except Exception:  # noqa: BLE001  (la foto dañada conocida)
            pass
par = {"lado_mayor_mediana": int(np.median(lados)), "lado_mayor_p10": int(np.percentile(lados, 10)),
       "calidad_jpeg": int(np.median(calidades)), "n_fotos": len(lados)}
json.dump(par, open(os.path.join(SAL, "control_resolucion_parametros.json"), "w"), indent=1)
print("Parámetros de Huila:", par, flush=True)

# --- 2. prueba interna de BRACOL "como Huila"
part = pd.read_csv(os.path.join("datos", "procesados", "particion", "particion_bracol.csv"))
ids = part.loc[part["particion"] == "prueba", "id"].to_numpy()
for nivel, lado in (("mediana", par["lado_mayor_mediana"]), ("p10", par["lado_mayor_p10"])):
    n = len(ids)
    X = np.zeros((n, 224, 224, 3), np.uint8); M = np.zeros((n, 224, 224), bool); Mi = np.zeros((n, 224, 224), bool)
    for k, i in enumerate(ids):
        with Image.open(os.path.join(BASE, "leaf", "images", f"{i}.jpg")) as im:
            im = ImageOps.exif_transpose(im).convert("RGB").resize(TAM, Image.BILINEAR)
        m = mascara_v2(im)
        arr = np.asarray(im).copy(); arr[~m] = 0
        fil, col = np.where(m.any(axis=1))[0], np.where(m.any(axis=0))[0]
        hoja = Image.fromarray(arr[fil[0]:fil[-1] + 1, col[0]:col[-1] + 1])
        esc = lado / max(hoja.size)
        hoja = hoja.resize((max(1, round(hoja.size[0] * esc)), max(1, round(hoja.size[1] * esc))), Image.BILINEAR)
        buf = io.BytesIO(); hoja.save(buf, "JPEG", quality=par["calidad_jpeg"]); buf.seek(0)
        a = np.asarray(Image.open(buf).convert("RGB")).copy()
        hm = a.max(axis=2) > 10
        lab, _ = label(hm, structure=np.ones((3, 3)))
        mm = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
        a[~mm] = 0
        pf, pc = int(0.02 * a.shape[0]) + 1, int(0.02 * a.shape[1]) + 1
        a = np.pad(a, ((pf, pf), (pc, pc), (0, 0))); mm = np.pad(mm, ((pf, pf), (pc, pc)))
        X[k], M[k] = recortar_hoja(a, mm)
        Mi[k] = mascara_interior(M[k])
    np.savez(os.path.join(SAL, f"bracol_prueba_res_{nivel}.npz"), ids=ids, X_hoja=X, M_hoja=M, M_interior=Mi)
    print(f"control {nivel} ({lado} px): {n} hojas preparadas", flush=True)

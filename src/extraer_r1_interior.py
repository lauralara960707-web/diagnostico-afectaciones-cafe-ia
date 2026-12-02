# -*- coding: utf-8 -*-
"""D-42 / D-45 / D-47 / D-51: R1 "interior" de BRACOL.
- Máscara interior = silueta rellena erosionada con un disco de radio 6 px, intersecada con la máscara
  (caracteristicas_comunes.mascara_interior; misma regla que en las bases externas, plan v2.1 sección 11).
- GLCM solo con pares de píxeles dentro de la máscara (caracteristicas_comunes.r1_interior, D-47).
Uso (desde la raíz del proyecto): python -I .trabajo\\scripts\\extraer_r1_interior.py
Salida: datos/procesados/caracteristicas/bracol_r1_interior.csv (mismas columnas que bracol_r1.csv)
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(".trabajo", "scripts"))
from caracteristicas_comunes import mascara_interior, r1_interior  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
ENT = r"datos\procesados\imagenes_224\bracol.npz"
SAL = r"datos\procesados\caracteristicas\bracol_r1_interior.csv"

d = np.load(ENT, allow_pickle=True)
filas, frac = [], []
for x, m in zip(d["X_hoja"], d["M_hoja"]):
    mi = mascara_interior(m)
    assert mi.sum() > 500, "máscara interior demasiado pequeña"
    frac.append(mi.sum() / m.sum())
    filas.append(r1_interior(x, mi))
R = pd.DataFrame(filas)
R.insert(0, "id", d["ids"])
ref = pd.read_csv(r"datos\procesados\caracteristicas\bracol_r1.csv")
assert list(R.columns) == list(ref.columns) and R.notna().all().all()
R.to_csv(SAL, index=False)
print("R1 interior:", R.shape, "| fracción de la hoja que se conserva: media %.3f, mín %.3f" % (np.mean(frac), np.min(frac)))

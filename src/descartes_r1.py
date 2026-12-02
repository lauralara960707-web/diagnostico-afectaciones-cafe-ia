# -*- coding: utf-8 -*-
"""Tabla de descartes de R1 por pliegue (D-38): qué características quita cada filtro y por qué.
Reproduce los pasos de selección del Pipeline (escala 0-1 -> varianza < 1e-6 -> |r| > 0,95) en los 5 pliegues de la
validación cruzada de cv_busqueda.py. SOLO ENTRENAMIENTO.
Uso: python -I .trabajo\\scripts\\descartes_r1.py   Salida: datos/procesados/modelos/descartes_r1.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

sys.path.insert(0, os.path.join(".trabajo", "scripts"))
from cv_busqueda import P, SEMILLA, cargar  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
part, conj = cargar()
ent = part[part["particion"] == "entrenamiento"].reset_index(drop=True)
grupos = np.where(ent["grupo_dup"].notna(), ent["grupo_dup"], "h" + ent["id"].astype(str))
y = LabelEncoder().fit(["sana", "minador", "roya", "phoma", "cercospora"]).transform(ent["clase"])
X = conj["R1"].loc[ent["id"]].to_numpy(float)
nombres = np.array(conj["R1"].columns)

filas = []
for f, (tr, _) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=SEMILLA).split(X, y, grupos)):
    Xs = MinMaxScaler().fit_transform(X[tr])
    vt = VarianceThreshold(1e-6).fit(Xs)
    quedan_v = np.where(vt.get_support())[0]
    for j in np.where(~vt.get_support())[0]:
        filas.append({"pliegue": f, "caracteristica": nombres[j], "motivo": "varianza", "redundante_con": "", "r": np.nan})
    c = np.abs(np.nan_to_num(np.corrcoef(Xs[:, quedan_v], rowvar=False)))
    quedan = []
    for a in range(len(quedan_v)):  # mismo algoritmo que FiltroCorrelacion (orden fijo de columnas)
        malas = [b for b in quedan if c[a, b] > 0.95]
        if malas:
            b = max(malas, key=lambda b: c[a, b])
            filas.append({"pliegue": f, "caracteristica": nombres[quedan_v[a]], "motivo": "correlacion",
                          "redundante_con": nombres[quedan_v[b]], "r": c[a, b]})
        else:
            quedan.append(a)
    print(f"pliegue {f}: quedan {len(quedan)} de {X.shape[1]}")
d = pd.DataFrame(filas)
tabla = (d.groupby(["caracteristica", "motivo"])
         .agg(pliegues=("pliegue", "nunique"), redundante_con=("redundante_con", lambda s: ", ".join(sorted(set(s) - {""}))),
              r_max=("r", "max")).reset_index().sort_values(["pliegues", "caracteristica"], ascending=[False, True]))
tabla["familia"] = tabla["caracteristica"].str.split("_").str[0]
tabla.round(3).to_csv(P("modelos", "descartes_r1.csv"), index=False)
pd.set_option("display.width", 220)
print(tabla.round(3).to_string(index=False))
print("\nDescartadas en los 5 pliegues por familia:", tabla[tabla["pliegues"] == 5].groupby("familia").size().to_dict())

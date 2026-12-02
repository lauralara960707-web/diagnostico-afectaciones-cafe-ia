# -*- coding: utf-8 -*-
"""D-42 / D-45: misma búsqueda de cv_busqueda.py (66 configuraciones congeladas, mismo Pipeline), pero con pliegues por
bloques de 100 id: StratifiedGroupKFold(5, shuffle=True, random_state=20261110), grupos = (id mínimo de la unidad de
duplicados) // 100. SOLO ENTRENAMIENTO.
Uso: python -I .trabajo\\scripts\\cv_busqueda_bloques.py R1_interior R1 R2_hoja
Salida: datos/procesados/modelos/cv_bloques_<conjunto>.csv
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, os.path.join(".trabajo", "scripts"))
from cv_busqueda import P, SEMILLA, cargar, clasificador, pipeline  # noqa: E402

part, conj = cargar()
conj["R1_interior"] = pd.read_csv(P("caracteristicas", "bracol_r1_interior.csv")).set_index("id")
ent = part[part["particion"] == "entrenamiento"].reset_index(drop=True)
unidad = np.where(ent["grupo_dup"].notna(), ent["grupo_dup"], "h" + ent["id"].astype(str))
bloque = ent.groupby(unidad)["id"].transform("min").to_numpy() // 100
y = LabelEncoder().fit(["sana", "minador", "roya", "phoma", "cercospora"]).transform(ent["clase"])
pliegues = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEMILLA).split(ent, y, bloque))
cfgs = json.load(open(P("modelos", "configuraciones.json"), encoding="utf-8"))["configuraciones"]
for nombre_c in sys.argv[1:]:
    X = conj[nombre_c].loc[ent["id"]].to_numpy(dtype=np.float64)
    filas, t0 = [], time.time()
    for nombre_m, lista in cfgs.items():
        for k, cfg in enumerate(lista):
            for f, (tr, va) in enumerate(pliegues):
                modelo = pipeline(clasificador(nombre_m, cfg))
                kw = {"clf__sample_weight": compute_sample_weight("balanced", y[tr])} if nombre_m == "xgboost" else {}
                modelo.fit(X[tr], y[tr], **kw)
                filas.append({"conjunto": nombre_c, "clasificador": nombre_m, "config": k, "pliegue": f,
                              "f1_macro": f1_score(y[va], modelo.predict(X[va]), average="macro"),
                              "n_caracteristicas": len(modelo.named_steps["correlacion"].quedan_)})
        print(f"{nombre_c} / {nombre_m}: {len(lista)} configs listas ({time.time() - t0:.0f} s)", flush=True)
    pd.DataFrame(filas).to_csv(P("modelos", f"cv_bloques_{nombre_c}.csv"), index=False)
    print(f"== {nombre_c} guardado ({time.time() - t0:.0f} s)", flush=True)

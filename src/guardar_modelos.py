# -*- coding: utf-8 -*-
"""Plan v2.1 §3 y §12: ajusta los modelos congelados SOLO con el entrenamiento, los guarda (joblib) y registra el sha256 del
archivo, de sus predicciones en la validación y del entorno. No toca la prueba ni las bases externas.
Uso: python -I .trabajo\\scripts\\guardar_modelos.py <nombre>=<conjunto>:<clasificador>:<config> [...]
  p. ej. base=R1:regresion_logistica:4 S1=R1:xgboost:1
Salida: datos/procesados/modelos/congelados/<nombre>.joblib y congelados/registro_modelos.csv (se agrega una fila por modelo)
"""
import hashlib
import json
import os
import platform
import sys
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, os.path.join(".trabajo", "scripts"))
from cv_busqueda import P, cargar, clasificador, pipeline  # noqa: E402

DIR = P("modelos", "congelados"); os.makedirs(DIR, exist_ok=True)
part, conj = cargar()
conj["R1_interior"] = pd.read_csv(P("caracteristicas", "bracol_r1_interior.csv")).set_index("id")
ent = part[part["particion"] == "entrenamiento"].reset_index(drop=True)
val = part[part["particion"] == "validacion"].reset_index(drop=True)
CLASES = sorted(["sana", "minador", "roya", "phoma", "cercospora"])
cod = {c: i for i, c in enumerate(CLASES)}
y = ent["clase"].map(cod).to_numpy()
cfgs = json.load(open(P("modelos", "configuraciones.json"), encoding="utf-8"))["configuraciones"]
h = lambda b: hashlib.sha256(b).hexdigest()
filas = []
for arg in sys.argv[1:]:
    nombre, resto = arg.split("=")
    conjunto, clf, k = resto.split(":"); k = int(k)
    X = conj[conjunto].loc[ent["id"]].to_numpy(float)
    kw = {"clf__sample_weight": compute_sample_weight("balanced", y)} if clf == "xgboost" else {}
    mod = pipeline(clasificador(clf, cfgs[clf][k])).fit(X, y, **kw)
    ruta = os.path.join(DIR, f"{nombre}.joblib")
    joblib.dump({"modelo": mod, "conjunto": conjunto, "clasificador": clf, "config": k, "clases": CLASES}, ruta)
    pv = mod.predict(conj[conjunto].loc[val["id"]].to_numpy(float)).astype(np.int8)
    filas.append({"nombre": nombre, "conjunto": conjunto, "clasificador": clf, "config": k, "hiperparametros": json.dumps(cfgs[clf][k]),
                  "sha256_modelo": h(open(ruta, "rb").read()), "sha256_pred_validacion": h(pv.tobytes()),
                  "fecha": datetime.now().isoformat(timespec="seconds"), "python": platform.python_version(),
                  "sklearn": sklearn.__version__, "xgboost": xgboost.__version__})
    print(nombre, conjunto, clf, k, "->", filas[-1]["sha256_modelo"][:16], flush=True)
reg = os.path.join(DIR, "registro_modelos.csv")
previo = [pd.read_csv(reg)] if os.path.exists(reg) else []
pd.concat(previo + [pd.DataFrame(filas)]).to_csv(reg, index=False)

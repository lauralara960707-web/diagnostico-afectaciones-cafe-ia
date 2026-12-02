# -*- coding: utf-8 -*-
"""D-41, complemento: con pocos bloques grandes el resultado depende de cómo caen los bloques en los pliegues.
Repite la CV por bloques (unidad, 25, 100, 200 id) con 10 repartos aleatorios de bloques (GroupKFold con shuffle,
no estratificado) para los 4 modelos. SOLO ENTRENAMIENTO.
Nota: una primera corrida con StratifiedGroupKFold dio el mismo reparto en las 10 semillas para 100 y 200 id.
Salida: datos/procesados/eda/senal_sesion_bloques_semillas.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, os.path.join(".trabajo", "scripts"))
from cv_busqueda import P, cargar, clasificador, pipeline  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
CLASES = ["sana", "minador", "roya", "phoma", "cercospora"]
cod = {c: i for i, c in enumerate(sorted(CLASES))}
part, conj = cargar()
ent = part[part["particion"] == "entrenamiento"].reset_index(drop=True)
assert len(ent) == 1176
ids, y = ent["id"].to_numpy(), ent["clase"].map(cod).to_numpy()
unidad = np.where(ent["grupo_dup"].notna(), ent["grupo_dup"], "h" + ent["id"].astype(str))
id_unidad = ent.groupby(unidad)["id"].transform("min").to_numpy()
sel = json.load(open(P("modelos", "seleccion.json"), encoding="utf-8"))["seleccion"]
cfgs = json.load(open(P("modelos", "configuraciones.json"), encoding="utf-8"))["configuraciones"]
mejor = pd.read_csv(P("modelos", "resumen_cv.csv"))
base_k = int(mejor[(mejor["conjunto"] == "R1") & (mejor["clasificador"] == "regresion_logistica")]["config"].iloc[0])
modelos = {f"{c} | {s['clasificador']}": (c, s["clasificador"], s["config"]) for c, s in sel.items()}
modelos["BASE: R1 | regresion_logistica"] = ("R1", "regresion_logistica", base_k)

filas = []
for semilla in range(10):
    for tam in (None, 25, 100, 200):
        grupos = unidad if tam is None else id_unidad // tam
        # Con pocos grupos grandes, StratifiedGroupKFold es casi determinista (la semilla solo desempata):
        # para ver la variabilidad real del reparto se usa GroupKFold con reparto aleatorio de bloques.
        pl = list(GroupKFold(5, shuffle=True, random_state=semilla).split(ids, y, grupos))
        for nombre, (c, m, k) in modelos.items():
            X = conj[c].loc[ids].to_numpy(float)
            pred = np.zeros_like(y)
            for tr, va in pl:
                kw = {"clf__sample_weight": compute_sample_weight("balanced", y[tr])} if m == "xgboost" else {}
                pred[va] = pipeline(clasificador(m, cfgs[m][k])).fit(X[tr], y[tr], **kw).predict(X[va])
            filas.append({"semilla": semilla, "bloques": "unidad" if tam is None else f"{tam} id", "modelo": nombre,
                          "f1_macro": f1_score(y, pred, average="macro"), "f1_phoma": f1_score(y == cod["phoma"], pred == cod["phoma"])})
    print(f"semilla {semilla} lista", flush=True)
r = pd.DataFrame(filas)
r.round(4).to_csv(P("eda", "senal_sesion_bloques_semillas.csv"), index=False)
res = r.groupby(["bloques", "modelo"]).agg(media=("f1_macro", "mean"), minimo=("f1_macro", "min"), maximo=("f1_macro", "max"),
                                         phoma_min=("f1_phoma", "min"), phoma_media=("f1_phoma", "mean"))
pd.set_option("display.width", 200)
print(res.round(3).to_string())

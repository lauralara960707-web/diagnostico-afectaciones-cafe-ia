# -*- coding: utf-8 -*-
"""Referencia interna menos optimista para la caída (H1b) y justificación del tamaño de bloque. SOLO ENTRENAMIENTO.

1. Predicciones fuera de pliegue con CV por bloques de 100 id (GroupKFold con reparto aleatorio, 10 repartos) y aleatoria
   por unidad, para los 4 modelos; métricas de la tarea de la caída: F1-macro roya vs sana (sobre hojas reales roya/sana,
   con la regla D-14: predicción de otra afección = error), recall de roya y recall de sana.
2. Autocorrelación, a lo largo del id, del brillo medio del fondo original una vez quitada la media de cada clase
   (¿a qué distancia de id deja de parecerse la captura?).
Salidas: datos/procesados/eda/referencia_bloques_rs.csv, datos/procesados/eda/autocorrelacion_fondo.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, os.path.join(".trabajo", "scripts"))
from cv_busqueda import P, cargar, clasificador, pipeline  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
CLASES = ["sana", "minador", "roya", "phoma", "cercospora"]
cod = {c: i for i, c in enumerate(sorted(CLASES))}
R, S = cod["roya"], cod["sana"]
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
rs = np.isin(y, [R, S])


def metricas_rs(yv, p):
    m = np.isin(yv, [R, S])
    return {"f1_roya_vs_sana": f1_score(yv[m], p[m], labels=[R, S], average="macro"),
            "recall_roya": recall_score(yv[m] == R, p[m] == R), "recall_sana": recall_score(yv[m] == S, p[m] == S),
            "f1_macro_5": f1_score(yv, p, average="macro")}


filas = []
for semilla in range(10):
    for esquema in ("unidad", "100 id"):
        grupos = unidad if esquema == "unidad" else id_unidad // 100
        pl = list(GroupKFold(5, shuffle=True, random_state=semilla).split(ids, y, grupos))
        for nombre, (c, m, k) in modelos.items():
            X = conj[c].loc[ids].to_numpy(float)
            pred = np.zeros_like(y)
            for tr, va in pl:
                kw = {"clf__sample_weight": compute_sample_weight("balanced", y[tr])} if m == "xgboost" else {}
                pred[va] = pipeline(clasificador(m, cfgs[m][k])).fit(X[tr], y[tr], **kw).predict(X[va])
            filas.append({"semilla": semilla, "esquema": esquema, "modelo": nombre, **metricas_rs(y, pred)})
    print(f"reparto {semilla} listo", flush=True)
r = pd.DataFrame(filas)
r.round(4).to_csv(P("eda", "referencia_bloques_rs.csv"), index=False)

# ---------------------------------------------------------------- autocorrelación del fondo a lo largo del id
fondo = pd.read_csv(P("caracteristicas", "bracol_fondo.csv")).set_index("id").loc[ids, "orig_fondo_V_media"].to_numpy()
resid = fondo - pd.Series(fondo).groupby(y).transform("mean").to_numpy()
serie = pd.Series(resid, index=ids).sort_index()
completa = serie.reindex(range(serie.index.min(), serie.index.max() + 1))  # huecos = hojas de validación, prueba o excluidas
ac = [{"distancia_id": d, "autocorrelacion": completa.autocorr(lag=d)} for d in (1, 5, 10, 25, 50, 75, 100, 150, 200)]
ac = pd.DataFrame(ac)
ac.round(3).to_csv(P("eda", "autocorrelacion_fondo.csv"), index=False)

pd.set_option("display.width", 200)
res = r.groupby(["modelo", "esquema"])[["f1_roya_vs_sana", "recall_roya", "recall_sana", "f1_macro_5"]].mean().unstack()
print(res.round(3).to_string())
caida = (r[r.esquema == "unidad"].set_index(["semilla", "modelo"])["f1_macro_5"]
         - r[r.esquema == "100 id"].set_index(["semilla", "modelo"])["f1_macro_5"])
print("\nCaída F1-macro 5 clases (unidad - 100 id) por reparto: media, mín, máx")
print(caida.groupby("modelo").agg(["mean", "min", "max"]).round(3).to_string())
print("\nAutocorrelación del brillo del fondo (sin la media de clase):")
print(ac.round(3).to_string(index=False))

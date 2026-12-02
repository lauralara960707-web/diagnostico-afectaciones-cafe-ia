# -*- coding: utf-8 -*-
"""D-42 / D-45: selección con la búsqueda por bloques de 100 id y la misma regla de 1 EE (orden RL -> SVM -> bosque -> XGBoost);
luego un único uso descriptivo de la validación por modelo elegido (segundo uso declarado de la validación).
Uso: python -I .trabajo\\scripts\\seleccion_bloques.py R1_interior R1 [R2_hoja]
Salida: datos/procesados/modelos/seleccion_bloques.json (se actualiza por conjunto) y validacion_bloques.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, os.path.join(".trabajo", "scripts"))
from cv_busqueda import P, cargar, clasificador, pipeline  # noqa: E402

ORDEN = ["regresion_logistica", "svm_rbf", "bosque_aleatorio", "xgboost"]
part, conj = cargar()
conj["R1_interior"] = pd.read_csv(P("caracteristicas", "bracol_r1_interior.csv")).set_index("id")
ent = part[part["particion"] == "entrenamiento"].reset_index(drop=True)
val = part[part["particion"] == "validacion"].reset_index(drop=True)
C = sorted(["sana", "minador", "roya", "phoma", "cercospora"]); cod = {c: i for i, c in enumerate(C)}
ye, yv = ent["clase"].map(cod).to_numpy(), val["clase"].map(cod).to_numpy()
R, S = cod["roya"], cod["sana"]
cfgs = json.load(open(P("modelos", "configuraciones.json"), encoding="utf-8"))["configuraciones"]
ruta_sel = P("modelos", "seleccion_bloques.json")
sel = json.load(open(ruta_sel, encoding="utf-8")) if os.path.exists(ruta_sel) else {}
filas = []
for c in sys.argv[1:]:
    cv = pd.read_csv(P("modelos", f"cv_bloques_{c}.csv"))
    res = cv.groupby(["clasificador", "config"])["f1_macro"].agg(["mean", "std"]).reset_index()
    mejor = res.loc[res.groupby("clasificador")["mean"].idxmax()].set_index("clasificador")
    mejor["ee"] = mejor["std"] / np.sqrt(5)
    top = mejor["mean"].idxmax()
    cand = mejor[mejor["mean"] >= mejor.loc[top, "mean"] - mejor.loc[top, "ee"]]
    elegido = min(cand.index, key=ORDEN.index)
    k = int(mejor.loc[elegido, "config"])
    sel[c] = {"clasificador": elegido, "config": k, "cv_bloques_media": float(mejor.loc[elegido, "mean"]),
              "mejor_bruto": top, "mejor_bruto_media": float(mejor.loc[top, "mean"]), "ee_mejor": float(mejor.loc[top, "ee"]),
              "por_clasificador": {i: [int(r["config"]), round(float(r["mean"]), 4), round(float(r["ee"]), 4)] for i, r in mejor.iterrows()}}
    X = conj[c].loc[ent["id"]].to_numpy(float)
    kw = {"clf__sample_weight": compute_sample_weight("balanced", ye)} if elegido == "xgboost" else {}
    p = pipeline(clasificador(elegido, cfgs[elegido][k])).fit(X, ye, **kw).predict(conj[c].loc[val["id"]].to_numpy(float))
    rs = np.isin(yv, [R, S])
    filas.append({"conjunto": c, "clasificador": elegido, "config": k, "f1_macro": f1_score(yv, p, average="macro"),
                  "exactitud": accuracy_score(yv, p), "recall_roya": recall_score(yv == R, p == R),
                  "f1_roya_vs_sana": f1_score(yv[rs], p[rs], labels=[R, S], average="macro")})
    print(c, "->", elegido, k, "| CV bloques", round(sel[c]["cv_bloques_media"], 3), "| mejor bruto", top,
          round(sel[c]["mejor_bruto_media"], 3), "±", round(sel[c]["ee_mejor"], 3), flush=True)
json.dump(sel, open(ruta_sel, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
ruta_v = P("modelos", "validacion_bloques.csv")
v = pd.concat(([pd.read_csv(ruta_v)] if os.path.exists(ruta_v) else []) + [pd.DataFrame(filas)]).drop_duplicates("conjunto", keep="last")
v.round(4).to_csv(ruta_v, index=False)
pd.set_option("display.width", 200)
print(v.round(3).to_string(index=False))

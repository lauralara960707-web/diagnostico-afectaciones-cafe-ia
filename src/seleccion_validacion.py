# -*- coding: utf-8 -*-
"""Nivel 2 y 3 de la regla de selección (D-34) + controles (D-35) + importancia por permutación (D-38).

1. Mejor configuración de cada clasificador por F1-macro promedio en la validación cruzada (entrenamiento).
2. Mejor clasificador por conjunto con regla de un error estándar (orden: RL -> SVM -> bosque -> XGBoost).
3. Sensibilidad: validación cruzada por bloques de 25 id para los modelos elegidos y el modelo base.
4. Validación (una vez por modelo elegido y para el modelo base): F1-macro con IC 95 % por bootstrap (2.000
   remuestreos por unidad = grupo de duplicados u hoja), métricas secundarias (D-33) y F1-macro roya vs sana.
5. Importancia por permutación del modelo elegido con R1 en la validación (30 repeticiones).

Uso (desde la raíz del proyecto): python -I seleccion_validacion.py
Salidas en datos/procesados/modelos/: resumen_cv.csv, seleccion.json, validacion.csv, confusion_*.csv,
importancia_r1.csv, sensibilidad_bloques.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, os.path.join(".trabajo", "scripts"))
from cv_busqueda import P, SEMILLA, cargar, clasificador, pipeline  # noqa: E402

ORDEN = ["regresion_logistica", "svm_rbf", "bosque_aleatorio", "xgboost"]
CLASES = ["sana", "minador", "roya", "phoma", "cercospora"]
part, conj = cargar()
eti = pd.read_csv(os.path.join("datos", "data_original", "coffee-datasets", "leaf", "dataset.csv"))
part = part.merge(eti[["id", "severity"]], on="id")
ent = part[part["particion"] == "entrenamiento"].reset_index(drop=True)
val = part[part["particion"] == "validacion"].reset_index(drop=True)
assert len(ent) == 1176 and len(val) == 255
cod = {c: i for i, c in enumerate(sorted(CLASES))}  # mismo orden que LabelEncoder de cv_busqueda
y_ent, y_val = ent["clase"].map(cod).to_numpy(), val["clase"].map(cod).to_numpy()
cfgs = json.load(open(P("modelos", "configuraciones.json"), encoding="utf-8"))["configuraciones"]

# ------------------------------------------------------------- niveles 1 y 2
cv = pd.concat([pd.read_csv(P("modelos", f"cv_{c}.csv")) for c in ["R1", "R2_hoja", "R2_orig", "fondo_orig", "fondo_hoja"]
                if os.path.exists(P("modelos", f"cv_{c}.csv"))])
res = cv.groupby(["conjunto", "clasificador", "config"])["f1_macro"].agg(["mean", "std"]).reset_index()
mejor_cfg = res.loc[res.groupby(["conjunto", "clasificador"])["mean"].idxmax()].reset_index(drop=True)
mejor_cfg["ee"] = mejor_cfg["std"] / np.sqrt(5)
mejor_cfg.round(4).to_csv(P("modelos", "resumen_cv.csv"), index=False)
seleccion = {}
for c, g in mejor_cfg[~mejor_cfg["conjunto"].str.startswith("fondo")].groupby("conjunto"):
    top = g.loc[g["mean"].idxmax()]
    cand = g[g["mean"] >= top["mean"] - top["ee"]]
    elegido = min(cand["clasificador"], key=ORDEN.index)
    fila = g[g["clasificador"] == elegido].iloc[0]
    seleccion[c] = {"clasificador": elegido, "config": int(fila["config"]), "cv_media": float(fila["mean"]),
                    "mejor_bruto": top["clasificador"], "mejor_bruto_media": float(top["mean"]), "ee_mejor": float(top["ee"])}
base_cfg = int(mejor_cfg[(mejor_cfg["conjunto"] == "R1") & (mejor_cfg["clasificador"] == "regresion_logistica")]["config"].iloc[0])
modelos = {f"{c} | {s['clasificador']}": (c, s["clasificador"], s["config"]) for c, s in seleccion.items()}
modelos["BASE: R1 | regresion_logistica"] = ("R1", "regresion_logistica", base_cfg)
json.dump({"seleccion": seleccion, "base_config_C": cfgs["regresion_logistica"][base_cfg]},
          open(P("modelos", "seleccion.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def ajustar(c, m, k, X, y):
    mod = pipeline(clasificador(m, cfgs[m][k]))
    if m == "xgboost":
        return mod.fit(X, y, clf__sample_weight=compute_sample_weight("balanced", y))
    return mod.fit(X, y)


# ------------------------------------------------------------- sensibilidad por bloques de id
unidad_ent = np.where(ent["grupo_dup"].notna(), ent["grupo_dup"], "h" + ent["id"].astype(str))
bloque = ent.groupby(unidad_ent)["id"].transform("min").to_numpy() // 25
filas = []
for nombre, (c, m, k) in modelos.items():
    X = conj[c].loc[ent["id"]].to_numpy(float)
    sc = []
    for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=SEMILLA).split(X, y_ent, bloque):
        sc.append(f1_score(y_ent[va], ajustar(c, m, k, X[tr], y_ent[tr]).predict(X[va]), average="macro"))
    aleatoria = cv[(cv["conjunto"] == c) & (cv["clasificador"] == m) & (cv["config"] == k)]["f1_macro"].mean()
    filas.append({"modelo": nombre, "cv_aleatoria": aleatoria, "cv_bloques_25id": np.mean(sc), "diferencia": aleatoria - np.mean(sc)})
pd.DataFrame(filas).round(4).to_csv(P("modelos", "sensibilidad_bloques.csv"), index=False)

# ------------------------------------------------------------- validación con bootstrap
unidad_val = np.where(val["grupo_dup"].notna(), val["grupo_dup"], "h" + val["id"].astype(str))
uni, inv = np.unique(unidad_val, return_inverse=True)
rng = np.random.default_rng(SEMILLA)
B = [np.concatenate([np.where(inv == u)[0] for u in rng.integers(0, len(uni), len(uni))]) for _ in range(2000)]
roya, sana = cod["roya"], cod["sana"]
rs = np.isin(y_val, [roya, sana])
muy_baja = (y_val == roya) & (val["severity"].to_numpy() == 1)


def metricas(y, p):
    m_rs = np.isin(y, [roya, sana])
    return {"f1_macro": f1_score(y, p, average="macro"), "exactitud": accuracy_score(y, p),
            "recall_roya": recall_score(y == roya, p == roya),
            "f1_macro_roya_vs_sana": f1_score(y[m_rs], p[m_rs], labels=[roya, sana], average="macro")}


filas, preds = [], {}
for nombre, (c, m, k) in modelos.items():
    mod = ajustar(c, m, k, conj[c].loc[ent["id"]].to_numpy(float), y_ent)
    Xv = conj[c].loc[val["id"]].to_numpy(float)
    p = mod.predict(Xv); preds[nombre] = (mod, Xv, p)
    punto = metricas(y_val, p)
    boot = pd.DataFrame([metricas(y_val[b], p[b]) for b in B])
    fila = {"modelo": nombre}
    for k2, v in punto.items():
        fila[k2] = v; fila[f"{k2}_ic_inf"], fila[f"{k2}_ic_sup"] = np.percentile(boot[k2], [2.5, 97.5])
    fila["recall_roya_muy_baja"] = recall_score(np.ones(muy_baja.sum()), p[muy_baja] == roya)
    fila["n_roya_muy_baja"] = int(muy_baja.sum())
    for cl, i in cod.items():
        fila[f"f1_{cl}"] = f1_score(y_val == i, p == i)
    filas.append(fila)
    pd.DataFrame(confusion_matrix(y_val, p, labels=list(range(5))), index=sorted(CLASES), columns=sorted(CLASES)).to_csv(
        P("modelos", f"confusion_{nombre.split(' |')[0].replace(': ', '_').replace(' ', '_')}_{m}.csv"))
v = pd.DataFrame(filas)
b_inf = v.loc[v["modelo"].str.startswith("BASE"), "f1_macro_ic_sup"].iloc[0]
v["supera_base_D12"] = v["f1_macro_ic_inf"] > b_inf
v.round(4).to_csv(P("modelos", "validacion.csv"), index=False)

# ------------------------------------------------------------- importancia por permutación (R1 elegido)
nom_r1 = [n for n in modelos if n.startswith("R1 |")][0]
mod, Xv, p0 = preds[nom_r1]
base = f1_score(y_val, p0, average="macro")
nombres = conj["R1"].columns
rng2 = np.random.default_rng(0)
imp = []
for j, nom in enumerate(nombres):
    caidas = []
    for _ in range(30):
        Xp = Xv.copy(); Xp[:, j] = rng2.permutation(Xp[:, j])
        caidas.append(base - f1_score(y_val, mod.predict(Xp), average="macro"))
    imp.append({"caracteristica": nom, "familia": nom.split("_")[0], "caida_media": np.mean(caidas), "caida_desv": np.std(caidas)})
imp = pd.DataFrame(imp).sort_values("caida_media", ascending=False)
imp.round(5).to_csv(P("modelos", "importancia_r1.csv"), index=False)

pd.set_option("display.width", 200)
print("=== Nivel 1-2: mejor configuración por clasificador (CV en entrenamiento) ===")
print(mejor_cfg[["conjunto", "clasificador", "config", "mean", "std"]].round(3).to_string(index=False))
print("\n=== Selección (regla de 1 EE) ===")
print(json.dumps(seleccion, indent=1, ensure_ascii=False))
print("\n=== Sensibilidad por bloques de 25 id ===")
print(pd.read_csv(P("modelos", "sensibilidad_bloques.csv")).to_string(index=False))
print("\n=== Validación (255 hojas) ===")
cols = ["modelo", "f1_macro", "f1_macro_ic_inf", "f1_macro_ic_sup", "exactitud", "recall_roya", "recall_roya_muy_baja",
        "f1_macro_roya_vs_sana", "supera_base_D12"]
print(v[cols].round(3).to_string(index=False))
print("\n=== Importancia por permutación (R1, top 12) ===")
print(imp.head(12).round(4).to_string(index=False))
print("\nPor familia (suma de caídas):", imp.groupby("familia")["caida_media"].sum().round(4).sort_values(ascending=False).to_dict())

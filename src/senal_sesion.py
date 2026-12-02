# -*- coding: utf-8 -*-
"""D-41: medir la señal de sesión dentro de la hoja. SOLO ENTRENAMIENTO (1.176 hojas); no toca validación ni prueba.

1. ¿Los rasgos de la hoja (R1) "ven" el color del fondo original? R² con validación cruzada agrupada de:
   (a) solo la clase, (b) R1 + clase -> cada rasgo de color/brillo medio del fondo original.
2. Dentro de cada clase, ¿R1 predice el bloque de 100 id (indicador aproximado de sesión)? F1-macro frente al azar.
3. ¿La geometría de la máscara (silueta) predice la clase? 6 rasgos, F1-macro frente al azar.
4. Sensibilidad por bloques de 25, 100 y 200 id para los 3 modelos elegidos y la base (F1-macro y F1 por clase).
5. Cercospora: coaparición de afecciones, severidad y reparto por bloques de 100 id (comparado con roya y phoma).

Uso (desde la raíz del proyecto): python -I .trabajo\\scripts\\senal_sesion.py
Salidas en datos/procesados/eda/senal_sesion_*.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import f1_score, r2_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, os.path.join(".trabajo", "scripts"))
from cv_busqueda import P, SEMILLA, cargar, clasificador, pipeline  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
SAL = lambda n: P("eda", f"senal_sesion_{n}.csv")
CLASES = ["sana", "minador", "roya", "phoma", "cercospora"]
cod = {c: i for i, c in enumerate(sorted(CLASES))}

part, conj = cargar()
ent = part[part["particion"] == "entrenamiento"].reset_index(drop=True)
assert len(ent) == 1176
ids = ent["id"].to_numpy()
y = ent["clase"].map(cod).to_numpy()
unidad = np.where(ent["grupo_dup"].notna(), ent["grupo_dup"], "h" + ent["id"].astype(str))
R1 = conj["R1"].loc[ids].to_numpy(float)
fondo = pd.read_csv(P("caracteristicas", "bracol_fondo.csv")).set_index("id").loc[ids]
onehot = np.eye(5)[y]


def azar_f1(yv, n=200):
    """F1-macro esperado de un clasificador que sortea según las proporciones (promedio de n sorteos)."""
    rng = np.random.default_rng(0)
    p = np.bincount(yv) / len(yv)
    return np.mean([f1_score(yv, rng.choice(len(p), len(yv), p=p), average="macro") for _ in range(n)])


# ----------------------------------------------------------------- 1. R1 -> color del fondo original
gkf = list(GroupKFold(5).split(R1, groups=unidad))
filas = []
for col in [c for c in fondo.columns if c.startswith("orig_") and c.endswith("_media")]:
    t = fondo[col].to_numpy()
    for nombre, X in (("solo_clase", onehot), ("R1_mas_clase", np.hstack([R1, onehot]))):
        pred = np.zeros_like(t)
        for tr, va in gkf:
            m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))).fit(X[tr], t[tr])
            pred[va] = m.predict(X[va])
        filas.append({"rasgo_fondo": col, "predictores": nombre, "r2_cv": r2_score(t, pred)})
r2 = pd.DataFrame(filas).pivot(index="rasgo_fondo", columns="predictores", values="r2_cv")
r2.round(3).to_csv(SAL("r2_fondo"))

# ----------------------------------------------------------------- 2. R1 -> bloque de 100 id dentro de cada clase
filas = []
for cl in CLASES:
    m = ent["clase"].to_numpy() == cl
    bl = ids[m] // 100
    vc = pd.Series(bl).value_counts()
    ok = np.isin(bl, vc[vc >= 10].index)  # bloques con al menos 10 hojas de la clase
    Xc, bc, uc = R1[m][ok], bl[ok], unidad[m][ok]
    if len(np.unique(bc)) < 2:
        filas.append({"clase": cl, "n_hojas": int(ok.sum()), "n_bloques": 1, "f1_macro_bloque": np.nan, "azar": np.nan})
        continue
    _, bc = np.unique(bc, return_inverse=True)
    pred = np.zeros_like(bc)
    for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=SEMILLA).split(Xc, bc, uc):
        mod = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))
        pred[va] = mod.fit(Xc[tr], bc[tr]).predict(Xc[va])
    filas.append({"clase": cl, "n_hojas": int(ok.sum()), "n_bloques": int(bc.max() + 1),
                  "f1_macro_bloque": f1_score(bc, pred, average="macro"), "azar": azar_f1(bc)})
pd.DataFrame(filas).round(3).to_csv(SAL("bloque_en_clase"), index=False)
bloque_clase = pd.DataFrame(filas)

# ----------------------------------------------------------------- 3. geometría de la máscara -> clase
d = np.load(P("imagenes_224", "bracol.npz"), allow_pickle=True)
pos = {i: k for k, i in enumerate(d["ids"])}
idx = np.array([pos[i] for i in ids])
assert (d["particion"][idx] == "entrenamiento").all()
geo = []
for k in idx:
    m, v = d["M_orig"][k], d["P_orig"][k]
    rr, cc = np.where(m)
    alto, ancho = np.ptp(rr) + 1, np.ptp(cc) + 1  # numpy 2: ndarray.ptp ya no existe
    borde = (m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))).sum()
    geo.append({"area_rel": m.sum() / v.sum(), "alto": alto, "ancho": ancho, "proporcion": alto / ancho,
                "borde_area": borde / m.sum(), "llenado": m.sum() / (alto * ancho)})
G = pd.DataFrame(geo).to_numpy(float)
pred = np.zeros_like(y)
for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=SEMILLA).split(G, y, unidad):
    mod = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))
    pred[va] = mod.fit(G[tr], y[tr]).predict(G[va])
geo_res = {"f1_macro_geometria": f1_score(y, pred, average="macro"), "azar": azar_f1(y),
           **{f"f1_{c}": f1_score(y == i, pred == i) for c, i in cod.items()}}
pd.DataFrame([geo_res]).round(3).to_csv(SAL("geometria"), index=False)

# ----------------------------------------------------------------- 4. sensibilidad por bloques de 25/100/200 id
sel = json.load(open(P("modelos", "seleccion.json"), encoding="utf-8"))
cfgs = json.load(open(P("modelos", "configuraciones.json"), encoding="utf-8"))["configuraciones"]
mejor = pd.read_csv(P("modelos", "resumen_cv.csv"))
base_k = int(mejor[(mejor["conjunto"] == "R1") & (mejor["clasificador"] == "regresion_logistica")]["config"].iloc[0])
modelos = {f"{c} | {s['clasificador']}": (c, s["clasificador"], s["config"]) for c, s in sel["seleccion"].items()}
modelos["BASE: R1 | regresion_logistica"] = ("R1", "regresion_logistica", base_k)
id_unidad = ent.groupby(unidad)["id"].transform("min").to_numpy()  # duplicados siempre en el mismo bloque
filas = []
for tam in (None, 25, 100, 200):
    grupos = unidad if tam is None else id_unidad // tam
    pl = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEMILLA).split(R1, y, grupos))
    for nombre, (c, m, k) in modelos.items():
        X = conj[c].loc[ids].to_numpy(float)
        pred = np.zeros_like(y)
        for tr, va in pl:
            mod = pipeline(clasificador(m, cfgs[m][k]))
            kw = {"clf__sample_weight": compute_sample_weight("balanced", y[tr])} if m == "xgboost" else {}
            pred[va] = mod.fit(X[tr], y[tr], **kw).predict(X[va])
        fila = {"bloques": "aleatoria (unidad)" if tam is None else f"{tam} id", "modelo": nombre,
                "f1_macro": f1_score(y, pred, average="macro")}
        fila.update({f"f1_{cl}": f1_score(y == i, pred == i) for cl, i in cod.items()})
        filas.append(fila)
        print(f"bloques {fila['bloques']:>18} | {nombre:32} | F1-macro {fila['f1_macro']:.3f}", flush=True)
sens = pd.DataFrame(filas)
sens.round(3).to_csv(SAL("bloques"), index=False)

# ----------------------------------------------------------------- 5. cercospora: coaparición, severidad y sesiones
eti = pd.read_csv(os.path.join("datos", "data_original", "coffee-datasets", "leaf", "dataset.csv")).set_index("id").loc[ids]
eti["clase"] = ent["clase"].to_numpy()
afe = {"minador": "miner", "roya": "rust", "phoma": "phoma", "cercospora": "cercospora"}
co = pd.DataFrame({cl: {f"con_{o}": eti.loc[eti["clase"] == cl, col].mean() for o, col in afe.items()}
                   for cl in afe}).T
sev = pd.crosstab(eti["clase"], eti["severity"], normalize="index")
ses = pd.crosstab(eti["clase"], (eti.index.to_numpy() // 100) * 100)
co.round(3).to_csv(SAL("coaparicion"))
sev.round(3).to_csv(SAL("severidad"))
ses.to_csv(SAL("clase_por_bloque100"))

pd.set_option("display.width", 220)
print("\n=== 1. R² (CV agrupada) del color/brillo medio del fondo ORIGINAL ===")
print(r2.round(3).to_string())
print("\n=== 2. R1 predice el bloque de 100 id dentro de cada clase ===")
print(bloque_clase.round(3).to_string(index=False))
print("\n=== 3. Geometría de la máscara -> clase ===")
print({k: round(v, 3) for k, v in geo_res.items()})
print("\n=== 4. Sensibilidad por bloques ===")
print(sens.round(3).to_string(index=False))
print("\n=== 5. Coaparición (fracción de hojas de la clase predominante que también tienen la afección) ===")
print(co.round(3).to_string())
print("\nSeveridad por clase (fracción):")
print(sev.round(3).to_string())
print("\nHojas de entrenamiento por clase y bloque de 100 id:")
print(ses.to_string())

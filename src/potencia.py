# -*- coding: utf-8 -*-
"""R-6: diferencia mínima detectable (DMD) para H1 y las secundarias, fijada antes de abrir las pruebas.

Se estima el error estándar del F1-macro roya vs sana (y de las diferencias pareadas entre modelos) con bootstrap por
unidad en la VALIDACIÓN (122 hojas roya/sana), usando los modelos ya elegidos (sin ajustar nada). Para la prueba interna
(tamaño parecido) se usa el mismo error estándar; para las bases externas se escala por sqrt(122 / n_externo).
DMD = (z_{1-α/2} + z_{potencia}) × EE, con potencia 80 %; para las secundarias, α de Holm en el peor caso (0,05 / m).
Aproximación: supone la misma variabilidad por hoja en todas las bases e ignora la agrupación por planta (la DMD real es
mayor). Salida: datos/procesados/modelos/potencia.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, os.path.join(".trabajo", "scripts"))
from cv_busqueda import P, SEMILLA, cargar, clasificador, pipeline  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
part, conj = cargar()
ent = part[part["particion"] == "entrenamiento"].reset_index(drop=True)
val = part[part["particion"] == "validacion"].reset_index(drop=True)
C = sorted(["sana", "minador", "roya", "phoma", "cercospora"]); cod = {c: i for i, c in enumerate(C)}
R, S = cod["roya"], cod["sana"]
ye, yv = ent["clase"].map(cod).to_numpy(), val["clase"].map(cod).to_numpy()
sel = json.load(open(P("modelos", "seleccion.json"), encoding="utf-8"))["seleccion"]
cfgs = json.load(open(P("modelos", "configuraciones.json"), encoding="utf-8"))["configuraciones"]
modelos = {"base": ("R1", "regresion_logistica", 4), "R1_xgb": ("R1", "xgboost", sel["R1"]["config"]),
           "R2_hoja": ("R2_hoja", "regresion_logistica", sel["R2_hoja"]["config"]),
           "R2_orig": ("R2_orig", "regresion_logistica", sel["R2_orig"]["config"])}
pred = {}
for n, (c, m, k) in modelos.items():
    kw = {"clf__sample_weight": compute_sample_weight("balanced", ye)} if m == "xgboost" else {}
    mod = pipeline(clasificador(m, cfgs[m][k])).fit(conj[c].loc[ent["id"]].to_numpy(float), ye, **kw)
    pred[n] = mod.predict(conj[c].loc[val["id"]].to_numpy(float))

rs = np.isin(yv, [R, S]); n_rs = int(rs.sum())
u = np.where(val["grupo_dup"].notna(), val["grupo_dup"], "h" + val["id"].astype(str))
uni, inv = np.unique(u, return_inverse=True)
rng = np.random.default_rng(SEMILLA)
B = [np.concatenate([np.where(inv == k)[0] for k in rng.integers(0, len(uni), len(uni))]) for _ in range(2000)]
f1rs = lambda y, p: f1_score(y[np.isin(y, [R, S])], p[np.isin(y, [R, S])], labels=[R, S], average="macro")
boot = pd.DataFrame([{n: f1rs(yv[b], p[b]) for n, p in pred.items()} for b in B])
ee = {"F1 roya-sana, un modelo": boot["base"].std()}
for a, b in (("R1_xgb", "base"), ("R2_hoja", "base"), ("R2_orig", "R2_hoja")):
    ee[f"diferencia {a} - {b} (pareada)"] = (boot[a] - boot[b]).std()

N_EXT = {"RoCoLe (≈1.300 hojas roya/sana, aprox.)": 1300, "Huila (1.120 hojas)": 1120}
z80 = norm.ppf(0.80)
filas = []
for base_ext, n_ext in N_EXT.items():
    esc = np.sqrt(n_rs / n_ext)
    ee_h1 = np.hypot(ee["F1 roya-sana, un modelo"], ee["F1 roya-sana, un modelo"] * esc)
    filas.append({"base externa": base_ext, "contraste": "H1: caída del base", "EE": ee_h1,
                  "DMD α=0,05 (Holm m=2: 0,025)": (norm.ppf(1 - 0.025 / 2) + z80) * ee_h1})
    for k, v in ee.items():
        if k.startswith("diferencia"):
            ee_d = np.hypot(v, v * esc)
            filas.append({"base externa": base_ext, "contraste": f"Δ caídas: {k}", "EE": ee_d,
                          "DMD α=0,05 (Holm m=2: 0,025)": np.nan,
                          "DMD Holm peor caso (0,05/7)": (norm.ppf(1 - 0.05 / 7 / 2) + z80) * ee_d,
                          "DMD Holm mejor caso (0,05)": (norm.ppf(1 - 0.05 / 2) + z80) * ee_d})
res = pd.DataFrame(filas)
res.round(4).to_csv(P("modelos", "potencia.csv"), index=False)
pd.set_option("display.width", 220)
print("Hojas roya/sana en validación:", n_rs)
print({k: round(v, 4) for k, v in ee.items()})
print((res.set_index(["base externa", "contraste"]) * 100).round(1).to_string())

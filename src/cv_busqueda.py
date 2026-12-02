# -*- coding: utf-8 -*-
"""Búsqueda de hiperparámetros con validación cruzada SOLO en el entrenamiento de BRACOL (D-32 a D-40).

- StratifiedGroupKFold(5) con grupos = grupo de duplicados (o la hoja), semilla 20261110.
- Pipeline por pliegue: escala 0-1 -> varianza < 1e-6 fuera -> |r| > 0,95 fuera (se queda la primera en el orden
  de columnas) -> estandarizar -> clasificador con pesos balanceados.
- Conjuntos: R1 (dentro de la hoja), R2_hoja, R2_orig; control solo fondo: fondo_orig, fondo_hoja (D-35).
- Configuraciones: datos/procesados/modelos/configuraciones.json (congeladas).

Uso (desde la raíz del proyecto): python -I cv_busqueda.py [conjunto ...]
Salida: datos/procesados/modelos/cv_<conjunto>.csv (una fila por conjunto, clasificador, configuración y pliegue).
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

P = lambda *a: os.path.join("datos", "procesados", *a)
SEMILLA = 20261110


class FiltroCorrelacion(BaseEstimator, TransformerMixin):
    """Descarta columnas con |r| > umbral respecto de una columna anterior ya conservada (orden fijo)."""
    def __init__(self, umbral=0.95):
        self.umbral = umbral

    def fit(self, X, y=None):
        c = np.abs(np.corrcoef(X, rowvar=False))
        c = np.nan_to_num(c)
        quedan = []
        for j in range(X.shape[1]):
            if all(c[j, k] <= self.umbral for k in quedan):
                quedan.append(j)
        self.quedan_ = np.array(quedan)
        return self

    def transform(self, X):
        return X[:, self.quedan_]


class SVCRelativo(SVC):
    """SVM RBF con gamma = gamma_mult / n.º de características que llegan (datos estandarizados) (D-40)."""
    def __init__(self, C=1.0, gamma_mult=1.0, class_weight="balanced"):
        super().__init__(C=C, kernel="rbf", class_weight=class_weight)
        self.gamma_mult = gamma_mult

    def fit(self, X, y, sample_weight=None):
        self.gamma = self.gamma_mult / X.shape[1]
        return super().fit(X, y, sample_weight=sample_weight)


def clasificador(nombre, cfg):
    if nombre == "regresion_logistica":
        return LogisticRegression(C=cfg["C"], class_weight="balanced", max_iter=5000)
    if nombre == "svm_rbf":
        return SVCRelativo(C=cfg["C"], gamma_mult=cfg["gamma_mult"])
    if nombre == "bosque_aleatorio":
        return RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample", random_state=0, n_jobs=1,
                                      **cfg)
    if nombre == "xgboost":
        return XGBClassifier(tree_method="hist", n_jobs=4, random_state=0, eval_metric="mlogloss", **cfg)
    raise ValueError(nombre)


def pipeline(clf):
    return Pipeline([("escala01", MinMaxScaler()), ("varianza", VarianceThreshold(1e-6)),
                     ("correlacion", FiltroCorrelacion(0.95)), ("estandar", StandardScaler()), ("clf", clf)])


def cargar():
    part = pd.read_csv(P("particion", "particion_bracol.csv"))
    r1 = pd.read_csv(P("caracteristicas", "bracol_r1.csv"))
    fondo = pd.read_csv(P("caracteristicas", "bracol_fondo.csv"))
    ids2 = np.load(P("caracteristicas", "bracol_r2_ids.npy"), allow_pickle=True) if os.path.exists(
        P("caracteristicas", "bracol_r2_ids.npy")) else None
    conj = {"R1": r1.set_index("id"),
            "fondo_orig": fondo.set_index("id").filter(like="orig_"),
            "fondo_hoja": fondo.set_index("id").filter(like="hoja_")}
    for c in ("hoja", "orig"):
        ruta = P("caracteristicas", f"bracol_r2_{c}.npy")
        if os.path.exists(ruta):
            conj[f"R2_{c}"] = pd.DataFrame(np.load(ruta), index=ids2)
    return part, conj


if __name__ == "__main__":
    part, conj = cargar()
    ent = part[part["particion"] == "entrenamiento"].reset_index(drop=True)
    grupos = np.where(ent["grupo_dup"].notna(), ent["grupo_dup"], "h" + ent["id"].astype(str))
    le = LabelEncoder().fit(["sana", "minador", "roya", "phoma", "cercospora"])
    y = le.transform(ent["clase"])
    pliegues = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEMILLA).split(ent, y, grupos))
    cfgs = json.load(open(P("modelos", "configuraciones.json"), encoding="utf-8"))["configuraciones"]
    pedidos = sys.argv[1:] or list(conj)
    for nombre_c in pedidos:
        X = conj[nombre_c].loc[ent["id"]].to_numpy(dtype=np.float64)
        filas, t0 = [], time.time()
        if nombre_c.startswith("fondo"):
            modelos = {"regresion_logistica": cfgs["regresion_logistica"]}
        else:
            modelos = cfgs
        for nombre_m, lista in modelos.items():
            for k, cfg in enumerate(lista):
                for f, (tr, va) in enumerate(pliegues):
                    Xtr, Xva = X[tr], X[va]
                    if np.allclose(Xtr.std(axis=0), 0):  # control "solo fondo" en la condición hoja: sin información
                        modelo = DummyClassifier(strategy="stratified", random_state=0).fit(Xtr, y[tr])
                        n_car = 0
                    else:
                        modelo = pipeline(clasificador(nombre_m, cfg))
                        if nombre_m == "xgboost":  # XGBoost no tiene class_weight: pesos balanceados por muestra
                            modelo.fit(Xtr, y[tr], clf__sample_weight=compute_sample_weight("balanced", y[tr]))
                        else:
                            modelo.fit(Xtr, y[tr])
                        n_car = len(modelo.named_steps["correlacion"].quedan_)
                    pred = modelo.predict(Xva)
                    filas.append({"conjunto": nombre_c, "clasificador": nombre_m, "config": k, "pliegue": f,
                                  "f1_macro": f1_score(y[va], pred, average="macro"), "n_caracteristicas": n_car})
            print(f"{nombre_c} / {nombre_m}: {len(lista)} configs listas ({time.time() - t0:.0f} s)", flush=True)
        pd.DataFrame(filas).to_csv(P("modelos", f"cv_{nombre_c}.csv"), index=False)
        print(f"== {nombre_c} guardado ({time.time() - t0:.0f} s)", flush=True)

# -*- coding: utf-8 -*-
"""Sorteo y registro de las configuraciones de hiperparámetros ANTES de entrenar (D-40).

Uso (desde la raíz del proyecto): python -I configuraciones_busqueda.py
Salida: datos/procesados/modelos/configuraciones.json (no se sobrescribe si ya existe).
"""
import hashlib
import json
import os

import numpy as np

SAL = os.path.join("datos", "procesados", "modelos")
os.makedirs(SAL, exist_ok=True)
RUTA = os.path.join(SAL, "configuraciones.json")
if os.path.exists(RUTA):
    raise SystemExit(f"{RUTA} ya existe: las configuraciones se fijan una sola vez (D-40).")

rng = np.random.default_rng(20261110)
logu = lambda a, b: float(10 ** rng.uniform(np.log10(a), np.log10(b)))

conf = {
    "regresion_logistica": [{"C": c} for c in [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]],
    "svm_rbf": [{"C": logu(0.01, 1000), "gamma_mult": logu(0.1, 10)} for _ in range(20)],
    "bosque_aleatorio": [{"max_depth": None if rng.random() < 0.25 else int(rng.integers(10, 41)),
                          "min_samples_leaf": int(rng.integers(1, 11)),
                          "max_features": float(rng.uniform(0.1, 0.6))} for _ in range(20)],
    "xgboost": [{"n_estimators": int(rng.integers(100, 801)), "learning_rate": logu(0.01, 0.3),
                 "max_depth": int(rng.integers(2, 9)), "colsample_bytree": float(rng.uniform(0.4, 1.0)),
                 "subsample": float(rng.uniform(0.6, 1.0)), "min_child_weight": float(rng.uniform(1, 10))}
                for _ in range(20)],
}
fijos = {"todos": "pesos de clase balanceados", "regresion_logistica": "L2, lbfgs, max_iter=5000",
         "svm_rbf": "kernel rbf, gamma = gamma_mult / n_caracteristicas (datos estandarizados)",
         "bosque_aleatorio": "n_estimators=500, class_weight=balanced_subsample",
         "xgboost": "tree_method=hist, sample_weight balanceado", "semilla_sorteo": 20261110}
json.dump({"configuraciones": conf, "fijos": fijos}, open(RUTA, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print({k: len(v) for k, v in conf.items()}, "| sha256:", hashlib.sha256(open(RUTA, "rb").read()).hexdigest())

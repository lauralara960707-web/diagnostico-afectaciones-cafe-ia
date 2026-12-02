# -*- coding: utf-8 -*-
"""Prueba de atajo (exploración, solo entrenamiento): ¿cuánto predicen la clase las condiciones de captura?

Clasificador (bosque aleatorio) con validación cruzada estratificada de 5 pliegues sobre el entrenamiento de BRACOL.
Conjuntos de variables:
  captura  = color y brillo del fondo, fracción de hoja, peso del archivo (no miran la lesión)
  hoja     = color HSV y fracciones de color dentro de la hoja + textura GLCM
  id       = solo el número de la foto (control: mide cuánto del orden de captura predice la clase)
  azar     = etiquetas permutadas (control negativo)
Métrica: F1-macro (5 clases) y F1-macro de roya frente a sana (solo hojas de esas dos clases).

Uso (desde la raíz del proyecto): python -I eda_atajos.py
"""
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

m = pd.read_csv(os.path.join("datos", "procesados", "eda", "metricas_entrenamiento.csv"))
CONJ = {
    "captura": ["fondo_R", "fondo_G", "fondo_B", "fondo_brillo", "frac_hoja", "peso_kb"],
    "hoja": ["hoja_H", "hoja_S", "hoja_V", "frac_verde", "frac_amarillo_naranja", "frac_marron",
             "glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_correlation"],
    "id": ["id"],
}
cv = StratifiedKFold(5, shuffle=True, random_state=20261110)
modelo = lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=0, n_jobs=1)  # n_jobs>1 falla en Python 3.14


def evaluar(X, y):
    p = cross_val_predict(modelo(), X, y, cv=cv)
    return f1_score(y, p, average="macro")


filas = []
rs = m[m["clase"].isin(["roya", "sana"])]
rng = np.random.default_rng(0)
for nombre, cols in list(CONJ.items()) + [("azar", CONJ["captura"])]:
    y5 = m["clase"].to_numpy()
    y2 = rs["clase"].to_numpy()
    if nombre == "azar":
        y5, y2 = rng.permutation(y5), rng.permutation(y2)
    filas.append({"variables": nombre, "F1-macro 5 clases": evaluar(m[cols], y5),
                  "F1-macro roya vs sana": evaluar(rs[cols], y2)})
res = pd.DataFrame(filas).round(3)
res.to_csv(os.path.join("datos", "procesados", "eda", "prueba_atajos.csv"), index=False)
print(res.to_string(index=False))
print("\nReferencia: F1-macro al azar ~0,20 (5 clases) y ~0,50 (2 clases).")

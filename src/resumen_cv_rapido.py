# -*- coding: utf-8 -*-
"""Resumen rápido: mejor configuración por clasificador y conjunto (CV en entrenamiento)."""
import pandas as pd

cv = pd.concat([pd.read_csv(f"datos/procesados/modelos/cv_{c}.csv") for c in ["R1", "R2_hoja", "R2_orig"]])
r = cv.groupby(["conjunto", "clasificador", "config"]).agg(media=("f1_macro", "mean"), desv=("f1_macro", "std"),
                                                           n_car=("n_caracteristicas", "mean")).reset_index()
b = r.loc[r.groupby(["conjunto", "clasificador"])["media"].idxmax()]
b["ee"] = b["desv"] / 5 ** 0.5
print(b.round(3).to_string(index=False))

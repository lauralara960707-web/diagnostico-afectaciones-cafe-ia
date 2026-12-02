# -*- coding: utf-8 -*-
"""Partición de BRACOL 70/15/15 estratificada por clase, con grupos de duplicados juntos (D-26, D-27, D-31).

Unidad de partición = grupo de duplicados (6 grupos de 2 hojas) o hoja suelta. Las hojas de un grupo tienen
la misma etiqueta (verificado), así que el grupo hereda la clase. Semilla fija.
Verificaciones con código; de la prueba NO se imprimen conteos (solo cumple / no cumple).

Uso (desde la raíz del proyecto): python -I particion_bracol.py
Salida: datos/procesados/particion/particion_bracol.csv (id, clase, particion, grupo_dup) y su sha256.
"""
import hashlib
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEMILLA = 20261110
CLASES = {0: "sana", 1: "minador", 2: "roya", 3: "phoma", 4: "cercospora"}
SAL = os.path.join("datos", "procesados", "particion")
os.makedirs(SAL, exist_ok=True)

eti = pd.read_csv(os.path.join("datos", "data_original", "coffee-datasets", "leaf", "dataset.csv"))
pob = eti[eti["predominant_stress"] != 5].copy()
assert len(pob) == 1685
pob["clase"] = pob["predominant_stress"].map(CLASES)
grupos = pd.read_csv(os.path.join("datos", "procesados", "duplicados", "grupos_bracol.csv"))
pob = pob.merge(grupos[["id", "grupo_dup"]], on="id", how="left")
pob["unidad"] = np.where(pob["grupo_dup"].notna(), pob["grupo_dup"], "h" + pob["id"].astype(str))
assert pob.groupby("unidad")["clase"].nunique().max() == 1, "un grupo con clases distintas"

unidades = pob.groupby("unidad")["clase"].first().reset_index()
u_ent, u_resto = train_test_split(unidades, test_size=0.30, stratify=unidades["clase"], random_state=SEMILLA)
u_val, u_pru = train_test_split(u_resto, test_size=0.50, stratify=u_resto["clase"], random_state=SEMILLA)
asig = {**{u: "entrenamiento" for u in u_ent["unidad"]}, **{u: "validacion" for u in u_val["unidad"]},
        **{u: "prueba" for u in u_pru["unidad"]}}
pob["particion"] = pob["unidad"].map(asig)

# ---------------------------------------------------------------- verificaciones
assert pob["particion"].notna().all() and pob["id"].is_unique
assert (pob.groupby("unidad")["particion"].nunique() == 1).all(), "un grupo de duplicados cruza particiones"
prop = pd.crosstab(pob["clase"], pob["particion"], normalize="columns")
prop_pob = pob["clase"].value_counts(normalize=True)
dif_clase = (prop.sub(prop_pob, axis=0)).abs().max().max() * 100
sev = pd.crosstab(pob["severity"], pob["particion"], normalize="columns")
dif_sev = (sev.sub(pob["severity"].value_counts(normalize=True), axis=0)).abs().max().max() * 100
tam = pob["particion"].value_counts()

print("Tamaños:", {k: int(tam[k]) for k in ("entrenamiento", "validacion", "prueba")},
      "| fracciones:", {k: round(tam[k] / len(pob), 3) for k in ("entrenamiento", "validacion", "prueba")})
print("Grupos de duplicados dentro de una sola partición: CUMPLE")
print(f"Proporción por clase, máxima diferencia frente a la población: {'CUMPLE' if dif_clase < 1 else 'NO CUMPLE'} (< 1 pp)")
print(f"Severidad, máxima diferencia frente a la población: {'CUMPLE' if dif_sev < 3 else 'NO CUMPLE'} (< 3 pp)")
print("\nConteos por clase (solo entrenamiento y validación; la prueba queda sellada):")
print(pd.crosstab(pob["clase"], pob["particion"])[["entrenamiento", "validacion"]].reindex(list(CLASES.values())))

ruta = os.path.join(SAL, "particion_bracol.csv")
pob.sort_values("id")[["id", "clase", "particion", "grupo_dup"]].to_csv(ruta, index=False)
print("\nGuardado:", ruta, "| sha256:", hashlib.sha256(open(ruta, "rb").read()).hexdigest())

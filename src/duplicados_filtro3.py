# -*- coding: utf-8 -*-
"""Revisión dirigida de casi duplicados por id cercano (D-29).

Pares de BRACOL (población D-26) con |id_a - id_b| <= 10 y pHash 256 sobre la hoja (8 orientaciones) < 84,
excluyendo los ya revisados en D-28. Genera hojas de contacto sin etiquetas.

Uso: python -I duplicados_filtro3.py <raiz_proyecto>
"""
import os
import sys

import pandas as pd

sys.argv = [sys.argv[0], sys.argv[1]]
RAIZ = sys.argv[1]
sys.path.insert(0, os.path.join(RAIZ, ".trabajo", "scripts"))
from duplicados_filtro2_lib import dist  # noqa: E402

SAL = os.path.join(RAIZ, "datos", "procesados", "duplicados")
eti = pd.read_csv(os.path.join(RAIZ, "datos", "data_original", "coffee-datasets", "leaf", "dataset.csv"))
ids = sorted(int(i) for i in eti.loc[eti["predominant_stress"] != 5, "id"])
ya = pd.read_csv(os.path.join(SAL, "filtro2_revision.csv"), dtype=str)
revisados = {frozenset((a, b)) for a, b in zip(ya["clave_a"], ya["clave_b"])}

conj = set(ids)
pares = [(a, b) for a in ids for b in range(a + 1, a + 11) if b in conj]
res = []
for n, (a, b) in enumerate(pares, 1):
    res.append((str(a), str(b), dist(str(a), str(b))))
    if n % 2000 == 0:
        print(f"{n}/{len(pares)}", flush=True)
res = pd.DataFrame(res, columns=["clave_a", "clave_b", "distancia256"])
res.to_csv(os.path.join(SAL, "filtro3_ids_cercanos.csv"), index=False)
no_revisado = pd.Series([frozenset((a, b)) not in revisados for a, b in zip(res["clave_a"], res["clave_b"])], index=res.index)
nuevos = res[(res["distancia256"] < 84) & no_revisado]
nuevos = nuevos.sort_values("distancia256")
nuevos.to_csv(os.path.join(SAL, "filtro3_revision.csv"), index=False)
print(f"pares con id cercano: {len(res)} | d256 < 84 y no revisados: {len(nuevos)}")
print(nuevos.to_string(index=False))

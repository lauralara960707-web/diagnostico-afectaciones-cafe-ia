# -*- coding: utf-8 -*-
"""OE5 (D-46): k-means sin etiquetas sobre el ENTRENAMIENTO. ¿Los grupos siguen a las enfermedades o a las tandas?
Uso: python -I .trabajo\\scripts\\kmeans_oe5.py
Salidas: datos/procesados/oe5/kmeans_metricas.csv, kmeans_resumen.csv, contingencia_<conjunto>.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score as nmi
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.join(".trabajo", "scripts"))
from cv_busqueda import P, SEMILLA, cargar, pipeline  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
OUT = P("oe5"); os.makedirs(OUT, exist_ok=True)
part, conj = cargar()
conj["R1_interior"] = pd.read_csv(P("caracteristicas", "bracol_r1_interior.csv")).set_index("id")
ent = part[part["particion"] == "entrenamiento"].reset_index(drop=True)
assert len(ent) == 1176
clase = ent["clase"].to_numpy()
unidad = np.where(ent["grupo_dup"].notna(), ent["grupo_dup"], "h" + ent["id"].astype(str))
bloque = ent.groupby(unidad)["id"].transform("min").to_numpy() // 100
ref_clase_bloque = nmi(clase, bloque)


def preparar(X, es_r2):
    pasos = pipeline(None).steps[:-1]  # escala 0-1, varianza, correlación, estandarizar (sin clasificador)
    Z = Pipeline(pasos).fit_transform(X)
    return PCA(50, random_state=SEMILLA).fit_transform(Z) if es_r2 else Z


def nmi_dentro_de_clase(g, rng=None):
    """NMI grupo–bloque promedio dentro de cada clase (ponderado por tamaño). Con rng: grupos permutados dentro de la clase."""
    tot = 0.0
    for c in np.unique(clase):
        m = clase == c
        gg = rng.permutation(g[m]) if rng is not None else g[m]
        tot += m.sum() * nmi(gg, bloque[m])
    return tot / len(clase)


filas = []
for nombre in ("R1", "R1_interior", "R2_hoja", "R2_orig"):
    Z = preparar(conj[nombre].loc[ent["id"]].to_numpy(float), nombre.startswith("R2"))
    for s in range(10):
        g = KMeans(5, n_init=20, random_state=SEMILLA + s).fit_predict(Z)
        rng = np.random.default_rng(s)
        filas.append({"conjunto": nombre, "semilla": s, "nmi_clase": nmi(clase, g), "ari_clase": adjusted_rand_score(clase, g),
                      "nmi_bloque": nmi(bloque, g), "nmi_bloque_dentro_clase": nmi_dentro_de_clase(g),
                      "nmi_bloque_dentro_clase_permutado": np.mean([nmi_dentro_de_clase(g, rng) for _ in range(20)])})
        if s == 0:
            pd.crosstab(pd.Series(g, name="grupo"), pd.Series(clase, name="clase")).to_csv(os.path.join(OUT, f"contingencia_{nombre}.csv"))
    print(nombre, "listo", flush=True)

m = pd.DataFrame(filas)
m.round(4).to_csv(os.path.join(OUT, "kmeans_metricas.csv"), index=False)
res = m.groupby("conjunto").agg(["mean", "std"]).drop(columns="semilla").round(3)
res.to_csv(os.path.join(OUT, "kmeans_resumen.csv"))
pd.set_option("display.width", 220)
print(f"\nReferencia NMI clase–bloque de 100 id (entrenamiento): {ref_clase_bloque:.3f}")
print(m.groupby("conjunto")[["nmi_clase", "ari_clase", "nmi_bloque", "nmi_bloque_dentro_clase",
                             "nmi_bloque_dentro_clase_permutado"]].agg(lambda x: f"{x.mean():.3f} ± {x.std():.3f}").to_string())
for nombre in ("R1", "R2_hoja", "R2_orig"):
    print(f"\nContingencia {nombre} (semilla 0):")
    print(pd.read_csv(os.path.join(OUT, f"contingencia_{nombre}.csv"), index_col=0).to_string())

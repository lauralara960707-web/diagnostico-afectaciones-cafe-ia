# -*- coding: utf-8 -*-
"""Apertura, paso 1 (plan v2.1 §12.3): predicciones de TODOS los modelos congelados en la prueba interna de BRACOL, RoCoLe,
Huila y las variantes del control de resolución, en una sola corrida y SIN ETIQUETAS. No imprime nada sobre las predicciones.
Uso: python -I .trabajo\\scripts\\apertura_predicciones.py   (TORCH_HOME dentro del proyecto)
Salida: datos/procesados/apertura/pred_<muestra>.csv (id + una columna por modelo) y huellas_predicciones.json
"""
import hashlib
import json
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
import torchvision

sys.path.insert(0, os.path.join(".trabajo", "scripts"))
from caracteristicas_comunes import r1, r1_interior  # noqa: E402

warnings.filterwarnings("ignore")
assert "TORCH_HOME" in os.environ
PR = os.path.join("datos", "procesados")
C = os.path.join(PR, "caracteristicas")
OUT = os.path.join(PR, "apertura"); os.makedirs(OUT, exist_ok=True)
reg = pd.read_csv(os.path.join(PR, "modelos", "congelados", "registro_modelos.csv")).drop_duplicates("nombre", keep="last")
modelos = {}
for _, f in reg.iterrows():
    ruta = os.path.join(PR, "modelos", "congelados", f"{f['nombre']}.joblib")
    assert hashlib.sha256(open(ruta, "rb").read()).hexdigest() == f["sha256_modelo"], f"huella distinta: {f['nombre']}"
    modelos[f["nombre"]] = joblib.load(ruta)
print("Modelos verificados:", list(modelos), flush=True)

# ---- características por muestra: dict conjunto -> DataFrame indexado por id
part = pd.read_csv(os.path.join(PR, "particion", "particion_bracol.csv"), usecols=["id", "particion"])  # sin etiquetas
ids_prueba = part.loc[part["particion"] == "prueba", "id"].to_numpy()
r2_ids = np.load(os.path.join(C, "bracol_r2_ids.npy"), allow_pickle=True)
muestras = {"bracol_prueba": {
    "R1": pd.read_csv(os.path.join(C, "bracol_r1.csv")).set_index("id").loc[ids_prueba],
    "R1_interior": pd.read_csv(os.path.join(C, "bracol_r1_interior.csv")).set_index("id").loc[ids_prueba],
    "R2_hoja": pd.DataFrame(np.load(os.path.join(C, "bracol_r2_hoja.npy")), index=r2_ids).loc[ids_prueba],
    "R2_orig": pd.DataFrame(np.load(os.path.join(C, "bracol_r2_orig.npy")), index=r2_ids).loc[ids_prueba]}}
for base in ("rocole", "huila"):
    ids = np.load(os.path.join(C, f"{base}_r2_ids.npy"), allow_pickle=True)
    m = {"R1": pd.read_csv(os.path.join(C, f"{base}_r1.csv")).set_index("id"),
         "R1_interior": pd.read_csv(os.path.join(C, f"{base}_r1_interior.csv")).set_index("id"),
         "R2_hoja": pd.DataFrame(np.load(os.path.join(C, f"{base}_r2_hoja.npy")), index=ids)}
    if os.path.exists(os.path.join(C, f"{base}_r2_orig.npy")):
        m["R2_orig"] = pd.DataFrame(np.load(os.path.join(C, f"{base}_r2_orig.npy")), index=ids)
    muestras[base] = m

# control de resolución: R1 y R2 hoja (plan §8: solo base y R2 hoja)
torch.manual_seed(0); torch.set_num_threads(4)
red = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2); red.fc = torch.nn.Identity(); red.eval()
MEDIA = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); DESV = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
for nivel in ("mediana", "p10"):
    d = np.load(os.path.join(PR, "imagenes_224", f"bracol_prueba_res_{nivel}.npz"), allow_pickle=True)
    with torch.no_grad():
        r2 = np.concatenate([red((torch.from_numpy(d["X_hoja"][i:i + 32]).permute(0, 3, 1, 2).float() / 255 - MEDIA) / DESV).numpy()
                             for i in range(0, len(d["ids"]), 32)])
    muestras[f"bracol_prueba_res_{nivel}"] = {
        "R1": pd.DataFrame([r1(x, mk) for x, mk in zip(d["X_hoja"], d["M_hoja"])], index=d["ids"]),
        "R2_hoja": pd.DataFrame(r2, index=d["ids"])}

# ---- predicciones
huellas = {}
for nombre_m, campos in muestras.items():
    tabla = None
    for nombre, o in modelos.items():
        if o["conjunto"] not in campos:
            continue
        if nombre_m.startswith("bracol_prueba_res") and nombre not in ("base", "S2"):
            continue
        X = campos[o["conjunto"]]
        p = pd.Series(np.array(o["clases"])[o["modelo"].predict(X.to_numpy(float))], index=X.index, name=nombre)
        tabla = p.to_frame() if tabla is None else tabla.join(p, how="outer")
    tabla.index.name = "id"
    assert tabla.notna().all().all(), f"predicciones faltantes en {nombre_m}"
    ruta = os.path.join(OUT, f"pred_{nombre_m}.csv")
    tabla.to_csv(ruta)
    huellas[nombre_m] = {"filas": len(tabla), "modelos": list(tabla.columns),
                         "sha256": hashlib.sha256(open(ruta, "rb").read()).hexdigest()}
    print(f"{nombre_m}: {len(tabla)} filas, modelos {list(tabla.columns)}", flush=True)
json.dump(huellas, open(os.path.join(OUT, "huellas_predicciones.json"), "w", encoding="utf-8"), indent=1)
print("Listo. Huellas en", os.path.join(OUT, "huellas_predicciones.json"))

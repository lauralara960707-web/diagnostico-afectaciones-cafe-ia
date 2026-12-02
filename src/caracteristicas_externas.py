# -*- coding: utf-8 -*-
"""Características de RoCoLe y Huila con exactamente el mismo cálculo que BRACOL. NO CARGA ETIQUETAS.
- R1 (caracteristicas_comunes.r1) y R1 interior (r1_interior con M_interior) sobre la condición hoja.
- R2: ResNet50 IMAGENET1K_V2 congelada (mismo código que extraer_r2.py), condición hoja (ambas bases) y original (RoCoLe).
Uso: python -I .trabajo\\scripts\\caracteristicas_externas.py   (requiere TORCH_HOME dentro del proyecto)
Salidas en datos/procesados/caracteristicas/: <base>_r1.csv, <base>_r1_interior.csv, <base>_r2_hoja.npy, rocole_r2_orig.npy,
<base>_r2_ids.npy
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
import torch
import torchvision

sys.path.insert(0, os.path.join(".trabajo", "scripts"))
from caracteristicas_comunes import r1, r1_interior  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
assert "TORCH_HOME" in os.environ, "definir TORCH_HOME dentro del proyecto"
C = os.path.join("datos", "procesados", "caracteristicas")
ref = list(pd.read_csv(os.path.join(C, "bracol_r1.csv"), nrows=1).columns)

torch.manual_seed(0); torch.set_num_threads(4)
modelo = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
modelo.fc = torch.nn.Identity(); modelo.eval()
MEDIA = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
DESV = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def r2(X):
    out = np.zeros((len(X), 2048), np.float32)
    with torch.no_grad():
        for i in range(0, len(X), 32):
            lote = torch.from_numpy(X[i:i + 32]).permute(0, 3, 1, 2).float() / 255.0
            out[i:i + 32] = modelo((lote - MEDIA) / DESV).numpy()
    assert np.isfinite(out).all()
    return out


for base in ("rocole", "huila"):
    d = np.load(os.path.join("datos", "procesados", "imagenes_224", f"{base}.npz"), allow_pickle=True)
    ok = d["ok"]; ids = d["ids"][ok]
    Xh, Mh, Mi = d["X_hoja"][ok], d["M_hoja"][ok], d["M_interior"][ok]
    for nombre, fun, masc in (("r1", r1, Mh), ("r1_interior", r1_interior, Mi)):
        R = pd.DataFrame([fun(x, m) for x, m in zip(Xh, masc)]); R.insert(0, "id", ids)
        assert list(R.columns) == ref and R.notna().all().all()
        R.to_csv(os.path.join(C, f"{base}_{nombre}.csv"), index=False)
        print(base, nombre, R.shape, flush=True)
    np.save(os.path.join(C, f"{base}_r2_ids.npy"), ids)
    np.save(os.path.join(C, f"{base}_r2_hoja.npy"), r2(Xh)); print(base, "R2 hoja listo", flush=True)
    if "X_orig" in d.files:
        np.save(os.path.join(C, f"{base}_r2_orig.npy"), r2(d["X_orig"][ok])); print(base, "R2 original listo", flush=True)

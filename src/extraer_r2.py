# -*- coding: utf-8 -*-
"""R2: características de ResNet50 preentrenada en ImageNet y congelada (D-11), 2.048 por imagen
(salida del promedio global, antes de la capa final), en las condiciones "hoja" y "original".

Pesos: torchvision IMAGENET1K_V2. TORCH_HOME debe apuntar a una carpeta del proyecto.
Uso (desde la raíz del proyecto): python -I extraer_r2.py <npz_entrada> <prefijo_salida>
Salida: <prefijo>_hoja.npy, <prefijo>_orig.npy (float32, N x 2048) e <prefijo>_ids.npy
"""
import os
import sys
import time

import numpy as np
import torch
import torchvision

ENT, PRE = sys.argv[1], sys.argv[2]
assert "TORCH_HOME" in os.environ, "definir TORCH_HOME dentro del proyecto"
torch.manual_seed(0)
torch.set_num_threads(4)
pesos = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
modelo = torchvision.models.resnet50(weights=pesos)
modelo.fc = torch.nn.Identity()
modelo.eval()
MEDIA = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
DESV = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

d = np.load(ENT, allow_pickle=True)
np.save(f"{PRE}_ids.npy", d["ids"])
for cond, clave in (("hoja", "X_hoja"), ("orig", "X_orig")):
    X = d[clave]
    salida = np.zeros((len(X), 2048), np.float32)
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(X), 32):
            lote = torch.from_numpy(X[i:i + 32]).permute(0, 3, 1, 2).float() / 255.0
            salida[i:i + 32] = modelo((lote - MEDIA) / DESV).numpy()
            if (i // 32) % 10 == 0:
                print(f"{cond}: {i + len(lote)}/{len(X)} ({time.time() - t0:.0f} s)", flush=True)
    assert np.isfinite(salida).all()
    np.save(f"{PRE}_{cond}.npy", salida)
    print(f"{cond}: listo, {salida.shape}, {time.time() - t0:.0f} s", flush=True)

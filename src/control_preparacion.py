# -*- coding: utf-8 -*-
"""Control visual de la preparación: 6 hojas al azar del ENTRENAMIENTO en las dos condiciones."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = np.load(r"datos\procesados\imagenes_224\bracol.npz", allow_pickle=True)
ent = np.where(d["particion"] == "entrenamiento")[0]
sel = np.random.default_rng(1).choice(ent, 6, replace=False)
fig, ax = plt.subplots(2, 6, figsize=(14, 5))
for j, k in enumerate(sel):
    ax[0, j].imshow(d["X_orig"][k]); ax[0, j].set_title(f"id {d['ids'][k]} original", fontsize=8)
    ax[1, j].imshow(d["X_hoja"][k]); ax[1, j].set_title("solo la hoja", fontsize=8)
for a in ax.flat:
    a.axis("off")
plt.tight_layout()
fig.savefig(r".trabajo\control_preparacion.png", dpi=70)
print("ok")

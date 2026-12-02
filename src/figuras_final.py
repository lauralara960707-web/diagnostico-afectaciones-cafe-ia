# -*- coding: utf-8 -*-
"""Figuras de resultados del informe final (después de la apertura). Salida: informe_final/figuras/f11–f13.
Uso: python -I .trabajo\\scripts\\figuras_final.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, ScalarFormatter  # noqa: E402

AP = os.path.join("datos", "procesados", "apertura")
OUT = os.path.join("informe_final", "figuras"); os.makedirs(OUT, exist_ok=True)
SERIE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SUP, TINTA, TINTA2, MUTED, GRID, EJE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": EJE, "axes.labelcolor": TINTA2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": TINTA, "axes.titlesize": 10,
                     "axes.titleweight": "bold", "axes.facecolor": SUP, "figure.facecolor": SUP, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
NOMBRES = {"base": "Base: R1 + RL", "S1": "S1: R1 + XGBoost", "S2": "S2: R2 hoja + RL", "S3": "S3: R2 original + RL",
           "S4": "S4: R1 interior + bosque", "E1": "E1: R1 + bosque (expl.)", "E2": "E2: R2 hoja + XGBoost (expl.)"}
coma = lambda v, _: f"{v:g}".replace(".", ",")


def guardar(fig, nombre):
    for a in fig.axes:
        for eje in (a.xaxis, a.yaxis):
            if isinstance(eje.get_major_formatter(), ScalarFormatter):
                eje.set_major_formatter(FuncFormatter(coma))
    fig.savefig(os.path.join(OUT, nombre), facecolor=SUP); plt.close(fig); print("ok", nombre)


# ---------------------------------------------------------------- f11: F1 interna → externa por modelo y base
c = pd.read_csv(os.path.join(AP, "resultados_caidas.csv"))
orden = ["base", "S1", "S2", "S3", "S4", "E1", "E2"]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"wspace": 0.55})
for a, b in zip(axs, ("RoCoLe", "Huila")):
    d = c[c["base"] == b].set_index("modelo")
    mods = [m for m in orden if m in d.index]
    for i, m in enumerate(mods):
        expl = d.loc[m, "papel"] == "exploratorio"
        col = MUTED if expl else (SERIE[0] if m == "base" else SERIE[1])
        a.plot([d.loc[m, "f1_externa"], d.loc[m, "f1_interna"]], [i, i], color=col, linewidth=2, alpha=0.6 if expl else 1)
        a.plot(d.loc[m, "f1_interna"], i, "o", color=col, markersize=7, markeredgecolor=SUP, markeredgewidth=1.5)
        a.plot(d.loc[m, "f1_externa"], i, "D", color=col, markersize=6, markeredgecolor=SUP, markeredgewidth=1.5)
        a.text(d.loc[m, "f1_externa"] - 0.01, i + 0.3, f"caída {d.loc[m, 'caida']:.2f}".replace(".", ","), fontsize=7.5, color=TINTA2, ha="center")
    a.set_yticks(range(len(mods)), [NOMBRES[m] for m in mods])
    a.set_xlim(0.3, 1.0); a.grid(axis="y", visible=False)
    a.set_title(f"{b} ({'envés' if b == 'RoCoLe' else 'roya / sana'})", loc="left")
    a.set_xlabel("F1 roya vs sana   ● interna BRACOL   ◆ base externa")
    a.invert_yaxis()
fig.suptitle("Caída del F1 roya vs sana al cambiar de fuente (en gris, modelos exploratorios)", x=0.02, ha="left",
             fontweight="bold", fontsize=10, color=TINTA, y=1.02)
guardar(fig, "f11_caidas.png")

# ---------------------------------------------------------------- f12: qué pasa con las hojas externas (base, S2, S4)
e = pd.read_csv(os.path.join(AP, "exploratorio_3_tipos_de_error.csv"))
fig, axs = plt.subplots(2, 2, figsize=(10, 4.2), sharex=True)
cats = {"roya": [("roya_bien", "detectada como roya", SERIE[2]), ("roya_a_sana", "→ sana", SERIE[1]), ("roya_a_otra", "→ otra afección", SERIE[4])],
        "sana": [("sana_bien", "detectada como sana", SERIE[2]), ("sana_a_roya", "→ roya", SERIE[1]), ("sana_a_otra", "→ otra afección", SERIE[4])]}
for fila, b in enumerate(("RoCoLe", "Huila")):
    for col, clase in enumerate(("roya", "sana")):
        a = axs[fila, col]
        d = e[(e["muestra"] == b) & e["modelo"].isin(["base", "S2", "S4"])].set_index("modelo").loc[["base", "S2", "S4"]]
        n = d[f"n_{clase}"]
        izq = np.zeros(3)
        for k, nom, colr in cats[clase]:
            v = (d[k] / n).to_numpy()
            a.barh(range(3), v, left=izq, color=colr, height=0.6, edgecolor=SUP, linewidth=1, label=nom)
            for i, (x0, w) in enumerate(zip(izq, v)):
                if w > 0.08:
                    a.text(x0 + w / 2, i, f"{100 * w:.0f} %", ha="center", va="center", fontsize=7.5, color="#ffffff" if colr != SERIE[3] else TINTA)
            izq += v
        a.set_yticks(range(3), ["Base", "S2", "S4"]); a.invert_yaxis(); a.grid(False); a.set_xlim(0, 1)
        a.set_title(f"{b}: hojas con {clase} (n = {int(n.iloc[0])})", loc="left", fontsize=9)
        if fila == 0:
            a.legend(loc="lower center", bbox_to_anchor=(0.5, -2.05), ncol=3, fontsize=7.5)
for a in axs[1]:
    a.set_xlabel("Proporción de hojas")
fig.suptitle("Qué predicen los modelos en las bases externas (exploratorio)", x=0.02, ha="left", fontweight="bold", fontsize=10, color=TINTA)
fig.subplots_adjust(hspace=0.45)
guardar(fig, "f12_tipos_error.png")

# ---------------------------------------------------------------- f13: recall de roya por severidad
s = pd.read_csv(os.path.join(AP, "exploratorio_4_recall_por_severidad.csv"))
fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
for a, mu in zip(axs, ("BRACOL interna", "RoCoLe envés")):
    d = s[s["muestra"] == mu].set_index("nivel")
    for m, colr in (("base", SERIE[0]), ("S2", SERIE[2]), ("S4", SERIE[1])):
        a.plot(d.index, d[m], marker="o", color=colr, linewidth=2, markersize=6, markeredgecolor=SUP, label=NOMBRES[m])
    a.set_xticks(d.index, [f"{i}\n(n = {n})" for i, n in zip(d.index, d["n"])])
    a.set_ylim(0, 1.05); a.grid(axis="x", visible=False)
    a.set_title(mu, loc="left"); a.set_xlabel("Nivel de severidad de la roya")
axs[0].set_ylabel("Recall de roya")
axs[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.32), ncol=3, fontsize=8)
fig.suptitle("Detección de roya según su severidad (exploratorio)", x=0.02, ha="left", fontweight="bold", fontsize=10, color=TINTA, y=1.02)
guardar(fig, "f13_severidad.png")

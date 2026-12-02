# -*- coding: utf-8 -*-
"""Figuras de la entrega 2. Exploración: SOLO ENTRENAMIENTO. Modelos: validación cruzada (entrenamiento) y validación.
Nunca se usa la partición "prueba".
Uso: python -I .trabajo\\scripts\\figuras_entrega2.py   Salida: segunda_entrega/figuras/*.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

P = lambda *a: os.path.join("datos", "procesados", *a)
OUT = os.path.join("segunda_entrega", "figuras")
os.makedirs(OUT, exist_ok=True)

# Paleta de referencia (dataviz), modo claro; orden fijo de ranuras
SERIE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SUP, TINTA, TINTA2, MUTED, GRID, EJE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
AZUL = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
CLASES = ["sana", "minador", "roya", "phoma", "cercospora"]
COL_CLASE = dict(zip(CLASES, SERIE[:5]))
NOM_CLF = {"regresion_logistica": "Reg. logística", "svm_rbf": "SVM RBF", "bosque_aleatorio": "Bosque aleatorio",
           "xgboost": "XGBoost"}
COL_CLF = dict(zip(NOM_CLF, SERIE[:4]))
MODELOS = [("BASE: R1 | regresion_logistica", "Base: R1 + RL"), ("R1 | xgboost", "R1 + XGBoost"),
           ("R2_hoja | regresion_logistica", "R2 hoja + RL"), ("R2_orig | regresion_logistica", "R2 original + RL")]
COL_MOD = {m: SERIE[i] for i, (m, _) in enumerate(MODELOS)}

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": EJE, "axes.labelcolor": TINTA2,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": TINTA, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.facecolor": SUP, "figure.facecolor": SUP, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})


def guardar(fig, nombre):
    from matplotlib.ticker import FuncFormatter, ScalarFormatter
    coma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    for a in fig.axes:  # decimales con coma en los ejes numéricos
        for eje in (a.xaxis, a.yaxis):
            if isinstance(eje.get_major_formatter(), ScalarFormatter):
                eje.set_major_formatter(coma)
    fig.savefig(os.path.join(OUT, nombre), facecolor=SUP)
    plt.close(fig)
    print("ok", nombre)


part = pd.read_csv(P("particion", "particion_bracol.csv"))
part = part[part["particion"] != "prueba"]  # la prueba no se toca
ent = part[part["particion"] == "entrenamiento"]

# ---------------------------------------------------------------- F1. clases en entrenamiento y validación
cnt = part.groupby(["clase", "particion"]).size().unstack().loc[CLASES[::-1]]
fig, ax = plt.subplots(figsize=(6, 2.8))
yy = np.arange(len(cnt))
for k, (p, nom, col) in enumerate((("entrenamiento", "Entrenamiento", SERIE[0]), ("validacion", "Validación", SERIE[1]))):
    b = ax.barh(yy + (0.2 if k == 0 else -0.2), cnt[p], height=0.38, color=col, label=nom, edgecolor=SUP, linewidth=1)
    ax.bar_label(b, padding=3, color=TINTA2, fontsize=8)
ax.set_yticks(yy, [c.capitalize() for c in cnt.index])
ax.grid(axis="y", visible=False)
ax.set_xlabel("Número de hojas")
ax.legend(loc="lower right")
ax.set_title("Hojas por clase (entrenamiento 1.176, validación 255)", loc="left")
guardar(fig, "f01_clases.png")

# ---------------------------------------------------------------- F2. ejemplos por clase (entrenamiento)
d = np.load(P("imagenes_224", "bracol.npz"), allow_pickle=True)
rng = np.random.default_rng(7)
fig, axs = plt.subplots(2, 5, figsize=(10, 4.4))
for j, cl in enumerate(CLASES):
    k = rng.choice(np.where((d["particion"] == "entrenamiento") & (d["clase"] == cl))[0])
    axs[0, j].imshow(d["X_orig"][k]); axs[0, j].set_title(cl.capitalize(), loc="center")
    axs[1, j].imshow(d["X_hoja"][k])
for a in axs.flat:
    a.axis("off")
axs[0, 0].text(-0.08, 0.5, "Original", transform=axs[0, 0].transAxes, rotation=90, va="center", ha="right", color=TINTA2)
axs[1, 0].text(-0.08, 0.5, "Solo la hoja", transform=axs[1, 0].transAxes, rotation=90, va="center", ha="right", color=TINTA2)
fig.suptitle("Una hoja de entrenamiento por clase en las dos condiciones (224 × 224 px)", x=0.02, ha="left",
             fontweight="bold", fontsize=10, color=TINTA)
guardar(fig, "f02_ejemplos.png")

# ---------------------------------------------------------------- F3. clase según el número de hoja (atajo de sesión)
ses = pd.read_csv(P("eda", "senal_sesion_clase_por_bloque100.csv"), index_col=0)[lambda t: t.columns].T
ses = ses[CLASES]
prop = ses.div(ses.sum(axis=1), axis=0)
fig, ax = plt.subplots(figsize=(8, 3.2))
x = np.arange(len(prop)); base = np.zeros(len(prop))
for cl in CLASES:
    ax.bar(x, prop[cl], bottom=base, color=COL_CLASE[cl], label=cl.capitalize(), width=0.85, edgecolor=SUP, linewidth=1)
    base += prop[cl].to_numpy()
ax.set_xticks(x, [f"{int(i)}–{int(i) + 99}" for i in prop.index], rotation=45, ha="right", fontsize=7)
ax.set_ylabel("Proporción de hojas")
ax.set_xlabel("Bloque de número de hoja (orden de captura)")
ax.grid(axis="x", visible=False)
ax.legend(ncol=5, loc="upper left", bbox_to_anchor=(0, -0.32))
ax.set_title("La clase cambia con el orden de captura: cada tanda de fotos tiene casi una sola afección", loc="left")
for i, n in enumerate(ses.sum(axis=1)):
    ax.text(i, 1.02, str(n), ha="center", fontsize=6.5, color=MUTED)
ax.set_ylim(0, 1.08)
guardar(fig, "f03_atajo_sesion.png")

# ---------------------------------------------------------------- F4. máscara: ejemplos e IoU
iou = pd.read_csv(P("mascaras", "validacion_iou_v1_v2_entrenamiento.csv"))
fig, axs = plt.subplots(1, 4, figsize=(11, 2.8), gridspec_kw={"width_ratios": [1, 1, 1, 1.6], "wspace": 0.35})
ids = d["ids"]
for a, i in zip(axs[:3], [iou.sort_values("iou_v2").iloc[k]["id"] for k in (0, 175, 349)]):
    k = int(np.where(ids == i)[0][0])
    a.imshow(d["X_orig"][k]); a.contour(d["M_orig"][k], levels=[0.5], colors=[SERIE[1]], linewidths=1)
    a.set_title(f"Hoja {int(i)}: IoU {iou.set_index('id').loc[i, 'iou_v2']:.3f}".replace(".", ","), fontsize=8,
                fontweight="normal")
    a.axis("off")
bins = np.linspace(0.85, 1.0, 31)
axs[3].hist(iou["iou_v1"], bins=bins, histtype="step", color=SERIE[1], linewidth=2, label="v1 (saturación)")
axs[3].hist(iou["iou_v2"], bins=bins, histtype="step", color=SERIE[0], linewidth=2, label="v2 (saturación o color, adoptada)")
axs[3].axvline(0.90, color=MUTED, linestyle="--", linewidth=1)
axs[3].text(0.898, axs[3].get_ylim()[1] * 0.45, "umbral 0,90", color=MUTED, fontsize=7, rotation=90, ha="right")
axs[3].set_xlabel("IoU frente a la máscara manual (350 hojas de entrenamiento)")
axs[3].set_ylabel("Hojas")
axs[3].legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=7)
fig.suptitle("Máscara automática: peor caso, caso mediano y mejor caso (contorno naranja) y distribución de IoU",
             x=0.02, ha="left", fontweight="bold", fontsize=10, color=TINTA)
guardar(fig, "f04_mascara.png")

# ---------------------------------------------------------------- F5. validación cruzada por conjunto y clasificador
res = pd.read_csv(P("modelos", "resumen_cv.csv"))
res = res[~res["conjunto"].str.startswith("fondo")]
conjuntos = [("R1", "R1 (color y textura)"), ("R2_hoja", "R2 solo hoja (ResNet50)"), ("R2_orig", "R2 original (ResNet50)")]
fig, ax = plt.subplots(figsize=(7.5, 3.2))
w = 0.2
for k, clf in enumerate(NOM_CLF):
    r = res[res["clasificador"] == clf].set_index("conjunto").loc[[c for c, _ in conjuntos]]
    xs = np.arange(3) + (k - 1.5) * w
    ax.bar(xs, r["mean"], width=w - 0.02, color=COL_CLF[clf], label=NOM_CLF[clf])
    ax.errorbar(xs, r["mean"], yerr=r["ee"], fmt="none", ecolor=TINTA2, elinewidth=1, capsize=2)
    for xv, v in zip(xs, r["mean"]):
        ax.text(xv, v + 0.03, f"{v:.2f}".replace(".", ","), ha="center", fontsize=6.5, color=TINTA2)
ax.set_xticks(np.arange(3), [n for _, n in conjuntos])
ax.set_ylim(0.5, 0.88)
ax.set_ylabel("F1-macro (media de 5 pliegues ± EE)")
ax.grid(axis="x", visible=False)
ax.legend(ncol=4, loc="upper right", fontsize=8)
ax.set_title("Validación cruzada en el entrenamiento: mejor configuración de cada clasificador", loc="left")
guardar(fig, "f05_cv_modelos.png")

# ---------------------------------------------------------------- F6. validación con IC 95 %
v = pd.read_csv(P("modelos", "validacion.csv")).set_index("modelo")
fig, axs = plt.subplots(1, 2, figsize=(9, 2.6), sharey=True)
for a, (met, tit) in zip(axs, (("f1_macro", "F1-macro, 5 clases"), ("f1_macro_roya_vs_sana", "F1-macro, roya vs sana"))):
    for i, (m, nom) in enumerate(MODELOS):
        p, lo, hi = v.loc[m, met], v.loc[m, f"{met}_ic_inf"], v.loc[m, f"{met}_ic_sup"]
        a.plot([lo, hi], [i, i], color=COL_MOD[m], linewidth=2, solid_capstyle="round")
        a.plot(p, i, "o", color=COL_MOD[m], markersize=8, markeredgecolor=SUP, markeredgewidth=2)
        a.text(hi + 0.005, i, f"{p + 1e-9:.3f}".replace(".", ","), va="center", fontsize=7.5, color=TINTA2)  # CSV a 4 decimales: redondeo hacia arriba en el empate
    a.set_title(tit, loc="left")
    a.grid(axis="y", visible=False)
    a.set_xlabel("Validación (255 hojas), IC 95 % por bootstrap")
axs[0].set_yticks(range(4), [n for _, n in MODELOS])
axs[0].invert_yaxis()
fig.suptitle("Los intervalos se cruzan: ningún modelo supera a la base (D-12)", x=0.02, ha="left", fontweight="bold",
             fontsize=10, color=TINTA, y=1.04)
guardar(fig, "f06_validacion.png")

# ---------------------------------------------------------------- F7. matrices de confusión (validación)
orden = ["sana", "minador", "roya", "phoma", "cercospora"]
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8), gridspec_kw={"wspace": 0.45})
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
cmap = LinearSegmentedColormap.from_list("azul", [SUP] + AZUL)
for a, (arch, tit) in zip(axs, (("confusion_BASE_R1_regresion_logistica.csv", "Base: R1 + regresión logística"),
                               ("confusion_R1_xgboost.csv", "R1 + XGBoost"))):
    cm = pd.read_csv(P("modelos", arch), index_col=0).loc[orden, orden]
    fr = cm.div(cm.sum(axis=1), axis=0)
    a.imshow(fr, cmap=cmap, vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            a.text(j, i, cm.iat[i, j], ha="center", va="center", fontsize=8,
                   color="#ffffff" if fr.iat[i, j] > 0.55 else TINTA)
    a.set_xticks(range(5), [o.capitalize() for o in orden], rotation=30, ha="right")
    a.set_yticks(range(5), [o.capitalize() for o in orden])
    a.set_xlabel("Predicha"); a.set_ylabel("Real")
    a.grid(False); a.set_title(tit, loc="left")
    for s in a.spines.values():
        s.set_visible(False)
fig.suptitle("Matrices de confusión en la validación (conteos; color = fracción de la fila)", x=0.02, ha="left",
             fontweight="bold", fontsize=10, color=TINTA)
guardar(fig, "f07_confusion.png")

# ---------------------------------------------------------------- F8. sensibilidad por bloques de id
s = pd.read_csv(P("eda", "senal_sesion_bloques_semillas.csv"))
esq = ["unidad", "25 id", "100 id", "200 id"]
fig, ax = plt.subplots(figsize=(7, 3.4))
for m, nom in MODELOS:
    g = s[s["modelo"] == m].groupby("bloques")["f1_macro"].agg(["mean", "min", "max"]).loc[esq]
    x = np.arange(4)
    ax.fill_between(x, g["min"], g["max"], color=COL_MOD[m], alpha=0.12, linewidth=0)
    ax.plot(x, g["mean"], color=COL_MOD[m], linewidth=2, marker="o", markersize=6, markeredgecolor=SUP,
            markeredgewidth=1.5, label=nom)
ax.set_xticks(range(4), ["Aleatoria\n(por hoja)", "Bloques\n25 id", "Bloques 100 id\n(~ una tanda)", "Bloques\n200 id"])
ax.set_xlim(-0.2, 3.2)
ax.set_ylabel("F1-macro (media de 10 repartos;\nbanda = mín.–máx.)")
ax.grid(axis="x", visible=False)
ax.legend(loc="lower left", fontsize=7.5)
ax.set_title("Con bloques de 100 id no vistos, el F1-macro baja en promedio 2,4 a 4,9 puntos", loc="left")
guardar(fig, "f08_bloques.png")

# ---------------------------------------------------------------- F9. señal de sesión dentro de la clase
bc = pd.read_csv(P("eda", "senal_sesion_bloque_en_clase.csv")).set_index("clase").loc[CLASES]
fig, ax = plt.subplots(figsize=(6.5, 2.8))
x = np.arange(5)
b1 = ax.bar(x - 0.2, bc["f1_macro_bloque"], width=0.38, color=SERIE[0], label="R1 predice el bloque de 100 id")
b2 = ax.bar(x + 0.2, bc["azar"], width=0.38, color=EJE, label="Azar")
ax.bar_label(b1, labels=[f"{t:.2f}".replace(".", ",") for t in bc["f1_macro_bloque"]], padding=2, fontsize=7.5, color=TINTA2)
ax.bar_label(b2, labels=[f"{t + 1e-9:.2f}".replace(".", ",") for t in bc["azar"]], padding=2, fontsize=7.5, color=TINTA2)
ax.set_xticks(x, [f"{c.capitalize()}\n{int(n)} hojas\n{int(k)} bloques" for c, n, k in
                  zip(CLASES, bc["n_hojas"], bc["n_bloques"])], fontsize=7.5)
ax.set_ylabel("F1-macro")
ax.set_ylim(0, 0.95)
ax.grid(axis="x", visible=False)
ax.legend(loc="upper right", fontsize=7.5)
ax.set_title("Dentro de una misma clase, los rasgos de la hoja predicen su bloque de captura", loc="left")
guardar(fig, "f09_sesion_en_clase.png")

# ---------------------------------------------------------------- F10. importancia por permutación (R1 + XGBoost)
imp = pd.read_csv(P("modelos", "importancia_r1.csv")).head(15)[::-1]
fig, ax = plt.subplots(figsize=(6, 4))
ax.barh(imp["caracteristica"], imp["caida_media"], xerr=imp["caida_desv"], color=SERIE[0], height=0.65,
        error_kw={"ecolor": TINTA2, "elinewidth": 0.8, "capsize": 2})
ax.axvline(0, color=EJE, linewidth=1)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Caída del F1-macro en validación al permutar (media ± desv., 30 rep.)")
ax.set_title("R1 + XGBoost: 15 características más importantes", loc="left")
guardar(fig, "f10_importancia.png")

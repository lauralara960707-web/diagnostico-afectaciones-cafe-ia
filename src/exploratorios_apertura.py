# -*- coding: utf-8 -*-
"""ANÁLISIS EXPLORATORIOS POSTERIORES A LA APERTURA (23-nov-2026). No son confirmatorios; se declaran como tales.
Acordados con el usuario tras la revisión del abogado del diablo:
 1. Robustez de H1 (modelo base) a la forma de contar.
 2. Diferencias entre modelos separadas en interna y externa (¿"cae más" porque parte más alto?).
 3. Tipos de error externos por modelo.
 4. Recall de roya por nivel de severidad (RoCoLe envés y BRACOL interna).
 5. Control de reescalado y recompresión: halo en el borde, S4 frente al control, patrón de errores.
No reejecuta la apertura: usa las predicciones con huella y, para el argmax restringido, las probabilidades de los
modelos congelados (verificados por huella). Salidas: datos/procesados/apertura/exploratorio_*.csv
Uso: python -I .trabajo\\scripts\\exploratorios_apertura.py
"""
import hashlib
import json
import os
import re
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from skimage.color import rgb2hsv

sys.path.insert(0, os.path.join(".trabajo", "scripts"))
from caracteristicas_comunes import r1_interior  # noqa: E402

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
PR = os.path.join("datos", "procesados"); AP = os.path.join(PR, "apertura"); C = os.path.join(PR, "caracteristicas")
B, rng = 2000, np.random.default_rng(20261123)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)

# ------------------------------------------------------------------ datos (misma lógica que apertura_metricas.py)
huellas = json.load(open(os.path.join(AP, "huellas_predicciones.json"), encoding="utf-8"))
pred = {}
for m, h in huellas.items():
    ruta = os.path.join(AP, f"pred_{m}.csv")
    assert hashlib.sha256(open(ruta, "rb").read()).hexdigest() == h["sha256"]
    pred[m] = pd.read_csv(ruta, index_col="id")
part = pd.read_csv(os.path.join(PR, "particion", "particion_bracol.csv"))
sev = pd.read_csv(os.path.join("datos", "data_original", "coffee-datasets", "leaf", "dataset.csv"))[["id", "severity"]]
interna = part[part["particion"] == "prueba"].merge(sev, on="id").set_index("id")
interna["unidad"] = np.where(interna["grupo_dup"].notna(), interna["grupo_dup"], "h" + interna.index.astype(str))
normaliza = lambda s: re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")


def clase_rocole(s):
    n = normaliza(s)
    if n == "healthy":
        return "sana", None
    m = re.fullmatch(r"(leaf_)?rust(_level)?_?([1-4])", n)
    if m:
        return "roya", int(m.group(3))
    return ("arañita", None) if re.fullmatch(r"(red_)?spider_mite", n) else ("otra", None)


FOT = os.path.join("datos", "data_original", "rocole", "Photos")
locales = sorted(f for f in os.listdir(FOT) if f.lower().endswith(".jpg"))
lab = {}
for r in json.load(open(os.path.join("datos", "data_original", "rocole", "Annotations", "RoCoLE-json.json"), encoding="utf-8")):
    n = [f for f in locales if str(r["External ID"]).endswith(f) or f.endswith(str(r["External ID"]))][0]
    lab[n] = clase_rocole(r["Label"].get("classification"))
meta = pd.read_csv(os.path.join(PR, "imagenes_224", "rocole_meta.csv"))
sha = {f: hashlib.sha256(open(os.path.join(FOT, f), "rb").read()).hexdigest() for f in locales}
grupos = {}
for f in locales:
    grupos.setdefault(sha[f], []).append(f)
filas = []
for _, r in meta[meta["ok"]].iterrows():
    tareas = {lab[f][0] for f in grupos[r["sha256"]]}
    filas.append({"id": r["id"], "cara": r["cara"], "unidad": r["unidad"], "tarea": lab[r["archivo"]][0],
                  "nivel": lab[r["archivo"]][1], "excluir": len(tareas) > 1})
roc = pd.DataFrame(filas).set_index("id")
rocE = roc[(~roc["excluir"]) & roc["tarea"].isin(["roya", "sana"]) & (roc["cara"] == "E")]
mapa = pd.read_csv(os.path.join(PR, "imagenes_224", "huila_mapa.csv")).set_index("id")
hu = mapa.loc[pred["huila"].index].copy()
hu["tarea"] = hu["ruta"].str.split(r"[\\/]").str[0].map({"Rust": "roya", "NoRust": "sana"})
yi = interna["clase"]
MUESTRAS = {"BRACOL": (yi, pred["bracol_prueba"].loc[yi.index], interna.loc[yi.index, "unidad"]),
            "RoCoLe": (rocE["tarea"], pred["rocole"].loc[rocE.index], rocE["unidad"]),
            "Huila": (hu["tarea"], pred["huila"].loc[hu.index], pd.Series(hu.index, index=hu.index))}


def f1rs(y, p):
    y, p = np.asarray(y), np.asarray(p)
    m = np.isin(y, ["roya", "sana"]); y, p = y[m], p[m]
    out = []
    for c in ("roya", "sana"):
        tp = ((y == c) & (p == c)).sum(); fp = ((y != c) & (p == c)).sum(); fn = ((y == c) & (p != c)).sum()
        out.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
    return float(np.mean(out))


def boot_idx(unidades):
    u = np.asarray(unidades); uni, inv = np.unique(u, return_inverse=True)
    pos = [np.where(inv == k)[0] for k in range(len(uni))]
    return [np.concatenate([pos[k] for k in rng.integers(0, len(uni), len(uni))]) for _ in range(B)]


IDX = {k: boot_idx(v[2]) for k, v in MUESTRAS.items()}
ic = lambda x: (round(float(np.percentile(x, 2.5)), 3), round(float(np.percentile(x, 97.5)), 3))

# probabilidades de los modelos congelados (para el argmax restringido a roya/sana)
reg = pd.read_csv(os.path.join(PR, "modelos", "congelados", "registro_modelos.csv")).drop_duplicates("nombre", keep="last")
mods = {}
for _, f in reg.iterrows():
    ruta = os.path.join(PR, "modelos", "congelados", f"{f['nombre']}.joblib")
    assert hashlib.sha256(open(ruta, "rb").read()).hexdigest() == f["sha256_modelo"]
    mods[f["nombre"]] = joblib.load(ruta)
r2i = np.load(os.path.join(C, "bracol_r2_ids.npy"), allow_pickle=True)
FEAT = {"BRACOL": {"R1": pd.read_csv(os.path.join(C, "bracol_r1.csv")).set_index("id"),
                   "R1_interior": pd.read_csv(os.path.join(C, "bracol_r1_interior.csv")).set_index("id"),
                   "R2_hoja": pd.DataFrame(np.load(os.path.join(C, "bracol_r2_hoja.npy")), index=r2i),
                   "R2_orig": pd.DataFrame(np.load(os.path.join(C, "bracol_r2_orig.npy")), index=r2i)}}
for b, base in (("RoCoLe", "rocole"), ("Huila", "huila")):
    ids = np.load(os.path.join(C, f"{base}_r2_ids.npy"), allow_pickle=True)
    FEAT[b] = {"R1": pd.read_csv(os.path.join(C, f"{base}_r1.csv")).set_index("id"),
               "R1_interior": pd.read_csv(os.path.join(C, f"{base}_r1_interior.csv")).set_index("id"),
               "R2_hoja": pd.DataFrame(np.load(os.path.join(C, f"{base}_r2_hoja.npy")), index=ids)}
    if base == "rocole":
        FEAT[b]["R2_orig"] = pd.DataFrame(np.load(os.path.join(C, "rocole_r2_orig.npy")), index=ids)


def pred_restringida(nombre, b, idx):
    o = mods[nombre]
    X = FEAT[b][o["conjunto"]].loc[idx].to_numpy(float)
    pr = o["modelo"].predict_proba(X)
    cl = np.array(o["clases"])
    iR, iS = list(cl).index("roya"), list(cl).index("sana")
    return pd.Series(np.where(pr[:, iR] >= pr[:, iS], "roya", "sana"), index=idx)


# ------------------------------------------------------------------ 1. robustez de H1 (base)
filas = []
yb, pb, _ = MUESTRAS["BRACOL"]
for b in ("RoCoLe", "Huila"):
    y, P, _ = MUESTRAS[b]
    variantes = {
        "oficial (otra afección = error)": (lambda yy, pp: f1rs(yy, pp)),
        "otra afección contada como 'no roya' (= sana)": (lambda yy, pp: f1rs(yy, pp.where(pp == "roya", "sana"))),
        "excluyendo hojas predichas como otra afección": (lambda yy, pp: f1rs(yy[pp.isin(["roya", "sana"])], pp[pp.isin(["roya", "sana"])])),
    }
    for nombre, fun in variantes.items():
        fi, fe = fun(yb, pb["base"]), fun(y, P["base"])
        filas.append({"base": b, "variante": nombre, "f1_interna": fi, "f1_externa": fe, "caida": fi - fe})
    ri, re_ = pred_restringida("base", "BRACOL", yb.index), pred_restringida("base", b, y.index)
    fi, fe = f1rs(yb, ri), f1rs(y, re_)
    filas.append({"base": b, "variante": "argmax restringido a roya/sana", "f1_interna": fi, "f1_externa": fe, "caida": fi - fe})
    filas.append({"base": b, "variante": "frente a la referencia por bloques (0,856)", "f1_interna": 0.856,
                  "f1_externa": f1rs(y, P["base"]), "caida": 0.856 - f1rs(y, P["base"])})
rob = pd.DataFrame(filas)
rob.round(3).to_csv(os.path.join(AP, "exploratorio_1_robustez_H1.csv"), index=False)

# ------------------------------------------------------------------ 2. Δ interna y Δ externa por contraste
CONTR = {"S1": ("S1", "base"), "S2": ("S2", "base"), "S3": ("S3", "S2"), "S4": ("S4", "base"),
         "S4 vs E1 [EXPL]": ("S4", "E1"), "E1 vs base [EXPL]": ("E1", "base")}
filas = []
for nombre, (a, bm) in CONTR.items():
    di = np.array([f1rs(yb.iloc[i], pb[a].iloc[i]) - f1rs(yb.iloc[i], pb[bm].iloc[i]) for i in IDX["BRACOL"]])
    for b in ("RoCoLe", "Huila"):
        y, P, _ = MUESTRAS[b]
        if a not in P.columns or bm not in P.columns:
            continue
        de = np.array([f1rs(y.iloc[i], P[a].iloc[i]) - f1rs(y.iloc[i], P[bm].iloc[i]) for i in IDX[b]])
        filas.append({"contraste": nombre, "A": a, "B": bm, "base": b,
                      "dif_interna_A_menos_B": f1rs(yb, pb[a]) - f1rs(yb, pb[bm]), "ic_interna": ic(di),
                      "dif_externa_A_menos_B": f1rs(y, P[a]) - f1rs(y, P[bm]), "ic_externa": ic(de)})
dif = pd.DataFrame(filas)
dif.round(3).to_csv(os.path.join(AP, "exploratorio_2_interna_vs_externa.csv"), index=False)

# ------------------------------------------------------------------ 3. tipos de error externos
filas = []
for b in ("BRACOL", "RoCoLe", "Huila"):
    y, P, _ = MUESTRAS[b]
    nR, nS = int((y == "roya").sum()), int((y == "sana").sum())
    for m in P.columns:
        p = P[m]
        filas.append({"muestra": b, "modelo": m, "n_roya": nR, "n_sana": nS,
                      "roya_bien": int(((y == "roya") & (p == "roya")).sum()),
                      "roya_a_sana": int(((y == "roya") & (p == "sana")).sum()),
                      "roya_a_otra": int(((y == "roya") & ~p.isin(["roya", "sana"])).sum()),
                      "sana_bien": int(((y == "sana") & (p == "sana")).sum()),
                      "sana_a_roya": int(((y == "sana") & (p == "roya")).sum()),
                      "sana_a_otra": int(((y == "sana") & ~p.isin(["roya", "sana"])).sum())})
err = pd.DataFrame(filas)
err.to_csv(os.path.join(AP, "exploratorio_3_tipos_de_error.csv"), index=False)

# ------------------------------------------------------------------ 4. recall de roya por severidad
filas = []
for b, y, P, nivel in (("RoCoLe envés", rocE["tarea"], pred["rocole"].loc[rocE.index], rocE["nivel"]),
                       ("BRACOL interna", yb, pb, interna.loc[yb.index, "severity"])):
    for nv in sorted(nivel[y == "roya"].dropna().unique()):
        msk = (y == "roya") & (nivel == nv)
        fila = {"muestra": b, "nivel": int(nv), "n": int(msk.sum())}
        fila.update({m: round(float((P.loc[msk, m] == "roya").mean()), 3) for m in P.columns})
        filas.append(fila)
sevr = pd.DataFrame(filas)
sevr.to_csv(os.path.join(AP, "exploratorio_4_recall_por_severidad.csv"), index=False)

# ------------------------------------------------------------------ 5. control de reescalado y recompresión
d0 = np.load(os.path.join(PR, "imagenes_224", "bracol.npz"), allow_pickle=True)
pos = {i: k for k, i in enumerate(d0["ids"])}
from caracteristicas_comunes import mascara_interior  # noqa: E402


def halo(X, M):
    oscuro = rgb2hsv(X.astype(np.float32) / 255)[..., 2] < 0.25
    mi = mascara_interior(M); anillo = M & ~mi
    return float(oscuro[anillo].mean()), float(oscuro[mi].mean())


filas, s4c = [], {}
ids_p = pred["bracol_prueba"].index.to_numpy()
h0 = np.array([halo(d0["X_hoja"][pos[i]], d0["M_hoja"][pos[i]]) for i in ids_p])
filas.append({"version": "original", "oscuro_anillo_mediana": float(np.median(h0[:, 0])), "oscuro_interior_mediana": float(np.median(h0[:, 1]))})
for nivel in ("mediana", "p10"):
    d = np.load(os.path.join(PR, "imagenes_224", f"bracol_prueba_res_{nivel}.npz"), allow_pickle=True)
    h = np.array([halo(x, m) for x, m in zip(d["X_hoja"], d["M_hoja"])])
    filas.append({"version": f"control {nivel}", "oscuro_anillo_mediana": float(np.median(h[:, 0])), "oscuro_interior_mediana": float(np.median(h[:, 1]))})
    Xi = pd.DataFrame([r1_interior(x, mk) for x, mk in zip(d["X_hoja"], d["M_interior"])], index=d["ids"])
    ps4 = pd.Series(np.array(mods["S4"]["clases"])[mods["S4"]["modelo"].predict(Xi.to_numpy(float))], index=d["ids"])
    s4c[nivel] = f1rs(interna.loc[d["ids"], "clase"], ps4)
    pc = pred[f"bracol_prueba_res_{nivel}"]["base"]
    yy = interna.loc[pc.index, "clase"]
    filas[-1].update({"S4_f1rs": s4c[nivel], "base_roya_a_cercospora": int(((yy == "roya") & (pc == "cercospora")).sum()),
                      "base_roya_a_minador": int(((yy == "roya") & (pc == "minador")).sum()),
                      "base_roya_a_sana": int(((yy == "roya") & (pc == "sana")).sum())})
filas[0].update({"S4_f1rs": f1rs(yb, pb["S4"]), "base_roya_a_cercospora": int(((yb == "roya") & (pb["base"] == "cercospora")).sum()),
                 "base_roya_a_minador": int(((yb == "roya") & (pb["base"] == "minador")).sum()),
                 "base_roya_a_sana": int(((yb == "roya") & (pb["base"] == "sana")).sum())})
ctl = pd.DataFrame(filas)
ctl.round(3).to_csv(os.path.join(AP, "exploratorio_5_control_reescalado.csv"), index=False)

print("=== EXPLORATORIOS (posteriores a la apertura) ===\n\n1. Robustez de H1 (base)")
print(rob.round(3).to_string(index=False))
print("\n2. Diferencias A − B en F1 roya vs sana: interna y externa (IC 95 %, bootstrap por unidad)")
print(dif.round(3).to_string(index=False))
print("\n3. Tipos de error (conteos)")
print(err.to_string(index=False))
print("\n4. Recall de roya por nivel de severidad")
print(sevr.to_string(index=False))
print("\n5. Control de reescalado y recompresión")
print(ctl.round(3).to_string(index=False))

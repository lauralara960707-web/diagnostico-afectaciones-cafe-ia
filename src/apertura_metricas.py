# -*- coding: utf-8 -*-
"""Apertura, paso 2 (plan v2.1 §12.4): une las etiquetas y calcula TODO de una vez, según el plan de análisis v2.1.
Requiere las predicciones de apertura_predicciones.py (verifica sus huellas). Ejecutar una sola vez.
Uso: python -I .trabajo\\scripts\\apertura_metricas.py
Salidas en datos/procesados/apertura/: resultados_*.csv, resumen.json; el informe se imprime.
"""
import hashlib
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

sys.stdout.reconfigure(encoding="utf-8")
PR = os.path.join("datos", "procesados")
AP = os.path.join(PR, "apertura")
B, SEMILLA = 10_000, 20261110
CLASES = sorted(["sana", "minador", "roya", "phoma", "cercospora"])
PUBLICADO_ROCOLE = {"sana": 791, "arañita": 167, "roya_1": 344, "roya_2": 166, "roya_3": 62, "roya_4": 30}
REF_BLOQUES_BASE = 0.856   # §5: base, roya vs sana, CV por bloques de 100 id
CONTRASTES = {"S1": ("S1", "base"), "S2": ("S2", "base"), "S3": ("S3", "S2"), "S4": ("S4", "base")}
rng = np.random.default_rng(SEMILLA)

# ------------------------------------------------------------------ predicciones (con verificación de huellas)
huellas = json.load(open(os.path.join(AP, "huellas_predicciones.json"), encoding="utf-8"))
pred = {}
for m, h in huellas.items():
    ruta = os.path.join(AP, f"pred_{m}.csv")
    assert hashlib.sha256(open(ruta, "rb").read()).hexdigest() == h["sha256"], f"predicciones alteradas: {m}"
    pred[m] = pd.read_csv(ruta, index_col="id")
    assert pred[m].notna().all().all(), f"predicciones faltantes en {m}"
FILAS = {"bracol_prueba": 254, "rocole": 1493, "huila": 1120, "bracol_prueba_res_mediana": 254, "bracol_prueba_res_p10": 254}
assert {k: len(v) for k, v in pred.items()} == FILAS, {k: len(v) for k, v in pred.items()}
assert set(pred["bracol_prueba"].columns) == {"base", "S1", "S2", "S3", "S4", "E1", "E2"}
PAPEL = {"base": "principal", "S1": "secundario", "S2": "secundario", "S3": "secundario", "S4": "secundario",
         "E1": "exploratorio", "E2": "exploratorio"}

# ------------------------------------------------------------------ etiquetas
# BRACOL prueba interna
part = pd.read_csv(os.path.join(PR, "particion", "particion_bracol.csv"))
eti = pd.read_csv(os.path.join("datos", "data_original", "coffee-datasets", "leaf", "dataset.csv"))[["id", "severity"]]
interna = part[part["particion"] == "prueba"].merge(eti, on="id").set_index("id")
interna["unidad"] = np.where(interna["grupo_dup"].notna(), interna["grupo_dup"], "h" + interna.index.astype(str))
interna["tarea"] = interna["clase"]

# RoCoLe
FOT = os.path.join("datos", "data_original", "rocole", "Photos")
locales = sorted(f for f in os.listdir(FOT) if f.lower().endswith(".jpg"))
js = json.load(open(os.path.join("datos", "data_original", "rocole", "Annotations", "RoCoLE-json.json"), encoding="utf-8"))


normaliza = lambda s: re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")


def clase_rocole(s):
    """Patrones exactos (verificador, 20-nov): lo que no calce se marca y detiene el script antes de calcular métricas."""
    n = normaliza(s)
    if n == "healthy":
        return "sana", None
    m = re.fullmatch(r"(leaf_)?rust(_level)?_?([1-4])", n)
    if m:
        return "roya", int(m.group(3))
    if re.fullmatch(r"(red_)?spider_mite", n):
        return "arañita", None
    return "otra:" + n, None


lab = {}
for r in js:
    n = [f for f in locales if str(r["External ID"]).endswith(f) or f.endswith(str(r["External ID"]))]
    assert len(n) == 1, r["External ID"]
    c, nv = clase_rocole(r["Label"].get("classification"))
    estado = normaliza(r["Label"]["Leaf"][0].get("state", "")) if r["Label"].get("Leaf") else ""
    lab[n[0]] = {"tarea": c, "nivel": nv, "estado": estado}
assert len(lab) == len(locales)
todas = pd.DataFrame.from_dict(lab, orient="index")
no_reconocidas = sorted({t for t in todas["tarea"] if t.startswith("otra:")})
if no_reconocidas:   # se detiene ANTES de calcular métricas; solo muestra los textos de categoría, no resultados
    raise SystemExit(f"Etiquetas de RoCoLe no reconocidas (corregir el lector y declararlo): {no_reconocidas}")
assert todas.loc[todas["tarea"] == "roya", "nivel"].isin([1, 2, 3, 4]).all()
conteo = todas.apply(lambda r: f"roya_{int(r['nivel'])}" if r["tarea"] == "roya" else r["tarea"], axis=1).value_counts().to_dict()
dif_publicado = {k: int(conteo.get(k, 0)) - v for k, v in PUBLICADO_ROCOLE.items()}
discord = int((((todas["tarea"] == "sana") & (todas["estado"] != "healthy")) |
               ((todas["tarea"] != "sana") & (todas["estado"] == "healthy"))).sum())
meta = pd.read_csv(os.path.join(PR, "imagenes_224", "rocole_meta.csv"))
sha = {f: hashlib.sha256(open(os.path.join(FOT, f), "rb").read()).hexdigest() for f in locales}
grupo_sha = {}
for f in locales:
    grupo_sha.setdefault(sha[f], []).append(f)
filas = []
for _, r in meta[meta["ok"]].iterrows():
    copias = grupo_sha[r["sha256"]]
    tareas = {lab[f]["tarea"] for f in copias}
    niveles = {lab[f]["nivel"] for f in copias}
    filas.append({"id": r["id"], "archivo": r["archivo"], "cara": r["cara"], "unidad": r["unidad"],
                  "tarea": lab[r["archivo"]]["tarea"], "nivel": lab[r["archivo"]]["nivel"],
                  "excluir_dup": len(tareas) > 1, "sin_severidad": len(tareas) == 1 and len(niveles) > 1})
roc = pd.DataFrame(filas).set_index("id")
roc_inc = roc[~roc["excluir_dup"] & roc["tarea"].isin(["roya", "sana"])]
roc_E, roc_H = roc_inc[roc_inc["cara"] == "E"], roc_inc[roc_inc["cara"] == "H"]

# Huila
mapa = pd.read_csv(os.path.join(PR, "imagenes_224", "huila_mapa.csv")).set_index("id")
hu = mapa.loc[pred["huila"].index].copy()
hu["carpeta"] = hu["ruta"].str.split(r"[\\/]").str[0]
hu["tarea"] = hu["carpeta"].map({"Rust": "roya", "NoRust": "sana"})
hu["numero"] = hu["ruta"].str.extract(r"(\d+)\.JPG$", flags=re.I)[0].astype(int)
assert hu["tarea"].notna().all()

# ------------------------------------------------------------------ bootstrap por pesos
def pesos(unidades, estratos=None):
    """Matriz B x n de pesos (veces que entra cada hoja) remuestreando unidades, opcionalmente dentro de estratos."""
    unidades = np.asarray(unidades)
    est = np.zeros(len(unidades), int) if estratos is None else pd.factorize(np.asarray(estratos))[0]
    W = np.zeros((B, len(unidades)), np.float32)
    for e in np.unique(est):
        idx = np.where(est == e)[0]
        uni, inv = np.unique(unidades[idx], return_inverse=True)
        sorteo = rng.integers(0, len(uni), size=(B, len(uni)))
        cnt = np.zeros((B, len(uni)), np.float32)
        np.add.at(cnt, (np.repeat(np.arange(B), len(uni)), sorteo.ravel()), 1)
        W[:, idx] = cnt[:, inv]
    return W


def rs(y, p, w=None):
    """F1-macro roya vs sana (otra predicción = error), recall de roya y de sana, falsas alarmas. w: (n,) o (B, n)."""
    y, p = np.asarray(y), np.asarray(p)
    w = np.ones(len(y)) if w is None else w
    s = lambda m: (w * m).sum(axis=-1)
    yR, yS, pR, pS = y == "roya", y == "sana", p == "roya", p == "sana"
    tpR, fpR, fnR = s(yR & pR), s(yS & pR), s(yR & ~pR)
    tpS, fpS, fnS = s(yS & pS), s(yR & pS), s(yS & ~pS)
    f1 = lambda tp, fp, fn: np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12), 0.0)
    return {"f1": (f1(tpR, fpR, fnR) + f1(tpS, fpS, fnS)) / 2, "recall_roya": tpR / np.maximum(tpR + fnR, 1e-12),
            "recall_sana": tpS / np.maximum(tpS + fnS, 1e-12), "falsa_alarma": fpR / np.maximum(s(yS), 1e-12)}


ic = lambda x: (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))
p_uni = lambda d: float((1 + (d <= 0).sum()) / (B + 1))
p_bi = lambda d: float(min(1.0, 2 * min((1 + (d <= 0).sum()) / (B + 1), (1 + (d >= 0).sum()) / (B + 1))))


def holm(ps, alfa=0.05):
    orden = sorted(ps, key=ps.get)
    rech, seguir = {}, True
    for i, k in enumerate(orden):
        umbral = alfa / (len(ps) - i)
        seguir = seguir and ps[k] <= umbral
        rech[k] = {"p": ps[k], "umbral_holm": umbral, "rechaza": bool(seguir)}
    return rech


# muestras: (etiquetas, predicciones) solo hojas roya/sana para la tarea de la caída
yi = interna.loc[pred["bracol_prueba"].index, "tarea"]
Wi = pesos(interna.loc[yi.index, "unidad"])
ext = {"RoCoLe": (roc_E["tarea"], pred["rocole"].loc[roc_E.index], {"principal": pesos(roc_E["unidad"])})}
pi = pred["huila"].loc[hu.index]
ext["Huila"] = (hu["tarea"], pi, {"hoja": pesos(hu.index, hu["carpeta"]),
                                  "bloque10": pesos(hu["carpeta"] + "_" + (hu["numero"] // 100).astype(str), hu["carpeta"]),
                                  "bloque25": pesos(hu["carpeta"] + "_" + (hu["numero"] // 250).astype(str), hu["carpeta"])})
modelos_int = list(pred["bracol_prueba"].columns)

# ------------------------------------------------------------------ puntos, caídas e intervalos
puntos, boot_int, boot_ext = [], {}, {}
for m in modelos_int:
    boot_int[m] = rs(yi, pred["bracol_prueba"].loc[yi.index, m], Wi)
    for b, (y, P, esquemas) in ext.items():
        if m not in P.columns:
            continue
        pt_i, pt_e = rs(yi, pred["bracol_prueba"].loc[yi.index, m]), rs(y, P[m])
        for esq, W in esquemas.items():
            boot_ext[(b, esq, m)] = rs(y, P[m], W)
        esq0 = next(iter(esquemas))
        caida = boot_int[m]["f1"] - boot_ext[(b, esq0, m)]["f1"]
        puntos.append({"base": b, "modelo": m, "papel": PAPEL[m], "f1_interna": float(pt_i["f1"]), "f1_externa": float(pt_e["f1"]),
                       "caida": float(pt_i["f1"] - pt_e["f1"]),
                       "caida_relativa": float((pt_i["f1"] - pt_e["f1"]) / pt_i["f1"]) if pt_i["f1"] > 0 else np.nan, "caida_ic_inf": ic(caida)[0], "caida_ic_sup": ic(caida)[1],
                       "recall_roya_int": float(pt_i["recall_roya"]), "recall_roya_ext": float(pt_e["recall_roya"]),
                       "recall_sana_int": float(pt_i["recall_sana"]), "recall_sana_ext": float(pt_e["recall_sana"]),
                       "n_roya_ext": int((y == "roya").sum()), "n_sana_ext": int((y == "sana").sum()),
                       "ext_predichas_otras_clases": int((~P[m].isin(["roya", "sana"])).sum())})
puntos = pd.DataFrame(puntos)

# H1 (confirmatoria): base, p unilateral, Holm m = 2; en Huila decide el esquema con p mayor
h1_p, h1_det = {}, []
for b, (_, _, esquemas) in ext.items():
    ps = {esq: p_uni(boot_int["base"]["f1"] - boot_ext[(b, esq, "base")]["f1"]) for esq in esquemas}
    h1_p[b] = max(ps.values())
    for esq, pv in ps.items():
        d = boot_int["base"]["f1"] - boot_ext[(b, esq, "base")]["f1"]
        h1_det.append({"base": b, "esquema": esq, "p_unilateral": pv, "ic95_inf": ic(d)[0], "ic95_sup": ic(d)[1],
                       "ic90_inf": float(np.percentile(d, 5))})
h1 = holm(h1_p)

# Secundarias S1–S4 (bilaterales), Holm m = 7 (o 5 sin S4)
sec_p, sec_det = {}, []
for nombre, (a, bm) in CONTRASTES.items():
    for b, (_, P, esquemas) in ext.items():
        if a not in P.columns or bm not in P.columns or a not in modelos_int:
            continue
        ps = {}
        for esq in esquemas:
            d = (boot_int[a]["f1"] - boot_ext[(b, esq, a)]["f1"]) - (boot_int[bm]["f1"] - boot_ext[(b, esq, bm)]["f1"])
            ps[esq] = p_bi(d)
            pa_i, pa_e = rs(yi, pred["bracol_prueba"].loc[yi.index, a]), rs(ext[b][0], P[a])
            pb_i, pb_e = rs(yi, pred["bracol_prueba"].loc[yi.index, bm]), rs(ext[b][0], P[bm])
            sec_det.append({"contraste": nombre, "A": a, "B": bm, "base": b, "esquema": esq,
                            "delta": float((pa_i["f1"] - pa_e["f1"]) - (pb_i["f1"] - pb_e["f1"])),
                            "delta_mediana_bootstrap": float(np.median(d)), "ic95_inf": ic(d)[0], "ic95_sup": ic(d)[1], "p_bilateral": ps[esq]})
        sec_p[f"{nombre}|{b}"] = max(ps.values())
assert len(sec_p) == 7, f"la familia secundaria debía tener m = 7: {sorted(sec_p)}"
sec = holm(sec_p)

# ------------------------------------------------------------------ descriptivos predefinidos
desc = {}
# prevalencia: F1 externo reponderado a la prevalencia interna
pi_int = float((yi[yi.isin(["roya", "sana"])] == "roya").mean())   # roya/(roya+sana)
rep = []
for b, (y, P, _) in ext.items():
    pe = float((y == "roya").mean())
    w = np.where(y == "roya", pi_int / pe, (1 - pi_int) / (1 - pe))
    for m in P.columns:
        rep.append({"base": b, "modelo": m, "prevalencia_roya_ext": pe, "f1_reponderado": float(rs(y, P[m], w)["f1"])})
desc["prevalencia_interna"] = pi_int
# interna: roya de severidad muy baja frente a sana
m_sev = (interna.loc[yi.index, "tarea"] == "sana") | ((interna.loc[yi.index, "tarea"] == "roya") & (interna.loc[yi.index, "severity"] == 1))
sev1 = {m: float(rs(yi[m_sev], pred["bracol_prueba"].loc[yi.index, m][m_sev])["f1"]) for m in modelos_int}
sev1_recall = {m: float(rs(yi[m_sev], pred["bracol_prueba"].loc[yi.index, m][m_sev])["recall_roya"]) for m in modelos_int}
# RoCoLe haz
haz = {m: float(rs(roc_H["tarea"], pred["rocole"].loc[roc_H.index, m])["f1"]) for m in pred["rocole"].columns}
# interna, 5 clases
yt = interna.loc[pred["bracol_prueba"].index, "clase"]
cinco = []
for m in modelos_int:
    p = pred["bracol_prueba"][m]
    fila = {"modelo": m, "f1_macro_5": float(f1_score(yt, p, labels=CLASES, average="macro", zero_division=0))}
    fila.update({f"f1_{c}": float(f1_score(yt == c, p == c, zero_division=0)) for c in CLASES})
    fila.update({f"recall_{c}": float(((yt == c) & (p == c)).sum() / max((yt == c).sum(), 1)) for c in CLASES})
    fila["papel"] = PAPEL[m]
    cinco.append(fila)
    pd.DataFrame(confusion_matrix(yt, p, labels=CLASES), index=CLASES, columns=CLASES).to_csv(os.path.join(AP, f"confusion_interna_{m}.csv"))
# R-8: costo de los falsos negativos (modelo base)
r8 = []
muestras_r8 = {"BRACOL interna": (yi, pred["bracol_prueba"].loc[yi.index, "base"], Wi),
               "BRACOL interna, roya sev. 1 vs sana": (yi.where(m_sev | (yi != "roya"), "otra_sev"),
                                                       pred["bracol_prueba"].loc[yi.index, "base"], Wi)}
muestras_r8.update({b: (y, P["base"], esquemas[next(iter(esquemas))]) for b, (y, P, esquemas) in ext.items()})
for b, (y, p, W) in muestras_r8.items():
    pt, bt = rs(y, p), rs(y, p, W)
    r, f = float(pt["recall_roya"]), float(pt["falsa_alarma"])
    pstar = lambda r, f: np.where((r - f) > 0, (0.05 - f) / np.maximum(r - f, 1e-12), np.nan)
    ps_b = pstar(bt["recall_roya"], bt["falsa_alarma"])
    caso = "dispara siempre (f ≥ 0,05)" if f >= 0.05 else ("no discrimina (r ≤ f)" if r <= f else
                                                            ("nunca cruza (p* > 1)" if (0.05 - f) / (r - f) > 1 else "normal"))
    r8.append({"muestra": b, "recall_roya": r, "no_detecta_de_100": 100 * (1 - r), "falsa_alarma": f,
               "incidencia_estimada_si_real_5pct": r * 0.05 + f * 0.95,
               "p_estrella": float((0.05 - f) / (r - f)) if r > f else np.nan, "caso": caso,
               "p_estrella_ic": ic(ps_b[np.isfinite(ps_b)]) if np.isfinite(ps_b).any() else (np.nan, np.nan),
               "replicas_no_discrimina": float((bt["recall_roya"] <= bt["falsa_alarma"]).mean()),
               "replicas_dispara_siempre": float((bt["falsa_alarma"] >= 0.05).mean()),
               "replicas_nunca_cruza": float((np.nan_to_num(ps_b, nan=0) > 1).mean())})
f_no_roya = float(((interna.loc[pred["bracol_prueba"].index, "clase"] != "roya") & (pred["bracol_prueba"]["base"] == "roya")).sum()
                  / (interna.loc[pred["bracol_prueba"].index, "clase"] != "roya").sum())
# control de resolución
res = []
for nivel in ("mediana", "p10"):
    k = f"bracol_prueba_res_{nivel}"
    for m in pred[k].columns:
        yy = interna.loc[pred[k].index]
        msk = yy["tarea"].isin(["roya", "sana"])
        res.append({"nivel": nivel, "modelo": m, "f1_rs": float(rs(yy["tarea"][msk], pred[k][m][msk])["f1"]),
                    "f1_rs_original": float(rs(yi, pred["bracol_prueba"].loc[yi.index, m])["f1"]),
                    "f1_macro_5": float(f1_score(yy["clase"], pred[k][m], labels=CLASES, average="macro", zero_division=0))})

# ------------------------------------------------------------------ guardar
puntos.to_csv(os.path.join(AP, "resultados_caidas.csv"), index=False)
pd.DataFrame(h1_det).to_csv(os.path.join(AP, "resultados_H1.csv"), index=False)
pd.DataFrame(sec_det).to_csv(os.path.join(AP, "resultados_secundarias.csv"), index=False)
pd.DataFrame(rep).to_csv(os.path.join(AP, "resultados_prevalencia.csv"), index=False)
pd.DataFrame(cinco).to_csv(os.path.join(AP, "resultados_interna_5clases.csv"), index=False)
pd.DataFrame(r8).to_csv(os.path.join(AP, "resultados_R8.csv"), index=False)
pd.DataFrame(res).to_csv(os.path.join(AP, "resultados_resolucion.csv"), index=False)
resumen = {"H1": h1, "secundarias_holm": sec, "m_familia": len(sec_p), "rocole": {
    "conteos_todas_las_fotos": conteo, "publicado": PUBLICADO_ROCOLE, "discordancias_estado": discord,
    "unicas": int(len(roc)), "excluidas_por_duplicado_discordante": int(roc["excluir_dup"].sum()),
    "sin_severidad_por_nivel_discordante": int(roc["sin_severidad"].sum()),
    "envés_roya": int((roc_E["tarea"] == "roya").sum()), "envés_sana": int((roc_E["tarea"] == "sana").sum()),
    "unidades_envés": int(roc_E["unidad"].nunique()),
    "mayor_unidad_envés_plantas": int(meta[meta["ok"] & (meta["cara"] == "E")].groupby("unidad")["planta"].nunique().max()),
    "diferencia_frente_a_publicado": dif_publicado},
    "prevalencia_interna_roya_sobre_roya_y_sana": pi_int, "papel_modelos": PAPEL, "sev1_vs_sana_recall_roya": sev1_recall,
    "huila": {"roya": int((hu["tarea"] == "roya").sum()), "sana": int((hu["tarea"] == "sana").sum())},
    "interna": {"n": int(len(yt)), "roya": int((yi == "roya").sum()), "sana": int((yi == "sana").sum())},
    "sev1_vs_sana_f1": sev1, "rocole_haz_f1": haz, "referencia_bloques_base": REF_BLOQUES_BASE,
    "caida_base_vs_referencia_bloques": {b: REF_BLOQUES_BASE - float(puntos.query("base == @b and modelo == 'base'")["f1_externa"].iloc[0])
                                         for b in ext},
    "falsa_alarma_base_todas_no_roya_interna": f_no_roya}
json.dump(resumen, open(os.path.join(AP, "resumen.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print("=== Poblaciones ===")
print(json.dumps({k: resumen[k] for k in ("interna", "rocole", "huila")}, ensure_ascii=False, indent=1, default=str))
print("\n=== Caídas (F1 roya vs sana; interna − externa) ===")
print(puntos.round(3).to_string(index=False))
print("\n=== H1 (base; p unilateral; Holm m = 2) ===")
print(pd.DataFrame(h1_det).round(4).to_string(index=False)); print(json.dumps(h1, indent=1))
print("\n=== Secundarias (bilaterales; Holm m = %d) ===" % len(sec_p))
print(pd.DataFrame(sec_det).round(4).to_string(index=False)); print(json.dumps(sec, indent=1))
print("\n=== Descriptivos ===")
print(pd.DataFrame(rep).round(3).to_string(index=False))
print("Roya muy baja vs sana (interna):", {k: round(v, 3) for k, v in sev1.items()})
print("RoCoLe haz:", {k: round(v, 3) for k, v in haz.items()})
print(pd.DataFrame(cinco).round(3).to_string(index=False))
print(pd.DataFrame(r8).round(3).to_string(index=False))
print(pd.DataFrame(res).round(3).to_string(index=False))

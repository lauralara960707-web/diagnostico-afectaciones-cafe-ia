# -*- coding: utf-8 -*-
"""Crea y ejecuta el notebook narrado del proyecto (notebooks/proyecto_cafe_bracol.ipynb).
El notebook LEE resultados ya guardados en datos/procesados/ y figuras de segunda_entrega/figuras/: no reentrena nada
y nunca abre la partición de prueba ni RoCoLe/Huila.
Uso (desde la raíz del proyecto): python -I .trabajo\\scripts\\crear_notebook.py
"""
import os

import nbformat
from nbclient import NotebookClient

SALIDA = os.path.join("notebooks", "proyecto_cafe_bracol.ipynb")
celdas = []
md = lambda t: celdas.append(nbformat.v4.new_markdown_cell(t.strip("\n")))
code = lambda t: celdas.append(nbformat.v4.new_code_cell(t.strip("\n")))

md(r"""
# Diagnóstico de afecciones en hojas de café — datos, exploración y modelos de referencia

**Proyecto de Inteligencia Artificial I · Maestría en IA Aplicada · Universidad Icesi**
Laura Lara, Juliana Alarcón, Leslie Pérez y Aldo Patiño · noviembre de 2026

## Para qué sirve este notebook

Recorre, en orden y con explicaciones, todo lo que se hizo hasta la entrega 2: verificación de los datos, partición,
exploración, máscara de la hoja, características, modelos de referencia, validación y controles. Es el acompañante del
documento `segunda_entrega/Entrega2_Diagnostico_afecciones_cafe.pdf`.

**Cómo está construido.** El trabajo pesado (búsqueda de hiperparámetros de ~10 horas, extracción con ResNet50, revisión de
duplicados) se hizo con scripts de `.trabajo/scripts/`, que guardaron sus resultados en `datos/procesados/`. Este notebook
**solo lee esos resultados** y los explica, así que corre en segundos. Al final hay un mapa de qué script produce cada
resultado, por si se quiere reproducir algo desde cero.

**Reglas que respeta** (ver `registro_proyecto.md`):
- La **prueba interna de BRACOL está sellada**: este notebook no muestra nada de ella (ni conteos por clase).
- **RoCoLe y Huila** tampoco se abren: se usarán una sola vez, con los modelos congelados.
- La exploración usa **solo el entrenamiento**; de la validación solo se muestran conteos y métricas finales.
- Los códigos **D-xx** remiten al registro de decisiones.
""")

code(r"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display

RAIZ = Path("..").resolve()                       # el notebook vive en notebooks/
PROC = RAIZ / "datos" / "procesados"
FIG = RAIZ / "segunda_entrega" / "figuras"
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 30)

def figura(nombre, ancho=850):
    display(Image(filename=str(FIG / nombre), width=ancho))

print("Raíz del proyecto:", RAIZ)
""")

md(r"""
---
## 1. Datos: selección y viabilidad (OE1)

| Base | Contenido | Papel |
|---|---|---|
| **BRACOL** (Brasil, arábica) | 1.747 fotos de hojas arrancadas sobre fondo blanco, 2048 × 1024 px; 5 clases y severidad | Entrenamiento, validación y prueba interna |
| **RoCoLe** (Ecuador, robusta) | 1.560 fotos de hojas en campo, fondo vegetal; polígono de la hoja | Prueba externa principal (roya y sana) |
| **Huila** (Colombia) | 1.121 recortes RGB con el fondo en cero; roya / sana | Segunda prueba externa |

**Verificación.** Los archivos de BRACOL y RoCoLe se compararon con los hashes sha256 publicados. Sorpresa: el zip de
BRACOL en Mendeley coincide con su hash **pero está truncado** (faltan 346 fotos); se usó la copia completa de los autores
en Google Drive, verificada byte a byte contra lo que sí traía el zip. En Huila (sin hash publicado) se registró uno propio
y se excluyó una foto dañada.
""")

code(r"""
eti = pd.read_csv(RAIZ / "datos" / "data_original" / "coffee-datasets" / "leaf" / "dataset.csv")
print("Fotos en dataset.csv:", len(eti))
print("Hojas 'indeterminadas' (código 5), excluidas (D-26):", int((eti["predominant_stress"] == 5).sum()))
print("Población del proyecto:", int((eti["predominant_stress"] != 5).sum()), "hojas en 5 clases")
""")

md(r"""
### Duplicados (D-27 a D-30)

Una foto repetida en entrenamiento y prueba infla el resultado. Se buscaron con un embudo: huella exacta (sha256), huella
perceptual (pHash, 8 orientaciones), una huella más fina sobre la hoja recortada y revisión visual sin etiquetas, apoyada en
puntos característicos coincidentes (ORB + RANSAC). Se revisaron 535 pares. Resultado: **6 grupos de la misma hoja**.
""")

code(r"""
dup = pd.read_csv(PROC / "duplicados" / "grupos_bracol.csv")
display(dup)
""")

md(r"""
### Partición (D-31)

70/15/15 estratificada por clase, con cada grupo de duplicados siempre en la misma parte. La huella sha256 del archivo de
partición permite comprobar que nadie la alteró.
""")

code(r"""
ruta_part = PROC / "particion" / "particion_bracol.csv"
huella = hashlib.sha256(ruta_part.read_bytes()).hexdigest()
assert huella == "9b701813004a488445dd3c47f627c8e9bbe35e01e9830dd27d60f3bf3c647ce5", "¡La partición cambió!"
part = pd.read_csv(ruta_part)
print("Huella de la partición: OK")
print(part["particion"].value_counts().rename("hojas").to_string())

# ningún grupo de duplicados cruza partes (se revisa sin mirar clases de la prueba)
cruces = part.dropna(subset=["grupo_dup"]).groupby("grupo_dup")["particion"].nunique()
print("Grupos de duplicados que cruzan partes:", int((cruces > 1).sum()))

ent = part[part["particion"] == "entrenamiento"].merge(eti, on="id")
val = part[part["particion"] == "validacion"]
CLASES = ["roya", "minador", "phoma", "sana", "cercospora"]
display(pd.DataFrame({"entrenamiento": ent["clase"].value_counts(), "validación": val["clase"].value_counts()}).loc[CLASES])
""")

md(r"""
---
## 2. Análisis exploratorio (solo entrenamiento)

### 2.1 Clases y severidad

La clase más frecuente (roya) es 3,6 veces la menos frecuente (cercospora): por eso la métrica principal es el **F1-macro** y
los clasificadores usan pesos de clase balanceados. La mayoría de las hojas enfermas tiene severidad **muy baja** (nivel 1).
""")

code(r"""
sev = pd.crosstab(ent["clase"], ent["severity"], normalize="index").loc[CLASES]
sev.columns = [f"nivel {c}" for c in sev.columns]
display((100 * sev).round(0).astype(int).astype(str) + " %")
figura("f01_clases.png", 650)
figura("f02_ejemplos.png")
""")

md(r"""
### 2.2 Un atajo: las fotos se tomaron por tandas

El número de la foto sigue el orden de captura, y **la clase cambia con él**: hay tandas casi de una sola afección (por
ejemplo, las hojas 300–399 son todas Phoma). Cada tanda puede tener su propia luz y papel de fondo.
""")

code(r"""
figura("f03_atajo_sesion.png")
met = pd.read_csv(PROC / "eda" / "metricas_entrenamiento.csv")
display(met.groupby("clase")[["fondo_brillo", "frac_hoja"]].mean().loc[CLASES].round(3)
        .rename(columns={"fondo_brillo": "brillo del fondo", "frac_hoja": "fracción de la foto que es hoja"}))
""")

md(r"""
**Prueba del atajo.** Un bosque aleatorio que solo recibe condiciones de captura (color y brillo del fondo, fracción de hoja,
peso del archivo), sin mirar la lesión, ya predice la clase muy por encima del azar.
""")

code(r"""
atajos = pd.read_csv(PROC / "eda" / "prueba_atajos.csv").set_index("variables")
nombres = {"captura": "solo condiciones de captura", "id": "solo el número de la foto",
           "hoja": "color y textura de la hoja (10 rasgos simples)"}
atajos.index = [nombres.get(x, x) for x in atajos.index]
display(atajos)
""")

md(r"""
### 2.3 La tanda también está en la hoja (D-41)

Quitar el fondo no basta: la luz de la tanda tiñe también la hoja, y la silueta de la hoja también delata la clase.
""")

code(r"""
r2 = pd.read_csv(PROC / "eda" / "senal_sesion_r2_fondo.csv").set_index("rasgo_fondo")
print("R² (validación cruzada agrupada) del color del fondo ORIGINAL, predicho con:")
display(r2.rename(columns={"solo_clase": "solo la clase", "R1_mas_clase": "rasgos de la hoja + clase"}))

bc = pd.read_csv(PROC / "eda" / "senal_sesion_bloque_en_clase.csv").set_index("clase")
print("Dentro de cada clase, ¿los rasgos de la hoja predicen el bloque de 100 fotos?")
display(bc.round(3))
figura("f09_sesion_en_clase.png", 700)

geo = pd.read_csv(PROC / "eda" / "senal_sesion_geometria.csv")
print(f"La silueta (6 medidas de forma) predice la clase con F1-macro {geo['f1_macro_geometria'][0]:.2f} "
      f"(azar {geo['azar'][0]:.2f}); sobre todo Phoma ({geo['f1_phoma'][0]:.2f}).")
""")

md(r"""
### 2.4 Por qué la cercospora será difícil

Muchas hojas de cercospora también tienen roya, casi todas son de severidad muy baja y comparten tandas con la roya.
""")

code(r"""
co = pd.read_csv(PROC / "eda" / "senal_sesion_coaparicion.csv", index_col=0)
print("Fracción de hojas de cada clase predominante que también tiene la afección de la columna:")
display((100 * co).round(0).astype(int).astype(str) + " %")
""")

md(r"""
---
## 3. Preprocesamiento: la hoja sola (D-32, D-35 a D-37)

**Dos condiciones de imagen.** *Solo la hoja* (resultado principal): la hoja segmentada, recortada, con el lado mayor a 224 px
y relleno negro hasta 224 × 224. *Original* (comparación): la foto completa al mismo tamaño.

**Máscara automática.** Hoja = saturación por encima del umbral de Otsu **o** color alejado del fondo de la propia foto;
región más grande; huecos rellenos. Se validó contra **350 máscaras manuales** de los autores (solo del entrenamiento) con un
criterio fijado antes de medir: IoU promedio ≥ 0,95 y al menos 95 % de hojas con IoU ≥ 0,90.
""")

code(r"""
iou = pd.read_csv(PROC / "mascaras" / "validacion_iou_v1_v2_entrenamiento.csv")
resumen = pd.DataFrame({v: {"IoU promedio": iou[f"iou_{v}"].mean(), "% de hojas con IoU ≥ 0,90": 100 * (iou[f"iou_{v}"] >= 0.9).mean(),
                            "IoU mínimo": iou[f"iou_{v}"].min()} for v in ("v1", "v2")}).T.round(3)
resumen.index = ["v1 (solo saturación)", "v2 (adoptada)"]
display(resumen)
figura("f04_mascara.png")
""")

md(r"""
---
## 4. Características (D-38) y su selección

- **R1 — color y textura dentro de la hoja** (81 rasgos, sin forma ni tamaño): estadísticas de color HSV y Lab, histogramas de
  tono y saturación, fracciones de colores de síntoma, textura GLCM y patrones binarios locales (LBP).
- **R2 — ResNet50 preentrenada en ImageNet, congelada**: 2.048 valores por imagen, en las dos condiciones.

**Selección y descarte**, dentro de cada pliegue para no filtrar información: se quitan las de varianza nula y, de cada par
con correlación > 0,95, se conserva la primera en un orden fijo. Quedan 66–68 de 81. Estas son las descartadas:
""")

code(r"""
r1 = pd.read_csv(PROC / "caracteristicas" / "bracol_r1.csv")
print("R1:", r1.shape[1] - 1, "características;", "por familia:", r1.columns[1:].str.split("_").str[0].value_counts().to_dict())
print("R2:", np.load(PROC / "caracteristicas" / "bracol_r2_hoja.npy", mmap_mode="r").shape[1], "características")
desc = pd.read_csv(PROC / "modelos" / "descartes_r1.csv")
display(desc[["caracteristica", "motivo", "pliegues", "redundante_con", "r_max"]])
""")

md(r"""
---
## 5. Modelos de referencia (D-11, D-33, D-34, D-39, D-40)

**Clasificadores:** regresión logística (modelo base), SVM RBF, bosque aleatorio y XGBoost, con pesos de clase balanceados.

**Búsqueda de hiperparámetros**, solo con el entrenamiento: validación cruzada de 5 pliegues agrupada por duplicados;
6 valores de C para la regresión logística y 20 configuraciones aleatorias (sorteadas y congeladas antes de correr) para los
otros tres. **Regla de un error estándar:** si un modelo más simple queda a menos de un error estándar del mejor, se elige
el más simple.
""")

code(r"""
cfg = json.loads((PROC / "modelos" / "configuraciones.json").read_text(encoding="utf-8"))["configuraciones"]
print({k: len(v) for k, v in cfg.items()}, "configuraciones por clasificador")
# medias exactas desde los resultados por pliegue (resumen_cv.csv está redondeado a 4 decimales)
pl = pd.concat([pd.read_csv(PROC / "modelos" / f"cv_{c}.csv") for c in ("R1", "R2_hoja", "R2_orig")])
cv = pl.groupby(["conjunto", "clasificador", "config"])["f1_macro"].agg(["mean", "std"]).reset_index()
cv = cv.loc[cv.groupby(["conjunto", "clasificador"])["mean"].idxmax()].assign(ee=lambda d: d["std"] / np.sqrt(5))
tabla = cv.assign(valor=lambda d: d["mean"].map("{:.3f}".format) + " ± " + d["ee"].map("{:.3f}".format)) \
          .pivot(index="conjunto", columns="clasificador", values="valor")
display(tabla[["regresion_logistica", "svm_rbf", "bosque_aleatorio", "xgboost"]])
sel = json.loads((PROC / "modelos" / "seleccion.json").read_text(encoding="utf-8"))
display(pd.DataFrame(sel["seleccion"]).T[["clasificador", "config", "cv_media", "mejor_bruto", "mejor_bruto_media"]])
print("Modelo base: R1 + regresión logística con", sel["base_config_C"])
figura("f05_cv_modelos.png", 750)
""")

md(r"""
### 5.1 Validación (255 hojas, usada una sola vez por modelo)

Por la regla fijada de antemano (D-12), un modelo supera al base si los intervalos de confianza del 95 % no se cruzan.
""")

code(r"""
v = pd.read_csv(PROC / "modelos" / "validacion.csv").set_index("modelo")
cols = {"f1_macro": "F1-macro", "f1_macro_ic_inf": "IC inf.", "f1_macro_ic_sup": "IC sup.", "exactitud": "exactitud",
        "recall_roya": "recall roya", "recall_roya_muy_baja": "recall roya muy baja", "f1_macro_roya_vs_sana": "F1 roya vs sana",
        "supera_base_D12": "¿supera al base?"}
display(v[list(cols)].rename(columns=cols))   # el CSV guarda 4 decimales; el documento los redondea a 3
figura("f06_validacion.png")
figura("f07_confusion.png", 800)
""")

md(r"""
**Lectura:** los cuatro modelos **empatan**; ninguno supera al base. Por parsimonia, el **modelo principal es el base**
(R1 + regresión logística, D-43). La cercospora es la clase débil en todos (F1 de 0,41 a 0,54 con solo 22 hojas).
""")

md(r"""
---
## 6. Controles y sensibilidad

**Control solo fondo.** Con el fondo original, su color predice la clase (F1-macro ≈ 0,41, azar ≈ 0,20). En la condición
"solo la hoja" el fondo es negro y constante: el control solo confirma que la máscara lo pone en negro.

**Sensibilidad por tandas.** Se repite la validación cruzada formando pliegues por bloques de fotos consecutivas, para
evaluar con tandas no vistas (10 repartos al azar). Es la medida de cuán optimista es la evaluación interna.
""")

code(r"""
fondo = pd.concat([pd.read_csv(PROC / "modelos" / f"cv_fondo_{c}.csv") for c in ("orig", "hoja")])
print("F1-macro del control solo fondo (mejor valor de C):")
print(fondo.groupby(["conjunto", "config"])["f1_macro"].mean().groupby("conjunto").max().round(3).to_string())

s = pd.read_csv(PROC / "eda" / "senal_sesion_bloques_semillas.csv")
tab = s.groupby(["modelo", "bloques"])["f1_macro"].mean().unstack()[["unidad", "25 id", "100 id", "200 id"]]
tab["caída a 100 id"] = tab["unidad"] - tab["100 id"]
display(tab.round(3))
figura("f08_bloques.png", 750)

ac = pd.read_csv(PROC / "eda" / "autocorrelacion_fondo.csv")
print("¿Por qué bloques de 100? Autocorrelación del brillo del fondo (sin la media de clase) según la distancia entre fotos:")
display(ac.set_index("distancia_id").T.round(2))
""")

md(r"""
**Referencia interna para la caída externa** (la tarea que se medirá en RoCoLe y Huila es roya vs sana):
""")

code(r"""
ref = pd.read_csv(PROC / "eda" / "referencia_bloques_rs.csv")
display(ref.groupby(["modelo", "esquema"])[["f1_roya_vs_sana", "recall_roya", "recall_sana"]].mean().unstack().round(3))
""")

md(r"""
### 6.1 Qué usa el modelo (importancia por permutación, R1 + XGBoost)

Las más importantes son colores pardos y rojo-naranja, compatibles con las lesiones. Con características correlacionadas la
importancia se reparte, así que no se interpreta por familia.
""")

code(r"""
imp = pd.read_csv(PROC / "modelos" / "importancia_r1.csv")
display(imp.head(10)[["caracteristica", "caida_media", "caida_desv"]].round(4))
figura("f10_importancia.png", 600)
""")

md(r"""
---
## 7. Hipótesis y próximos pasos (D-42 a D-44)

| | Hipótesis | Modelos |
|---|---|---|
| **H1** (confirmatoria) | El F1 de roya vs sana del modelo base es menor en cada base externa que en la prueba interna | Base |
| S1 | La caída de un clasificador más complejo difiere de la del base | R1 + XGBoost vs base |
| S2 | La caída de las características de una red difiere de la del color y la textura | R2 hoja + RL vs base |
| S3 | Quitar el fondo cambia la caída (solo RoCoLe) | R2 original vs R2 hoja |
| S4 | Un modelo entrenado para resistir el atajo cae distinto | Variante D-42 vs base |

Las secundarias son bilaterales y se corrigen con Holm. **Siguiente:** experimento de control del atajo (D-42), k-means
(objetivo 5), guardar los modelos congelados y abrir las pruebas **una sola vez**.

---
## Mapa de scripts (para reproducir desde cero)

Todos en `.trabajo/scripts/`, ejecutados desde la raíz con `python -I <script>`:

| Paso | Script | Produce |
|---|---|---|
| Verificar descargas | `verificar_descarga.py` | manifiestos con sha256 |
| Duplicados | `duplicados.py`, `duplicados_filtro2.py`, `duplicados_filtro3.py`, `duplicados_orb.py`, `duplicados_dudosos.py` | `duplicados/grupos_bracol.csv` |
| Partición | `particion_bracol.py` | `particion/particion_bracol.csv` |
| Exploración | `eda_metricas.py`, `eda_atajos.py` | `eda/metricas_entrenamiento.csv`, `eda/prueba_atajos.csv` |
| Máscara | `mascara_bracol.py`, `mascara_bracol_v2.py` | `mascaras/validacion_iou_*.csv` |
| Imágenes 224 px | `preparar_bracol.py` | `imagenes_224/bracol.npz` |
| Características | `extraer_r1.py`, `extraer_r2.py` | `caracteristicas/` |
| Búsqueda | `configuraciones_busqueda.py`, `cv_busqueda.py` | `modelos/configuraciones.json`, `modelos/cv_*.csv` |
| Selección y validación | `seleccion_validacion.py` | `modelos/seleccion.json`, `validacion.csv`, `confusion_*.csv`, `importancia_r1.csv` |
| Descartes | `descartes_r1.py` | `modelos/descartes_r1.csv` |
| Señal de tanda | `senal_sesion.py`, `senal_sesion_semillas.py`, `referencia_bloques_rs.py` | `eda/senal_sesion_*.csv`, `eda/referencia_bloques_rs.csv`, `eda/autocorrelacion_fondo.csv` |
| Figuras y documento | `figuras_entrega2.py`, `documento_entrega2.py` | `segunda_entrega/` |
""")

nb = nbformat.v4.new_notebook(cells=celdas, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                       "language": "python"},
                                                        "language_info": {"name": "python"}})
os.makedirs("notebooks", exist_ok=True)
NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": "notebooks"}}).execute()
nbformat.write(nb, SALIDA)
print("ok", SALIDA, len(celdas), "celdas")

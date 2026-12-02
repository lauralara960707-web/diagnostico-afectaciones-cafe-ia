# Diagnóstico de afecciones en hojas de café

**Generalización de clasificadores de afecciones foliares del café a fuentes externas: evaluación preregistrada entrenando con BRACOL y probando en RoCoLe y Huila, con análisis de atajos de captura**

Proyecto del curso Proyecto I · Maestría en Inteligencia Artificial Aplicada · Universidad Icesi, Cali (2026)

**Estado:** terminado (informe final entregado el 1 de diciembre de 2026)

| Integrantes |
|---|
| Laura Lara |
| Juliana Alarcón |
| Leslie Pérez |
| Aldo Patiño |

Informe final: [`docs/Informe_final_Diagnostico_afecciones_cafe.pdf`](docs/Informe_final_Diagnostico_afecciones_cafe.pdf)

---

## Pregunta y objetivo

Los clasificadores publicados de afecciones de la hoja de café reportan exactitudes de 94 % a 99,8 %. Sin embargo, todos se evalúan con fotos de la misma base con la que se entrenan.

**Pregunta de investigación:** ¿cuánto cae el desempeño de un clasificador entrenado con BRACOL (Brasil) cuando se prueba con fotos de otra fuente: RoCoLe (Ecuador) y Huila (Colombia)?

**Objetivos específicos:**

| Objetivo | Qué se hizo |
|---|---|
| OE1 | Preparar y verificar los datos: duplicados, partición y máscaras |
| OE2 | Fijar el plan de análisis antes de abrir las pruebas ([`docs/plan_de_analisis.md`](docs/plan_de_analisis.md); decisiones en [`docs/decisiones.md`](docs/decisiones.md)) |
| OE3 | Entrenar y seleccionar modelos de referencia |
| OE4 | Medir la caída de desempeño en las bases externas |
| OE5 | Explorar si las afecciones se separan sin etiquetas, con k-means |

**Métodos:** clasificación supervisada de imágenes con características de color y textura y con una ResNet50 congelada; validación cruzada agrupada; inferencia por bootstrap con corrección de Holm; agrupamiento no supervisado.

**Tecnologías:** Python 3.14, scikit-learn, XGBoost, PyTorch/torchvision, scikit-image, pandas, Jupyter.

## Esquema del proyecto

```mermaid
flowchart TD
    A["BRACOL · Brasil<br/>1.747 fotos, 5 clases"] --> B["Control de duplicados<br/>sha256 · pHash · ORB+RANSAC"]
    B --> C["Partición 70/15/15<br/>estratificada, duplicados juntos"]
    C --> D["Exploración solo del entrenamiento<br/>hallazgo: atajo de tanda de captura"]
    C --> E["Máscara de la hoja<br/>IoU 0,987 · 224 px"]
    E --> F["Representaciones<br/>R1: 81 rasgos de color y textura<br/>R1 interior: sin borde ni silueta<br/>R2: ResNet50 congelada, 2.048"]
    F --> G["Clasificadores<br/>regresión logística · SVM · bosque · XGBoost<br/>validación cruzada agrupada y por bloques"]
    D --> G
    G --> H["Plan de análisis v2.1 congelado<br/>hipótesis, métricas y reglas · sha256"]
    H --> I["7 modelos congelados<br/>base · S1–S4 · E1–E2"]
    I --> J["Apertura única · 23-nov-2026"]
    J --> K["Prueba interna BRACOL"]
    J --> L["RoCoLe · Ecuador<br/>envés: 268 roya, 377 sanas"]
    J --> M["Huila · Colombia<br/>847 roya, 273 sanas"]
    K & L & M --> N["F1 roya vs sana · caída<br/>bootstrap 10.000 · Holm"]
```

## Datos

Las imágenes no están en este repositorio: pertenecen a sus autores y se descargan de las fuentes originales. Los pasos de descarga y la ubicación de cada carpeta están en [`docs/instalacion.md`](docs/instalacion.md).

| Base | Origen | Uso en el proyecto | Licencia |
|---|---|---|---|
| BRACOL (Esgario et al., 2020) | [Mendeley Data](https://data.mendeley.com/datasets/yy2k5y8mxg/1) y copia completa de los autores ([esgario/lara2018](https://github.com/esgario/lara2018)) | Entrenamiento, validación y prueba interna; 1.685 hojas en 5 clases | CC BY 4.0 |
| RoCoLe (Parraga-Alava et al., 2019) | [Mendeley Data](https://data.mendeley.com/datasets/c5yvn32dzg/2) | Prueba externa, solo envés | CC BY 4.0 |
| Huila (Aroca-Trujillo y Pérez-Ruiz, 2025) | [Kaggle](https://doi.org/10.34740/kaggle/ds/5644659) | Prueba externa | CC0 1.0 |

## Resultados principales

La tarea es roya frente a sana, la única clase común a las tres bases. El modelo base es R1 + regresión logística.

| Modelo | F1 interno (BRACOL) | F1 RoCoLe | F1 Huila | Caída RoCoLe [IC 95 %] | Caída Huila [IC 95 %] |
|---|---|---|---|---|---|
| Base (R1 + reg. logística) | 0,917 | 0,535 | 0,392 | **0,38** [0,33; 0,43] | **0,53** [0,48; 0,57] |
| S1 (R1 + XGBoost) | 0,971 | 0,490 | 0,371 | 0,48 | 0,60 |
| S2 (ResNet50, hoja + reg. logística) | 0,893 | 0,608 | 0,485 | 0,29 | 0,41 |
| S3 (ResNet50, foto original + reg. logística) | 0,893 | 0,418 | — | 0,48 | — |
| S4 (R1 interior + bosque aleatorio) | 0,963 | 0,690 | 0,427 | 0,27 | 0,54 |

- **H1 (confirmatoria):** se sostiene. El modelo base cae en las dos bases externas (p < 0,001), y la caída se mantiene con distintas formas de medirla.
- **ResNet50 frente a color y textura:** con el mismo clasificador lineal, la ResNet50 congelada cayó menos, 0,10 puntos menos en RoCoLe y 0,12 en Huila.
- **Efecto del fondo:** en RoCoLe, darle a la red la foto completa en lugar de la hoja aislada aumentó la caída en 0,19.
- **XGBoost:** cayó más que la regresión logística, en buena parte porque partía de un F1 interno más alto.
- **S4:** cayó menos en RoCoLe, pero no en Huila.
- **Error dominante en Huila:** "roya → sana". De cada 100 hojas con roya, el modelo base no detecta 25 en BRACOL, 62 en RoCoLe y 78 en Huila.
- **Atajo:** BRACOL se fotografió por tandas casi de una sola afección, y las condiciones de captura predicen la clase sin mirar la lesión. Las cifras obtenidas dentro de una misma base deben leerse con cautela.
- **OE5:** los grupos de k-means coinciden poco con las afecciones (NMI 0,14–0,25) y tienden a seguir las tandas de captura.

Las tablas completas están en [`experiments/results/apertura/`](experiments/results/apertura/); el análisis y la discusión, en el informe final.

## Estructura del repositorio

La estructura sigue la guía del curso.

```
├── README.md                  este archivo
├── requirements.txt           dependencias de Python
├── LICENSE                    licencia del código (MIT)
├── docs/
│   ├── Informe_final_Diagnostico_afecciones_cafe.pdf
│   ├── entregas/              entregas 1 y 2 (PDF)
│   ├── plan_de_analisis.md    plan preregistrado v2.1, congelado antes de abrir las pruebas
│   ├── decisiones.md          registro de las 54 decisiones (D-01 a D-54) con razón y alternativas
│   ├── arquitectura.md        representaciones, modelos y protocolo de evaluación
│   ├── instalacion.md         entorno, descarga de datos y orden de ejecución
│   ├── estado_del_arte.xlsx   matriz de la revisión bibliográfica
│   ├── huellas_sha256.csv     huella sha256 de cada archivo copiado del proyecto
│   └── figuras/               figuras de las entregas y del informe final
├── src/                       44 scripts del análisis (ver tabla abajo)
├── notebooks/
│   └── proyecto_cafe_bracol.ipynb   recorrido narrado del proyecto, ya ejecutado
└── experiments/
    ├── checkpoints/           los 7 modelos congelados (.joblib) y su registro
    ├── logs/                  bitácora de la validación cruzada
    └── results/               métricas y tablas por etapa
        ├── duplicados/  particion/  mascaras/  eda/
        ├── modelos/           validación cruzada, selección, potencia
        ├── oe5/               k-means
        └── apertura/          predicciones y resultados de la apertura única
```

## Scripts (`src/`) por etapa

Los scripts se publican sin modificaciones: sus huellas sha256 coinciden con las registradas en el plan de análisis antes de abrir las pruebas (ver [`docs/huellas_sha256.csv`](docs/huellas_sha256.csv)).

| Etapa | Scripts, en orden de ejecución |
|---|---|
| 1. Datos | `descargar_mendeley`, `verificar_descarga`, `duplicados`, `duplicados_filtro2_lib`, `duplicados_filtro2`, `hojas_contacto_pares`, `duplicados_filtro3`, `duplicados_orb`, `duplicados_ssim`, `hojas_contacto_filtro3`, `duplicados_dudosos`, `particion_bracol`, `mascara_bracol`, `mascara_bracol_v2`, `preparar_bracol`, `control_preparacion` |
| 2. Exploración (solo entrenamiento) | `eda_metricas`, `eda_atajos`, `senal_sesion`, `senal_sesion_semillas`, `referencia_bloques_rs` |
| 3. Características | `caracteristicas_comunes` (funciones), `extraer_r1`, `extraer_r1_interior`, `extraer_r2`, `descartes_r1` |
| 4. Modelos y selección | `configuraciones_busqueda`, `cv_busqueda`, `resumen_cv_rapido`, `seleccion_validacion`, `cv_busqueda_bloques`, `seleccion_bloques`, `potencia`, `kmeans_oe5`, `guardar_modelos` |
| 5. Bases externas y apertura | `preparar_externas`, `caracteristicas_externas`, `preparar_control_resolucion`, `apertura_predicciones`, `apertura_metricas`, `exploratorios_apertura` |
| 6. Figuras y notebook | `figuras_entrega2`, `figuras_final`, `crear_notebook` |

`apertura_predicciones.py` y `apertura_metricas.py` se ejecutaron **una sola vez**, el 23 de noviembre de 2026. Volver a correrlos reproduce los resultados, pero ya no constituye una evaluación ciega.

## Cómo empezar

1. Clonar el repositorio e instalar las dependencias: `pip install -r requirements.txt`. Las precisiones sobre PyTorch para CPU están en `docs/instalacion.md`.
2. Para **ver** el trabajo no hace falta descargar nada: el informe, el notebook ya ejecutado y todas las tablas de resultados están en el repositorio.
3. Para **reproducirlo**, descargue las tres bases como indica [`docs/instalacion.md`](docs/instalacion.md) y ejecute los scripts de `src/` en el orden de la tabla, desde la raíz del repositorio.

## Declaración de uso de inteligencia artificial

En este proyecto se usó un asistente de inteligencia artificial generativa (Claude, de Anthropic) como apoyo para:

- escribir y depurar el código de análisis y ejecutar los experimentos;
- proponer alternativas metodológicas con sus ventajas y desventajas;
- revisar de forma crítica los resultados y los textos;
- redactar borradores de los documentos.

Todas las decisiones fueron tomadas por los integrantes del grupo: la pregunta de investigación, los objetivos y el alcance, la partición de los datos, las reglas del plan de análisis, la selección de los modelos, la apertura de las pruebas y la interpretación de los resultados. Cada decisión quedó registrada con su razón y las alternativas descartadas ([`docs/decisiones.md`](docs/decisiones.md)). Las cifras del informe provienen de los scripts y las tablas publicadas, y se cotejaron con la salida del código. Los autores asumen la responsabilidad por el contenido.

## Licencia

El código se publica con licencia MIT. Las imágenes y etiquetas de BRACOL, RoCoLe y Huila pertenecen a sus autores y se rigen por sus propias licencias.

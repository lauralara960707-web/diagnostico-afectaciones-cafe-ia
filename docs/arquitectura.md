# Arquitectura: representaciones, modelos y evaluación

El detalle completo está en el informe final (sección de métodos y anexos A–C) y en el plan de análisis v2.1.

## Preprocesamiento

**Condición principal, "solo la hoja":**

1. Una máscara automática separa la hoja del fondo. Se validó contra 350 máscaras manuales, con IoU promedio de 0,987.
2. La hoja se recorta y se lleva a 224 px.
3. El resto del cuadro se rellena con negro.

**Condición "original":** la foto completa, al mismo tamaño.

**Bases externas:**

- **RoCoLe:** la máscara es el polígono de los autores.
- **Huila:** el fondo ya venía en cero.

## Representaciones

| Nombre | Qué contiene |
|---|---|
| R1 | 81 rasgos de color (HSV, Lab, histogramas, fracciones de síntoma) y textura (GLCM, LBP) dentro de la hoja. Los filtros de varianza y correlación, aplicados dentro de cada pliegue, conservan 66–68 rasgos. |
| R1 interior | R1 sin un anillo de 6 px del borde, con la GLCM calculada solo con píxeles de la hoja. Elimina la información de borde y silueta que se vinculó al atajo de tanda. |
| R2 | ResNet50 preentrenada en ImageNet (IMAGENET1K_V2), congelada: 2.048 características por imagen, sobre la hoja aislada (R2 hoja) o sobre la foto original (R2 original). |

## Selección de modelos

- **Clasificadores:** regresión logística, SVM RBF, bosque aleatorio y XGBoost.
- **Búsqueda:** 66 configuraciones de hiperparámetros sorteadas y registradas antes de entrenar.
- **Validación:** validación cruzada de 5 pliegues agrupada, solo con el entrenamiento de BRACOL. Para S4, E1 y E2, la validación cruzada se hizo por bloques de 100 fotos consecutivas, equivalentes a una tanda de captura.
- **Regla de un error estándar:** entre los modelos estadísticamente empatados se elige el más simple.

## Los siete modelos congelados

Están en `experiments/checkpoints/`. El registro completo, con la huella sha256 de cada modelo, está en `registro_modelos.csv`.

| Modelo | Representación | Clasificador | Hiperparámetros principales | Papel |
|---|---|---|---|---|
| base | R1 | Regresión logística | C = 10 | Principal (H1) |
| S1 | R1 | XGBoost | 434 árboles, profundidad 3, tasa 0,072 | Secundario |
| S2 | R2 hoja | Regresión logística | C = 0,01 | Secundario |
| S3 | R2 original | Regresión logística | C = 0,001 | Secundario |
| S4 | R1 interior | Bosque aleatorio | hojas ≥ 2, max_features 0,32 | Secundario |
| E1 | R1 | Bosque aleatorio | hojas ≥ 5, max_features 0,40 | Exploratorio |
| E2 | R2 hoja | XGBoost | 779 árboles, profundidad 3, tasa 0,246 | Exploratorio |

## Protocolo de evaluación

**Plan congelado.** El plan de análisis v2.1 quedó congelado el 19 de noviembre de 2026, antes de abrir las pruebas.

**Métrica.** F1-macro de roya frente a sana. La caída es el F1 interno menos el externo.

**Contrastes:**

- **H1 (confirmatoria):** la caída del modelo base en RoCoLe y en Huila. Se prueba con p unilateral y corrección de Holm con m = 2.
- **Secundarias (bilaterales, Holm con m = 7):**
  - S1 frente a base;
  - S2 frente a base;
  - S3 frente a S2 (solo RoCoLe);
  - S4 frente a base.

**Bootstrap.** 10.000 réplicas, pareado entre modelos:

- en BRACOL se remuestrea por grupo de duplicados;
- en RoCoLe, por planta;
- en Huila, por hoja y, como sensibilidad, por bloques de 10 y 25 archivos consecutivos.

**Apertura única (23 de noviembre de 2026):**

1. `apertura_predicciones.py` genera las predicciones sin etiquetas.
2. `apertura_metricas.py` calcula todas las métricas en una sola ejecución.

Todo análisis no previsto en el plan se marca como exploratorio [EXPL].

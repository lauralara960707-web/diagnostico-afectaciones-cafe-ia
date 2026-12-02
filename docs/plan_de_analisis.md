# Plan de análisis (OE2) — versión 2.1, 19 de noviembre de 2026

Versión 1: 10 de noviembre (antes de entrenar; copia en `.trabajo/versiones/plan_v1_2026-11-10/`). Versión 2: 19 de noviembre.
Esta versión 2.1 incorpora la revisión del abogado del diablo del mismo día y las decisiones D-41 a D-49, y se fija
**antes de abrir la prueba interna de BRACOL, RoCoLe y Huila**. Los códigos D-xx remiten a `registro_proyecto.md`.
Cualquier cambio posterior a la apertura se reporta como desviación y su análisis como exploratorio.

**Qué cambió frente a la versión 1 y por qué (declarado):**
- D-41 (después de ver la validación): la señal de la tanda está también dentro de la hoja; sensibilidad con bloques de 25, 100 y 200 id.
- D-42, D-45, D-47 (después de ver la validación): experimento de control del atajo (S4), con GLCM calculada solo dentro de la hoja.
- D-43, D-44 (después de ver la validación): modelo principal = base; jerarquía H1 + S1–S4 con Holm.
- D-48, D-49: RoCoLe solo envés; reglas de RoCoLe.
- R-6, R-7, R-8 (profesor): criterios y potencia por escrito, Huila sin planta, costo de los falsos negativos.
- **Corrección declarada:** en R1 la energía GLCM codifica la forma de la hoja (fracción del cuadro, r = −0,99); R1 *no* está
  libre de forma, contra lo dicho en D-38 y en la entrega 2. Solo se corrige en R1 interior (S4).

## 1. Pregunta (D-22)

¿Cuánto cae el desempeño de un clasificador de afecciones de la hoja de café entrenado con BRACOL al probarlo con fotos de
otra fuente (otra región, variedad o condiciones de captura)? (a) ¿Cuánto cae el F1-macro de roya frente a sana en RoCoLe y
en Huila? (b) ¿Cuánto cambia esa caída al quitar el fondo? (c) ¿Qué representación pierde menos?

## 2. Datos y población

| Base | Papel | Población y reglas |
|---|---|---|
| BRACOL | Entrenamiento (1.176), validación (255), prueba interna (254, sellada) | 1.685 hojas, 5 clases; etiqueta = afección predominante (D-26); 6 grupos de duplicados siempre juntos; partición sha256 `9b701813…647ce5` |
| RoCoLe | Prueba externa principal | **Solo envés** (D-48); reglas de la sección 9 (D-49). Haz: descripción aparte |
| Huila | Segunda prueba externa | 1.120 hojas; "sin roya" = hojas sanas según el artículo; cara de la hoja desconocida; preprocesamiento de la sección 11 |

## 3. Modelos congelados (D-43, D-45, D-47)

| Papel | Modelo |
|---|---|
| **Principal (H1)** | **Base: R1 + regresión logística (C = 10)**, condición solo la hoja |
| S1 | R1 + XGBoost (configuración 1) |
| S2 | R2 solo hoja (ResNet50 congelada) + regresión logística (C = 0,01) |
| S3 | R2 original + regresión logística (C = 0,001) |
| S4 | Modelo elegido con R1 interior (sin borde, GLCM solo dentro de la hoja) + selección por bloques de 100 id |
| Exploratorios | Modelos elegidos con R1 + bloques y R2 hoja + bloques |

- Cada modelo se ajusta **solo con el entrenamiento** (no se reentrena con la validación).
- El modelo elegido para S4 va a las pruebas **sea cual sea su resultado en la validación**; si la regla elige la misma
  configuración que la base, S4 se reporta igual. La validación se usa una vez por modelo de D-42 y solo para describir.
- **"Listo" para S4** = modelo elegido, ajustado y con su sha256 en el registro antes de abrir. Si no está listo el
  20 de noviembre, S4 sale y la familia pasa a m = 5 automáticamente (esa decisión no depende de su validación).

## 4. Métricas

- **Tarea de la caída:** F1-macro de roya frente a sana, sobre las hojas reales roya o sana; el modelo predice entre 5 clases
  y una predicción de otra afección cuenta como error (D-14); `zero_division = 0`. Se reporta aparte cuántas hojas caen en las
  otras 3 clases.
- **Independientes de la prevalencia** (roya ≈ 67 % en la validación de BRACOL, ≈ 43 % en RoCoLe y ≈ 76 % en Huila, según
  conteos publicados o de carpetas): recall de roya y recall de sana. Descriptivo predefinido: F1 recalculado reponderando la
  base externa a la prevalencia interna.
- **Prueba interna de BRACOL:** además, F1-macro de 5 clases, F1 por clase (incluida cercospora) y matriz de confusión.
- **Caída** = F1 interna − F1 externa (absoluta; la relativa solo como descripción).

## 5. Criterios de decisión (R-6)

**Bootstrap:** B = 10.000 réplicas, semilla 20261110, intervalos por percentiles, p = (k + 1)/(B + 1) con tope 1. En cada
réplica hay un sorteo interno (grupos de duplicados de la prueba interna) compartido por todos los modelos, contrastes y bases,
y un sorteo externo independiente por base, compartido por los modelos.

**H1 (confirmatoria).** El F1 de roya frente a sana del modelo base es menor en cada base externa que en la prueba interna.
p unilateral = (1 + #{caída* ≤ 0}) / (B + 1). Holm con α = 0,05 sobre las dos bases (m = 2): el p menor se compara con 0,025
y el otro con 0,05. Equivale a exigir, en el primer paso, que el límite inferior del IC bilateral del 95 % sea > 0 y, en el
segundo, que lo sea el del IC bilateral del 90 %. Se reportan además los IC 95 % bilaterales como descripción. Las dos pruebas comparten la muestra interna y están
correlacionadas.

**Secundarias S1–S4 (bilaterales).** Para dos modelos A y B:
Δ = (F1 interna de A − F1 externa de A) − (F1 interna de B − F1 externa de B), con el bootstrap pareado de arriba;
p bilateral = 2 × min(P(Δ* ≤ 0), P(Δ* ≥ 0)), con la corrección (k + 1)/(B + 1). Familia: S1, S2 y S4 en RoCoLe y en Huila;
S3 solo en RoCoLe (Huila no tiene condición original): **m = 7** (m = 5 sin S4). Corrección de **Holm** por valor p.
**No significativo = no concluyente**, nunca "igual".

**Unidades de remuestreo:** grupo de duplicados (BRACOL), planta o grupo de plantas (RoCoLe, sección 9), hoja (Huila,
sección 6).

**Referencias descriptivas (no son pruebas):** caída frente a la estimación interna por bloques de 100 id (base, roya vs sana:
0,894 → 0,856); prueba interna restringida a roya de severidad muy baja frente a sana (Huila tiene hojas jóvenes, de baja
infección); RoCoLe haz.

### 5.1 Potencia: diferencia mínima detectable (R-6)

Estimada antes de abrir, con el error estándar del bootstrap en la validación (122 hojas roya/sana) y escalada al tamaño de
cada base externa (`.trabajo/scripts/potencia.py`, `datos/procesados/modelos/potencia.csv`; n de RoCoLe a partir de los
conteos publicados). Potencia 80 %:

| Contraste | DMD aproximada |
|---|---|
| H1: caída del modelo base (cada base) | **≈ 8 puntos** de F1 |
| S1: XGBoost frente a base | ≈ 6–8 puntos |
| S2, S3: R2 frente a base; con fondo frente a sin fondo | ≈ 9–12 puntos |

La varianza la domina la prueba interna (≈ 122 hojas roya/sana, ≈ 90 % de la varianza de H1), así que el tamaño externo o la
agrupación por planta la cambian poco. Una diferencia igual a la DMD se detecta con 80 % de probabilidad; una de ≈ 0,7 × DMD,
con ≈ 50 %. **Diferencias bastante menores que la DMD probablemente no se detectarán**, y así se dirá en el informe. La DMD de
S4 se calcula cuando su modelo esté elegido y antes de abrir.

## 6. Huila sin identificador de planta (R-7)

- IC principal: bootstrap por hoja, **estratificado por carpeta** (roya / sana).
- **Sensibilidad:** bootstrap por bloques de archivos con números consecutivos **dentro de cada carpeta** (número // 100 y
  número // 250; los archivos van de 10 en 10, así que son bloques de 10 y 25 archivos), estratificado por carpeta.
- **Supuesto declarado:** que la numeración siga el orden de captura no está verificado (la numeración es continua por carpeta
  y puede ser una renumeración).
- Para las decisiones en Huila (H1 y los p de S1, S2 y S4) se usa, en cada contraste, **el esquema con el p mayor** (el
  conservador); los tres se reportan.

## 7. Costo de los falsos negativos y clase débil (R-8)

- **Falsos negativos:** "de cada 100 hojas con roya, el modelo no detecta X", en cada base (en BRACOL también en roya de
  severidad muy baja).
- **Efecto sobre el umbral de manejo** (Cenicafé: 5 % de hojas con roya). Con recall de roya r y tasa de falsas alarmas f
  (hojas sanas predichas como roya), la incidencia que estimaría el modelo es r·p + f·(1 − p) para una incidencia real p; la
  incidencia real a la que el modelo cruzaría el umbral es p* = (0,05 − f)/(r − f). Casos borde: si f ≥ 0,05, el modelo
  "dispara siempre" el umbral aun sin roya; si r ≤ f, no discrimina y p* no se define; si p* > 1, nunca lo cruza. Solo para el
  modelo base, con IC con las mismas réplicas. Ilustración, no costo en pesos (S-07). Declarado: f se mide solo con hojas
  sanas; en un lote real, otras afecciones (p. ej., cercospora → roya) suben las falsas alarmas; en BRACOL se reporta también
  f sobre todas las hojas que no son roya.
- **Cercospora:** F1, recall y confusiones con roya en la prueba interna, con la explicación compatible (coaparición, severidad
  muy baja, tandas compartidas).

## 8. Controles (descriptivos)

- **Resolución (D-25):** la prueba interna de BRACOL se evalúa también reduciendo la hoja antes del preprocesamiento a dos
  tamaños de Huila (mediana, 315 px, y percentil 10 del lado mayor) con interpolación bilineal y recompresión JPEG con la calidad
  estimada de las tablas de cuantización de Huila (estimada en conjunto, sin separar carpetas). Solo modelo base y R2 hoja.
- **Solo fondo:** ya reportado (solo comprueba el relleno negro en la condición hoja).

## 9. RoCoLe (D-48, D-49)

1. Una foto por huella sha256 (67 pares idénticos); se conserva la primera en orden alfabético.
2. Si las dos copias de un par tienen etiquetas distintas en la tarea (roya / sana / arañita), se excluyen ambas; si solo difiere
   el nivel de roya, se conservan y salen del análisis por severidad.
3. Etiqueta = campo de clasificación detallada: sana = "healthy", roya = niveles 1–4; **se excluye la arañita roja**; las
   discordancias con el campo sano/enfermo del objeto se reportan.
4. **Solo envés ("E")** como población principal; haz ("H") como descripción.
5. Unidad de remuestreo: la planta; plantas unidas por duplicados forman un grupo (se reporta el componente de 23 plantas en
   C11–C12).
6. Casi duplicados por pHash, sin etiquetas ni revisión visual: solo unen plantas, no excluyen fotos.
7. Se cotejan los conteos totales con los publicados (791 sanas, 167 arañita, roya 344/166/62/30).
8. Máscara: polígono COCO de los autores.

## 10. Qué se reporta pase lo que pase

Todos los modelos (incluidos los que pierden), todas las caídas con sus intervalos (aunque no sean significativas), los
controles, las referencias descriptivas, las limitaciones declaradas y cada desviación de este plan.

## 11. Preprocesamiento de las bases externas (mismo camino que BRACOL, `preparar_bracol.py`)

Común: un solo script de preparación, congelado con su sha256 antes de correrlo; se ejecuta **sin cargar etiquetas**.
- **RoCoLe:** orientación EXIF corregida (`exif_transpose`) y comprobación de que las coordenadas del polígono caen dentro de
  la foto en su tamaño real (3 resoluciones). Condición hoja: máscara del polígono, fondo a negro, recorte al rectángulo de la
  máscara con margen del 2 %, lado mayor a 224 px (LANCZOS; máscara con vecino más cercano), relleno negro a 224 × 224 y negro
  forzado fuera de la máscara. Condición original: foto completa al mismo tamaño de trabajo con relleno negro, como en BRACOL.
- **Huila:** hoja = píxeles con máximo de los tres canales > 10 (de 255; el JPEG deja valores bajos ≠ 0 en el borde); se
  agrega un margen negro del 2 % y el mismo camino a 224 px. **Huecos interiores** (la máscara NDVI puede haber borrado
  pústulas): no se rellenan, porque esos píxeles no tienen color; R1 se calcula solo sobre píxeles de hoja; se reporta la
  fracción de huecos por hoja como diagnóstico. R1 interior: se erosiona la silueta exterior ya rellena y luego se interseca
  con los píxeles de hoja (para no agrandar los huecos). Si la máscara interior queda con ≤ 500 píxeles, se usa la máscara sin
  erosionar para esa hoja y se reporta el conteo.
- **Controles técnicos** (sin etiquetas): decodifica, área de la máscara > 500 px, polígono dentro de la imagen, fracción de
  huecos. **Regla de fallos:** la imagen se excluye y se reporta el conteo; si falla más del 5 % de una base, se detiene todo y
  se declara la desviación antes de unir las etiquetas.

## 12. Protocolo de apertura

1. Ajustar los modelos de la sección 3 con el entrenamiento y guardarlos con sha256, junto con el sha256 de sus predicciones
   en la validación y de los scripts usados.
2. Congelar el preprocesamiento externo (sección 11) y generar las características de RoCoLe y Huila.
3. Un script de predicción genera, en una sola corrida y **sin etiquetas**, las predicciones de todos los modelos en la prueba
   interna, RoCoLe y Huila (y en las variantes del control de resolución), y guarda su sha256.
4. Un script de métricas une las etiquetas y calcula todo de una vez, según este plan.
5. Errores: solo se corrigen fallos de código verificables sin mirar métricas; se declaran como desviación y se conserva la
   corrida original.

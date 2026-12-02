# Instalación y reproducción

## 1. Entorno

- Python 3.14 (el proyecto se ejecutó con 3.14.3 en Windows 11, solo CPU).
- Dependencias: `pip install -r requirements.txt`.
- PyTorch para CPU, si `pip` instala por defecto una versión con CUDA:
  `pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu`
- `src/extraer_r2.py` y los demás scripts que usan ResNet50 exigen la variable `TORCH_HOME`. Debe apuntar a una carpeta del proyecto, donde se guardan los pesos IMAGENET1K_V2. Ejemplo en PowerShell: `$env:TORCH_HOME = "$PWD\torch_cache"`.

## 2. Datos

Los scripts esperan esta estructura, relativa a la raíz del repositorio:

```
datos/
├── data_original/
│   ├── coffee-datasets/          BRACOL, copia completa de los autores
│   │   ├── leaf/                 images/ + dataset.csv  (las 1.747 fotos)
│   │   └── segmentation/         máscaras manuales; solo para validar la máscara automática
│   └── rocole/
│       ├── Photos/               las 1.560 fotos .jpg
│       └── Annotations/          RoCoLE-json.json, RoCoLE-coco.json, ...
└── procesados/
    └── huila/Dataset/            Huila descomprimida: carpetas Rust/ y NoRust/
```

**BRACOL.** El zip de Mendeley Data (`yy2k5y8mxg/1`) está truncado: coincide con el sha256 publicado, pero le faltan 346 fotos. Por eso se usó la copia completa que enlaza el repositorio de los autores, [github.com/esgario/lara2018](https://github.com/esgario/lara2018). Se verificó así:

- su `dataset.csv` es idéntico byte a byte al de Mendeley;
- las fotos comunes a ambas fuentes son idénticas.

Solo se usa `leaf/`, más `segmentation/` para validar la máscara automática.

**RoCoLe.** [Mendeley Data `c5yvn32dzg/2`](https://data.mendeley.com/datasets/c5yvn32dzg/2). `src/descargar_mendeley.py` descarga los archivos y `src/verificar_descarga.py` los compara con los sha256 publicados.

**Huila.** [Kaggle, doi:10.34740/kaggle/ds/5644659](https://doi.org/10.34740/kaggle/ds/5644659). Descomprima `archive.zip` en `datos/procesados/huila/`. Se usan solo las fotos RGB (JPG).

## 3. Orden de ejecución

Ejecute cada script desde la raíz del repositorio con `python src/<script>.py`, en el orden de la tabla del README. No use la opción `-I`: los scripts importan funciones de otros scripts de `src/`.

Las salidas se escriben en `datos/procesados/`. Las copias publicadas en `experiments/` corresponden a estas carpetas:

| En el repositorio | Carpeta que escriben los scripts |
|---|---|
| `experiments/results/<etapa>/` | `datos/procesados/<etapa>/` |
| `experiments/checkpoints/` | `datos/procesados/modelos/congelados/` |

Para volver a correr solo la apertura con los modelos publicados:

1. Copie `experiments/checkpoints/` en `datos/procesados/modelos/congelados/`.
2. Ejecute `preparar_externas`, `caracteristicas_externas`, `apertura_predicciones` y `apertura_metricas`.

Los dos scripts de apertura verifican huellas sha256 antes de continuar:

- `apertura_predicciones` comprueba la huella de cada modelo contra `experiments/checkpoints/registro_modelos.csv`;
- `apertura_metricas` comprueba la de cada archivo de predicciones.

## 4. Lo que no está en el repositorio, y por qué

| Elemento | Motivo |
|---|---|
| Imágenes originales y procesadas (≈ 4,8 GB) | Pertenecen a sus autores; se descargan de las fuentes |
| Características extraídas (`.npy`, `.csv`, ≈ 70 MB) | Se regeneran con los scripts de la etapa 3 |
| PDF de los artículos citados | Derechos de autor; las referencias completas están en el informe |
| Scripts que solo arman los documentos Word | No forman parte del análisis |

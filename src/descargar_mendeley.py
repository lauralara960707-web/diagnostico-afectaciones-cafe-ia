# -*- coding: utf-8 -*-
"""Descarga un dataset público de Mendeley Data y deja un manifiesto verificable (D-24, OE1).

Uso: python -I descargar_mendeley.py <id_dataset> <version> <carpeta_destino> [patrón_a_omitir ...]
Cada archivo se verifica contra el tamaño publicado (y el hash, si Mendeley lo publica).
El manifiesto (manifiesto.csv) queda en la carpeta destino con nombre, tamaño, sha256 y estado.
Si un archivo ya existe con el tamaño correcto no se vuelve a descargar (reanudable).
"""
import csv
import hashlib
import json
import os
import re
import sys
import time
import urllib.request

ID, VER, DEST = sys.argv[1], sys.argv[2], sys.argv[3]
OMITIR = [re.compile(p) for p in sys.argv[4:]]
API = f"https://data.mendeley.com/public-api/datasets/{ID}"  # versión vigente; se verifica abajo que sea VER

def leer_json(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


meta = leer_json(API)
assert str(meta["version"]) == str(VER), (meta["version"], VER)
os.makedirs(DEST, exist_ok=True)
with open(os.path.join(DEST, "metadatos_mendeley.json"), "w", encoding="utf-8") as f:
    json.dump({k: meta.get(k) for k in ("id", "doi", "name", "version", "data_licence", "publish_date", "modified_on")},
              f, ensure_ascii=False, indent=2)

archivos = meta["files"]
filas, fallos = [], []
for i, a in enumerate(archivos, 1):
    nombre, tam = a["filename"], a["size"]
    if any(p.search(nombre) for p in OMITIR):
        filas.append([nombre, tam, "", "omitido"])
        continue
    assert os.path.basename(nombre) == nombre and not nombre.startswith("."), nombre  # sin rutas raras
    ruta = os.path.join(DEST, nombre)
    det = a.get("content_details", {})
    url = det.get("download_url")
    if not (os.path.exists(ruta) and os.path.getsize(ruta) == tam):
        for intento in range(3):
            try:
                tmp = ruta + ".parcial"
                urllib.request.urlretrieve(url, tmp)
                os.replace(tmp, ruta)
                break
            except Exception as e:  # reintento simple
                print("reintento", nombre, e, flush=True)
                time.sleep(3 * (intento + 1))
    ok_tam = os.path.exists(ruta) and os.path.getsize(ruta) == tam
    h = sha256(ruta) if os.path.exists(ruta) else ""
    h_pub = det.get("sha256_hash")
    ok_hash = (h_pub is None) or (h_pub.lower() == h)
    estado = "ok" if (ok_tam and ok_hash) else f"FALLO tam={ok_tam} hash={ok_hash}"
    if estado != "ok":
        fallos.append(nombre)
    filas.append([nombre, tam, h, estado])
    if i % 100 == 0:
        print(f"{i}/{len(archivos)}", flush=True)

with open(os.path.join(DEST, "manifiesto.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["archivo", "bytes_publicados", "sha256", "estado"])
    w.writerows(filas)

desc = [f for f in filas if f[3] == "ok"]
print(f"listo {ID} v{VER}: {len(desc)} ok, {sum(1 for f in filas if f[3] == 'omitido')} omitidos, "
      f"{len(fallos)} fallos, {sum(f[1] for f in desc) / 1e6:.1f} MB")
if fallos:
    print("FALLOS:", fallos[:20])
    sys.exit(1)

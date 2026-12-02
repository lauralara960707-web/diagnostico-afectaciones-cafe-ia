# -*- coding: utf-8 -*-
"""Verifica archivos descargados a mano contra los sha256 publicados por Mendeley (OE1, D-24).

Uso: python -I verificar_descarga.py <metadatos_mendeley.json> <carpeta_con_archivos> <manifiesto_salida.csv>
Busca cada archivo publicado por nombre (recursivo) dentro de la carpeta, compara tamaño y sha256,
y reporta faltantes, sobrantes y discrepancias. No abre imágenes ni etiquetas.
"""
import csv
import hashlib
import json
import os
import sys

META, CARPETA, SALIDA = sys.argv[1], sys.argv[2], sys.argv[3]
meta = json.load(open(META, encoding="utf-8-sig"))
publicados = {f["filename"]: f for f in meta["files"]}

locales = {}
for raiz, _, nombres in os.walk(CARPETA):
    for n in nombres:
        locales.setdefault(n, []).append(os.path.join(raiz, n))


def sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


filas, problemas = [], []
for nombre, f in sorted(publicados.items()):
    rutas = locales.get(nombre, [])
    if len(rutas) != 1:
        estado = "FALTA" if not rutas else f"DUPLICADO x{len(rutas)}"
        filas.append([nombre, f["size"], "", "", estado]); problemas.append((nombre, estado)); continue
    ruta = rutas[0]
    tam = os.path.getsize(ruta)
    h = sha256(ruta)
    pub = f["content_details"]["sha256_hash"].lower()
    estado = "ok" if (tam == f["size"] and h == pub) else f"FALLO tam={tam == f['size']} hash={h == pub}"
    if estado != "ok":
        problemas.append((nombre, estado))
    filas.append([nombre, f["size"], h, os.path.relpath(ruta, CARPETA), estado])

sobrantes = sorted(n for n in locales if n not in publicados)
with open(SALIDA, "w", newline="", encoding="utf-8") as fo:
    w = csv.writer(fo)
    w.writerow(["archivo", "bytes_publicados", "sha256", "ruta_local", "estado"])
    w.writerows(filas)

print(f"{meta['name'][:40]} v{meta['version']}: publicados={len(publicados)} ok={sum(r[4] == 'ok' for r in filas)} "
      f"problemas={len(problemas)} sobrantes_locales={len(sobrantes)}")
for p in problemas[:20]:
    print("  PROBLEMA", p)
for s in sobrantes[:20]:
    print("  SOBRANTE", s, locales[s])

"""Descarga el Polygon Set del dataset NIH-NLM-ThinBloodSmearsPf.

Baja los archivos GT completos de los 33 pacientes y 3 de las 5 imágenes de cada uno,
elegidas al azar con semilla fija para que la selección sea reproducible.

Uso, desde la raíz del repo:
    python final/preparacion_datos/descargar_dataset.py
    python final/preparacion_datos/descargar_dataset.py --listar     # muestra qué bajaría, sin bajar nada
"""

import argparse
import csv
import random
import re
import sys
import urllib.request
from pathlib import Path

BASE = ("https://data.lhncbc.nlm.nih.gov/public/Malaria/"
        "NIH-NLM-ThinBloodSmearsPf/Polygon%20Set")
DESTINO = Path("data/raw")
IMAGENES_POR_PACIENTE = 3
SEMILLA = 42
# Lista de las imágenes elegidas por el sorteo; la usa el final para saber qué imágenes procesar.
CSV_SELECCION = Path("final/preparacion_datos/imagenes_final.csv")


def listar(url):
    # Devuelve los nombres que aparecen en el índice HTML de una carpeta del servidor.
    # Las subcarpetas figuran como "nombre/index.html" y los archivos con su nombre.
    with urllib.request.urlopen(url + "/index.html", timeout=60) as r:
        html = r.read().decode("utf-8", errors="ignore")
    nombres = []
    for href in re.findall(r"""href=['"]([^'"]+)['"]""", html):
        if href.startswith(("http", "..", "/", "?", "#")) or href == "index.html":
            continue
        nombres.append(urllib.parse.unquote(href[: -len("/index.html")]
                                            if href.endswith("/index.html") else href))
    return nombres


def descargar(url, destino):
    # Baja un archivo si todavía no está. Devuelve True si lo descargó.
    if destino.exists() and destino.stat().st_size > 0:
        return False
    destino.parent.mkdir(parents=True, exist_ok=True)
    parcial = destino.with_suffix(destino.suffix + ".parcial")
    urllib.request.urlretrieve(url, parcial)
    parcial.rename(destino)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--listar", action="store_true",
                    help="muestra la selección sin descargar")
    args = ap.parse_args()

    pacientes = sorted(listar(BASE))
    print(f"Pacientes en el Polygon Set: {len(pacientes)}")

    rng = random.Random(SEMILLA)
    total_bajados = 0
    seleccion = []  # una fila por cada imagen elegida

    for i, paciente in enumerate(pacientes, 1):
        url_paciente = f"{BASE}/{urllib.parse.quote(paciente)}"

        imagenes = sorted(n for n in listar(f"{url_paciente}/Img")
                          if n.lower().endswith(".jpg"))
        # Se ordenan antes de sortear para que la selección no dependa
        # del orden en que el servidor devuelva los archivos.
        elegidas = sorted(rng.sample(imagenes, min(IMAGENES_POR_PACIENTE, len(imagenes))))

        print(f"[{i:2d}/{len(pacientes)}] {paciente}: {', '.join(elegidas)}")
        for img in elegidas:
            seleccion.append({"image_id": img, "patient_id": paciente})
        if args.listar:
            continue

        # El GT pesa muy poco, así que se baja completo: deja abierta la
        # posibilidad de cambiar la selección de imágenes sin volver al servidor.
        for gt in listar(f"{url_paciente}/GT"):
            if descargar(f"{url_paciente}/GT/{urllib.parse.quote(gt)}",
                         DESTINO / paciente / "GT" / gt):
                total_bajados += 1

        for img in elegidas:
            if descargar(f"{url_paciente}/Img/{urllib.parse.quote(img)}",
                         DESTINO / paciente / "Img" / img):
                total_bajados += 1
                print(f"          bajada {img}")

    #Se guarda la lista de imágenes elegidas, se hayan descargado o no.
    with open(CSV_SELECCION, "w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=["image_id", "patient_id"])
        escritor.writeheader()
        escritor.writerows(seleccion)
    print(f"Selección guardada en {CSV_SELECCION} ({len(seleccion)} imágenes)")

    if args.listar:
        print(f"\nSelección: {len(pacientes) * IMAGENES_POR_PACIENTE} imágenes.")
    else:
        print(f"\nArchivos nuevos descargados: {total_bajados}")


if __name__ == "__main__":
    import urllib.parse  # noqa: E402  (se usa dentro de las funciones)
    sys.exit(main())

# Función del archivo: aplica el algoritmo completo del final a imágenes nuevas, sin GT.
# Se corre desde la carpeta principal del repo, después de guardar los modelos (python -m final.modelos.guardar):
#   python -m final.predecir_final ruta/a/imagen.jpg                 (una imagen)
#   python -m final.predecir_final ruta/a/carpeta/                   (todas las imágenes de una carpeta)
#   python -m final.predecir_final ruta/a/carpeta/ --modelo SVM      (con el SVM en lugar del Random Forest)
#   python -m final.predecir_final ruta/a/carpeta/ --salida otra/carpeta

# Es el mismo algoritmo que se evalúa en test, pero sin usar el GT ni la partición: solo necesita la imagen.
#   1. Segmentación del TP, sin cambios: campo circular, CLAHE, Otsu, Watershed, exclusión de glóbulos blancos y
#      filtro por área y borde. Guarda el recorte y la máscara de cada eritrocito.       (segmentacion/segmentar.py)
#   2. Características de cada eritrocito: las 11 del TP y la energía wavelet.           (caracteristicas/caracteristicas.py)
#   3. Modelo entrenado con todo train (guardar.py): puntaje de cada célula; se marca como parasitada si supera
#      el umbral elegido con validación cruzada.
#   4. Parasitemia de la imagen = porcentaje de eritrocitos marcados como parasitados.

# Los parámetros de la segmentación están ajustados para imágenes del mismo tipo que las del dataset: frotis delgados
# teñidos con Giemsa, fotografiados a 5312 x 2988 píxeles. Con otra resolución o tinción los resultados no son
# confiables. Es un trabajo académico y no una herramienta de diagnóstico.

# Una célula a la que no se le pudo calcular alguna característica (máscara vacía) no se clasifica: se la cuenta
# como no parasitada y se avisa cuántas fueron.

# Genera, en data/final/incognita/ (una carpeta por imagen y un resumen general):
#   <imagen>/celulas.csv              -> una fila por eritrocito: posición, puntaje y decisión
#   <imagen>/crops/ y masks/          -> recorte y máscara de cada eritrocito
#   <imagen>/mascara_parasitadas.png  -> máscara con los eritrocitos marcados como parasitados completos
#   <imagen>/imagen_parasitadas.png   -> la imagen mostrando solo esos eritrocitos
#   <imagen>/contornos.jpg            -> contorno de cada eritrocito (rojo = parasitada, verde = sana)
#   resumen.csv                       -> una fila por imagen: eritrocitos, parasitadas y parasitemia


import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from common.config import DATA_DIR
from common.io_utils import cargar_celula
from final.caracteristicas.caracteristicas import caracteristicas_una
from final.modelos.pipeline import cargar_modelo
from final.segmentacion.segmentar import segmentar_una

# Funciones del TP (dibujar_contornos y listar_imagenes están en predecir.py, así no se repite el código)
from color_stain.color_classifier import mascara_infectados
from color_stain.color_features import cargar_rangos
from color_stain.normalizacion import mediana_fondo
from predecir import dibujar_contornos, listar_imagenes
from segmentation.a1_segmentacion_base import limpiar_resultados_anteriores
from segmentation.preprocess import mascara_circular


CARPETA_SALIDA = DATA_DIR / "final" / "incognita"
MODELO_POR_DEFECTO = "Random Forest"

PACIENTE = "incognita"            # no se conoce el paciente: se usa este nombre para armar el cell_id de cada célula
TAMANO_ESPERADO = (2988, 5312)    # alto y ancho de las imágenes del dataset, en píxeles


# Función clasificar_celulas: calcula las características de cada célula y les pone puntaje y decisión.
# fondo: color de fondo de la imagen. rangos: rangos de color del TP. guardado: lo que devuelve cargar_modelo().
# Devuelve el puntaje de cada célula (NaN si no se pudo calcular), si se marca como parasitada y cuántas células
# quedaron sin clasificar por tener alguna característica vacía.
def clasificar_celulas(celulas, rutas, fondo, rangos, guardado):

    filas = []
    for celula in celulas:
        recorte, mascara = cargar_celula(rutas, celula["cell_id"])
        filas.append(caracteristicas_una(recorte, mascara, fondo, rangos))

    X = pd.DataFrame(filas)[guardado["columnas"]]   # solo las columnas con las que se entrenó, en el mismo orden

    completas = X.notna().all(axis=1).to_numpy()
    puntajes = np.full(len(X), np.nan)

    if completas.any():
        modelo = guardado["pipeline"]
        if guardado["metodo"] == "predict_proba":
            puntajes[completas] = modelo.predict_proba(X.loc[completas])[:, 1]
        else:
            puntajes[completas] = modelo.decision_function(X.loc[completas])

    parasitada = completas & (puntajes >= guardado["umbral"])

    return puntajes, parasitada, int((~completas).sum())


# Función procesar_imagen: aplica el algoritmo completo a una imagen y guarda sus resultados.
# Devuelve una fila para el resumen, o None si no se pudo leer la imagen.
def procesar_imagen(ruta, carpeta_salida, guardado, rangos):

    imagen_bgr = cv2.imread(str(ruta), cv2.IMREAD_COLOR)
    if imagen_bgr is None:
        print(f"No se pudo leer: {ruta}")
        return None
    imagen_rgb = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB)

    if imagen_rgb.shape[:2] != TAMANO_ESPERADO:
        print(f"Aviso: {ruta.name} mide {imagen_rgb.shape[1]} x {imagen_rgb.shape[0]} y las del dataset "
              f"{TAMANO_ESPERADO[1]} x {TAMANO_ESPERADO[0]}: los parámetros de la segmentación pueden no servir.")

    # Carpeta propia de la imagen (si ya existía, se borran solo sus recortes, máscaras y CSV anteriores)
    carpeta = Path(carpeta_salida) / ruta.stem
    rutas = {"crops": carpeta / "crops", "masks": carpeta / "masks", "csv": carpeta / "celulas.csv"}
    limpiar_resultados_anteriores(rutas)

    # 1. Segmentación del TP
    celulas, _, etiquetas, _ = segmentar_una(imagen_rgb, PACIENTE, ruta.name, "incognita", rutas)

    if not celulas:
        print(f"{ruta.name}: no se segmentó ningún eritrocito")
        return {"imagen": ruta.name, "eritrocitos": 0, "parasitadas": 0, "parasitemia_%": 0.0, "sin_caracteristicas": 0}

    # 2 y 3. Características y modelo. El fondo se calcula igual que al armar la tabla de entrenamiento.
    fondo = mediana_fondo(imagen_rgb, mascara_circular(imagen_rgb))
    puntajes, parasitada, sin_caracteristicas = clasificar_celulas(celulas, rutas, fondo, rangos, guardado)

    tabla = pd.DataFrame(celulas)
    tabla["puntaje"] = puntajes
    tabla["parasitada"] = parasitada
    tabla.to_csv(rutas["csv"], index=False)

    # Imágenes de salida. El número de etiqueta de cada célula (1, 2, 3...) es su posición en la lista, como en el TP.
    ids_parasitadas = [k for k, marcada in enumerate(parasitada, start=1) if marcada]
    mascara_parasitadas = mascara_infectados(etiquetas, ids_parasitadas)

    cv2.imwrite(str(carpeta / "mascara_parasitadas.png"), mascara_parasitadas.astype(np.uint8) * 255)
    cv2.imwrite(str(carpeta / "imagen_parasitadas.png"),
                cv2.cvtColor(imagen_rgb * mascara_parasitadas[..., None].astype(np.uint8), cv2.COLOR_RGB2BGR))
    contornos = dibujar_contornos(imagen_rgb, tabla, rutas["masks"])
    cv2.imwrite(str(carpeta / "contornos.jpg"), cv2.cvtColor(contornos, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 90])

    # 4. Parasitemia: eritrocitos marcados sobre eritrocitos segmentados (lo único que se conoce sin GT)
    n_parasitadas = int(parasitada.sum())
    if sin_caracteristicas:
        print(f"  Aviso: {sin_caracteristicas} células sin alguna característica no se clasificaron "
              f"(se cuentan como no parasitadas).")

    return {"imagen": ruta.name, "eritrocitos": len(celulas), "parasitadas": n_parasitadas,
            "parasitemia_%": round(100 * n_parasitadas / len(celulas), 2), "sin_caracteristicas": sin_caracteristicas}


# Función predecir: aplica el algoritmo a todas las imágenes indicadas y guarda el resumen.
def predecir(rutas_entrada, nombre_modelo=MODELO_POR_DEFECTO, carpeta_salida=CARPETA_SALIDA):

    imagenes = listar_imagenes(rutas_entrada)
    if not imagenes:
        raise ValueError("No se encontró ninguna imagen para procesar.")

    guardado = cargar_modelo(nombre_modelo)
    rangos = cargar_rangos()   # rangos de color del TP, calculados con su train

    print(f"Imágenes a procesar: {len(imagenes)} | modelo: {guardado['modelo']} "
          f"({guardado['conjunto']}, umbral {guardado['umbral']:.4f}) | resultados en: {carpeta_salida}\n")

    resumen = []
    for i, ruta in enumerate(imagenes, start=1):
        fila = procesar_imagen(ruta, carpeta_salida, guardado, rangos)
        if fila is None:
            continue
        resumen.append(fila)
        print(f"[{i}/{len(imagenes)}] {fila['imagen']}: {fila['eritrocitos']} eritrocitos | "
              f"{fila['parasitadas']} parasitados | parasitemia {fila['parasitemia_%']:.2f} %")

    if not resumen:   # no se pudo leer ninguna imagen: no se escribe un resumen vacío
        raise ValueError("No se pudo procesar ninguna imagen.")

    tabla = pd.DataFrame(resumen)
    Path(carpeta_salida).mkdir(parents=True, exist_ok=True)
    tabla.to_csv(Path(carpeta_salida) / "resumen.csv", index=False)

    total_eritrocitos = tabla["eritrocitos"].sum()
    if len(tabla) > 1 and total_eritrocitos:
        print(f"\nTodas las imágenes juntas: {tabla['parasitadas'].sum()} parasitados de {total_eritrocitos} "
              f"eritrocitos ({100 * tabla['parasitadas'].sum() / total_eritrocitos:.2f} %)")
    print(f"Resumen -> {Path(carpeta_salida) / 'resumen.csv'}")

    return tabla


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aplica el algoritmo del final a imágenes nuevas, sin GT.")
    parser.add_argument("entradas", nargs="+", help="imágenes o carpetas con imágenes")
    parser.add_argument("--modelo", default=MODELO_POR_DEFECTO, help='modelo a usar: "Random Forest" o "SVM"')
    parser.add_argument("--salida", default=str(CARPETA_SALIDA), help="carpeta de resultados")
    argumentos = parser.parse_args()

    predecir(argumentos.entradas, argumentos.modelo, argumentos.salida)
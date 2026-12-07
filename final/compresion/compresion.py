# Función del archivo: efecto de la compresión JPEG sobre la detección de eritrocitos parasitados (solo train).
# Se corre desde la carpeta principal del repo, después de segmentar train y de ajuste.py y umbral.py:
#   python -m final.compresion.compresion                 (reusa las características ya calculadas, si están)
#   python -m final.compresion.compresion --recalcular    (vuelve a calcular todo)

# Pasos (los mismos que en la parte C6 del TP):
#   1. Recomprimir cada imagen de train con calidad JPEG 95, 85, 75, 50, 25 y 10, y anotar cuánto pesa.
#   2. Medir cuánto se pierde respecto de la imagen sin recomprimir: PSNR y SSIM sobre el canal verde, y ΔE CIE76
#      (diferencia de color en Lab) adentro de los eritrocitos del GT.
#   3. Recalcular las características de cada célula sobre la imagen comprimida, con las MISMAS máscaras de la
#      segmentación de la imagen sin recomprimir (no se vuelve a segmentar).
#   4. Clasificar con los dos modelos, sin cambiarles nada, y con la regla del TP.

# Decisiones:
#   1. Los modelos se entrenan con las imágenes SIN recomprimir y se aplican a las comprimidas: es la situación real.
#   2. No se usan los modelos guardados por guardar.py: se entrenaron con TODAS las células de train y aplicarlos a
#      train daría optimista. Se usa la misma validación cruzada por paciente que evaluar.py, así la fila "original"
#      da lo mismo que los resultados de train del informe.
#   3. PSNR y SSIM solo adentro del campo circular: afuera está negro y JPEG lo comprime casi sin error.
#   4. Solo se clasifican las células que tienen clase en el GT.

# Genera:
#   data/final/compresion/caracteristicas_<calidad>.csv -> características de cada célula para cada calidad (pesado, no se sube)
#   final/compresion/resultados/calidad_imagen.csv      -> tamaño, PSNR, SSIM y ΔE de cada calidad (promedio de las imágenes)
#   final/compresion/resultados/clasificacion.csv       -> precisión, sensibilidad y F1 de cada método y calidad


import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

from common.config import DATA_DIR
from common.io_utils import cargar_imagen, cargar_gt, obtener_rutas
from common.generar_gt_utils import mapa_gt
from final.preparacion_datos.particion import cargar_particion
from final.segmentacion.segmentar import rutas_final
from final.caracteristicas.caracteristicas import caracteristicas_una
from final.modelos import umbral as modulo_umbral
from final.modelos.baseline import aplicar as aplicar_baseline, metricas
from final.modelos.datos import CLASE_POSITIVA, SIN_PAREJA, preparar
from final.evaluacion.evaluar import BASELINE, cargar_umbrales, pipeline_de, puntaje

# Funciones del TP
from segmentation.preprocess import mascara_circular
from segmentation.a1_segmentacion_base import CLASES_ERITROCITOS
from color_stain.normalizacion import mediana_fondo
from color_stain.color_features import cargar_rangos


CALIDADES = [95, 85, 75, 50, 25, 10]   # las del anteproyecto
ORIGINAL = "original"                   # la imagen tal como viene en el dataset, sin recomprimir

# Procesos en paralelo (una imagen por proceso). Cada imagen ocupa unos 50 MB y el cálculo de la SSIM varias veces
# eso, así que con más procesos una computadora de 8 GB puede quedarse sin memoria.
N_PROCESOS = 3

CARPETA_DATOS = DATA_DIR / "final" / "compresion"                       # características (pesadas, no se suben)
CARPETA_RESULTADOS = Path(__file__).resolve().parent / "resultados"    # tablas de resultados (livianas, se suben)
ARCHIVO_CALIDAD = CARPETA_RESULTADOS / "calidad_imagen.csv"


# Función recomprimir: guarda la imagen en JPEG con la calidad pedida (en memoria, sin escribir archivos) y la vuelve
# a leer. Devuelve la imagen comprimida y cuántos bytes ocupa el archivo JPEG.
def recomprimir(imagen_rgb, calidad):

    ok, archivo = cv2.imencode(".jpg", cv2.cvtColor(imagen_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, calidad])
    if not ok:
        raise ValueError(f"No se pudo comprimir con calidad {calidad}")

    comprimida = cv2.cvtColor(cv2.imdecode(archivo, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return comprimida, archivo.size


# Función mapa_ssim: SSIM de cada píxel entre dos imágenes en escala de grises (Wang et al., 2004).
# Compara, en una ventana gaussiana de 11 x 11 (σ = 1,5) alrededor de cada píxel, el brillo medio, el contraste y la
# estructura de las dos imágenes. 1 = iguales. Es la misma fórmula que structural_similarity de scikit-image con
# gaussian_weights=True, pero calculada con OpenCV en float32, porque la de scikit-image usa float64 y con imágenes
# de 5312 x 2988 ocupa más de 1 GB por imagen.
def mapa_ssim(a, b):

    a = a.astype(np.float32)
    b = b.astype(np.float32)
    C1 = (0.01 * 255) ** 2   # constantes de la fórmula, para no dividir por cero en zonas planas
    C2 = (0.03 * 255) ** 2

    def suavizar(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)

    media_a, media_b = suavizar(a), suavizar(b)
    var_a = suavizar(a * a) - media_a ** 2
    var_b = suavizar(b * b) - media_b ** 2
    cov_ab = suavizar(a * b) - media_a * media_b

    return (((2 * media_a * media_b + C1) * (2 * cov_ab + C2)) /
            ((media_a ** 2 + media_b ** 2 + C1) * (var_a + var_b + C2)))


# Función calidad_imagen: cuánto se perdió al comprimir, comparando con la imagen sin recomprimir.
#   PSNR (dB): relación entre el valor máximo posible (255) y el error cuadrático medio. Más alto = menos error.
#   SSIM: similitud estructural promedio (1 = iguales). Se parece más que el PSNR a lo que percibe el ojo.
#   ΔE CIE76: distancia entre los colores en Lab, píxel a píxel, promediada adentro de los eritrocitos del GT.
#             Un ΔE de alrededor de 2,3 es la menor diferencia de color que se nota a simple vista.
# campo: campo circular del microscopio. eritrocitos: máscara de los eritrocitos del GT.
def calidad_imagen(original, comprimida, campo, eritrocitos):

    verde_o = original[:, :, 1]
    verde_c = comprimida[:, :, 1]

    error_cuadratico = np.mean((verde_o[campo].astype(float) - verde_c[campo].astype(float)) ** 2)
    psnr = 10 * np.log10(255 ** 2 / error_cuadratico) if error_cuadratico > 0 else np.inf

    ssim = float(mapa_ssim(verde_o, verde_c)[campo].mean())

    # Lab solo de los píxeles de los eritrocitos (convertir la imagen entera sería mucho más lento).
    # OpenCV necesita el RGB entre 0 y 1 en float32 para devolver L entre 0 y 100, y a y b en sus unidades reales.
    def lab(imagen):
        pixeles = imagen[eritrocitos].reshape(-1, 1, 3).astype(np.float32) / 255
        return cv2.cvtColor(pixeles, cv2.COLOR_RGB2Lab).reshape(-1, 3)

    delta_e = float(np.linalg.norm(lab(original) - lab(comprimida), axis=1).mean())

    return {"PSNR (dB)": psnr, "SSIM": ssim, "ΔE CIE76": delta_e}


# Función caracteristicas_celulas: características de las células de una imagen, con las máscaras ya guardadas.
# El recorte se arma igual que en la segmentación del TP (filtrar_y_extraer): la caja de la célula sobre la imagen,
# con el fondo en negro. Si la imagen es la original, sale el mismo recorte que se guardó al segmentar.
def caracteristicas_celulas(imagen_rgb, celulas_img, rutas, campo, rangos):

    # Color de fondo de la imagen (para normalizar el color de sus células), igual que en caracteristicas.py.
    # El campo circular es el de la imagen original, para que lo único que cambie sean los píxeles.
    fondo = mediana_fondo(imagen_rgb, campo)

    filas = []
    for _, celula in celulas_img.iterrows():
        mascara = cv2.imread(str(rutas["masks"] / f"{celula['cell_id']}.png"), cv2.IMREAD_GRAYSCALE)
        x, y, w, h = celula["bbox_x"], celula["bbox_y"], celula["bbox_w"], celula["bbox_h"]
        recorte = imagen_rgb[y:y + h, x:x + w] * (mascara > 0)[..., None]

        filas.append({"cell_id": celula["cell_id"], "patient_id": celula["patient_id"],
                      "image_id": celula["image_id"], "clase_gt": celula["clase_gt"],
                      **caracteristicas_una(recorte, mascara, fondo, rangos)})
    return filas


# Función procesar_imagen: para una imagen, calcula las características de sus células en la versión original y en
# cada calidad, y la calidad de cada versión comprimida. Es lo que se reparte entre los procesos.
# Devuelve: filas de calidad de imagen y {calidad: filas de características}.
def procesar_imagen(imagen, celulas_img, rutas, rangos):

    patient_id, image_id = imagen["patient_id"], imagen["image_id"]
    original = cargar_imagen(patient_id, image_id)
    campo = mascara_circular(original)

    anotaciones, _ = cargar_gt(patient_id, image_id)
    eritrocitos = mapa_gt(original.shape, anotaciones, clases=CLASES_ERITROCITOS) > 0

    tamano_original = obtener_rutas(patient_id, image_id)[0].stat().st_size   # el JPEG del dataset

    calidad = []
    caracteristicas = {ORIGINAL: caracteristicas_celulas(original, celulas_img, rutas, campo, rangos)}

    for q in CALIDADES:
        comprimida, n_bytes = recomprimir(original, q)
        calidad.append({"patient_id": patient_id, "image_id": image_id, "calidad": q,
                        "tamaño (MB)": n_bytes / 1e6, "tamaño original (MB)": tamano_original / 1e6,
                        **calidad_imagen(original, comprimida, campo, eritrocitos)})
        caracteristicas[q] = caracteristicas_celulas(comprimida, celulas_img, rutas, campo, rangos)

    return calidad, caracteristicas


# Función ruta_tabla: dónde se guardan las características de una calidad.
def ruta_tabla(calidad):
    return CARPETA_DATOS / f"caracteristicas_{calidad}.csv"


# Función calcular_tablas: recorre las imágenes de train (en paralelo) y guarda las tablas de características de
# cada calidad y la calidad de imagen promediada por calidad.
def calcular_tablas():

    rutas = rutas_final("train")
    if not rutas["csv"].is_file():
        raise FileNotFoundError(f"No existe {rutas['csv']}. Correr antes: python -m final.segmentacion.segmentar")

    celulas = pd.read_csv(rutas["csv"])
    celulas = celulas[celulas["clase_gt"] != SIN_PAREJA]   # solo las que tienen clase en el GT (decisión 4)
    rangos = cargar_rangos()
    imagenes = cargar_particion("train")

    print(f"Compresión: {len(imagenes)} imágenes de train, {len(celulas)} células con clase en el GT, "
          f"calidades {CALIDADES} (puede tardar más de media hora)\n", flush=True)

    # Una tarea por imagen. joblib devuelve los resultados en el mismo orden que las imágenes, así que las células
    # quedan en el mismo orden que en la tabla de características de train (eso hace que las particiones de la
    # validación cruzada sean las mismas que en evaluar.py).
    tareas = (delayed(procesar_imagen)(img, celulas[(celulas.patient_id == img["patient_id"]) &
                                                    (celulas.image_id == img["image_id"])], rutas, rangos)
              for img in imagenes)
    resultados = Parallel(n_jobs=N_PROCESOS, verbose=5)(tareas)

    CARPETA_DATOS.mkdir(parents=True, exist_ok=True)
    CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)

    # Calidad de imagen: promedio de las imágenes para cada calidad
    calidad = pd.DataFrame([fila for filas, _ in resultados for fila in filas])
    resumen = calidad.groupby("calidad", sort=False).mean(numeric_only=True)
    resumen["% del original"] = 100 * resumen["tamaño (MB)"] / resumen["tamaño original (MB)"]
    resumen.reindex(CALIDADES).round(3).to_csv(ARCHIVO_CALIDAD)

    for q in [ORIGINAL] + CALIDADES:
        tabla = pd.DataFrame([fila for _, por_calidad in resultados for fila in por_calidad[q]])
        tabla.to_csv(ruta_tabla(q), index=False)


# Función puntajes_por_calidad: puntaje de cada célula en cada calidad, con validación cruzada por paciente.
# En cada partición el modelo se entrena con las células ORIGINALES de los pacientes de entrenamiento y puntúa a los
# pacientes de validación en todas las calidades. Las particiones son las mismas que en evaluar.py y umbral.py
# (GroupKFold sobre las mismas células, en el mismo orden).
# Devuelve {calidad: puntajes}.
def puntajes_por_calidad(nombre_modelo, tablas):

    pipeline, metodo, conjunto = pipeline_de(nombre_modelo)
    X_original, y, pacientes = preparar(tablas[ORIGINAL], conjunto)
    X = {q: preparar(tabla, conjunto)[0] for q, tabla in tablas.items()}

    puntajes = {q: np.full(len(y), np.nan) for q in tablas}

    for entrenamiento, validacion in GroupKFold(n_splits=modulo_umbral.N_PARTICIONES).split(
            X_original, y, groups=pacientes):

        modelo = clone(pipeline).fit(X_original.iloc[entrenamiento], y[entrenamiento])

        for q in tablas:
            puntajes[q][validacion] = puntaje(modelo, X[q].iloc[validacion], metodo)

    return puntajes


# Función evaluar_clasificacion: precisión, sensibilidad y F1 de los tres métodos en cada calidad.
def evaluar_clasificacion(tablas):

    umbrales = cargar_umbrales()
    y = (tablas[ORIGINAL]["clase_gt"] == CLASE_POSITIVA).to_numpy()

    # Decisión de cada método en cada calidad
    decisiones = {}
    for nombre in modulo_umbral.CLASES:
        print(f"Validación cruzada de {nombre} sobre todas las calidades...", flush=True)
        puntajes = puntajes_por_calidad(nombre, tablas)
        decisiones[nombre] = {q: puntajes[q] >= umbrales[nombre] for q in tablas}
    decisiones[BASELINE] = {q: aplicar_baseline(tabla) for q, tabla in tablas.items()}

    return pd.DataFrame([{"modelo": nombre, "calidad": q, **metricas(y, decision)}
                         for nombre, por_calidad in decisiones.items()
                         for q, decision in por_calidad.items()])


# Función estudio_compresion: principal. Calcula (o lee) las características de cada calidad y clasifica.
def estudio_compresion(recalcular=False):

    archivos = [ruta_tabla(q) for q in [ORIGINAL] + CALIDADES] + [ARCHIVO_CALIDAD]
    if recalcular or not all(archivo.is_file() for archivo in archivos):
        calcular_tablas()
    else:
        print(f"Se reusan las características de {CARPETA_DATOS} (para recalcularlas: --recalcular)\n")

    tablas = {q: pd.read_csv(ruta_tabla(q)) for q in [ORIGINAL] + CALIDADES}

    # Todas las tablas tienen que tener las mismas células en el mismo orden
    for q, tabla in tablas.items():
        if not tabla["cell_id"].equals(tablas[ORIGINAL]["cell_id"]):
            raise ValueError(f"Las células de la calidad {q} no coinciden con las de la original")

    clasificacion = evaluar_clasificacion(tablas)
    clasificacion.round(4).to_csv(CARPETA_RESULTADOS / "clasificacion.csv", index=False)

    print("\nTamaño y pérdida de calidad (promedio de las imágenes):")
    print(pd.read_csv(ARCHIVO_CALIDAD).to_string(index=False))
    print("\nClasificación (validación cruzada por paciente, modelos entrenados con las imágenes originales):")
    print(clasificacion.round(3).to_string(index=False))
    print(f"\nGuardado en {CARPETA_RESULTADOS}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Efecto de la compresión JPEG sobre la clasificación (solo train).")
    parser.add_argument("--recalcular", action="store_true", help="vuelve a calcular las características de todas las calidades")
    estudio_compresion(parser.parse_args().recalcular)

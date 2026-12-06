# Función del archivo: calcula las características cromática y de textura de cada célula segmentada y las guarda en una tabla (una fila por célula).
# Se corre desde la carpeta principal del repo, después de segmentar: python -m final.caracteristicas.caracteristicas   (solo train)

# Las características son las del TP más la wavelet. Las del TP se calculan importando sus funciones, sin cambios:
#   - Color: caracteristicas_celula (recorte normalizado por el fondo, con la referencia de train del TP).
#   - Textura: glcm_celula (canal verde del recorte original).
#   - Wavelet (nueva): energía de detalle de 4 niveles, para 3 wavelets madre (ver wavelet.py).
# Las funciones del TP devuelven todas sus características juntas (47 de color y 15 de textura), y en la tabla
# se guardan solo las que se usan (COLUMNAS_TABLA):
#   - Las 11 seleccionadas en el TP: 8 de color (COLOR_TP) y 3 de textura (TEXTURA_TP).
#   - n_manchas: no es de las 11, pero la necesita el baseline (regla del TP: n_manchas >= 1 y contrast_d3 >= 0,709).
#   - Las 12 de wavelet.
# Cada etapa toma de la tabla las columnas que usa:
#   - Baseline (regla del TP, no se entrena): n_manchas y contrast_d3.
#   - Modelo A: las 11 del TP.
#   - Modelo B: las 11 del TP + la wavelet.

# Las 11 del TP se leen de b_metodo_elegido.json (el archivo con el método final del TP), no se escriben a mano.
# Se eligieron en el TP solo con sus 6 pacientes de train, que en el final también son de train: test no intervino.

# Genera:
#   data/final/caracteristicas/caracteristicas_{split}.csv -> una fila por célula: datos de la célula, clase del GT y características
#   final/caracteristicas/resultados/auc_{split}.csv       -> chequeo: qué tan bien separa cada característica (AUC), solo train


import json

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

from common.config import DATA_DIR, LABEL_PARASITIZED, LABEL_UNINFECTED
from common.io_utils import cargar_imagen, cargar_celula
from final.preparacion_datos.particion import cargar_particion
from final.segmentacion.segmentar import rutas_final
from final.caracteristicas.wavelet import wavelet_celula, nombres_columnas, MADRES, N_NIVELES

# Funciones del TP
from segmentation.preprocess import mascara_circular
from color_stain.normalizacion import mediana_fondo
from color_stain.color_features import caracteristicas_celula, cargar_rangos
from texture_eval.glcm_features import glcm_celula
from texture_eval.clasificacion_pred import RUTA_DECISION


# Carpetas de salida
CARPETA_DATOS = DATA_DIR / "final" / "caracteristicas"                   # la tabla (pesada, no se sube)
CARPETA_RESULTADOS = Path(__file__).resolve().parent / "resultados"     # el chequeo de AUC (liviano, se sube)

# Las 11 características seleccionadas en el TP (8 de color y 3 de textura)
with open(RUTA_DECISION, encoding="utf-8") as archivo:
    _metodo_tp = json.load(archivo)
COLOR_TP = _metodo_tp["sel_color"]    # b_rel_p1, contraste_G_mancha, a_desvio, G_hist_0, frac_violeta, b_desvio, b_hist_2, a_p95
TEXTURA_TP = _metodo_tp["sel_tex"]    # contrast_d3, entropy_d2, correlation_d1


# Función columnas_wavelet: nombres de las columnas de wavelet de una wavelet madre.
# Los nombres los define wavelet.py, así quedan en un solo lugar: son 3 estadísticos (energía, entropía y
# desvío) por cada uno de los 4 niveles, o sea wav_db2_energia1 ... wav_db2_desvio4.
def columnas_wavelet(madre):
    return nombres_columnas(madre)


# Columnas que se guardan en la tabla, además de los datos de cada célula (cell_id, paciente, clase del GT...)
WAVELET = [c for madre in MADRES for c in columnas_wavelet(madre)]   # 12 por madre, 36 en total
COLUMNAS_TABLA = COLOR_TP + TEXTURA_TP + ["n_manchas"] + WAVELET


# Función caracteristicas_una: calcula color, textura y wavelet de UNA CÉLULA. 
# fondo: color de fondo de su imagen (se calcula una vez por imagen). rangos: rangos de color del TP (se cargan una vez).
# Si alguna parte no se puede calcular (máscara vacía), sus columnas quedan vacías (NaN) en la tabla.
# Devuelve: un diccionario con las características de esa célula, solo las de COLUMNAS_TABLA
def caracteristicas_una(recorte, mascara, fondo, rangos):

    color = caracteristicas_celula(recorte, mascara, fondo, rangos)  # las 47 de color (normaliza el recorte por el fondo adentro)
    textura = glcm_celula(recorte, mascara)                         # las 15 de textura (recorte original, igual que en el TP)
    wavelet = wavelet_celula(recorte, mascara)                      # las 12 de wavelet

    todas = {**(color or {}), **(textura or {}), **wavelet} #se juntan todas las características calculadas. 
    return {columna: todas.get(columna, np.nan) for columna in COLUMNAS_TABLA} #devuelve sólo las de COLUMNAS_TABLA (24): las 11 del TP (8 color, 3 textura), n_manchas y las 12 de wavelet


# Función calcular_conjunto: principal, calcula las características de todas las células segmentadas del conjunto llamando caracteristicas_una y guarda la tabla.
# Usa la lista de células que guardó segmentar.py (celulas.csv), así que hay que segmentar antes.
# permitir_test: test queda bloqueado. Solo main_final.py lo habilita, una única vez al final.
def calcular_conjunto(split="train", permitir_test=False):

    if split == "test" and not permitir_test:
        raise ValueError("Las características de test se calculan una única vez al final, desde main_final.py.")

    rutas = rutas_final(split)
    if not rutas["csv"].is_file():
        raise FileNotFoundError(f"No existe {rutas['csv']}. Correr antes: python -m final.segmentacion.segmentar")

    celulas = pd.read_csv(rutas["csv"])
    rangos = cargar_rangos()  # rangos de color del TP (oscuro, violeta e histogramas), calculados con su train

    imagenes = cargar_particion(split)
    print(f"Características de {split}: {len(celulas)} células de {len(imagenes)} imágenes\n")

    filas = []
    for i, imagen in enumerate(imagenes, start=1):
        patient_id, image_id = imagen["patient_id"], imagen["image_id"]

        # Color de fondo de la imagen entera (para normalizar el color de sus células), igual que main.py del TP
        imagen_rgb = cargar_imagen(patient_id, image_id)
        fondo = mediana_fondo(imagen_rgb, mascara_circular(imagen_rgb))

        celulas_img = celulas[(celulas.patient_id == patient_id) & (celulas.image_id == image_id)]
        for _, celula in celulas_img.iterrows():
            recorte, mascara = cargar_celula(rutas, celula["cell_id"])
            filas.append({**celula.to_dict(), **caracteristicas_una(recorte, mascara, fondo, rangos)})

        print(f"[{i:2d}/{len(imagenes)}] {patient_id} / {image_id}: {len(celulas_img)} células")

    tabla = pd.DataFrame(filas)

    CARPETA_DATOS.mkdir(parents=True, exist_ok=True)
    ruta_tabla = CARPETA_DATOS / f"caracteristicas_{split}.csv"
    tabla.to_csv(ruta_tabla, index=False)
    print(f"\nGuardado: {ruta_tabla} ({tabla.shape[0]} células, {tabla.shape[1]} columnas)")

    # Células a las que no se les pudo calcular alguna característica (no debería pasar)
    incompletas = tabla[COLUMNAS_TABLA].isna().any(axis=1).sum()
    if incompletas:
        print(f"Atención: {incompletas} células con alguna característica vacía (NaN)")

    if split == "train":
        mostrar_auc(tabla)
    return tabla


# Función mostrar_auc: chequeo rápido. Para cada característica, qué tan bien separa
# parasitadas de no infectadas por sí sola (AUC), en las células de train que tienen clase del GT.
# Sirve para ver si la wavelet separa algo antes de entrenar. Se informa como el TP: si la característica es
# menor en las parasitadas, se da 1 - AUC (así 0,5 = no separa y 1 = separa perfecto, en los dos sentidos).
def mostrar_auc(tabla):

    con_clase = tabla[tabla.clase_gt.isin([LABEL_PARASITIZED, LABEL_UNINFECTED])]  # sin las "sin_pareja"
    es_parasitada = (con_clase.clase_gt == LABEL_PARASITIZED).astype(int)

    grupos = {"color TP": COLOR_TP, "textura TP": TEXTURA_TP}
    grupos.update({f"wavelet {m}": columnas_wavelet(m) for m in MADRES})

    filas = []
    for grupo, columnas in grupos.items():
        for columna in columnas:
            valores = con_clase[columna]
            validos = valores.notna()
            auc = roc_auc_score(es_parasitada[validos], valores[validos])
            filas.append({
                "grupo": grupo,
                "caracteristica": columna,
                "AUC": round(max(auc, 1 - auc), 3),
                "sentido": "mayor en parasitadas" if auc >= 0.5 else "menor en parasitadas",
            })

    auc_df = pd.DataFrame(filas)
    CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    auc_df.to_csv(CARPETA_RESULTADOS / "auc_train.csv", index=False)

    print(f"\nAUC de cada característica en train ({es_parasitada.sum()} parasitadas, "
          f"{(es_parasitada == 0).sum()} no infectadas):")
    print(auc_df.to_string(index=False))


if __name__ == "__main__":
    calcular_conjunto("train")

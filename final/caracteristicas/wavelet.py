# Función del archivo: característica nueva del final, la energía wavelet de cada eritrocito (DWT 2D).
# La usa caracteristicas.py, que arma la tabla de características de todas las células.

# Idea (clase de Wavelet, Parte 1): la DWT pasa la imagen por un filtro pasa-altos y uno pasa-bajos y la submuestrea.
#   - Lo que sale del pasa-altos es el DETALLE (los cambios de intensidad de ese tamaño).
#   - Lo que sale del pasa-bajos es la APROXIMACIÓN (la imagen más gruesa), y se vuelve a descomponer en el nivel siguiente.
# Cada nivel mira detalles del doble de tamaño que el anterior. Una célula sana es lisa (poco detalle);
# una parasitada tiene un punto o anillo oscuro, que aumenta el detalle en los niveles del tamaño del parásito.

# Decisiones:
#   1. Canal verde del recorte original: el mismo que usa la textura GLCM del TP (más contraste en Giemsa).
#   2. 4 niveles: cubren detalles de ~2 a ~32 px. El parásito más chico que detecta el TP es una mancha de 50 px
#      (unos 8 px de diámetro); más allá de 32 px ya es la célula entera (unos 127 px), no el parásito.
#   3. Wavelets madre: Haar, Daubechies 2 (db2) y Coiflet 1 (coif1), las tres de la clase. Se calculan las tres
#      y en la etapa de modelos se elige con train (la clase dice que la limitación es elegir bien la wavelet madre).
#   4. Energía = promedio de los coeficientes de detalle al cuadrado, sumando las 3 orientaciones (horizontal,
#      vertical y diagonal). Se suman porque la célula puede estar en cualquier orientación (igual que en la GLCM
#      del TP, que promedia los 4 ángulos). Es un promedio y no una suma, para que no dependa del tamaño de la célula.

import warnings

import cv2
import numpy as np
import pywt

N_NIVELES = 4
MADRES = ["haar", "db2", "coif1"]

# Erosión de la máscara: la misma que usa la máscara de manchas del TP (C3) para no contar el borde de la célula,
# que es más oscuro que el citoplasma y daría mucho detalle aunque la célula esté sana
EROSION = 5


# Función preparar_verde: canal verde del recorte, con el fondo relleno con la mediana de la célula.
# El recorte del TP tiene el fondo en negro: sin rellenarlo, el salto célula -> negro sería el detalle más grande de todos.
def preparar_verde(recorte_rgb, mascara):
    verde = recorte_rgb[:, :, 1].astype(float)
    dentro = mascara > 0
    verde[~dentro] = np.median(verde[dentro])
    return verde


# Función energia_wavelet: energía del detalle de cada nivel, para una wavelet madre.
# Devuelve un diccionario {wav_<madre>_e1: ..., wav_<madre>_e4: ...}. El nivel 1 es el detalle más fino.
def energia_wavelet(recorte_rgb, mascara, madre):

    verde = preparar_verde(recorte_rgb, mascara)

    # Máscara achicada (sin el borde de la célula)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * EROSION + 1, 2 * EROSION + 1))
    dentro = cv2.erode((mascara > 0).astype(np.uint8), kernel)

    # DWT 2D de 4 niveles. coef = [aproximación 4, detalle 4, detalle 3, detalle 2, detalle 1]
    # Cada detalle es una terna (horizontal, vertical, diagonal)
    # Aviso de PyWavelets que se silencia: "Level value of 4 is too high". Sale con coif1 (la wavelet más ancha) en las
    # células de menos de 80 px de lado (34 de 15.218 en train): el nivel 4 queda influido por el borde del recorte.
    # El valor se calcula igual; es una limitación menor (ver informe, sección 4.6). Con Haar y db2 no pasa.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Level value of")
        coef = pywt.wavedec2(verde, madre, level=N_NIVELES)

    energias = {}
    for nivel in range(1, N_NIVELES + 1):
        horizontal, vertical, diagonal = coef[-nivel]  # coef[-1] es el nivel 1, coef[-2] el nivel 2...
        detalle = horizontal ** 2 + vertical ** 2 + diagonal ** 2

        # La máscara se achica al tamaño de los coeficientes de este nivel (cada nivel tiene la mitad de tamaño)
        dentro_nivel = cv2.resize(dentro, (detalle.shape[1], detalle.shape[0]), interpolation=cv2.INTER_NEAREST) > 0

        # Si la célula es muy chica puede no quedar ningún coeficiente adentro: se deja vacío (NaN)
        energias[f"wav_{madre}_e{nivel}"] = detalle[dentro_nivel].mean() if dentro_nivel.any() else np.nan

    return energias


# Función wavelet_celula: energía de los 4 niveles para las 3 wavelets madre (12 valores por célula)
def wavelet_celula(recorte_rgb, mascara):
    resultado = {}
    for madre in MADRES:
        resultado.update(energia_wavelet(recorte_rgb, mascara, madre))
    return resultado

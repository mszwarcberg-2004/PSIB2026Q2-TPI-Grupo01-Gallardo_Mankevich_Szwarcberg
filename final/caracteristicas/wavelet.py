# Función del archivo: característica nueva del final, los descriptores wavelet de cada eritrocito (DWT 2D).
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
#   4. Tres descriptores por nivel, los que pide el anteproyecto (ver ESTADISTICOS más abajo): energía, entropía
#      y desvío estándar. Miden cosas distintas: cuánto detalle hay, cómo está repartido y cuánto varía.
#   5. Las tres orientaciones (horizontal, vertical y diagonal) se combinan en lugar de usarse por separado.
#      El anteproyecto las nombraba separadas, pero separar horizontal de vertical sería arbitrario: una célula
#      puede estar en cualquier orientación, y es la misma razón por la que la GLCM del TP promedia los 4 ángulos.

import warnings

import cv2
import numpy as np
import pywt

N_NIVELES = 4
MADRES = ["haar", "db2", "coif1"]
ESTADISTICOS = ["energia", "entropia", "desvio"]

# Erosión de la máscara: la misma que usa la máscara de manchas del TP (C3) para no contar el borde de la célula,
# que es más oscuro que el citoplasma y daría mucho detalle aunque la célula esté sana
EROSION = 5


# Función nombres_columnas: cómo se llaman las columnas de una wavelet madre en la tabla.
# Ejemplo para haar: wav_haar_energia1 ... wav_haar_desvio4 (12 columnas por madre).
# La usa datos.py para armar los conjuntos de características, así los nombres se definen en un solo lugar.
def nombres_columnas(madre):
    return [f"wav_{madre}_{est}{nivel}"
            for nivel in range(1, N_NIVELES + 1)
            for est in ESTADISTICOS]


# Función preparar_verde: canal verde del recorte, con el fondo relleno con la mediana de la célula.
# El recorte del TP tiene el fondo en negro: sin rellenarlo, el salto célula -> negro sería el detalle más grande de todos.
def preparar_verde(recorte_rgb, mascara):
    verde = recorte_rgb[:, :, 1].astype(float)
    dentro = mascara > 0
    verde[~dentro] = np.median(verde[dentro])
    return verde


# Función descriptores_nivel: los tres estadísticos de un nivel, a partir de sus coeficientes de detalle.
#   energia  -> promedio de los coeficientes al cuadrado: cuánto detalle hay a esa escala. Es un promedio y no
#               una suma para que no dependa del tamaño de la célula.
#   entropia -> entropía de Shannon de la distribución de energía entre los coeficientes. Dice si el detalle está
#               concentrado en unos pocos puntos (entropía baja, como una mancha de parásito) o repartido por
#               toda la célula (entropía alta, como el ruido). Se normaliza por log(n) para que no dependa de
#               cuántos coeficientes hay, que cambia con el tamaño de la célula.
#   desvio   -> desvío estándar de los coeficientes: cuánto varía el detalle dentro de la célula.
def descriptores_nivel(coeficientes):

    energia_por_coef = coeficientes ** 2

    # Entropía: se reparte la energía total como si fuera una distribución de probabilidad.
    total = energia_por_coef.sum()
    if total > 0 and coeficientes.size > 1:
        p = energia_por_coef / total
        p = p[p > 0]                                    # los ceros no aportan (0·log0 = 0)
        entropia = float(-(p * np.log(p)).sum() / np.log(coeficientes.size))
    else:
        entropia = 0.0

    return {
        "energia": float(energia_por_coef.mean()),
        "entropia": entropia,
        "desvio": float(coeficientes.std()),
    }


# Función wavelet_madre: los 12 descriptores (3 estadísticos x 4 niveles) de una wavelet madre.
# El nivel 1 es el detalle más fino.
def wavelet_madre(recorte_rgb, mascara, madre):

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

    resultado = {}

    for nivel in range(1, N_NIVELES + 1):

        horizontal, vertical, diagonal = coef[-nivel]   # coef[-1] es el nivel 1, coef[-2] el nivel 2...

        # La máscara se achica al tamaño de los coeficientes de este nivel (cada nivel tiene la mitad de tamaño)
        dentro_nivel = cv2.resize(dentro, (horizontal.shape[1], horizontal.shape[0]),
                                  interpolation=cv2.INTER_NEAREST) > 0

        if not dentro_nivel.any():
            # Si la célula es muy chica puede no quedar ningún coeficiente adentro: se deja vacío (NaN)
            for est in ESTADISTICOS:
                resultado[f"wav_{madre}_{est}{nivel}"] = np.nan
            continue

        # Las tres orientaciones se juntan en un solo vector de coeficientes: los descriptores se calculan
        # sobre el conjunto, sin distinguir dirección (decisión 5 del encabezado).
        coeficientes = np.concatenate([orientacion[dentro_nivel]
                                       for orientacion in (horizontal, vertical, diagonal)])

        for est, valor in descriptores_nivel(coeficientes).items():
            resultado[f"wav_{madre}_{est}{nivel}"] = valor

    return resultado


# Función wavelet_celula: los descriptores de las 3 wavelets madre (36 valores por célula)
def wavelet_celula(recorte_rgb, mascara):
    resultado = {}
    for madre in MADRES:
        resultado.update(wavelet_madre(recorte_rgb, mascara, madre))
    return resultado

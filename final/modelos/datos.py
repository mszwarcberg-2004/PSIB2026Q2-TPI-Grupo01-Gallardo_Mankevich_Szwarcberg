# Función del archivo: carga la tabla de características y la deja lista para entrenar (X, y, pacientes).
# No se corre solo: lo importan comparar.py, ajuste.py y evaluacion.py.

# Qué hace:
#   1. Lee la tabla que generó caracteristicas.py (una fila por célula segmentada).
#   2. Saca las células sin pareja en el GT (ver abajo).
#   3. Arma la matriz de características X, el vector de clases y, y el vector de pacientes.

# Las células "sin_pareja" son objetos que la segmentación detectó pero que no coinciden con ninguna célula
# del GT (IoU < 0,5): basura, fragmentos o células muy mal delimitadas. No tienen clase real, así que no se
# pueden usar para entrenar ni para medir la clasificación, y se sacan. En train son 405 de 15.218 (2,7 %).
# Igual se las cuenta en la evaluación final (evaluacion.py), porque en una imagen nueva el modelo las ve y
# si las llama parasitadas suman falsos positivos. La regla del TP llama parasitadas a 15 de esas 405 (3,7 %).

# Los pacientes se devuelven aparte porque la validación cruzada tiene que agrupar por paciente: las células de
# un mismo frotis comparten tinción, así que si quedaran repartidas entre entrenamiento y validación el modelo
# podría reconocer la preparación en vez del parásito, y el resultado daría mejor de lo que es.

# Conjuntos de características (CONJUNTOS): son la misma tabla, con distintas columnas. Sirven para dos cosas.
#   - "tp" contra "tp+<madre>": responde si la wavelet suma algo sobre las características del TP.
#   - "tp+haar" / "tp+db2" / "tp+coif1": elige la wavelet madre, que quedó pendiente de caracteristicas.py.
# n_manchas no entra en ningún conjunto: no es una de las 11 del TP (se descartó por redundante) y solo la usa
# el baseline. Área y circularidad tampoco: en el TP el área daba AUC 0,52, o sea que no separa las clases.


import pandas as pd

from common.config import DATA_DIR
from final.caracteristicas.caracteristicas import COLOR_TP, TEXTURA_TP, columnas_wavelet
from final.caracteristicas.wavelet import MADRES


CARPETA_DATOS = DATA_DIR / "final" / "caracteristicas"

CLASE_POSITIVA = "Parasitized"   # la clase que queremos detectar
SIN_PAREJA = "sin_pareja"        # células sin clase del GT

CARACTERISTICAS_TP = COLOR_TP + TEXTURA_TP   # las 11 del TP: 8 de color y 3 de textura

# Los conjuntos de características que se comparan en comparar.py
CONJUNTOS = {"tp": CARACTERISTICAS_TP}                     # las 11 del TP solas

for _madre in MADRES:                                      # haar, db2, coif1
    CONJUNTOS[f"tp+{_madre}"] = CARACTERISTICAS_TP + columnas_wavelet(_madre)   # 11 + 12: ¿la wavelet suma?

for _madre in MADRES:
    CONJUNTOS[_madre] = columnas_wavelet(_madre)           # solo 12: ¿la wavelet reemplaza a las del TP?

# Los tres grupos de conjuntos, para leer la comparación: cada uno responde una pregunta distinta.
CONJUNTO_BASE = "tp"
CONJUNTOS_TP_MAS_WAVELET = [f"tp+{m}" for m in MADRES]     # ¿agregar wavelet mejora lo que ya había?
CONJUNTOS_SOLO_WAVELET = list(MADRES)                      # ¿4 características de wavelet alcanzan para igualar a las 11 del TP?


# Función cargar: lee la tabla de un conjunto (train o test) y devuelve sus filas.
# solo_etiquetadas=True saca las células sin pareja en el GT (es lo que hace falta para entrenar y comparar).
# Para la evaluación final se llama con solo_etiquetadas=False, para poder contarlas como falsos positivos.
def cargar(split, solo_etiquetadas=True):

    ruta = CARPETA_DATOS / f"caracteristicas_{split}.csv"
    if not ruta.is_file():
        raise FileNotFoundError(
            f"No está la tabla de {split} ({ruta}). Se genera con: python -m final.main_final"
        )

    tabla = pd.read_csv(ruta)

    if solo_etiquetadas:
        tabla = tabla[tabla["clase_gt"] != SIN_PAREJA].reset_index(drop=True)

    return tabla


# Función preparar: a partir de la tabla, arma lo que reciben los modelos.
# conjunto: nombre de un conjunto de características de CONJUNTOS ("tp", "tp+haar", ...).
# Devuelve:
#   X        -> una fila por célula, una columna por característica
#   y        -> True si la célula es parasitada según el GT
#   pacientes -> de qué paciente es cada célula (para agrupar la validación cruzada)
def preparar(tabla, conjunto):

    if conjunto not in CONJUNTOS:
        raise ValueError(f"Conjunto desconocido: {conjunto}. Están: {list(CONJUNTOS)}")

    columnas = CONJUNTOS[conjunto]

    faltan = [c for c in columnas if c not in tabla.columns]
    if faltan:
        raise ValueError(f"A la tabla le faltan columnas: {faltan}")

    X = tabla[columnas]
    y = (tabla["clase_gt"] == CLASE_POSITIVA).values
    pacientes = tabla["patient_id"].values

    return X, y, pacientes


# Si se ejecuta el archivo directamente, muestra un resumen de la tabla de train (chequeo rápido).
if __name__ == "__main__":

    tabla_completa = cargar("train", solo_etiquetadas=False)
    tabla = cargar("train")

    print(f"Tabla de train: {len(tabla_completa)} células segmentadas")
    print(tabla_completa["clase_gt"].value_counts().to_string())
    print(f"\nPara entrenar quedan {len(tabla)} células "
          f"de {tabla['patient_id'].nunique()} pacientes")

    X, y, pacientes = preparar(tabla, "tp")
    print(f"  parasitadas: {y.sum()} ({100 * y.mean():.1f} %)")

    print("\nConjuntos de características:")
    for nombre, columnas in CONJUNTOS.items():
        print(f"  {nombre:10s} {len(columnas):2d} características")

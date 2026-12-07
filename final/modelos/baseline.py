# Función del archivo: aplica la regla de clasificación del TP a la tabla de características, como punto de comparación.
# Se corre desde la carpeta principal del repo: python -m final.modelos.baseline   (solo train)

# Por qué está. Todo el trabajo del final se apoya en que los modelos mejoran sobre la regla del TP. Para que esa
# comparación exista hace falta poder correr la regla sobre las mismas células y con las mismas métricas que los
# modelos. Eso es lo que hace este archivo.

# La regla no se reescribe acá: se leen sus dos condiciones del archivo donde el TP las dejó guardadas
# (b_metodo_elegido.json) y se aplican a las columnas de la tabla. Si se copiara la regla, en algún momento las
# dos versiones se desincronizarían y la comparación dejaría de ser válida.

# La regla del TP es "C5 AND textura": una célula es parasitada si cumple las dos condiciones a la vez.
#   1. n_manchas >= 1       -> tiene al menos una mancha oscura dentro de la célula (criterio cromático, C5).
#   2. contrast_d3 >= 0,709 -> contraste GLCM a distancia 3 por encima del umbral elegido en el TP.
# Los dos umbrales se ajustaron en el TP con sus 6 pacientes de train, que en el final también son de train.

# Una aclaración para leer la comparación: la regla juega con ventaja. Sus umbrales se eligieron con 6 de los 25
# pacientes de train, así que sobre esos ya vio los datos, mientras que los modelos se miden con validación
# cruzada, o sea sobre pacientes que no vieron. Si aun así la regla pierde, la diferencia es real.

# Genera:
#   final/modelos/resultados/baseline_train.csv -> las métricas de la regla, en el mismo formato que umbral_pca_train.csv


import json

import pandas as pd
from pathlib import Path

from final.modelos.datos import CLASE_POSITIVA, cargar
from texture_eval.clasificacion_pred import RUTA_DECISION


CARPETA_RESULTADOS = Path(__file__).resolve().parent / "resultados"


# Función cargar_regla: lee del archivo del TP las dos condiciones de la regla.
# Devuelve el atributo de textura, su umbral y el sentido de la comparación (1 = mayor o igual).
def cargar_regla():

    with open(RUTA_DECISION, encoding="utf-8") as archivo:
        decision = json.load(archivo)

    if decision["metodo"] != "C5 AND textura":
        raise NotImplementedError(
            f"Este archivo aplica la regla 'C5 AND textura' del TP, y el método guardado es "
            f"'{decision['metodo']}'. Habría que adaptarlo.")

    return decision["regla_textura"]


# Función aplicar: devuelve, para cada fila de la tabla, si la regla la clasifica como parasitada.
def aplicar(tabla):

    regla = cargar_regla()

    tiene_mancha = tabla["n_manchas"] >= 1                                        # condición de color (C5)
    pasa_textura = regla["signo"] * tabla[regla["atributo"]] >= regla["umbral"]   # condición de textura

    return (tiene_mancha & pasa_textura).values


# Función metricas: cuenta aciertos y errores y calcula precisión, sensibilidad y F1.
# Se calculan a mano, y no con sklearn, para devolver también los conteos de células: con 550 parasitadas,
# un punto de sensibilidad son unas 5 células, y en conteos se lee mejor que en proporciones.
def metricas(y, prediccion):

    vp = int((prediccion & y).sum())
    fp = int((prediccion & ~y).sum())
    fn = int((~prediccion & y).sum())

    precision = vp / (vp + fp) if vp + fp else 0.0
    sensibilidad = vp / (vp + fn) if vp + fn else 0.0
    f1 = 2 * precision * sensibilidad / (precision + sensibilidad) if precision + sensibilidad else 0.0

    return {"precision": precision, "sensibilidad": sensibilidad, "F1": f1,
            "VP": vp, "FP": fp, "FN": fn}


# Función evaluar_baseline: aplica la regla a un conjunto y guarda sus métricas.
# Se llama con split="train" mientras se desarrolla; la evaluación final en test la hace evaluacion/.
def evaluar_baseline(split="train"):

    tabla = cargar(split)
    y = (tabla["clase_gt"] == CLASE_POSITIVA).values

    resultado = metricas(y, aplicar(tabla))

    print(f"Baseline (regla del TP) sobre {split}: {len(tabla)} células "
          f"de {tabla['patient_id'].nunique()} pacientes")
    print(f"  precisión {resultado['precision']:.3f} | sensibilidad {resultado['sensibilidad']:.3f} "
          f"| F1 {resultado['F1']:.3f}")
    print(f"  {resultado['VP']} parasitadas detectadas de {resultado['VP'] + resultado['FN']}, "
          f"con {resultado['FP']} falsos positivos")

    fila = pd.DataFrame([{"modelo": "Baseline (regla del TP)", "split": split, **resultado}])

    CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    ruta = CARPETA_RESULTADOS / f"baseline_{split}.csv"
    fila.to_csv(ruta, index=False)
    print(f"\nGuardado: {ruta}")

    return fila


if __name__ == "__main__":
    evaluar_baseline("train")

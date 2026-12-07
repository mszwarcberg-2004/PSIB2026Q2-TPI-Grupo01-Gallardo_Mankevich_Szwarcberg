# Función del archivo: elige el umbral de decisión de cada modelo.
# Se corre desde la carpeta principal del repo, después de ajuste.py: python -m final.modelos.umbral   (solo train)

# Por qué hace falta. Los modelos no dicen "parasitada" o "sana": devuelven un puntaje por célula. Random Forest
# devuelve una probabilidad entre 0 y 1; el SVM, la distancia al margen (puede ser negativa). Para convertir ese
# puntaje en una decisión hay que fijar a partir de qué valor se llama parasitada a una célula. Ese es el umbral.
# Hasta ahora no hizo falta porque PR-AUC resume el desempeño a lo largo de todos los umbrales posibles.

# Con qué criterio se elige. El umbral mueve el compromiso entre no perder parasitadas y no marcar sanas de más:
# bajarlo detecta más parasitadas pero suma falsos positivos, subirlo hace lo contrario. Se elige el umbral que
# maximiza F1 entre los que alcanzan al menos RECALL_MINIMO de sensibilidad. La restricción de sensibilidad es
# porque una parasitada que se pierde es un paciente infectado que no se detecta, mientras que un falso positivo
# se descarta en una revisión posterior.

# Sobre qué datos se elige. Sobre las predicciones de validación cruzada, no sobre el modelo entrenado con todo
# train. cross_val_predict devuelve, para cada célula, el puntaje que le dio un modelo que no vio a su paciente:
# con GroupKFold los pacientes de validación quedan afuera del entrenamiento de esa partición. Si el umbral se
# eligiera sobre las predicciones del modelo entrenado con todas las células, quedaría ajustado a células que el
# modelo ya vio y en test rendiría peor de lo esperado.

# Test no interviene en ningún momento.

# Pipeline. Se arma con pipeline.py (escalado -> PCA -> modelo), usando la cantidad de componentes que eligió
# ajuste.py para cada modelo. Si ese ajuste decidió no reducir, el paso de PCA queda como "passthrough".

# Genera:
#   final/modelos/resultados/umbral_pca_train.csv  -> el umbral elegido de cada modelo y sus métricas
#   final/modelos/resultados/curva_pr_pca_train.csv -> precisión y sensibilidad a lo largo de los umbrales (para la figura)


import json

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.svm import SVC

from common.config import SEED
from final.modelos.baseline import aplicar as aplicar_baseline, metricas
from final.modelos.datos import CLASE_POSITIVA, cargar, preparar
from final.modelos.pipeline import armar_pipeline

CARPETA_RESULTADOS = Path(__file__).resolve().parent / "resultados"
SUFIJO = "_pca" # Mismo sufijo que en ajuste.py: lee el ajuste con PCA si se coloca "_pca" y guarda los resultados aparte. Si esta vacío, lee los de sin PCA

N_PARTICIONES = 5
RECALL_MINIMO = 0.85         # sensibilidad mínima exigida al umbral

# El conjunto de características no se fija a mano: para cada modelo se toma aquel con el que mejor rindió en
# ajuste.py. Hace falta porque los dos no coinciden: Random Forest rinde mejor con haar y el SVM con db2, así
# que forzarlos a compartir conjunto dejaría a uno de los dos peor de lo que puede estar.

# Cómo pide cada modelo su puntaje. Random Forest da probabilidad de ser parasitada; el SVM, distancia al margen
# (se ajustó con probability=False porque calcular probabilidades lo vuelve mucho más lento, y para ordenar
# células y fijar un umbral la distancia alcanza).
CLASES = {
    "Random Forest": (RandomForestClassifier, "predict_proba"),
    "SVM": (SVC, "decision_function"),
}

# Función cargar_ajuste: lee el archivo que dejó ajuste.py con los resultados de todas las búsquedas.
def cargar_ajuste():

    ruta = CARPETA_RESULTADOS / f"ajuste{SUFIJO}_train.json"
    if not ruta.is_file():
        raise FileNotFoundError(f"Falta {ruta}. Se genera con: python -m final.modelos.ajuste")

    with open(ruta, encoding="utf-8") as archivo:
        return json.load(archivo)


# Función mejor_conjunto: de todas las búsquedas de un modelo, devuelve la del conjunto con mejor PR-AUC.
# Las claves del archivo tienen la forma "Random Forest | tp+haar", así que se filtran por el nombre del modelo.
# Devuelve el nombre del conjunto, los hiperparámetros, la cantidad de componentes del PCA (None si no se
# redujo) y el PR-AUC con el que ganó.
def mejor_conjunto(nombre_modelo, ajuste):

    busquedas = {clave.split(" | ")[1]: valor for clave, valor in ajuste.items()
                 if clave.split(" | ")[0] == nombre_modelo}

    if not busquedas:
        raise KeyError(f"No hay búsquedas de '{nombre_modelo}' en el ajuste. Hay: {list(ajuste)}")

    conjunto = max(busquedas, key=lambda c: busquedas[c]["pr_auc"])
    elegido = busquedas[conjunto]

    return conjunto, elegido["parametros"], elegido.get("n_componentes"), elegido["pr_auc"]


# Función configuracion: lo que define al modelo final de un modelo, leído del ajuste.
# La usan evaluar.py y guardar.py, que necesitan rearmar exactamente el mismo pipeline que se midió acá.
# Devuelve el nombre del conjunto de características, los hiperparámetros y la cantidad de componentes del PCA
# (None si ese modelo no reduce). Cada modelo tiene su propio conjunto, así que hay que pedirla por modelo.
def configuracion(nombre_modelo):

    conjunto, parametros, n_componentes, _ = mejor_conjunto(nombre_modelo, cargar_ajuste())

    return conjunto, parametros, n_componentes


# Función puntajes_validacion: devuelve el puntaje de cada célula, dado por un modelo que no vio a su paciente.
# Es lo que permite elegir el umbral sin mirar test y sin que el modelo se evalúe sobre células que ya entrenó.
def puntajes_validacion(nombre_modelo, parametros, n_componentes, X, y, pacientes):

    clase, metodo = CLASES[nombre_modelo]

    modelo = clase(random_state=SEED, **parametros)
    pipeline = armar_pipeline(modelo, n_componentes)

    puntajes = cross_val_predict(
        pipeline, X, y,
        groups=pacientes,
        cv=GroupKFold(n_splits=N_PARTICIONES),
        method=metodo,
        n_jobs=-1,
    )

    # predict_proba devuelve dos columnas (sana y parasitada); nos queda la segunda.
    if metodo == "predict_proba":
        puntajes = puntajes[:, 1]

    return puntajes

# Función elegir_umbral: recorre todos los umbrales posibles y se queda con el mejor según el criterio.
# Devuelve el umbral elegido, sus métricas, y la curva completa para graficarla después.
def elegir_umbral(y, puntajes):

    # precision_recall_curve devuelve un punto por cada umbral que cambia la decisión de alguna célula.
    # El último punto no tiene umbral asociado (es el caso de marcar todo como sana), así que se recorta.
    precision, sensibilidad, umbrales = precision_recall_curve(y, puntajes)
    precision, sensibilidad = precision[:-1], sensibilidad[:-1]

    f1 = np.divide(2 * precision * sensibilidad, precision + sensibilidad,
                   out=np.zeros_like(precision), where=(precision + sensibilidad) > 0)

    curva = pd.DataFrame({"umbral": umbrales, "precision": precision,
                          "sensibilidad": sensibilidad, "F1": f1})

    # De los umbrales que cumplen la sensibilidad mínima, el de mayor F1.
    cumplen = curva[curva["sensibilidad"] >= RECALL_MINIMO]

    if cumplen.empty:
        # No debería pasar, pero si ningún umbral llega a la sensibilidad pedida se avisa y se usa el de mayor F1,
        # para que el resultado quede registrado en lugar de cortar la ejecución.
        print(f"      Aviso: ningún umbral alcanza sensibilidad {RECALL_MINIMO}. "
              f"La máxima posible es {curva['sensibilidad'].max():.3f}. Se usa el de mayor F1.")
        cumplen = curva

    elegido = cumplen.loc[cumplen["F1"].idxmax()]

    return elegido, curva


# Función calcular_umbrales: lo hace para los dos modelos y guarda los resultados.
def calcular_umbrales():

    tabla = cargar("train")
    ajuste = cargar_ajuste()

    # y y pacientes no dependen del conjunto de características, así que se calculan una vez.
    _, y, pacientes = preparar(tabla, next(iter(ajuste)).split(" | ")[1])

    print(f"Umbral sobre train: {len(tabla)} células de {tabla['patient_id'].nunique()} pacientes")
    print(f"Sensibilidad mínima exigida: {RECALL_MINIMO}\n")

    filas = []
    curvas = []

    for nombre_modelo in CLASES:

        conjunto, parametros, n_componentes, pr_auc = mejor_conjunto(nombre_modelo, ajuste)
        X, _, _ = preparar(tabla, conjunto)

        print(f"--- {nombre_modelo}")
        print(f"    conjunto {conjunto} ({X.shape[1]} características), PR-AUC {pr_auc:.3f}")
        print(f"    PCA: {'no reduce' if n_componentes is None else f'{n_componentes} componentes'}")

        puntajes = puntajes_validacion(nombre_modelo, parametros, n_componentes, X, y, pacientes)
        elegido, curva = elegir_umbral(y, puntajes)

        # Cuántas células caen de cada lado con el umbral elegido, para leer el resultado en células y no solo
        # en proporciones: con 550 parasitadas, un punto de sensibilidad son unas 5 células.
        predicho = puntajes >= elegido["umbral"]
        conteos = metricas(y, predicho)

        print(f"    umbral {elegido['umbral']:.4f}")
        print(f"    precisión {conteos['precision']:.3f} | sensibilidad {conteos['sensibilidad']:.3f} "
              f"| F1 {conteos['F1']:.3f}")
        print(f"    {conteos['VP']} parasitadas detectadas de {conteos['VP'] + conteos['FN']}, "
              f"con {conteos['FP']} falsos positivos")

        filas.append({
            "modelo": nombre_modelo,
            "conjunto": conjunto,
            "umbral": elegido["umbral"],
            "componentes PCA": "sin PCA" if n_componentes is None else n_componentes,
            **conteos,
        })

        curva.insert(0, "modelo", nombre_modelo)
        curvas.append(curva)

    # El baseline se agrega a la misma tabla para que la comparación quede generada por el código y no a mano.
    # No tiene umbral porque es una regla fija: o cumple las dos condiciones o no.
    print("\n--- Baseline (regla del TP)")
    conteos_baseline = metricas(y, aplicar_baseline(tabla))
    print(f"    precisión {conteos_baseline['precision']:.3f} | "
          f"sensibilidad {conteos_baseline['sensibilidad']:.3f} | F1 {conteos_baseline['F1']:.3f}")
    print(f"    {conteos_baseline['VP']} parasitadas detectadas de "
          f"{conteos_baseline['VP'] + conteos_baseline['FN']}, con {conteos_baseline['FP']} falsos positivos")

    filas.append({"modelo": "Baseline (regla del TP)", "conjunto": "regla fija",
                  "umbral": float("nan"), **conteos_baseline})

    resultados = pd.DataFrame(filas).sort_values("F1", ascending=False).reset_index(drop=True)

    CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    resultados.to_csv(CARPETA_RESULTADOS / f"umbral{SUFIJO}_train.csv", index=False)
    pd.concat(curvas, ignore_index=True).to_csv(CARPETA_RESULTADOS / f"curva_pr{SUFIJO}_train.csv", index=False)

    print("\n\nComparación sobre las mismas células de train:")
    print(resultados.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nLa regla juega con ventaja: sus umbrales se ajustaron en el TP con 6 de estos 25 pacientes,")
    print("mientras que los modelos están medidos sobre pacientes que no vieron (validación cruzada).")

    print(f"\nGuardado: {CARPETA_RESULTADOS / f'umbral{SUFIJO}_train.csv'}")

    return resultados


if __name__ == "__main__":
    calcular_umbrales()

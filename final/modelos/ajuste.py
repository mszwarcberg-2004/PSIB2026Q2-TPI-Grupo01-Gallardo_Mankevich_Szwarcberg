# Función del archivo: ajusta los hiperparámetros de los dos modelos elegidos, sobre los dos conjuntos de características.
# Se corre desde la carpeta principal del repo, después de comparar.py: python -m final.modelos.ajuste   (solo train)

# Qué se ajusta y por qué:
#   - Dos modelos, de familias distintas, que fueron los mejores en comparar.py:
#       Random Forest (ensamble de árboles), PR-AUC 0,805
#       SVM (máximo margen con kernel),      PR-AUC 0,746
#     Se ajustan los dos, no solo el mejor para ver si ajustando los hiperparametros eso cambia
#   - Dos conjuntos de características: "tp" (las 11, sin wavelet) y "tp+haar" (las 11 más los 4 niveles de Haar,
#     que fue la mejor de las tres wavelets). Son los dos extremos de la pregunta que quedó abierta: con los
#     hiperparámetros ya ajustados, ¿la wavelet mejora o no? Los otros dos conjuntos con wavelet son la misma
#     pregunta con una wavelet peor, así que no hace falta ajustarlos.

# Son 2 modelos x 2 conjuntos = 4 búsquedas.

# Cómo se busca:
#   - Búsqueda aleatoria (RandomizedSearchCV): prueba N combinaciones sorteadas del espacio de parámetros.
#     Se usa en lugar de probar todas porque el espacio es grande y el SVM es lento con 14.813 células.
#   - La misma validación cruzada que en comparar.py: 5 particiones agrupadas por paciente, y PR-AUC como métrica.
#   - El escalado sigue adentro del Pipeline, así se reajusta en cada partición y no hay fuga.

# El desbalance (3,7 % de parasitadas) se trata acá, no antes: class_weight entra como un parámetro más de la
# búsqueda, de modo que sea la validación cruzada la que decida si conviene pesar más la clase minoritaria.

# El SVM se busca con probability=False, que es mucho más rápido: en vez de probabilidades devuelve la distancia
# al margen (decision_function), que alcanza para ordenar las células y para PR-AUC. El umbral de decisión se
# elige después sobre ese puntaje, no sobre una probabilidad.

# Genera:
#   final/modelos/resultados/ajuste_train.csv  -> una fila por búsqueda: mejor PR-AUC y parámetros elegidos
#   final/modelos/resultados/ajuste_train.json -> los mejores parámetros, para que los lea la etapa siguiente


import json
import warnings

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common.config import SEED
from final.modelos.datos import cargar, preparar


CARPETA_RESULTADOS = Path(__file__).resolve().parent / "resultados"

N_PARTICIONES = 5
CONJUNTOS_A_AJUSTAR = ["tp", "tp+haar"]

# Los parámetros se escriben con el prefijo "modelo__" porque el modelo es un paso del Pipeline.
#
# Random Forest. Qué controla cada uno:
#   n_estimators     -> cuántos árboles. Más árboles estabilizan el resultado, a costa de tiempo.
#   max_depth        -> hasta dónde crece cada árbol. None es sin límite.
#   min_samples_leaf -> mínimo de células en una hoja. Subirlo evita hojas armadas con 1 o 2 células.
#   max_features     -> cuántas características mira cada corte. Es lo que hace distintos a los árboles entre sí.
#   class_weight     -> cuánto pesa cada clase. balanced compensa el desbalance; None lo deja como está.
RF_PARAMETROS = {
    "modelo__n_estimators": [200, 400, 600, 800],
    "modelo__max_depth": [None, 10, 20, 30],
    "modelo__min_samples_leaf": [1, 2, 5, 10],
    "modelo__max_features": ["sqrt", "log2", 0.3],
    "modelo__class_weight": [None, "balanced", "balanced_subsample"],
}

# SVM. Qué controla cada uno:
#   C            -> cuánto se penaliza equivocarse. C chico da una frontera más suave; C grande, más pegada a los datos.
#   gamma        -> cuán lejos llega la influencia de cada célula en el kernel radial.
#   kernel       -> rbf permite una frontera curva; linear, una recta.
#   class_weight -> igual que arriba.
SVM_PARAMETROS = {
    "modelo__C": [0.1, 1, 10, 100],
    "modelo__gamma": ["scale", "auto", 0.01, 0.1],
    "modelo__kernel": ["rbf", "linear"],
    "modelo__class_weight": [None, "balanced"],
}

# n_iteraciones: cuántas combinaciones se sortean. El SVM lleva menos porque cada ajuste es mucho más lento.
MODELOS = {
    "Random Forest": {
        "modelo": RandomForestClassifier(random_state=SEED, n_jobs=-1),
        "parametros": RF_PARAMETROS,
        "n_iteraciones": 30,
    },
    "SVM": {
        "modelo": SVC(random_state=SEED),      # probability=False: devuelve distancia al margen, es más rápido
        "parametros": SVM_PARAMETROS,
        "n_iteraciones": 20,
    },
}


# Función buscar: hace una búsqueda de hiperparámetros y devuelve el mejor resultado.
# Devuelve el PR-AUC de la mejor combinación, su desvío entre particiones, y los parámetros elegidos.
def buscar(config, X, y, pacientes):

    pipeline = Pipeline([
        ("escalado", StandardScaler()),
        ("modelo", config["modelo"]),
    ])

    busqueda = RandomizedSearchCV(
        pipeline,
        param_distributions=config["parametros"],
        n_iter=config["n_iteraciones"],
        scoring="average_precision",                    # PR-AUC, la métrica con la que se decide
        cv=GroupKFold(n_splits=N_PARTICIONES),
        random_state=SEED,
        n_jobs=-1,
        refit=True,                                     # deja entrenado el mejor con todo train
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        busqueda.fit(X, y, groups=pacientes)

    # El desvío entre particiones de la combinación ganadora: dice si rinde parecido en todos los pacientes.
    desvio = busqueda.cv_results_["std_test_score"][busqueda.best_index_]

    # Los nombres salen con el prefijo del Pipeline; se saca para que la tabla se lea.
    parametros = {k.replace("modelo__", ""): v for k, v in busqueda.best_params_.items()}

    return busqueda.best_score_, desvio, parametros


# Función ajustar: recorre las cuatro búsquedas (2 modelos x 2 conjuntos) y arma la tabla de resultados.
def ajustar():

    tabla = cargar("train")
    print(f"Ajuste sobre train: {len(tabla)} células de {tabla['patient_id'].nunique()} pacientes")
    print(f"{len(MODELOS)} modelos x {len(CONJUNTOS_A_AJUSTAR)} conjuntos = "
          f"{len(MODELOS) * len(CONJUNTOS_A_AJUSTAR)} búsquedas\n")

    filas = []
    mejores = {}

    for nombre_conjunto in CONJUNTOS_A_AJUSTAR:

        X, y, pacientes = preparar(tabla, nombre_conjunto)
        print(f"--- {nombre_conjunto} ({X.shape[1]} características)")

        for nombre_modelo, config in MODELOS.items():

            print(f"    {nombre_modelo}: probando {config['n_iteraciones']} combinaciones...", flush=True)
            pr_auc, desvio, parametros = buscar(config, X, y, pacientes)

            print(f"      PR-AUC {pr_auc:.3f} (±{desvio:.3f})")
            print(f"      {parametros}")

            filas.append({
                "conjunto": nombre_conjunto,
                "modelo": nombre_modelo,
                "PR-AUC": pr_auc,
                "PR-AUC desvío": desvio,
                "parámetros": json.dumps(parametros),
            })
            mejores[f"{nombre_modelo} | {nombre_conjunto}"] = {
                "pr_auc": pr_auc, "desvio": desvio, "parametros": parametros,
            }

    resultados = pd.DataFrame(filas).sort_values("PR-AUC", ascending=False).reset_index(drop=True)

    CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    resultados.to_csv(CARPETA_RESULTADOS / "ajuste_train.csv", index=False)
    with open(CARPETA_RESULTADOS / "ajuste_train.json", "w", encoding="utf-8") as archivo:
        json.dump(mejores, archivo, indent=2, ensure_ascii=False)

    print("\n\nResultado del ajuste:")
    print(resultados.to_string(index=False,
          columns=["conjunto", "modelo", "PR-AUC", "PR-AUC desvío"],
          float_format=lambda v: f"{v:.3f}"))

    # ¿Sirvió ajustar? Se compara contra el PR-AUC que dieron los parámetros por defecto en comparar.py.
    ruta_comparacion = CARPETA_RESULTADOS / "comparacion_train.csv"
    if ruta_comparacion.is_file():
        antes = pd.read_csv(ruta_comparacion).set_index(["conjunto", "modelo"])["PR-AUC"]
        print("\nContra los parámetros por defecto:")
        for _, fila in resultados.iterrows():
            previo = antes.get((fila["conjunto"], fila["modelo"]), np.nan)
            print(f"  {fila['conjunto']:9s} {fila['modelo']:15s} "
                  f"{previo:.3f} -> {fila['PR-AUC']:.3f}  ({fila['PR-AUC'] - previo:+.3f})")

    # ¿Sumó la wavelet, ya con los hiperparámetros ajustados?
    print("\n¿Suma la wavelet con los parámetros ajustados?")
    for nombre_modelo in MODELOS:
        por_conjunto = resultados[resultados["modelo"] == nombre_modelo].set_index("conjunto")["PR-AUC"]
        if {"tp", "tp+haar"} <= set(por_conjunto.index):
            print(f"  {nombre_modelo:15s} tp {por_conjunto['tp']:.3f} -> "
                  f"tp+haar {por_conjunto['tp+haar']:.3f}  ({por_conjunto['tp+haar'] - por_conjunto['tp']:+.3f})")

    print(f"\nGuardado: {CARPETA_RESULTADOS / 'ajuste_train.csv'}")

    return resultados


if __name__ == "__main__":
    ajustar()

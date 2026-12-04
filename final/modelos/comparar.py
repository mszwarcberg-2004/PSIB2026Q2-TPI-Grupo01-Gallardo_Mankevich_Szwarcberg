# Función del archivo: compara familias de clasificadores y conjuntos de características, para decidir con cuáles seguir.
# Se corre desde la carpeta principal del repo, después de tener la tabla: python -m final.modelos.comparar   (solo train)

# Seis familias con sus parámetros por defecto, sobre los cuatro conjuntos de características. 
# No busca el mejor modelo posible, sino descartar las familias que claramente no sirven para
# este problema y quedarse con dos de familias distintas, que se ajustan después en ajuste.py.

# Qué se compara:
#   - Seis familias, una por cada forma distinta de separar las clases (ver MODELOS).
#   - Cuatro conjuntos de características: las 11 del TP solas, y esas 11 más cada una de las tres wavelets.
#     De acá salen las dos respuestas que quedaron abiertas en 4.6: si la wavelet suma, y con qué wavelet madre.

# Cómo se mide:
#   - Validación cruzada de 5 particiones agrupadas por paciente (GroupKFold): las células de un mismo paciente
#     nunca quedan a la vez en entrenamiento y en validación. Con 25 pacientes, cada partición deja 5 afuera.
#   - Dos métricas, las dos sobre la probabilidad que da el modelo, sin fijar ningún umbral todavía:
#       ROC-AUC: probabilidad de que una parasitada reciba más puntaje que una sana.
#       PR-AUC (average precision): combina precisión y sensibilidad. Es la métrica principal, porque con
#               3,7 % de parasitadas la ROC-AUC se ve bien aunque haya muchos falsos positivos.
#   - El escalado va adentro del Pipeline, no antes: así se ajusta con cada partición de entrenamiento por
#     separado y la partición de validación no influye en la media ni en el desvío (si no, habría fuga).

# Dos cosas que acá NO se tocan y se resuelven en ajuste.py:
#   - El desbalance de clases (se deja el peso por defecto, igual para las dos clases).
#   - El umbral de decisión. Las dos métricas de esta etapa no necesitan uno.

# Genera:
#   final/modelos/resultados/comparacion_train.csv -> una fila por combinación de conjunto y modelo


import warnings

import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from common.config import SEED
from final.modelos.datos import (CONJUNTO_BASE, CONJUNTOS, CONJUNTOS_SOLO_WAVELET,
                                 CONJUNTOS_TP_MAS_WAVELET, cargar, preparar)


CARPETA_RESULTADOS = Path(__file__).resolve().parent / "resultados"

N_PARTICIONES = 5   # 25 pacientes de train, 5 por partición

# Las seis familias. Cada una separa las clases de una forma distinta:
#   Regresión logística -> una frontera recta, combinando las características con pesos.
#   Naive Bayes         -> probabilidades, suponiendo que las características son independientes entre sí.
#   K vecinos           -> mira las células más parecidas y vota.
#   SVM                 -> frontera de máximo margen, llevada a más dimensiones por el kernel.
#   Árbol de decisión   -> preguntas encadenadas sobre una característica por vez.
#   Random Forest       -> muchos árboles sobre muestras distintas, que votan.
# probability=True en el SVM es para que devuelva probabilidades y no solo la clase (lo necesitan las métricas).
MODELOS = {
    "Regresión logística": LogisticRegression(max_iter=1000, random_state=SEED),
    "Naive Bayes": GaussianNB(),
    "K vecinos": KNeighborsClassifier(),
    "SVM": SVC(probability=True, random_state=SEED),
    "Árbol de decisión": DecisionTreeClassifier(random_state=SEED),
    "Random Forest": RandomForestClassifier(random_state=SEED, n_jobs=-1),
}


# Función armar_pipeline: pone el escalado y el modelo en un solo objeto.
# Es necesario para que el escalado se ajuste dentro de cada partición de la validación cruzada.
# A los árboles el escalado no les cambia nada, pero se deja igual para que todas las familias
# pasen exactamente por el mismo procedimiento y la comparación sea justa.
def armar_pipeline(modelo):
    return Pipeline([
        ("escalado", StandardScaler()),
        ("modelo", modelo),
    ])


# Función evaluar: corre la validación cruzada de un modelo sobre un conjunto de características.
# Devuelve la media y el desvío de las dos métricas entre las particiones.
# El desvío importa tanto como la media: dice si el modelo rinde parecido en todos los pacientes
# o si depende de cuáles le tocaron.
def evaluar(modelo, X, y, pacientes):

    cv = GroupKFold(n_splits=N_PARTICIONES)

    resultado = cross_validate(
        armar_pipeline(modelo), X, y,
        groups=pacientes,                              # agrupa por paciente
        cv=cv,
        scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
        n_jobs=-1,
    )

    return {
        "ROC-AUC": resultado["test_roc_auc"].mean(),
        "ROC-AUC desvío": resultado["test_roc_auc"].std(),
        "PR-AUC": resultado["test_pr_auc"].mean(),
        "PR-AUC desvío": resultado["test_pr_auc"].std(),
    }


# Función comparar: recorre las 24 combinaciones (4 conjuntos x 6 familias) y arma la tabla de resultados.
def comparar():

    tabla = cargar("train")
    print(f"Comparación sobre train: {len(tabla)} células de {tabla['patient_id'].nunique()} pacientes")
    print(f"{len(CONJUNTOS)} conjuntos x {len(MODELOS)} familias = {len(CONJUNTOS) * len(MODELOS)} combinaciones\n")

    filas = []

    for nombre_conjunto in CONJUNTOS:

        X, y, pacientes = preparar(tabla, nombre_conjunto)
        print(f"--- {nombre_conjunto} ({X.shape[1]} características)")

        for nombre_modelo, modelo in MODELOS.items():

            # Algunas familias avisan de cosas que no afectan el resultado (por ejemplo, que no convergieron
            # del todo con los parámetros por defecto). Se silencian para que la salida se lea.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                metricas = evaluar(modelo, X, y, pacientes)

            print(f"    {nombre_modelo:22s} PR-AUC {metricas['PR-AUC']:.3f} "
                  f"(±{metricas['PR-AUC desvío']:.3f})   ROC-AUC {metricas['ROC-AUC']:.3f}")

            filas.append({"conjunto": nombre_conjunto, "modelo": nombre_modelo, **metricas})

    resultados = pd.DataFrame(filas).sort_values("PR-AUC", ascending=False).reset_index(drop=True)

    CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    ruta = CARPETA_RESULTADOS / "comparacion_train.csv"
    resultados.to_csv(ruta, index=False)

    # Resumen 1: ranking de las combinaciones, para elegir las dos familias con las que seguir.
    print("\n\nMejores combinaciones por PR-AUC:")
    print(resultados.head(8).to_string(index=False,
          columns=["conjunto", "modelo", "PR-AUC", "PR-AUC desvío", "ROC-AUC"],
          float_format=lambda v: f"{v:.3f}"))

    # Resumen 2: la misma tabla vista al revés, una fila por familia y una columna por conjunto.
    # Las dos últimas columnas resumen las dos preguntas sobre la wavelet, comparando siempre contra "tp":
    #   suma    -> el mejor "tp+wavelet" menos "tp". Positivo quiere decir que agregarla mejora.
    #   reemplaza -> la mejor wavelet sola menos "tp". Cerca de cero quiere decir que 4 características
    #                de wavelet igualan a las 11 del TP, o sea que podría usarse en lugar de ellas.
    # Las dos diferencias hay que leerlas contra el desvío entre particiones: si son mucho más chicas, es ruido.
    print("\n\nPR-AUC por familia y conjunto:")
    cruzada = resultados.pivot(index="modelo", columns="conjunto", values="PR-AUC")
    cruzada = cruzada[list(CONJUNTOS)]                        # ordena las columnas: tp primero
    cruzada["suma"] = cruzada[CONJUNTOS_TP_MAS_WAVELET].max(axis=1) - cruzada[CONJUNTO_BASE]
    cruzada["reemplaza"] = cruzada[CONJUNTOS_SOLO_WAVELET].max(axis=1) - cruzada[CONJUNTO_BASE]
    print(cruzada.sort_values(CONJUNTO_BASE, ascending=False).to_string(float_format=lambda v: f"{v:+.3f}"))

    print(f"\nGuardado: {ruta}")

    return resultados


if __name__ == "__main__":
    comparar()

# Función del archivo: arma el Pipeline de scikit-learn que comparten ajuste.py, umbral.py y la inferencia final.
# No se corre solo: lo importan los otros módulos.

# Por qué existe. El pipeline tiene tres pasos: escalado -> PCA -> modelo. Los tres van dentro del mismo Pipeline
# (y no aplicados antes sobre todo train) porque así scikit-learn los reajusta en cada partición de la validación
# cruzada usando solo las células de entrenamiento de esa partición. Si el escalado o el PCA se ajustaran sobre
# todo train y recién después se hiciera la validación cruzada, las células de validación ya habrían influido en
# la media, el desvío y los componentes principales: eso es fuga de información y vuelve optimista la evaluación.

# Qué hace el PCA. Reemplaza las características (estandarizadas) por combinaciones lineales no correlacionadas
# entre sí, ordenadas por la varianza que explican, y se queda con las primeras. La cantidad de componentes se
# trata como un hiperparámetro más de la búsqueda, y una de las opciones es no reducir ("passthrough"), de modo
# que la validación cruzada compara con y sin PCA en la misma corrida.

import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common.config import SEED


# Función armar_pipeline: construye el pipeline escalado -> PCA -> modelo.
# n_componentes=None deja el paso de PCA como "passthrough", es decir, no reduce la dimensión.
def armar_pipeline(modelo, n_componentes=None):

    if n_componentes is None:
        paso_pca = "passthrough"
    else:
        paso_pca = PCA(n_components=n_componentes, random_state=SEED)

    return Pipeline([
        ("escalado", StandardScaler()),
        ("pca", paso_pca),
        ("modelo", modelo),
    ])


# Función opciones_pca: lista de candidatos para el paso "pca" en la búsqueda de hiperparámetros.
# Incluye "no reducir" y cinco cantidades de componentes repartidas entre 3 y (n_caracteristicas - 1).
# Se calcula a partir del número de características porque PCA no admite más componentes que columnas, y los
# conjuntos de características tienen tamaños distintos (11 y 15).
def opciones_pca(n_caracteristicas):

    cantidades = np.unique(np.linspace(3, n_caracteristicas - 1, 5).round().astype(int))

    return ["passthrough"] + [PCA(n_components=int(k), random_state=SEED) for k in cantidades]
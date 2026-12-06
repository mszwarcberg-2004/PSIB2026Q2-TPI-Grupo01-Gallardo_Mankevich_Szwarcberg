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

# Guardado y carga. Los modelos ya entrenados (los que usa predecir_final.py) los deja guardar.py en
# data/final/modelos/, que no se versiona. Acá están las funciones para encontrarlos y cargarlos, de modo que quien
# predice no necesite importar el código de evaluación. Los archivos son pickles de joblib: solo hay que cargar
# los que generó guardar.py, nunca archivos de origen desconocido.
import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import joblib
import sklearn

from common.config import DATA_DIR, SEED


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

# Carpeta donde guardar.py deja los modelos entrenados (en data/, no se sube al repositorio).
CARPETA_MODELOS = DATA_DIR / "final" / "modelos"


# Función ruta_modelo: dónde está guardado el modelo de un nombre ("Random Forest" -> modelo_random_forest.joblib).
def ruta_modelo(nombre_modelo):

    return CARPETA_MODELOS / f"modelo_{nombre_modelo.lower().replace(' ', '_')}.joblib"


# Función cargar_modelo: carga lo que guardó guardar.py: un diccionario con el pipeline entrenado, el umbral, cómo
# pedirle el puntaje, las columnas que espera y datos para identificarlo. Avisa si se guardó con otra versión de
# scikit-learn, porque un modelo guardado con una versión puede comportarse distinto (o fallar) en otra.
def cargar_modelo(nombre_modelo):

    ruta = ruta_modelo(nombre_modelo)
    if not ruta.is_file():
        raise FileNotFoundError(f"Falta {ruta}. Se genera con: python -m final.modelos.guardar")

    guardado = joblib.load(ruta)

    if guardado.get("version_sklearn") != sklearn.__version__:
        print(f"Aviso: el modelo se guardó con scikit-learn {guardado.get('version_sklearn')} y esta es la "
              f"{sklearn.__version__}. Conviene volver a correr: python -m final.modelos.guardar")

    return guardado
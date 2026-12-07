# Función del archivo: entrena los modelos finales con todo train y los guarda, con su umbral, para aplicarlos a imágenes nuevas.
# Se corre desde la carpeta principal del repo, después de ajuste.py y umbral.py: python -m final.modelos.guardar   (solo train)

# Por qué hace falta. ajuste.py y umbral.py guardan hiperparámetros y umbrales, pero no modelos entrenados: evaluar.py
# reentrena el modelo cada vez que corre. Para predecir sobre una imagen nueva (predecir_final.py) hace falta un
# modelo ya entrenado, y tiene que ser el mismo que se evalúa en test.

# Es el mismo modelo que evalúa evaluar.py. El pipeline se arma con evaluar.pipeline_de (mismos hiperparámetros, con
# la cantidad de componentes de PCA que haya elegido ajuste.py) y se entrena como lo hace evaluar.puntajes_test: con
# todas las células de train que tienen clase en el GT. El umbral es el que eligió umbral.py. Si cambian los
# hiperparámetros, el umbral o la semilla, hay que volver a correr este archivo.

# Qué se guarda, un archivo por modelo, en data/final/modelos/:
#   pipeline          -> escalado -> PCA -> modelo, ya entrenado
#   umbral            -> a partir de qué puntaje una célula se marca como parasitada
#   metodo            -> cómo pedir el puntaje: predict_proba (Random Forest) o decision_function (SVM)
#   columnas          -> las características que espera, en orden
#   conjunto, modelo, n_celulas, version_sklearn -> para identificarlo

# Test no interviene: solo se usa train.


import joblib

from final.evaluacion.evaluar import cargar_umbrales, pipeline_de
from final.modelos import umbral as modulo_umbral
from final.modelos.datos import cargar, preparar
from final.modelos.pipeline import CARPETA_MODELOS, ruta_modelo

import sklearn


# Función guardar_modelos: entrena y guarda cada modelo.
def guardar_modelos():

    tabla = cargar("train")
    umbrales = cargar_umbrales()

    print(f"Modelos finales: {len(tabla)} células de {tabla['patient_id'].nunique()} pacientes\n")

    CARPETA_MODELOS.mkdir(parents=True, exist_ok=True)

    for nombre in modulo_umbral.CLASES:

        # Cada modelo trae de pipeline_de su propio conjunto de características, así que la matriz se arma
        # adentro del bucle y no una sola vez afuera.
        pipeline, metodo, conjunto = pipeline_de(nombre)
        X, y, _ = preparar(tabla, conjunto)

        print(f"Entrenando {nombre} con el conjunto {conjunto} ({X.shape[1]} características)...", flush=True)
        pipeline.fit(X, y)

        umbral = float(umbrales[nombre])
        ruta = ruta_modelo(nombre)

        joblib.dump({
            "pipeline": pipeline,
            "umbral": umbral,
            "metodo": metodo,
            "columnas": list(X.columns),
            "conjunto": conjunto,
            "modelo": nombre,
            "n_celulas": int(len(X)),
            "version_sklearn": sklearn.__version__,
        }, ruta, compress=3)

        # Chequeo de que el modelo guardado funciona. Es optimista porque el modelo ya vio estas células: no mide
        # desempeño, solo muestra que el umbral y el pipeline están conectados.
        if metodo == "predict_proba":
            puntajes = pipeline.predict_proba(X)[:, 1]
        else:
            puntajes = pipeline.decision_function(X)
        marcadas = puntajes >= umbral

        print(f"  umbral {umbral:.4f} | guardado en {ruta} ({ruta.stat().st_size / 1e6:.1f} MB)")
        print(f"  chequeo sobre train (optimista): marca {int(marcadas.sum())} células, "
              f"{int((marcadas & y).sum())} de las {int(y.sum())} parasitadas\n")


if __name__ == "__main__":
    guardar_modelos()
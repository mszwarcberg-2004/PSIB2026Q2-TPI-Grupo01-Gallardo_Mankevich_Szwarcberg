# Función del archivo: corre el pipeline completo del final, de las imágenes a los resultados.
# Se corre desde la carpeta principal del repo: python -m final.main_final

# Pipeline:
#   0. Partición por paciente (ya hecha, una única vez): solo se lee.              (preparacion_datos/particion.py)
#   1. Segmentación del TP, sin cambios, y clase del GT de cada célula.            (segmentacion/segmentar.py)
#   2. Características: las 11 del TP, n_manchas y la wavelet (3 madres).          (caracteristicas/caracteristicas.py)
#   3. Modelos: hiperparámetros y umbral, regla del TP y modelo final.             (modelos/)
#   4. Evaluación en train (validación cruzada por paciente) y análisis de errores. (evaluacion/)
#   5. Estudio de compresión JPEG, solo con train.                                 (compresion/compresion.py)
#   6. Evaluación en test, una única vez, con todo ya fijado.                      (evaluacion/)
# Las figuras del informe no están acá: se generan aparte con final/figuras.py (informe, sección 5.3).

# Test es intocable hasta el final: todo se elige con train. Este archivo es el único lugar del código que
# habilita test, y solo si EVALUACION_FINAL está en True.

from final.preparacion_datos.particion import cargar_particion
from final.segmentacion.segmentar import segmentar_conjunto
from final.caracteristicas.caracteristicas import calcular_conjunto
from final.modelos.comparar import comparar
from final.modelos.ajuste import ajustar
from final.modelos.umbral import calcular_umbrales
from final.modelos.baseline import evaluar_baseline
from final.modelos.guardar import guardar_modelos
from final.evaluacion.evaluar import evaluar
from final.evaluacion.errores import analizar
from final.compresion.compresion import estudio_compresion


# Test ya se evaluó una única vez (7/12/2026), con todo fijado. Queda en True para que el main reproduzca el
# pipeline completo: volver a correrlo da los mismos resultados y no se usa para elegir nada.
EVALUACION_FINAL = True

# Volver a elegir los modelos (comparar familias, buscar hiperparámetros y elegir el umbral) tarda horas.
# En False se usa lo que ya está elegido y guardado en final/modelos/resultados/ (se eligió solo con train).
RECALCULAR_MODELOS = False


# Función paso_particion: lee la partición (no la vuelve a hacer) y muestra cuántas imágenes y pacientes hay.
def paso_particion():
    print("=== Paso 0: partición ===")
    for split in ("train", "test"):
        imagenes = cargar_particion(split)
        pacientes = {img["patient_id"] for img in imagenes}
        print(f"{split}: {len(imagenes)} imágenes de {len(pacientes)} pacientes")


# Función paso_segmentacion: segmenta el conjunto con la segmentación del TP y le asigna a cada célula su clase del GT.
def paso_segmentacion(split):
    print(f"\n=== Paso 1: segmentación ({split}) ===")
    segmentar_conjunto(split, permitir_test=(split == "test"))


# Función paso_caracteristicas: arma la tabla de características (una fila por célula) del conjunto.
def paso_caracteristicas(split):
    print(f"\n=== Paso 2: características ({split}) ===")
    calcular_conjunto(split, permitir_test=(split == "test"))


# Función paso_modelos: todo con train y validación cruzada agrupada por paciente.
#   - Si RECALCULAR_MODELOS: compara familias, busca hiperparámetros (con la wavelet madre y el PCA) y elige el
#     umbral de cada modelo (máximo F1 con sensibilidad >= 0,85).
#   - Siempre: aplica la regla del TP (baseline) y entrena los modelos finales con todo train y los guarda.
def paso_modelos():
    print("\n=== Paso 3: modelos (train) ===")
    if RECALCULAR_MODELOS:
        comparar()
        ajustar()
        calcular_umbrales()
    else:
        print("Se usan los hiperparámetros y umbrales ya elegidos (RECALCULAR_MODELOS = False).")
    evaluar_baseline("train")
    guardar_modelos()


# Función paso_evaluacion: métricas de los cinco niveles, con intervalos por bootstrap de pacientes, y análisis de errores.
# En train los puntajes salen de validación cruzada; en test, de modelos entrenados con todo train.
def paso_evaluacion(split):
    print(f"\n=== Paso {4 if split == 'train' else 6}: evaluación ({split}) ===")
    evaluar(split)
    analizar(split)


# Función paso_compresion: efecto de la compresión JPEG sobre la clasificación. Solo usa train.
# Se recalculan las características de todas las calidades, porque el main acaba de volver a segmentar train.
def paso_compresion():
    print("\n=== Paso 5: compresión (train) ===")
    estudio_compresion(recalcular=True)


def main():

    paso_particion()

    # --- Train: se arma todo y se eligen los modelos ---
    paso_segmentacion("train")
    paso_caracteristicas("train")
    paso_modelos()
    paso_evaluacion("train")
    paso_compresion()

    if not EVALUACION_FINAL:
        print("\nEVALUACION_FINAL = False: test no se corre.")
        return

    # --- Test: una única vez, con todo ya fijo ---
    paso_segmentacion("test")
    paso_caracteristicas("test")
    paso_evaluacion("test")


if __name__ == "__main__":
    main()

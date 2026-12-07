# Función del archivo: integra el pipeline completo del final.
# Se corre desde la carpeta principal del repo: python -m final.main_final

# Pipeline:
#   0. Partición por paciente (ya hecha, una única vez): solo se lee.          (preparacion_datos/particion.py)
#   1. Segmentación del TP, sin cambios, y clase del GT de cada célula.        (segmentacion/segmentar.py)
#   2. Características: las 11 del TP, n_manchas y la energía wavelet.         (caracteristicas/caracteristicas.py)
#   3. Modelos: baseline (regla del TP), Modelo A, Modelo B y Modelo B + PCA.  (PENDIENTE: modelos/)
#   4. Evaluación en test, una única vez, con los modelos ya elegidos.         (PENDIENTE: evaluacion/)
#   5. Estudio de compresión, solo con train.                                  (compresion/compresion.py)

# Test es intocable hasta el final: todo se elige con train.
# Mientras EVALUACION_FINAL esté en False, el main corre solo train. Recién cuando todo esté fijo se pone en True,
# y es el único lugar del código que habilita test (permitir_test=True).

from final.preparacion_datos.particion import cargar_particion
from final.segmentacion.segmentar import segmentar_conjunto
from final.caracteristicas.caracteristicas import calcular_conjunto
from final.compresion.compresion import estudio_compresion


EVALUACION_FINAL = False  # va en False hasta que terminemos todo. Recién ahí se pone en True


# Función paso_particion: lee la partición (no la vuelve a hacer: el sorteo se hizo una sola vez)
# y muestra cuántas imágenes y pacientes hay en cada conjunto.
def paso_particion():
    print("=== Paso 0: partición ===")
    for split in ("train", "test"):
        imagenes = cargar_particion(split)
        pacientes = {img["patient_id"] for img in imagenes}
        print(f"{split}: {len(imagenes)} imágenes de {len(pacientes)} pacientes")


# Función paso_segmentacion: segmenta el conjunto con la segmentación del TP y le asigna a cada célula su clase del GT
def paso_segmentacion(split):
    print(f"\n=== Paso 1: segmentación ({split}) ===")
    segmentar_conjunto(split, permitir_test=(split == "test"))


# Función paso_caracteristicas: arma la tabla de características (una fila por célula) del conjunto
def paso_caracteristicas(split):
    print(f"\n=== Paso 2: características ({split}) ===")
    calcular_conjunto(split, permitir_test=(split == "test"))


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

    # Paso 3 (PENDIENTE): modelos, solo con train y validación cruzada agrupada por paciente.
    #   - Baseline: regla del TP (n_manchas >= 1 y contrast_d3 >= 0,709), no se entrena.
    #   - Modelo A: las 11 del TP.
    #   - Modelo B: las 11 del TP + wavelet (se elige la wavelet madre: haar, db2 o coif1).
    #   - Modelo B + PCA: componentes por varianza explicada acumulada, dentro de la validación cruzada.
    #   Se entrena el modelo final con todo train y se guarda, para aplicarlo después a test sin cambiar nada.

    # Paso 5: compresión. Va antes de test porque usa solo train (y los modelos ya ajustados en el paso 3).
    paso_compresion()

    if not EVALUACION_FINAL:
        print("\nEVALUACION_FINAL = False: test no se corre.")
        return

    # --- Test: una única vez, con todo ya fijo ---
    paso_segmentacion("test")
    paso_caracteristicas("test")

    # Paso 4 (PENDIENTE): evaluación en test de los modelos guardados en el paso 3 (F1, sensibilidad y parasitemia por paciente).


if __name__ == "__main__":
    main()

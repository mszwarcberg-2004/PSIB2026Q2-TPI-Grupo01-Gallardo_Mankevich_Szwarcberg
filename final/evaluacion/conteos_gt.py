# Función del archivo: cuenta, por imagen, cuántos eritrocitos y cuántos eritrocitos parasitados hay en el GT.
# No se corre solo: lo importa evaluar.py. Para generar la tabla de train sin evaluar:
#   python -m final.evaluacion.conteos_gt

# Por qué hace falta. La tabla de características solo tiene las células que la segmentación detectó. Para medir
# el algoritmo completo hay que saber también cuántas parasitadas existen en el GT, incluidas las que nunca se
# detectaron: sin ese número no se pueden contar los falsos negativos de segmentación ni calcular la parasitemia real.

# Qué se cuenta. Se usan los mismos criterios que la evaluación de la segmentación (segmentar.py): solo eritrocitos
# del GT (sin glóbulos blancos) y sin los que tocan el borde del campo circular, porque la segmentación descarta
# esas células a propósito y no corresponde contarlas como no detectadas.

# Verificación. Para cada imagen, los eritrocitos del GT sin borde deben coincidir con TP + FN de la evaluación de
# la detección (cada célula del GT sin borde fue detectada o no). Si no coinciden, se avisa: quiere decir que el
# campo circular o el mapa del GT no se están reconstruyendo igual que en segmentar.py.

# Como contar el GT requiere abrir las imágenes, el resultado se guarda y las siguientes corridas lo leen.

# Genera:
#   final/evaluacion/resultados/conteos_gt_{split}.csv -> una fila por imagen: gt_eritrocitos y gt_parasitadas

import numpy as np
import pandas as pd
from pathlib import Path

from common.config import LABEL_PARASITIZED
from common.io_utils import cargar_imagen, cargar_gt
from common.generar_gt_utils import mapa_gt
from final.preparacion_datos.particion import cargar_particion
from final.segmentacion.segmentar import CARPETA_RESULTADOS as CARPETA_SEGMENTACION

# Funciones del TP
from segmentation.a1_segmentacion_base import gt_sin_borde, CLASES_ERITROCITOS
from segmentation.preprocess import mascara_circular


CARPETA_RESULTADOS = Path(__file__).resolve().parent / "resultados"


# Función contar_imagen: cuenta los eritrocitos del GT de una imagen y cuántos son parasitados.
# Reconstruye el mapa del GT igual que evaluar_una() en segmentar.py: cada eritrocito del GT es una etiqueta
# numérica, y esa etiqueta menos uno es su posición en la lista de anotaciones.
def contar_imagen(patient_id, image_id):

    imagen_rgb = cargar_imagen(patient_id, image_id)
    campo = mascara_circular(imagen_rgb)

    anotaciones, _ = cargar_gt(patient_id, image_id)
    etiquetas_gt = mapa_gt(imagen_rgb.shape, anotaciones, clases=CLASES_ERITROCITOS)
    etiquetas_sin_borde = gt_sin_borde(etiquetas_gt, campo)

    ids = np.unique(etiquetas_sin_borde)
    ids = ids[ids > 0]                                   # 0 es el fondo

    parasitadas = sum(anotaciones[i - 1]["label"] == LABEL_PARASITIZED for i in ids)

    return {"gt_eritrocitos": int(len(ids)), "gt_parasitadas": int(parasitadas)}


# Función verificar: compara los conteos con TP + FN de la evaluación de la segmentación (ver el encabezado).
def verificar(conteos, split):

    ruta = CARPETA_SEGMENTACION / f"metricas_imagenes_{split}.csv"
    if not ruta.is_file():
        print(f"Aviso: no se pudo verificar los conteos del GT, falta {ruta}")
        return

    deteccion = pd.read_csv(ruta)
    unido = conteos.merge(deteccion, on=["patient_id", "image_id"], how="left")
    distintos = unido[unido["gt_eritrocitos"] != unido["TP"] + unido["FN"]]

    if distintos.empty:
        print("Verificación de los conteos del GT: coinciden con TP + FN en todas las imágenes.")
    else:
        print(f"Atención: en {len(distintos)} imágenes los eritrocitos del GT no coinciden con TP + FN:")
        print(distintos[["patient_id", "image_id", "gt_eritrocitos", "TP", "FN"]].to_string(index=False))


# Función conteos_gt: devuelve la tabla de conteos de un conjunto, calculándola si no está guardada.
# recalcular=True ignora la tabla guardada y vuelve a leer las imágenes.
def conteos_gt(split="train", recalcular=False):

    ruta = CARPETA_RESULTADOS / f"conteos_gt_{split}.csv"

    if ruta.is_file() and not recalcular:
        conteos = pd.read_csv(ruta)
    else:
        imagenes = cargar_particion(split)
        print(f"Conteos del GT sobre {split}: {len(imagenes)} imágenes")

        filas = []
        for i, imagen in enumerate(imagenes, start=1):
            patient_id, image_id = imagen["patient_id"], imagen["image_id"]
            filas.append({"patient_id": patient_id, "image_id": image_id,
                          **contar_imagen(patient_id, image_id)})
            print(f"[{i:2d}/{len(imagenes)}] {patient_id} / {image_id}: "
                  f"{filas[-1]['gt_eritrocitos']} eritrocitos, {filas[-1]['gt_parasitadas']} parasitados")

        conteos = pd.DataFrame(filas)
        CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)
        conteos.to_csv(ruta, index=False)
        print(f"Guardado: {ruta}")

    verificar(conteos, split)
    return conteos


if __name__ == "__main__":
    conteos_gt("train")
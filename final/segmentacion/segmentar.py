# Función del archivo: segmenta los eritrocitos de las imágenes del final y evalúa la segmentación contra el GT.
# Se corre desde la carpeta principal del repo: python -m final.segmentacion.segmentar   (solo train)

# La segmentación es la misma del TP, sin cambios: se importan sus funciones, no se copian ni se modifican.
#   1. Preprocesamiento: campo circular, CLAHE sobre el canal verde y filtro gaussiano 5x5.
#   2. Otsu sobre el canal verde y limpieza morfológica (apertura, cierre y relleno de huecos).
#   3. Watershed para separar células pegadas.
#   4. Exclusión de glóbulos blancos (detectados por color).
#   5. Filtro por área y borde. Se guarda el recorte y la máscara de cada célula aceptada.
# Antes de usarla, comprobamos en train que el filtro gaussiano no cambia el resultado (ver informe, sección 4.4).

# Además, a cada célula segmentada se le asigna la clase del GT (parasitada o no infectada), buscando la célula del GT
# con la que coincide (IoU >= 0.5). Esa clase es la etiqueta con la que después se entrenan los modelos.

# Genera:
#   data/final/segmentacion/{split}/crops/ y masks/  -> recorte y máscara de cada célula (no se suben al repo)
#   data/final/segmentacion/{split}/celulas.csv     -> una fila por célula segmentada, con su clase del GT
#   final/segmentacion/resultados/                  -> métricas de segmentación por imagen y por paciente

import numpy as np
import pandas as pd
from pathlib import Path

from common.config import DATA_DIR
from common.io_utils import cargar_imagen, cargar_gt
from common.generar_gt_utils import mapa_gt
from final.preparacion_datos.particion import cargar_particion, PACIENTES_TP

# Segmentación del TP (procesar_imagen se importa como segmentar_imagen, igual que en main.py del TP)
from segmentation.a1_segmentacion_base import procesar_imagen as segmentar_imagen
from segmentation.a1_segmentacion_base import limpiar_resultados_anteriores, gt_sin_borde, CLASES_ERITROCITOS
from color_stain.wbc_detection import detectar_wbc
from texture_eval.seg_metrics import evaluar_segmentacion, evaluar_imagen, metricas, resumen


METODO = "otsu"  # el método que se eligió en el TP

# Carpetas de salida
CARPETA_DATOS = DATA_DIR / "final" / "segmentacion"                     # recortes y máscaras (pesados, no se suben)
CARPETA_RESULTADOS = Path(__file__).resolve().parent / "resultados"    # métricas (livianas, se suben)


# Función rutas_final: carpetas donde se guardan los recortes, las máscaras y la lista de células de un conjunto.
# Tiene las mismas claves que rutas_segmentacion() del TP, así las funciones del TP la pueden usar tal cual.
def rutas_final(split):
    carpeta = CARPETA_DATOS / split
    return {
        "crops": carpeta / "crops",
        "masks": carpeta / "masks",
        "csv": carpeta / "celulas.csv",
    }


# Función segmentar_una: segmenta una imagen con la segmentación del TP. No usa el GT.
# Devuelve: lista de células aceptadas luego de todos los filtros, máscara binaria, mapa de etiquetas (1, 2, 3... una por célula) y campo circular.
def segmentar_una(imagen_rgb, patient_id, image_id, split, rutas):

    # Núcleos de glóbulos blancos. Dentro de segmentar_imagen se saca la célula entera que los contiene
    mascara_wbc = detectar_wbc(imagen_rgb)

    # Pasos 1 a 5. Guarda el recorte y la máscara de cada célula aceptada en rutas["crops"] y rutas["masks"]
    return segmentar_imagen(imagen_rgb, patient_id, image_id, split, rutas, METODO, mascara_wbc) 
    #segmentar_imagen: hace todo el procesamiento igual que en el tp. 


# Función evaluar_una: compara la segmentación de una imagen con su GT.
# Devuelve las métricas de la imagen y agrega a cada célula su clase del GT (columnas clase_gt e iou_gt).
def evaluar_una(imagen_rgb, celulas, mascara, etiquetas, campo, patient_id, image_id):

    anotaciones, _ = cargar_gt(patient_id, image_id)

    # Mapa de etiquetas del GT, solo con eritrocitos (sin glóbulos blancos)
    etiquetas_gt = mapa_gt(imagen_rgb.shape, anotaciones, clases=CLASES_ERITROCITOS)

    # IoU y Dice de toda la máscara, dentro del campo circular
    globales = evaluar_segmentacion(mascara, etiquetas_gt > 0, campo)

    # Detección célula a célula (IoU >= 0.5 = acierto).
    # Se sacan del GT las células del borde, porque la segmentación las descarta a propósito
    deteccion = evaluar_imagen(gt_sin_borde(etiquetas_gt, campo), etiquetas, campo=campo)

    # Clase del GT de cada célula segmentada. pred_id es el número de la célula en "etiquetas" (empieza en 1,
    # en el mismo orden que "celulas") y gt_id el lugar del polígono en las anotaciones (también empieza en 1)
    clase_gt = {p["pred_id"]: anotaciones[p["gt_id"] - 1]["label"] for p in deteccion["pares"]}
    iou_gt = {p["pred_id"]: round(p["iou"], 4) for p in deteccion["pares"]}

    for k, celula in enumerate(celulas, start=1):
        celula["clase_gt"] = clase_gt.get(k, "sin_pareja")  # sin_pareja: no coincide con ningún eritrocito del GT
        celula["iou_gt"] = iou_gt.get(k, np.nan)

    return {
        "patient_id": patient_id,
        "image_id": image_id,
        "paciente_tp": patient_id in PACIENTES_TP,  # para comparar los pacientes del TP con los nuevos
        "IoU": globales["IoU"],
        "Dice": globales["Dice"],
        "TP": deteccion["TP"],
        "FP": deteccion["FP"],
        "FN": deteccion["FN"],
    }


# Función segmentar_conjunto: segmenta todas las imágenes de un conjunto, las evalúa contra el GT y guarda los resultados.
# permitir_test: test queda bloqueado. Solo main_final.py lo habilita, una única vez al final.
def segmentar_conjunto(split="train", permitir_test=False):

    if split == "test" and not permitir_test:
        raise ValueError("Test se segmenta una única vez al final, desde main_final.py.")

    rutas = rutas_final(split)
    limpiar_resultados_anteriores(rutas)  # borra recortes, máscaras y CSV de la corrida anterior (del mismo conjunto)

    imagenes = cargar_particion(split)
    print(f"Segmentación del TP sobre {split}: {len(imagenes)} imágenes\n")

    celulas_total = []
    metricas_total = []

    for i, imagen in enumerate(imagenes, start=1):
        patient_id, image_id = imagen["patient_id"], imagen["image_id"]
        imagen_rgb = cargar_imagen(patient_id, image_id)

        celulas, mascara, etiquetas, campo = segmentar_una(imagen_rgb, patient_id, image_id, split, rutas)
        metricas_img = evaluar_una(imagen_rgb, celulas, mascara, etiquetas, campo, patient_id, image_id)

        celulas_total.extend(celulas)
        metricas_total.append(metricas_img)
        print(f"[{i:2d}/{len(imagenes)}] {patient_id} / {image_id}: {len(celulas)} células, "
              f"IoU {metricas_img['IoU']:.3f}")

    # Guardar la lista de células (con su clase del GT) y las métricas
    celulas_df = pd.DataFrame(celulas_total)
    celulas_df.to_csv(rutas["csv"], index=False)

    CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    metricas_df = pd.DataFrame(metricas_total)
    metricas_df.to_csv(CARPETA_RESULTADOS / f"metricas_imagenes_{split}.csv", index=False)

    # Por paciente (función resumen del TP): sirve para ver si la segmentación falla con algún paciente en particular
    resumen(metricas_df, "patient_id").sort_values("F1").round(4).to_csv(CARPETA_RESULTADOS / f"metricas_pacientes_{split}.csv")

    mostrar_resumen(celulas_df, metricas_df)
    return celulas_df, metricas_df


# Función mostrar_resumen: imprime lo esencial de la segmentación de un conjunto.
# Para la detección se suman TP, FP y FN de todas las imágenes y se calculan precisión, sensibilidad y F1 (función metricas del TP).
def mostrar_resumen(celulas_df, metricas_df):

    # 1. Qué tan bien se segmentó
    det = metricas(metricas_df)
    print(f"\nIoU {metricas_df.IoU.mean():.3f} | Dice {metricas_df.Dice.mean():.3f} | "
          f"precisión {det.precision:.3f} | sensibilidad {det.sensibilidad:.3f} | F1 {det.F1:.3f}")

    # 2. ¿Generaliza? F1 en los pacientes del TP (con los que se armó la segmentación) contra los nuevos
    f1_tp = metricas(metricas_df[metricas_df.paciente_tp]).F1
    f1_nuevos = metricas(metricas_df[~metricas_df.paciente_tp]).F1
    print(f"F1 pacientes del TP: {f1_tp:.3f} | F1 pacientes nuevos: {f1_nuevos:.3f}")

    # 3. Células por clase del GT (las "sin_pareja" no se usan para entrenar)
    print(f"Células: {len(celulas_df)} -> {celulas_df['clase_gt'].value_counts().to_dict()}")


if __name__ == "__main__":
    segmentar_conjunto("train")

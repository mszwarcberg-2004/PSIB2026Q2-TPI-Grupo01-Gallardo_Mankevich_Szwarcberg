# Función del archivo: genera las figuras del informe a partir de resultados ya guardados. No corre el pipeline.
# Se corre desde la carpeta principal del repo, después de evaluar.py y errores.py (cada figura es un comando):
#   python -m final.figuras curva-pr                    -> precisión contra sensibilidad, con el umbral elegido
#   python -m final.figuras recortes                    -> ejemplos de aciertos y errores, célula por célula
#   python -m final.figuras imagenes                    -> resultados sobre las imágenes de tres pacientes
#   python -m final.figuras imagenes 209 305 231        -> lo mismo, con los pacientes indicados
#   python -m final.figuras no-detectadas               -> parasitadas del GT que la segmentación no detectó
# Opciones: --modelo "SVM" (por defecto Random Forest), --n (cantidad de recortes), --mostrar (abre la ventana
# además de guardar el PNG) y, solo para la evaluación final, --split test --congelado.

# Qué muestra cada figura:
#   - curva-pr: precisión contra sensibilidad de cada modelo a lo largo de todos los umbrales, calculada con los
#     puntajes de validación cruzada (los mismos con los que umbral.py eligió el umbral). Marca el umbral elegido de
#     cada modelo, el punto único de la regla del TP y la sensibilidad mínima exigida.
#   - recortes: una fila por tipo de resultado (parasitada bien marcada, falso positivo de célula sana, falso
#     positivo de objeto sin pareja y falso negativo). Los ejemplos se sortean al azar con semilla fija y no se
#     eligen los más llamativos, para que la figura represente la mezcla real de errores. Cada recorte indica el
#     paciente y el puntaje que le dio el modelo.
#   - imagenes: para cada paciente, sus imágenes originales y el mismo campo con el resultado marcado: contorno azul
#     = parasitada bien marcada, naranja = falso positivo, rosa = parasitada detectada pero marcada como sana,
#     amarillo = parasitada del GT que la segmentación no detectó (se dibuja su polígono del GT). Las sanas bien
#     clasificadas no se dibujan, para que se vean los errores. Sin pacientes indicados se eligen tres: el infectado
#     con más parasitadas, el sano con más falsos positivos y, de los restantes, el que más parasitadas perdió en
#     la segmentación. Los colores se tomaron de una paleta distinguible para daltonismo.
#   - no-detectadas: recortes de la imagen original alrededor de las parasitadas del GT que no se detectaron, con
#     su polígono del GT en amarillo, para ver por qué se pierden en la segmentación.

# Las parasitadas no detectadas no están en ninguna tabla de células (nunca llegaron a existir como objeto), así
# que se obtienen volviendo a emparejar el GT con la segmentación: el mapa de etiquetas de la segmentación se
# reconstruye con las máscaras guardadas de cada célula y se empareja por IoU >= 0,5 igual que en segmentar.py. El
# resultado se contrasta con la columna "parasitadas no detectadas" de errores_pacientes_<split>.csv y se avisa si
# no coinciden.

# Test queda bloqueado: las figuras de test solo se generan con --congelado, después de evaluar.py test y
# errores.py test, para que mirar los errores de test no influya en ninguna decisión.


import argparse
import textwrap
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from common.config import SEED
from common.generar_gt_utils import mapa_gt
from common.io_utils import cargar_celula, cargar_gt, cargar_imagen
from final.evaluacion.errores import (BASELINE, CARPETA_RESULTADOS as CARPETA_EVALUACION, SIGLAS,
                                      leer_predicciones, resultado_por_celula)
from final.modelos import umbral as modulo_umbral
from final.modelos.datos import CLASE_POSITIVA
from final.preparacion_datos.particion import cargar_particion
from final.segmentacion.segmentar import rutas_final

# Funciones del TP
from segmentation.a1_segmentacion_base import CLASES_ERITROCITOS, gt_sin_borde
from segmentation.preprocess import mascara_circular
from texture_eval.seg_metrics import evaluar_imagen


CARPETA_FIGURAS = Path(__file__).resolve().parent / "informe" / "figuras"

MODELO_PRINCIPAL = "Random Forest"

ESCALA = 0.25            # las imágenes de 5312 x 2988 se achican al 25 % para la figura
GROSOR_CONTORNO = 8      # grosor del contorno en píxeles de la imagen original
MARGEN_RECORTE = 25      # píxeles de margen alrededor de una parasitada del GT, en la figura de no detectadas

# Colores (RGB), paleta de Okabe-Ito
COLORES = {
    "VP": (0, 114, 178),                  # parasitada bien marcada: azul
    "FP": (213, 94, 0),                   # falso positivo: naranja
    "FN clasificación": (204, 121, 167),  # parasitada detectada, marcada como sana: rosa
    "no detectada": (240, 228, 66),       # parasitada del GT que la segmentación no detectó: amarillo
}

# A qué color corresponde cada resultado de errores.resultado_por_celula (las correctas no se dibujan)
COLOR_DE_RESULTADO = {"VP": "VP", "FP sana": "FP", "FP sin pareja": "FP", "FN clasificación": "FN clasificación"}

TEXTO_LEYENDA = {
    "VP": "parasitada bien marcada",
    "FP": "falso positivo",
    "FN clasificación": "parasitada marcada como sana",
    "no detectada": "parasitada no detectada (GT)",
}


# Función comprobar_modelo: avisa con claridad si el modelo pedido no tiene resultados guardados.
def comprobar_modelo(modelo, metodos):

    if modelo not in metodos:
        raise ValueError(f"No hay resultados de '{modelo}'. Están: {metodos}")


# Función guardar_figura: guarda la figura en final/informe/figuras/ y, si se pide, la muestra en pantalla.
def guardar_figura(fig, nombre, mostrar):

    CARPETA_FIGURAS.mkdir(parents=True, exist_ok=True)
    ruta = CARPETA_FIGURAS / nombre
    fig.savefig(ruta, dpi=250, bbox_inches="tight")
    print(f"Figura guardada en: {ruta}")

    if mostrar:
        plt.show()
    plt.close(fig)


# Función leer_resultados: una fila por célula segmentada, con la decisión de cada método, su resultado (VP, FP,
# FN...) y la posición de la célula en la imagen. Combina predicciones_<split>.csv (de evaluar.py) con celulas.csv
# (de segmentar.py), que es donde está el bbox de cada célula.
def leer_resultados(split):

    pred, metodos = leer_predicciones(split)
    pred = resultado_por_celula(pred, metodos)

    bbox = pd.read_csv(rutas_final(split)["csv"])[["cell_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h"]]

    return pred.merge(bbox, on="cell_id", how="left"), metodos


# Función leer_errores_pacientes: la tabla por paciente que guardó errores.py.
def leer_errores_pacientes(split):

    ruta = CARPETA_EVALUACION / f"errores_pacientes_{split}.csv"
    if not ruta.is_file():
        raise FileNotFoundError(f"Falta {ruta}. Se genera con: python -m final.evaluacion.errores {split}")

    return pd.read_csv(ruta)


# Función reconstruir_etiquetas: arma el mapa de etiquetas de la segmentación de una imagen (0 = fondo, 1, 2, 3...
# una por célula) a partir de las máscaras guardadas, ubicadas con el bbox de cada célula.
def reconstruir_etiquetas(forma, celulas_img, carpeta_masks):

    etiquetas = np.zeros(forma[:2], dtype=np.int32)

    for k, (_, celula) in enumerate(celulas_img.iterrows(), start=1):
        mascara = cv2.imread(str(Path(carpeta_masks) / f"{celula['cell_id']}.png"), cv2.IMREAD_GRAYSCALE)
        if mascara is None:
            continue

        x, y = int(celula["bbox_x"]), int(celula["bbox_y"])
        zona = etiquetas[y:y + mascara.shape[0], x:x + mascara.shape[1]]   # vista: modificarla modifica etiquetas
        zona[mascara[:zona.shape[0], :zona.shape[1]] > 0] = k

    return etiquetas


# Función gt_no_detectadas: parasitadas del GT (sin las del borde) que la segmentación no detectó en una imagen.
# Empareja el GT con la segmentación por IoU >= 0,5 como en segmentar.py y devuelve las anotaciones del GT
# parasitadas que quedaron sin pareja (cada una con su polígono).
def gt_no_detectadas(imagen_rgb, campo, celulas_img, carpeta_masks, anotaciones):

    etiquetas = reconstruir_etiquetas(imagen_rgb.shape, celulas_img, carpeta_masks)
    etiquetas_gt = gt_sin_borde(mapa_gt(imagen_rgb.shape, anotaciones, clases=CLASES_ERITROCITOS), campo)

    emparejadas = {p["gt_id"] for p in evaluar_imagen(etiquetas_gt, etiquetas, campo=campo)["pares"]}
    ids_gt = [i for i in np.unique(etiquetas_gt) if i > 0]

    # La etiqueta de una célula del GT menos uno es su posición en la lista de anotaciones.
    return [anotaciones[i - 1] for i in ids_gt
            if i not in emparejadas and anotaciones[i - 1]["label"] == CLASE_POSITIVA]


# Función dibujar_resultados: dibuja sobre la imagen el contorno de cada célula con error o acierto de parasitada,
# y el polígono del GT de las parasitadas no detectadas. Devuelve una copia en RGB.
def dibujar_resultados(imagen_rgb, celulas_img, carpeta_masks, columna, no_detectadas=()):

    salida = imagen_rgb.copy()

    for _, celula in celulas_img.iterrows():
        clave = COLOR_DE_RESULTADO.get(celula[columna])
        if clave is None:
            continue

        mascara = cv2.imread(str(Path(carpeta_masks) / f"{celula['cell_id']}.png"), cv2.IMREAD_GRAYSCALE)
        if mascara is None:
            continue

        contornos, _ = cv2.findContours((mascara > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(salida, contornos, -1, COLORES[clave], GROSOR_CONTORNO,
                         offset=(int(celula["bbox_x"]), int(celula["bbox_y"])))

    for anotacion in no_detectadas:
        poligono = np.round(anotacion["polygon"]).astype(np.int32)
        cv2.polylines(salida, [poligono], True, COLORES["no detectada"], GROSOR_CONTORNO)

    return salida


# Función recortar_campo: recorta los paneles al rectángulo que contiene el círculo del microscopio y los achica.
def recortar_campo(paneles, campo):

    filas, columnas = np.where(campo)
    r0, r1, c0, c1 = filas.min(), filas.max() + 1, columnas.min(), columnas.max() + 1

    return [cv2.resize(p[r0:r1, c0:c1], None, fx=ESCALA, fy=ESCALA, interpolation=cv2.INTER_AREA) for p in paneles]


# Función figura_curva_pr: precisión contra sensibilidad de cada modelo, con el umbral elegido y el baseline.
def figura_curva_pr(mostrar=False):

    carpeta = modulo_umbral.CARPETA_RESULTADOS
    sufijo = modulo_umbral.SUFIJO
    ruta_curva = carpeta / f"curva_pr{sufijo}_train.csv"
    ruta_umbral = carpeta / f"umbral{sufijo}_train.csv"

    for ruta in (ruta_curva, ruta_umbral):
        if not ruta.is_file():
            raise FileNotFoundError(f"Falta {ruta}. Se genera con: python -m final.modelos.umbral")

    curvas = pd.read_csv(ruta_curva)
    puntos = pd.read_csv(ruta_umbral).set_index("modelo")

    fig, eje = plt.subplots(figsize=(6.5, 5))

    for i, (modelo, curva) in enumerate(curvas.groupby("modelo", sort=False)):
        color = f"C{i}"
        eje.plot(curva["sensibilidad"], curva["precision"], color=color, lw=1.8, label=modelo)

        elegido = puntos.loc[modelo]
        eje.plot(elegido["sensibilidad"], elegido["precision"], "o", color=color, ms=9, mec="black",
                 label=f"{modelo}: umbral elegido")

    if BASELINE in puntos.index:
        regla = puntos.loc[BASELINE]
        eje.plot(regla["sensibilidad"], regla["precision"], "s", color="black", ms=9, label=BASELINE)

    eje.axvline(modulo_umbral.RECALL_MINIMO, color="gray", ls="--", lw=1,
                label=f"sensibilidad mínima exigida ({modulo_umbral.RECALL_MINIMO:.2f})".replace(".", ","))

    eje.set_xlabel("Sensibilidad")
    eje.set_ylabel("Precisión")
    eje.set_xlim(0, 1.0)
    eje.set_ylim(0, 1.02)
    eje.grid(alpha=0.3)
    eje.legend(loc="lower left", fontsize=8)
    eje.set_title("Precisión contra sensibilidad\n(train, puntajes de validación cruzada por paciente)", fontsize=10)

    guardar_figura(fig, "curva_pr_train.png", mostrar)


# Función figura_recortes: ejemplos al azar de cada tipo de resultado de un modelo, célula por célula.
def figura_recortes(split, modelo, n, mostrar=False):

    pred, metodos = leer_resultados(split)
    comprobar_modelo(modelo, metodos)

    columna, columna_puntaje = f"resultado {modelo}", f"puntaje {modelo}"
    rutas = rutas_final(split)

    tipos = [
        ("Parasitadas bien marcadas (VP)", "VP"),
        ("Falsos positivos: sanas marcadas como parasitadas", "FP sana"),
        ("Falsos positivos: objetos sin pareja en el GT", "FP sin pareja"),
        ("Falsos negativos: parasitadas marcadas como sanas", "FN clasificación"),
    ]

    # Una columna extra a la izquierda para el nombre de cada fila
    fig, ejes = plt.subplots(len(tipos), n + 1, figsize=(1.5 * n + 2.8, 1.8 * len(tipos)),
                             gridspec_kw={"width_ratios": [2.4] + [1] * n}, squeeze=False)

    for i, (titulo, categoria) in enumerate(tipos):
        grupo = pred[pred[columna] == categoria]
        muestra = grupo.sample(n=min(n, len(grupo)), random_state=SEED) if len(grupo) else grupo

        ejes[i][0].axis("off")
        ejes[i][0].text(0.0, 0.5, textwrap.fill(titulo, 26) + f"\n({len(grupo)} en total)",
                        va="center", ha="left", fontsize=8)

        for j in range(n):
            eje = ejes[i][j + 1]
            eje.axis("off")
            if j < len(muestra):
                celula = muestra.iloc[j]
                recorte, _ = cargar_celula(rutas, celula["cell_id"])
                eje.imshow(recorte)
                eje.set_title(f"{celula['patient_id'][:3]} | {celula[columna_puntaje]:.2f}", fontsize=7)

    fig.suptitle(f"{modelo} ({split}): ejemplos al azar de cada resultado. Cada recorte indica paciente y puntaje.",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    guardar_figura(fig, f"recortes_{modelo.lower().replace(' ', '_')}_{split}.png", mostrar)


# Función resolver_pacientes: pasa de los prefijos que escribió el usuario (por ejemplo "209") a los nombres
# completos. Sin prefijos, elige tres pacientes por criterio (ver el encabezado).
def resolver_pacientes(prefijos, tabla, modelo):

    todos = tabla["patient_id"].tolist()

    if prefijos:
        elegidos = []
        for prefijo in prefijos:
            coinciden = [p for p in todos if p.startswith(prefijo)]
            if len(coinciden) != 1:
                raise ValueError(f"'{prefijo}' coincide con {len(coinciden)} pacientes: {coinciden}")
            elegidos.append(coinciden[0])
        return elegidos

    columna_fp = f"FP {SIGLAS.get(modelo, modelo)}"

    elegidos = [tabla.loc[tabla["gt_parasitadas"].idxmax(), "patient_id"]]   # el infectado con más parasitadas

    sanos = tabla[tabla["estado"] == "sano"]
    if len(sanos):
        elegidos.append(sanos.loc[sanos[columna_fp].idxmax(), "patient_id"])   # el sano con más falsos positivos

    resto = tabla[~tabla["patient_id"].isin(elegidos)]
    elegidos.append(resto.loc[resto["parasitadas no detectadas"].idxmax(), "patient_id"])   # el que más pierde

    return elegidos


# Función figura_imagenes: una figura por paciente, con cada una de sus imágenes (original y resultado marcado).
def figura_imagenes(split, modelo, prefijos, mostrar=False):

    resultados, metodos = leer_resultados(split)
    comprobar_modelo(modelo, metodos)

    columna = f"resultado {modelo}"
    errores_pacientes = leer_errores_pacientes(split)
    pacientes = resolver_pacientes(prefijos, errores_pacientes, modelo)

    rutas = rutas_final(split)
    imagenes = cargar_particion(split)

    leyenda = [Patch(color=np.array(COLORES[clave]) / 255, label=texto) for clave, texto in TEXTO_LEYENDA.items()]

    for paciente in pacientes:
        propias = [i for i in imagenes if i["patient_id"] == paciente]
        fig, ejes = plt.subplots(len(propias), 2, figsize=(7, 3.4 * len(propias)), squeeze=False)
        total_no_detectadas = 0

        for f, imagen in enumerate(propias):
            image_id = imagen["image_id"]
            print(f"  {paciente[:3]} / {image_id}", flush=True)

            imagen_rgb = cargar_imagen(paciente, image_id)
            campo = mascara_circular(imagen_rgb)
            anotaciones, _ = cargar_gt(paciente, image_id)

            celulas_img = resultados[(resultados["patient_id"] == paciente) & (resultados["image_id"] == image_id)]
            no_detectadas = gt_no_detectadas(imagen_rgb, campo, celulas_img, rutas["masks"], anotaciones)
            total_no_detectadas += len(no_detectadas)

            marcada = dibujar_resultados(imagen_rgb, celulas_img, rutas["masks"], columna, no_detectadas)
            paneles = recortar_campo([imagen_rgb, marcada], campo)

            conteos = celulas_img[columna].value_counts()
            etiqueta = (f"{Path(image_id).stem}\nVP {conteos.get('VP', 0)} | "
                        f"FP {conteos.get('FP sana', 0) + conteos.get('FP sin pareja', 0)}\n"
                        f"FN cls. {conteos.get('FN clasificación', 0)} | no det. {len(no_detectadas)}")

            for eje, panel in zip(ejes[f], paneles):
                eje.imshow(panel)
                eje.set_xticks([])
                eje.set_yticks([])
            ejes[f][0].set_ylabel(etiqueta, fontsize=7)

        ejes[0][0].set_title("Original", fontsize=9)
        ejes[0][1].set_title(f"Resultado de {modelo}", fontsize=9)
        fig.suptitle(f"Paciente {paciente[:3]} ({split})", fontsize=11)
        fig.legend(handles=leyenda, loc="lower center", ncol=2, fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0.06, 1, 0.97))

        # Contraste con el análisis de errores: la cuenta de no detectadas tiene que ser la misma
        esperado = int(errores_pacientes.loc[errores_pacientes["patient_id"] == paciente,
                                             "parasitadas no detectadas"].iloc[0])
        if total_no_detectadas == esperado:
            print(f"  Las {esperado} parasitadas no detectadas coinciden con errores_pacientes_{split}.csv")
        else:
            print(f"  Atención: acá salen {total_no_detectadas} parasitadas no detectadas y errores.py contó {esperado}")

        guardar_figura(fig, f"resultados_{paciente[:3]}_{split}.png", mostrar)


# Función figura_no_detectadas: recortes de las parasitadas del GT que la segmentación no detectó.
# Solo se recorren los pacientes que, según errores.py, tienen alguna (los demás no aportan ejemplos).
def figura_no_detectadas(split, n, mostrar=False):

    errores_pacientes = leer_errores_pacientes(split)
    con_perdidas = errores_pacientes[errores_pacientes["parasitadas no detectadas"] > 0]

    rutas = rutas_final(split)
    celulas = pd.read_csv(rutas["csv"])
    imagenes = cargar_particion(split)

    ejemplos = []   # (paciente, recorte de la imagen original con el polígono del GT dibujado)

    for _, fila in con_perdidas.iterrows():
        paciente = fila["patient_id"]
        print(f"  {paciente[:3]}: {int(fila['parasitadas no detectadas'])} no detectadas según errores.py", flush=True)

        for imagen in [i for i in imagenes if i["patient_id"] == paciente]:
            image_id = imagen["image_id"]
            imagen_rgb = cargar_imagen(paciente, image_id)
            campo = mascara_circular(imagen_rgb)
            anotaciones, _ = cargar_gt(paciente, image_id)
            celulas_img = celulas[(celulas["patient_id"] == paciente) & (celulas["image_id"] == image_id)]

            for anotacion in gt_no_detectadas(imagen_rgb, campo, celulas_img, rutas["masks"], anotaciones):
                poligono = np.round(anotacion["polygon"]).astype(np.int32)
                x0, y0 = np.maximum(poligono.min(axis=0) - MARGEN_RECORTE, 0)
                x1, y1 = poligono.max(axis=0) + MARGEN_RECORTE   # pasarse del borde no importa al recortar

                recorte = imagen_rgb[y0:y1, x0:x1].copy()
                cv2.polylines(recorte, [(poligono - np.array([x0, y0])).astype(np.int32)], True,
                              COLORES["no detectada"], 2)
                ejemplos.append((paciente, recorte))

    total_esperado = int(con_perdidas["parasitadas no detectadas"].sum())
    print(f"Parasitadas no detectadas encontradas: {len(ejemplos)} (errores.py contó {total_esperado})")
    if not ejemplos:
        return

    orden = np.random.default_rng(SEED).permutation(len(ejemplos))[:n]
    columnas = min(6, len(orden))
    filas = int(np.ceil(len(orden) / columnas))

    fig, ejes = plt.subplots(filas, columnas, figsize=(2.0 * columnas, 2.1 * filas), squeeze=False)
    for eje in ejes.ravel():
        eje.axis("off")
    for lugar, indice in enumerate(orden):
        paciente, recorte = ejemplos[indice]
        eje = ejes[lugar // columnas][lugar % columnas]
        eje.imshow(recorte)
        eje.set_title(paciente[:3], fontsize=8)

    fig.suptitle(f"Parasitadas del GT que la segmentación no detectó ({len(orden)} al azar de {len(ejemplos)}); "
                 f"contorno amarillo = GT", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    guardar_figura(fig, f"no_detectadas_{split}.png", mostrar)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Figuras del informe, a partir de los resultados guardados.")
    parser.add_argument("figura", choices=["curva-pr", "recortes", "imagenes", "no-detectadas"])
    parser.add_argument("pacientes", nargs="*",
                        help="solo para 'imagenes': comienzo del nombre de cada paciente (por ejemplo 209 305)")
    parser.add_argument("--modelo", default=MODELO_PRINCIPAL, help="modelo a mostrar (por defecto Random Forest)")
    parser.add_argument("--split", default="train", choices=["train", "test"])
    parser.add_argument("--n", type=int, default=8, help="cantidad de recortes por fila (recortes) o en total (no-detectadas)")
    parser.add_argument("--congelado", action="store_true",
                        help="confirma que todo está fijado; obligatorio para las figuras de test")
    parser.add_argument("--mostrar", action="store_true", help="abre la ventana además de guardar el PNG")
    argumentos = parser.parse_args()

    if argumentos.split == "test" and not argumentos.congelado:
        parser.error("Las figuras de test se generan al final, con todo fijado. Si es el caso, agregá --congelado.")
    if argumentos.figura == "curva-pr" and argumentos.split != "train":
        parser.error("La curva de precisión contra sensibilidad se calcula solo sobre train.")

    if argumentos.figura == "curva-pr":
        figura_curva_pr(argumentos.mostrar)
    elif argumentos.figura == "recortes":
        figura_recortes(argumentos.split, argumentos.modelo, argumentos.n, argumentos.mostrar)
    elif argumentos.figura == "imagenes":
        figura_imagenes(argumentos.split, argumentos.modelo, argumentos.pacientes, argumentos.mostrar)
    else:
        figura_no_detectadas(argumentos.split, argumentos.n, argumentos.mostrar)
# Función del archivo: divide los 33 pacientes del final en train y test, y tiene la función que lee esa división.
#   - main(): hace la división. Se corre una única vez, desde la carpeta principal del repo: python -m final.preparacion_datos.particion
#   - cargar_particion(): devuelve las imágenes de train o de test. La usa el resto del código del final:
#       from final.preparacion_datos.particion import cargar_particion

# Decisiones (justificadas en final/informe/informe.md, sección 4.2):
#   1. La división es por paciente: todas las imágenes de un paciente van al mismo conjunto.
#   2. Los 8 pacientes del TP van siempre a train (con 6 se entrenó el baseline y los otros 2 ya los vimos en el test del TP).
#   3. Los otros 25 se separan en 3 grupos según su parasitemia (sano, baja y alta), para que el test tenga los tres tipos de paciente.
#   4. De cada grupo se sortea una cantidad fija de pacientes para test, con semilla fija. Un solo sorteo, se acepta lo que salga.

# Genera:
#   final/preparacion_datos/subset_final.csv    -> una fila por imagen (image_id, patient_id, split). Es lo que lee el resto del código.
#   final/preparacion_datos/pacientes_final.csv -> una fila por paciente con sus conteos, grupo y split. Sirve para la tabla del informe.

import csv
import random
from pathlib import Path

import pandas as pd

from common.config import SELECTED_DIR, SEED, LABEL_PARASITIZED, LABEL_UNINFECTED


# Rutas de los archivos del final
CARPETA_FINAL = Path(__file__).resolve().parent
CSV_IMAGENES = CARPETA_FINAL / "imagenes_final.csv"    # las 99 imágenes elegidas por descargar_dataset.py
CSV_SUBSET = CARPETA_FINAL / "subset_final.csv"
CSV_PACIENTES = CARPETA_FINAL / "pacientes_final.csv"

# Pacientes del TP: van directo a train, no entran al sorteo.
PACIENTES_TP = [
    "208C67P28N_ThinF", "209C68P29N_ThinF", "211C70P31_ThinF",
    "212C71P32_ThinF", "263C115P76ThinF", "282C134P95ThinF",   # train del TP
    "231C89P50ThinF", "305C212ThinF",                          # test del TP
]

# Cuántos pacientes de cada grupo van a test: 8 en total (25 % de 33).
# Tamaño de cada grupo (8 sanos, 8 baja, 9 alta): sale de la parasitemia de los 25 pacientes que no son del TP,
# calculada con el GT de sus 3 imágenes (es lo que hacen los pasos 1 y 2 del main).
# Repartidos en proporción a esos tamaños da 2,6 / 2,6 / 2,9.
# Al redondear sobra uno: se le saca a "sano", porque para medir si el modelo encuentra
# parasitadas sirven los pacientes infectados.
N_TEST = {"sano": 2, "baja": 3, "alta": 3}


# Función contar_celulas: cuenta las parasitadas y no infectadas de una imagen a partir de su GT.
# No usamos cargar_gt() del TP porque exige que la imagen esté descargada, y para partir solo hace falta el GT.
def contar_celulas(patient_id, image_id):

    # Ruta del GT. Algunos pacientes (208 y 209) tienen la carpeta escrita "Gt" en vez de "GT".
    carpeta = SELECTED_DIR / patient_id
    ruta_gt = carpeta / "GT" / f"{Path(image_id).stem}.txt"
    if not ruta_gt.is_file():
        ruta_gt = carpeta / "Gt" / f"{Path(image_id).stem}.txt"

    parasitadas = 0
    no_infectadas = 0

    with open(ruta_gt, newline="", encoding="utf-8-sig") as archivo:
        lector = csv.reader(archivo)
        next(lector)  # la primera fila es la cabecera (cantidad de objetos, ancho, alto)

        for fila in lector:
            if not fila:
                continue
            clase = fila[1].strip()  # la segunda columna es la clase de la célula
            if clase == LABEL_PARASITIZED:
                parasitadas += 1
            elif clase == LABEL_UNINFECTED:
                no_infectadas += 1
            # los glóbulos blancos no se cuentan: la parasitemia es solo sobre eritrocitos

    return parasitadas, no_infectadas


def main():

    imagenes = pd.read_csv(CSV_IMAGENES)

    # 1. Contar las células de cada paciente, sumando sus 3 imágenes
    filas = []
    for paciente, imgs_paciente in imagenes.groupby("patient_id"):
        parasitadas = 0
        no_infectadas = 0
        for image_id in imgs_paciente["image_id"]:
            p, n = contar_celulas(paciente, image_id)
            parasitadas += p
            no_infectadas += n

        filas.append({
            "patient_id": paciente,
            "parasitadas": parasitadas,
            "no_infectadas": no_infectadas,
            "parasitemia": parasitadas / (parasitadas + no_infectadas),  # fracción de eritrocitos parasitados
        })

    pacientes = pd.DataFrame(filas)

    # Verificación: los 8 del TP tienen que estar entre los pacientes del final (evita errores de tipeo en la lista)
    faltan = set(PACIENTES_TP) - set(pacientes["patient_id"])
    if faltan:
        raise ValueError(f"Pacientes del TP que no están en imagenes_final.csv: {faltan}")

    # 2. Asignar un grupo a cada paciente
    # El corte entre baja y alta es la mediana de la parasitemia de los infectados que entran al sorteo (los que no son del TP).
    es_tp = pacientes["patient_id"].isin(PACIENTES_TP)
    infectados = pacientes[~es_tp & (pacientes["parasitadas"] > 0)]
    mediana = infectados["parasitemia"].median()

    def grupo(fila):
        if fila["patient_id"] in PACIENTES_TP:
            return "tp"
        if fila["parasitadas"] == 0:
            return "sano"
        if fila["parasitemia"] < mediana:
            return "baja"
        return "alta"

    pacientes["grupo"] = pacientes.apply(grupo, axis=1)

    # 3. Sorteo de test: de cada grupo se sacan N_TEST[grupo] pacientes. El resto (y los del TP) queda en train.
    # Se ordena la lista antes de sortear para que el resultado no dependa del orden de lectura.
    rng = random.Random(SEED)
    pacientes["split"] = "train"

    for nombre, cantidad in N_TEST.items():
        candidatos = sorted(pacientes.loc[pacientes["grupo"] == nombre, "patient_id"])
        elegidos = rng.sample(candidatos, cantidad)
        pacientes.loc[pacientes["patient_id"].isin(elegidos), "split"] = "test"

    # 4. Guardar los resultados
    # subset_final.csv: mismas columnas que el subset.csv del TP, una fila por imagen
    subset = imagenes.merge(pacientes[["patient_id", "split"]], on="patient_id")
    subset = subset[["image_id", "patient_id", "split"]].sort_values(["split", "patient_id", "image_id"])
    subset.to_csv(CSV_SUBSET, index=False)

    # pacientes_final.csv: una fila por paciente, con la parasitemia en %
    tabla = pacientes.copy()
    tabla["parasitemia"] = (100 * tabla["parasitemia"]).round(2)
    tabla = tabla.rename(columns={"parasitemia": "parasitemia_%"})
    tabla = tabla.sort_values(["split", "grupo", "parasitemia_%"], ascending=[False, True, True])
    tabla.to_csv(CSV_PACIENTES, index=False)

    # 5. Resumen por pantalla
    print(f"Corte entre parasitemia baja y alta (mediana de los infectados sorteables): {100 * mediana:.2f} %\n")
    print(tabla.to_string(index=False))

    print("\nRESUMEN POR CONJUNTO:")
    for split in ["train", "test"]:
        parte = pacientes[pacientes["split"] == split]
        par = parte["parasitadas"].sum()
        total = par + parte["no_infectadas"].sum()
        n_imagenes = (subset["split"] == split).sum()
        print(f"  {split:5s}: {len(parte):2d} pacientes, {n_imagenes:2d} imágenes, "
              f"{total:5d} eritrocitos, {par:3d} parasitados ({100 * par / total:.2f} %)")

    print(f"\nGuardado: {CSV_SUBSET.name} y {CSV_PACIENTES.name}")


# Función cargar_particion: lee subset_final.csv y devuelve la lista de imágenes del conjunto pedido.
# Devuelve lo mismo que la del TP: una lista de diccionarios, uno por imagen, con image_id, patient_id y split.
#   cargar_particion()          -> las 99 imágenes
#   cargar_particion("train")   -> solo las de train
#   cargar_particion("test")    -> solo las de test (usar únicamente en la evaluación final)
def cargar_particion(split=None):

    # Si todavía no se corrió main(), el archivo no existe
    if not CSV_SUBSET.is_file():
        raise FileNotFoundError(f"No existe {CSV_SUBSET}. Correr antes: python -m final.preparacion_datos.particion")

    with open(CSV_SUBSET, newline="", encoding="utf-8") as archivo:
        imagenes = list(csv.DictReader(archivo))  # cada fila del CSV pasa a ser un diccionario

    # Filtrar por train o test solamente si se pide
    if split is not None:
        if split not in ("train", "test"):
            raise ValueError(f"split tiene que ser 'train' o 'test', no '{split}'")
        imagenes = [img for img in imagenes if img["split"] == split]

    return imagenes


if __name__ == "__main__":
    main()

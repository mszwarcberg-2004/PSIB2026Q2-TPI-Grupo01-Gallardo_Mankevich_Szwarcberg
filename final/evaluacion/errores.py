# Función del archivo: analiza los errores de los modelos y del baseline: de dónde vienen y cómo se reparten.
# Se corre desde la carpeta principal del repo, después de evaluar.py:
#   python -m final.evaluacion.errores          -> sobre train
#   python -m final.evaluacion.errores test     -> sobre test (solo existe después de haber evaluado test)

# Qué responde. Tres preguntas, sobre las mismas células que evaluar.py:
#   1. ¿En qué etapa se pierde cada error? Una parasitada puede no detectarse nunca (error de segmentación: la
#      célula no llegó a existir como objeto con pareja en el GT) o detectarse y clasificarse mal (error de
#      clasificación). Los falsos positivos también tienen dos orígenes: células sanas marcadas como parasitadas, u
#      objetos sin pareja en el GT (fragmentos, células mal delimitadas) que el clasificador marcó.
#   2. ¿Cómo se reparten por paciente? Los intervalos de confianza de la precisión son anchos; acá se ve si es
#      porque pocos pacientes concentran los falsos positivos, y si estos caen en pacientes sanos.
#   3. ¿Qué corrige cada modelo respecto del baseline? Para cada tipo de error del baseline se cuenta cuántos
#      comete también el modelo, cuántos corrige y cuántos errores nuevos aparecen.

# Cada célula segmentada recibe, para cada método, uno de estos resultados:
#   VP                -> parasitada del GT marcada como parasitada
#   FN clasificación  -> parasitada del GT detectada, pero marcada como sana
#   FP sana           -> sana del GT marcada como parasitada
#   FP sin pareja     -> objeto sin pareja en el GT marcado como parasitado
#   correcta          -> el resto (sanas no marcadas y objetos sin pareja no marcados)
# Las parasitadas que la segmentación nunca detectó no son filas de la tabla de células: se cuentan por
# paciente como parasitadas del GT menos parasitadas segmentadas (ver conteos_gt.py).

# Este archivo solo cuenta. Mirar las células error por error (recortes de falsos positivos y negativos) se hace
# en figuras.py, que lee la lista de células con error que se guarda acá.

# Genera, en final/evaluacion/resultados/:
#   errores_descomposicion_<split>.csv       -> errores de cada método por etapa
#   errores_pacientes_<split>.csv            -> errores de cada método por paciente
#   errores_comparacion_baseline_<split>.csv -> qué corrige y qué agrega cada modelo respecto del baseline
#   errores_celulas_<split>.csv              -> las células con algún error, con sus puntajes (para figuras.py)


import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from final.evaluacion.conteos_gt import conteos_gt
from final.modelos.datos import CLASE_POSITIVA, SIN_PAREJA


CARPETA_RESULTADOS = Path(__file__).resolve().parent / "resultados"

BASELINE = "Baseline (regla del TP)"   # mismo nombre que usa evaluar.py

# Resultados posibles de una célula con clase en el GT o marcada, y los tipos que cuentan como error.
CATEGORIAS = ["VP", "FN clasificación", "FP sana", "FP sin pareja"]
TIPOS_ERROR = ["FP sana", "FP sin pareja", "FN clasificación"]

# Nombres cortos para las columnas de las tablas que se imprimen.
SIGLAS = {"Random Forest": "RF", "SVM": "SVM", BASELINE: "Base"}


# Función leer_predicciones: lee las decisiones por célula que guardó evaluar.py.
# Los métodos se detectan por las columnas "parasitada <método>", así no hay que repetir su lista acá.
def leer_predicciones(split):

    ruta = CARPETA_RESULTADOS / f"predicciones_{split}.csv"
    if not ruta.is_file():
        raise FileNotFoundError(f"Falta {ruta}. Se genera con: python -m final.evaluacion.evaluar {split}")

    pred = pd.read_csv(ruta)
    metodos = [c[len("parasitada "):] for c in pred.columns if c.startswith("parasitada ")]

    return pred, metodos


# Función resultado_por_celula: agrega, para cada método, la columna "resultado <método>" con una de las categorías.
def resultado_por_celula(pred, metodos):

    es_parasitada = (pred["clase_gt"] == CLASE_POSITIVA).to_numpy()
    es_sin_pareja = (pred["clase_gt"] == SIN_PAREJA).to_numpy()

    for metodo in metodos:
        marcada = pred[f"parasitada {metodo}"].to_numpy(dtype=bool)
        pred[f"resultado {metodo}"] = np.select(
            [es_parasitada & marcada,
             es_parasitada & ~marcada,
             es_sin_pareja & marcada,
             ~es_parasitada & ~es_sin_pareja & marcada],
            ["VP", "FN clasificación", "FP sin pareja", "FP sana"],
            default="correcta")

    return pred


# Función tabla_pacientes: una fila por paciente y método, con los conteos de cada resultado.
# Agrega las parasitadas que la segmentación no detectó (GT menos segmentadas con pareja), que son comunes a todos
# los métodos, y si el paciente es sano o infectado según el GT.
def tabla_pacientes(pred, metodos, gt_pacientes):

    base = gt_pacientes.copy()
    base["parasitadas segmentadas"] = (pred["clase_gt"] == CLASE_POSITIVA).groupby(pred["patient_id"]).sum()
    base["parasitadas no detectadas"] = base["gt_parasitadas"] - base["parasitadas segmentadas"]
    base["estado"] = np.where(base["gt_parasitadas"] > 0, "infectado", "sano")

    partes = []
    for metodo in metodos:
        conteos = (pd.crosstab(pred["patient_id"], pred[f"resultado {metodo}"])
                   .reindex(columns=CATEGORIAS, fill_value=0))
        parte = base.join(conteos).fillna(0).reset_index()
        parte.insert(1, "modelo", metodo)
        partes.append(parte)

    tabla = pd.concat(partes, ignore_index=True)
    tabla[CATEGORIAS] = tabla[CATEGORIAS].astype(int)

    return tabla


# Función descomposicion: suma los errores de todos los pacientes, separados por etapa, para cada método.
def descomposicion(tabla, metodos):

    filas = []
    for metodo in metodos:
        t = tabla[tabla["modelo"] == metodo]
        fn_segmentacion = int(t["parasitadas no detectadas"].sum())
        fn_clasificacion = int(t["FN clasificación"].sum())

        filas.append({
            "modelo": metodo,
            "parasitadas en el GT": int(t["gt_parasitadas"].sum()),
            "VP": int(t["VP"].sum()),
            "FN segmentación": fn_segmentacion,
            "FN clasificación": fn_clasificacion,
            "FP sanas": int(t["FP sana"].sum()),
            "FP sin pareja": int(t["FP sin pareja"].sum()),
            "% de los FN por segmentación": (100 * fn_segmentacion / (fn_segmentacion + fn_clasificacion)
                                            if fn_segmentacion + fn_clasificacion else np.nan),
        })

    return pd.DataFrame(filas)


# Función resumen_concentracion: cuánto de los falsos positivos y de los falsos negativos concentran los pacientes
# con más errores, y cuántos falsos positivos caen en pacientes sanos. Devuelve las líneas para imprimir.
def resumen_concentracion(tabla, metodos, n=3):

    lineas = []
    for metodo in metodos:
        t = tabla[tabla["modelo"] == metodo].copy()
        t["FP"] = t["FP sana"] + t["FP sin pareja"]
        t["FN"] = t["parasitadas no detectadas"] + t["FN clasificación"]

        partes = []
        for error, nombre in (("FP", "falsos positivos"), ("FN", "falsos negativos")):
            total = t[error].sum()
            mayores = t.nlargest(n, error)
            if total:
                partes.append(f"{n} pacientes con más {nombre}: {100 * mayores[error].sum() / total:.0f} % "
                              f"({', '.join(p[:3] for p in mayores['patient_id'])})")

        fp_total = t["FP"].sum()
        fp_sanos = t.loc[t["estado"] == "sano", "FP"].sum()
        if fp_total:
            partes.append(f"en pacientes sanos: {fp_sanos} de {fp_total} FP ({100 * fp_sanos / fp_total:.0f} %)")

        lineas.append(f"  {metodo}\n    " + "\n    ".join(partes))

    return lineas


# Función tabla_ancha: una fila por paciente con los errores de todos los métodos lado a lado, para leerla de un vistazo.
# FP = sanas y objetos sin pareja marcados; FN cls = parasitadas detectadas pero marcadas como sanas.
def tabla_ancha(tabla, metodos):

    ancho = tabla[tabla["modelo"] == metodos[0]][
        ["patient_id", "estado", "gt_eritrocitos", "gt_parasitadas", "parasitadas no detectadas"]].copy()

    for metodo in metodos:
        t = tabla[tabla["modelo"] == metodo].set_index("patient_id")
        sigla = SIGLAS.get(metodo, metodo)
        ancho[f"FP {sigla}"] = ancho["patient_id"].map(t["FP sana"] + t["FP sin pareja"])
        ancho[f"FN cls {sigla}"] = ancho["patient_id"].map(t["FN clasificación"])

    columnas_fp = [c for c in ancho.columns if c.startswith("FP ")]
    return ancho.sort_values(columnas_fp, ascending=False).reset_index(drop=True)


# Función comparar_con_baseline: para cada tipo de error, cuántos comete el baseline, cuántos de ellos comete
# también el modelo, cuántos corrige y cuántos errores de ese tipo aparecen solo en el modelo.
def comparar_con_baseline(pred, modelo):

    del_baseline = pred[f"resultado {BASELINE}"]
    del_modelo = pred[f"resultado {modelo}"]

    filas = []
    for tipo in TIPOS_ERROR:
        base = del_baseline == tipo
        nuevo = del_modelo == tipo
        filas.append({
            "modelo": modelo,
            "tipo de error": tipo,
            "baseline": int(base.sum()),
            "el modelo también lo comete": int((base & nuevo).sum()),
            "el modelo lo corrige": int((base & ~nuevo).sum()),
            "solo lo comete el modelo": int((~base & nuevo).sum()),
        })

    return pd.DataFrame(filas)


# Función analizar: corre los tres análisis sobre un conjunto, los imprime y guarda las tablas.
def analizar(split="train"):

    pred, metodos = leer_predicciones(split)
    pred = resultado_por_celula(pred, metodos)
    gt_pacientes = conteos_gt(split).groupby("patient_id")[["gt_eritrocitos", "gt_parasitadas"]].sum()
    tabla = tabla_pacientes(pred, metodos, gt_pacientes)

    formato = lambda v: f"{v:.1f}"

    # 1. Errores por etapa
    por_etapa = descomposicion(tabla, metodos)
    print(f"\nErrores por etapa ({split}):")
    print(por_etapa.to_string(index=False, float_format=formato))

    # 2. Reparto por paciente
    print("\nConcentración de los errores:")
    print("\n".join(resumen_concentracion(tabla, metodos)))

    ancho = tabla_ancha(tabla, metodos)
    imprimible = ancho.copy()
    imprimible["patient_id"] = imprimible["patient_id"].str[:3]
    print("\nErrores por paciente (ordenados por falsos positivos):")
    print(imprimible.to_string(index=False))

    # 3. Comparación contra el baseline
    comparaciones = []
    if BASELINE in metodos:
        for modelo in metodos:
            if modelo != BASELINE:
                comparaciones.append(comparar_con_baseline(pred, modelo))
        comparacion = pd.concat(comparaciones, ignore_index=True)
        print("\nQué corrige cada modelo respecto del baseline (en células):")
        print(comparacion.to_string(index=False))
    else:
        comparacion = pd.DataFrame()

    # Células con algún error, para que figuras.py las muestre
    columnas_resultado = [f"resultado {m}" for m in metodos]
    con_error = pred[pred[columnas_resultado].isin(TIPOS_ERROR).any(axis=1)]

    CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    por_etapa.to_csv(CARPETA_RESULTADOS / f"errores_descomposicion_{split}.csv", index=False)
    ancho.to_csv(CARPETA_RESULTADOS / f"errores_pacientes_{split}.csv", index=False)
    comparacion.to_csv(CARPETA_RESULTADOS / f"errores_comparacion_baseline_{split}.csv", index=False)
    con_error.to_csv(CARPETA_RESULTADOS / f"errores_celulas_{split}.csv", index=False)

    print(f"\nGuardado en {CARPETA_RESULTADOS}")

    return por_etapa, ancho, comparacion


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Análisis de errores de los modelos y del baseline.")
    parser.add_argument("split", nargs="?", default="train", choices=["train", "test"])
    argumentos = parser.parse_args()

    analizar(argumentos.split)
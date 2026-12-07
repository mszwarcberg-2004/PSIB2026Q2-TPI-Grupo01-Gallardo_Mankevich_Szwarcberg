# Función del archivo: calcula las métricas de evaluación de los modelos y del baseline, con intervalos de confianza.
# Se corre desde la carpeta principal del repo:
#   python -m final.evaluacion.evaluar                    -> sobre train (para desarrollar)
#   python -m final.evaluacion.evaluar test --congelado   -> sobre test (una sola vez, con todo ya fijado)

# Qué se evalúa. Tres métodos sobre las mismas células: el Random Forest ajustado, el SVM ajustado y la regla del
# TP (baseline). Los modelos usan el conjunto de características y el umbral de decisión que eligieron
# ajuste.py y umbral.py (se lee el mismo SUFIJO que usa umbral.py, para que ambos apunten a los mismos archivos).

# De dónde salen los puntajes de cada modelo:
#   - train: por validación cruzada agrupada por paciente, con las mismas particiones que usa umbral.py. Cada
#     célula recibe el puntaje de un modelo que no entrenó con su paciente. Evaluar sobre las células con las que
#     se entrenó daría resultados optimistas.
#   - test: se entrena un modelo con todas las células etiquetadas de train y se aplica a test. Los modelos
#     ajustados no se guardan en disco (solo sus hiperparámetros y umbrales), por eso se reentrenan acá; con la
#     misma semilla el resultado es el mismo. El umbral se eligió sobre puntajes de validación cruzada y se aplica
#     a un modelo entrenado con más células: los puntajes son comparables pero no idénticos.

# Test se corre una sola vez, cuando todo está congelado. Para evitar correrlo por accidente exige el argumento
# --congelado.

# Los cinco niveles de evaluación:
#   1. Segmentación: IoU y Dice de la máscara de eritrocitos contra el GT, promediados por imagen. Es común a los
#      tres métodos, porque todos reciben las mismas células segmentadas.
#   2. Detección de células: precisión, sensibilidad y F1 de la detección de eritrocitos individuales (acierto =
#      IoU >= 0,5 con una célula del GT). También es común a los tres métodos. Las células que tocan el borde del
#      campo se excluyen del GT, porque la segmentación las descarta a propósito.
#   3. Clasificación: sobre las células segmentadas que tienen pareja en el GT (las que tienen clase real),
#      precisión, sensibilidad y F1, y la matriz de confusión. A los dos modelos se les agrega la ROC-AUC; el
#      baseline no la tiene porque es una regla binaria y no devuelve un puntaje.
#   4. Detección final de parasitadas: mide el algoritmo completo, de la imagen a la decisión. Las parasitadas
#      verdaderas son todas las del GT (sin borde), se hayan detectado o no. VP: parasitadas que el algoritmo
#      detectó y marcó. FN: parasitadas que no marcó, ya sea porque la segmentación nunca las detectó o porque el
#      clasificador las llamó sanas. FP: lo que marcó sin ser parasitado, incluidos los objetos sin pareja en el GT
#      (fragmentos, glóbulos blancos), que en una imagen nueva el modelo también ve.
#   5. Parasitemia: porcentaje de eritrocitos parasitados de cada paciente (las imágenes de un paciente se suman).
#      La real sale del GT y la estimada, de las células que el algoritmo marcó sobre todas las que segmentó. Se
#      informa en puntos porcentuales (pp) y por separado según el estado del paciente, como en el TP: en los
#      infectados, el error absoluto medio y el sesgo; en los sanos, la parasitemia falsa (la real es 0 %).

# Intervalos de confianza. Todas las métricas llevan un intervalo del 95 % por bootstrap a nivel de paciente (ver
# bootstrap.py). Además, para los niveles 3 y 4 se calcula la diferencia entre cada modelo y el baseline con
# bootstrap pareado: en cada remuestreo se usan los mismos pacientes para ambos métodos. Los intervalos de cada
# método por separado pueden superponerse aunque la diferencia sea real, porque comparten los pacientes; el
# intervalo de la diferencia es el que permite afirmar si un modelo mejora al baseline (si no contiene el 0).

# Los puntajes y las decisiones de cada célula se guardan aparte para que los reutilicen errores.py y figuras.py.

# Genera, en final/evaluacion/resultados/:
#   metricas_<split>.csv             -> una fila por nivel, método y métrica, con su intervalo de confianza
#   conteos_<split>.csv              -> VP, FP, FN (y VN en clasificación) de cada nivel y método
#   parasitemia_pacientes_<split>.csv -> parasitemia real y estimada de cada paciente, por método
#   predicciones_<split>.csv         -> puntaje y decisión de cada método para cada célula segmentada


import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from common.config import SEED
from final.evaluacion.bootstrap import intervalo_bootstrap
from final.modelos import umbral as modulo_umbral
from final.modelos.baseline import aplicar as aplicar_baseline
from final.evaluacion.conteos_gt import conteos_gt
from final.modelos.datos import CLASE_POSITIVA, CONJUNTO_BASE, SIN_PAREJA, cargar, preparar
from final.segmentacion.segmentar import CARPETA_RESULTADOS as CARPETA_SEGMENTACION
from final.modelos.pipeline import armar_pipeline


CARPETA_RESULTADOS = Path(__file__).resolve().parent / "resultados"

BASELINE = "Baseline (regla del TP)"
# Nombres de los niveles de evaluación. El número los mantiene en orden en las tablas.
NIVEL_SEGMENTACION = "1. Segmentación"
NIVEL_DETECCION = "2. Detección de células"
NIVEL_CLASIFICACION = "3. Clasificación"
NIVEL_FINAL = "4. Detección final de parasitadas"
NIVEL_PARASITEMIA = "5. Parasitemia"

# Los niveles 1 y 2 son iguales para los tres métodos, porque parten de la misma segmentación.
COMUN = "(común a los tres)"

# Función cargar_umbrales: lee el umbral elegido de cada modelo en umbral.py.
def cargar_umbrales():

    ruta = modulo_umbral.CARPETA_RESULTADOS / f"umbral{modulo_umbral.SUFIJO}_train.csv"
    if not ruta.is_file():
        raise FileNotFoundError(f"Falta {ruta}. Se genera con: python -m final.modelos.umbral")

    return pd.read_csv(ruta).set_index("modelo")["umbral"]


# Función pipeline_de: arma el pipeline (sin entrenar) del modelo, con los hiperparámetros que eligió ajuste.py.
# Devuelve tres cosas: el pipeline, cómo se le pide el puntaje (predict_proba o decision_function) y con qué
# conjunto de características hay que armarle la matriz. El conjunto viene acá porque los dos modelos no usan el
# mismo: en el ajuste, Random Forest rindió mejor con una wavelet madre y el SVM con otra.
def pipeline_de(nombre_modelo):

    clase, metodo = modulo_umbral.CLASES[nombre_modelo]
    conjunto, parametros, n_componentes = modulo_umbral.configuracion(nombre_modelo)

    return armar_pipeline(clase(random_state=SEED, **parametros), n_componentes), metodo, conjunto


# Función puntaje: puntaje de parasitada de cada fila. Random Forest da la probabilidad; el SVM, la distancia al margen.
def puntaje(modelo_entrenado, X, metodo):

    if metodo == "predict_proba":
        return modelo_entrenado.predict_proba(X)[:, 1]
    return modelo_entrenado.decision_function(X)


# Función puntajes_train: puntaje de cada célula de train dado por un modelo que no vio a su paciente.
# Usa las mismas particiones que umbral.py (GroupKFold sobre las células etiquetadas), de modo que el umbral elegido
# allá es coherente con estos puntajes. Se entrena solo con células etiquetadas, pero se puntúan también las
# células sin pareja de los pacientes de validación: en una imagen nueva el modelo las ve, y los niveles de
# evaluación que cuentan falsos positivos finales las necesitan.
def puntajes_train(nombre_modelo, tabla, y, pacientes, etiquetada):

    pipeline, metodo, conjunto = pipeline_de(nombre_modelo)
    X, _, _ = preparar(tabla, conjunto)
    puntajes = np.full(len(X), np.nan)

    filas_etiquetadas = np.flatnonzero(etiquetada)
    particiones = GroupKFold(n_splits=modulo_umbral.N_PARTICIONES).split(
        filas_etiquetadas, y[filas_etiquetadas], groups=pacientes[filas_etiquetadas])

    for entrenamiento, validacion in particiones:
        filas_entrenamiento = filas_etiquetadas[entrenamiento]
        pacientes_validacion = np.unique(pacientes[filas_etiquetadas[validacion]])

        modelo = clone(pipeline).fit(X.iloc[filas_entrenamiento], y[filas_entrenamiento])

        filas_validacion = np.flatnonzero(np.isin(pacientes, pacientes_validacion))
        puntajes[filas_validacion] = puntaje(modelo, X.iloc[filas_validacion], metodo)

    return puntajes


# Función puntajes_test: entrena con todas las células etiquetadas de train y puntúa todas las de test.
# Las dos matrices se arman con el conjunto de características de este modelo, para que las columnas coincidan.
def puntajes_test(nombre_modelo, tabla_test):

    pipeline, metodo, conjunto = pipeline_de(nombre_modelo)

    X_train, y_train, _ = preparar(cargar("train"), conjunto)
    X_test, _, _ = preparar(tabla_test, conjunto)

    pipeline.fit(X_train, y_train)

    return puntaje(pipeline, X_test, metodo)


# Función metricas_desde_conteos: precisión, sensibilidad y F1 a partir de los conteos de aciertos y errores.
# Devuelve NaN cuando la métrica no está definida (por ejemplo, sensibilidad sin células parasitadas), para que
# el bootstrap descarte ese remuestreo en lugar de contarlo como cero.
def metricas_desde_conteos(vp, fp, fn):

    precision = vp / (vp + fp) if vp + fp else np.nan
    sensibilidad = vp / (vp + fn) if vp + fn else np.nan

    if np.isnan(precision) or np.isnan(sensibilidad):
        f1 = np.nan
    elif precision + sensibilidad == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * sensibilidad / (precision + sensibilidad)

    return {"precisión": precision, "sensibilidad": sensibilidad, "F1": f1}


# Función evaluar_clasificacion: métricas de clasificación de un método, con intervalos por bootstrap de pacientes.
# real, decision, pacientes: clase real, decisión y paciente de cada célula etiquetada.
# puntajes: puntaje de cada célula (None si el método no lo tiene, como el baseline); habilita la ROC-AUC.
# Devuelve la tabla de métricas con sus intervalos y los conteos de la matriz de confusión de cada paciente.
def evaluar_clasificacion(real, decision, pacientes, puntajes=None):

    # Conteos por paciente. Con ellos, recalcular una métrica en cada remuestreo es sumar filas, sin recorrer células.
    conteos = (pd.DataFrame({"VP": real & decision, "FP": ~real & decision,
                             "FN": real & ~decision, "VN": ~real & ~decision})
               .astype(int).groupby(pacientes).sum())

    # Filas de cada paciente, para la ROC-AUC (que sí necesita los puntajes de las células).
    filas_de = {paciente: np.flatnonzero(pacientes == paciente) for paciente in conteos.index}

    def calcular(sorteo):
        c = conteos.loc[sorteo].sum()
        resultado = metricas_desde_conteos(c["VP"], c["FP"], c["FN"])

        if puntajes is not None:
            filas = np.concatenate([filas_de[p] for p in sorteo])
            hay_ambas_clases = 0 < real[filas].sum() < len(filas)
            resultado["ROC-AUC"] = roc_auc_score(real[filas], puntajes[filas]) if hay_ambas_clases else np.nan

        return resultado

    tabla = intervalo_bootstrap(conteos.index.to_numpy(), calcular)
    return tabla, conteos
# Función etiquetar: agrega a una tabla de métricas las columnas que dicen a qué nivel y método corresponde.
def etiquetar(metricas, nivel, modelo):

    metricas = metricas.copy()
    metricas.insert(0, "modelo", modelo)
    metricas.insert(0, "nivel", nivel)
    return metricas


# Función fila_conteos: arma una fila de la tabla de conteos a partir de la suma de los conteos de todos los pacientes.
def fila_conteos(nivel, modelo, suma):

    return {"nivel": nivel, "modelo": modelo,
            **{k: int(suma[k]) for k in ("VP", "FP", "FN", "VN") if k in suma.index}}


# Función bootstrap_conteos: precisión, sensibilidad y F1 con intervalo, a partir de los conteos de cada paciente.
# conteos: tabla indexada por paciente con las columnas VP, FP y FN. Sirve para la detección de células y para la
# detección final, que no necesitan puntajes de las células.
def bootstrap_conteos(conteos):

    def calcular(sorteo):
        suma = conteos.loc[sorteo].sum()
        return metricas_desde_conteos(suma["VP"], suma["FP"], suma["FN"])

    return intervalo_bootstrap(conteos.index.to_numpy(), calcular)


# Función comparar_con_baseline: diferencia de precisión, sensibilidad y F1 entre un modelo y el baseline.
# Es un bootstrap pareado: en cada remuestreo se sortean los pacientes una vez y se calcula la métrica de los dos
# métodos sobre esos mismos pacientes. Si el intervalo de una diferencia no contiene el 0, el modelo se distingue del
# baseline con esta muestra de pacientes.
# por_metodo: {nombre del método: conteos por paciente con VP, FP y FN}.
def comparar_con_baseline(por_metodo, nombre):

    modelo, base = por_metodo[nombre], por_metodo[BASELINE]
    columnas = ["VP", "FP", "FN"]

    def calcular(sorteo):
        del_modelo = metricas_desde_conteos(*modelo.loc[sorteo, columnas].sum())
        del_baseline = metricas_desde_conteos(*base.loc[sorteo, columnas].sum())
        return {f"Δ {k}": del_modelo[k] - del_baseline[k] for k in del_modelo}

    return intervalo_bootstrap(modelo.index.to_numpy(), calcular)


# Función leer_metricas_imagenes: lee las métricas de segmentación por imagen que guardó segmentar.py.
def leer_metricas_imagenes(split):

    ruta = CARPETA_SEGMENTACION / f"metricas_imagenes_{split}.csv"
    if not ruta.is_file():
        raise FileNotFoundError(f"Falta {ruta}. Se genera con: python -m final.segmentacion.segmentar")

    return pd.read_csv(ruta)


# Función evaluar_segmentacion (nivel 1): IoU y Dice promedio por imagen, con intervalo por bootstrap de pacientes.
# En cada remuestreo se promedian las imágenes de los pacientes sorteados (un paciente sorteado dos veces cuenta dos veces).
def evaluar_segmentacion(imagenes):

    por_paciente = imagenes.groupby("patient_id").agg(
        IoU=("IoU", "sum"), Dice=("Dice", "sum"), n_imagenes=("IoU", "size"))

    def calcular(sorteo):
        suma = por_paciente.loc[sorteo].sum()
        return {"IoU": suma["IoU"] / suma["n_imagenes"], "Dice": suma["Dice"] / suma["n_imagenes"]}

    return intervalo_bootstrap(por_paciente.index.to_numpy(), calcular)


# Función evaluar_deteccion (nivel 2): precisión, sensibilidad y F1 de la detección de eritrocitos individuales.
# Suma los aciertos (TP), falsos positivos y falsos negativos de las imágenes de cada paciente.
def evaluar_deteccion(imagenes):

    conteos = imagenes.groupby("patient_id")[["TP", "FP", "FN"]].sum().rename(columns={"TP": "VP"})
    return bootstrap_conteos(conteos), conteos


# Función conteos_finales (nivel 4): conteos de cada paciente para el algoritmo completo, de un método.
# decision: True si el método marca como parasitada cada célula segmentada (de todas, también las sin pareja).
# gt_pacientes: parasitadas y eritrocitos del GT por paciente (conteos_gt.py).
# Devuelve una tabla por paciente con VP, FP, FN, las células marcadas (positivas) y las segmentadas, más los
# conteos del GT; la parasitemia usa estas últimas columnas.
def conteos_finales(tabla, decision, gt_pacientes):

    es_parasitada = (tabla["clase_gt"] == CLASE_POSITIVA).to_numpy()

    por_paciente = (pd.DataFrame({
                        "VP": es_parasitada & decision,        # parasitadas del GT que el algoritmo marcó
                        "FP": ~es_parasitada & decision,       # marcadas sin ser parasitadas (sanas o sin pareja)
                        "positivas": decision,
                        "segmentadas": np.ones(len(tabla))})
                    .astype(int)
                    .groupby(tabla["patient_id"].to_numpy()).sum()
                    .join(gt_pacientes))

    # Las parasitadas del GT que no se marcaron incluyen las que la segmentación nunca detectó.
    por_paciente["FN"] = por_paciente["gt_parasitadas"] - por_paciente["VP"]

    if (por_paciente["FN"] < 0).any():
        raise ValueError("Hay pacientes con más parasitadas detectadas que parasitadas en el GT: los conteos del "
                         "GT no coinciden con los de la segmentación (ver conteos_gt.py).")

    return por_paciente


# Función evaluar_parasitemia (nivel 5): error de la parasitemia estimada de cada paciente.
# Parasitemia = porcentaje de eritrocitos parasitados. Real: parasitadas / eritrocitos del GT. Estimada: células
# marcadas / células segmentadas, que es lo único que se conoce en una imagen nueva.
# El error se mide en puntos porcentuales (pp): una parasitemia estimada de 4 % contra una real de 3 % es 1 pp.
# Se informa por separado para pacientes infectados y sanos, porque mezclarlos daría un número que no describe a
# ninguno de los dos grupos:
#   - Infectados (con al menos una parasitada en el GT): error absoluto medio y sesgo (error con signo: positivo
#     = sobreestima, negativo = subestima).
#   - Sanos (ninguna parasitada en el GT): la parasitemia real es 0 %, así que cualquier valor estimado es una
#     parasitemia falsa. Se informa su promedio.
# Si en un remuestreo del bootstrap no sale ningún paciente de un grupo, la métrica de ese grupo no está definida y
# el remuestreo se descarta para ella.
# Devuelve la tabla de métricas con intervalos y el detalle por paciente.
def evaluar_parasitemia(por_paciente):

    real = 100 * por_paciente["gt_parasitadas"] / por_paciente["gt_eritrocitos"]
    estimada = 100 * por_paciente["positivas"] / por_paciente["segmentadas"]
    error = estimada - real
    infectado = por_paciente["gt_parasitadas"] > 0

    def media(valores):
        return valores.mean() if len(valores) else np.nan

    def calcular(sorteo):
        e = error.loc[sorteo].to_numpy()
        es_infectado = infectado.loc[sorteo].to_numpy()
        return {
            "error absoluto medio, infectados (pp)": media(np.abs(e[es_infectado])),
            "sesgo, infectados (pp)": media(e[es_infectado]),
            "parasitemia falsa media, sanos (pp)": media(e[~es_infectado]),
        }

    detalle = pd.DataFrame({"estado": np.where(infectado, "infectado", "sano"),
                            "parasitemia real (%)": real,
                            "parasitemia estimada (%)": estimada,
                            "error (pp)": error}).rename_axis("patient_id").reset_index()

    return intervalo_bootstrap(por_paciente.index.to_numpy(), calcular), detalle

# Función evaluar: calcula los cinco niveles de métricas de los tres métodos sobre un conjunto (train o test) y las guarda.
def evaluar(split="train"):

    tabla = cargar(split, solo_etiquetadas=False)
    etiquetada = (tabla["clase_gt"] != SIN_PAREJA).to_numpy()
    umbrales = cargar_umbrales()

    # y y pacientes salen de las columnas del GT, así que no dependen del conjunto de características: se piden
    # una sola vez con el conjunto base. La matriz X sí depende, y la arma cada modelo con el conjunto que le toca.
    _, y, pacientes = preparar(tabla, CONJUNTO_BASE)

    print(f"Evaluación sobre {split}: {len(tabla)} células segmentadas "
          f"({etiquetada.sum()} con clase en el GT) de {tabla['patient_id'].nunique()} pacientes\n")

    # Puntaje y decisión de cada método para todas las células segmentadas.
    puntajes = {}
    decisiones = {}
    for nombre in modulo_umbral.CLASES:
        conjunto, _, n_componentes = modulo_umbral.configuracion(nombre)
        reduccion = "sin PCA" if n_componentes is None else f"PCA {n_componentes}"
        print(f"Calculando puntajes de {nombre} (conjunto {conjunto}, {reduccion})...", flush=True)

        if split == "train":
            puntajes[nombre] = puntajes_train(nombre, tabla, y, pacientes, etiquetada)
        else:
            puntajes[nombre] = puntajes_test(nombre, tabla)

        decisiones[nombre] = puntajes[nombre] >= umbrales[nombre]

    decisiones[BASELINE] = aplicar_baseline(tabla)
    puntajes[BASELINE] = None   # es una regla fija, no devuelve puntaje

    # Datos que no están en la tabla de características: la evaluación de la segmentación y el GT completo.
    imagenes = leer_metricas_imagenes(split)
    gt_pacientes = conteos_gt(split).groupby("patient_id")[["gt_eritrocitos", "gt_parasitadas"]].sum()

    resultados = []   # tablas de métricas, una por nivel y método, en el orden de los niveles
    conteos = []      # filas de la tabla de conteos

    # Nivel 1: segmentación
    print("\nNivel 1: segmentación", flush=True)
    resultados.append(etiquetar(evaluar_segmentacion(imagenes), NIVEL_SEGMENTACION, COMUN))

    # Nivel 2: detección de células
    print("Nivel 2: detección de células", flush=True)
    metricas, por_paciente = evaluar_deteccion(imagenes)
    resultados.append(etiquetar(metricas, NIVEL_DETECCION, COMUN))
    conteos.append(fila_conteos(NIVEL_DETECCION, COMUN, por_paciente.sum()))

    # Nivel 3: clasificación, solo sobre las células con clase real
    clasificacion = {}
    for nombre, decision in decisiones.items():
        print(f"Nivel 3: clasificación, {nombre}", flush=True)
        puntaje_etiquetadas = None if puntajes[nombre] is None else puntajes[nombre][etiquetada]

        metricas, por_paciente = evaluar_clasificacion(
            y[etiquetada], decision[etiquetada], pacientes[etiquetada], puntaje_etiquetadas)

        clasificacion[nombre] = por_paciente
        resultados.append(etiquetar(metricas, NIVEL_CLASIFICACION, nombre))
        conteos.append(fila_conteos(NIVEL_CLASIFICACION, nombre, por_paciente.sum()))

    # Nivel 4: detección final de parasitadas, con todo el GT y todas las células segmentadas
    final = {}
    for nombre, decision in decisiones.items():
        print(f"Nivel 4: detección final, {nombre}", flush=True)
        final[nombre] = conteos_finales(tabla, decision, gt_pacientes)

        resultados.append(etiquetar(bootstrap_conteos(final[nombre]), NIVEL_FINAL, nombre))
        conteos.append(fila_conteos(NIVEL_FINAL, nombre, final[nombre].sum()))

    # Nivel 5: parasitemia por paciente
    parasitemias = []
    for nombre in decisiones:
        print(f"Nivel 5: parasitemia, {nombre}", flush=True)
        metricas, detalle = evaluar_parasitemia(final[nombre])

        resultados.append(etiquetar(metricas, NIVEL_PARASITEMIA, nombre))
        detalle.insert(0, "modelo", nombre)
        parasitemias.append(detalle)

    # Diferencia de cada modelo contra el baseline (bootstrap pareado), en clasificación y en detección final
    for nivel, por_metodo in (("Diferencia con el baseline: clasificación", clasificacion),
                              ("Diferencia con el baseline: detección final", final)):
        for nombre in modulo_umbral.CLASES:
            print(f"{nivel}, {nombre}", flush=True)
            resultados.append(etiquetar(comparar_con_baseline(por_metodo, nombre), nivel, nombre))

    resultados = pd.concat(resultados, ignore_index=True)
    conteos = pd.DataFrame(conteos)
    parasitemias = pd.concat(parasitemias, ignore_index=True)

    imprimir(resultados, conteos)
    guardar(split, tabla, puntajes, decisiones, resultados, conteos, parasitemias)

    return resultados


# Función imprimir: muestra las métricas con su intervalo de confianza y, donde corresponde, los conteos.
def imprimir(resultados, conteos):

    conteos = conteos.set_index(["nivel", "modelo"])

    for (nivel, modelo), grupo in resultados.groupby(["nivel", "modelo"], sort=False):
        print(f"\n{nivel} - {modelo}")
        for _, fila in grupo.iterrows():
            print(f"  {fila['metrica']:27s} {fila['valor']:7.3f}   "
                  f"IC 95 % [{fila['ic_inf']:.3f}, {fila['ic_sup']:.3f}]   ({fila['n_validos']} remuestreos válidos)")

        if (nivel, modelo) in conteos.index:
            c = conteos.loc[(nivel, modelo)]
            texto = f"VP {c['VP']:.0f} | FP {c['FP']:.0f} | FN {c['FN']:.0f}"
            if pd.notna(c["VN"]):
                texto += f" | VN {c['VN']:.0f}"
            print(f"  conteos: {texto}")


# Función guardar: escribe las tablas de resultados y las predicciones por célula.
def guardar(split, tabla, puntajes, decisiones, resultados, conteos, parasitemias):

    CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)

    # Identificadores de la célula, los que existan en la tabla, para poder volver a la imagen en errores.py y figuras.py.
    identificadores = [c for c in ("cell_id", "image_id", "patient_id", "clase_gt") if c in tabla.columns]
    predicciones = tabla[identificadores].copy()
    for nombre in decisiones:
        if puntajes[nombre] is not None:
            predicciones[f"puntaje {nombre}"] = puntajes[nombre]
        predicciones[f"parasitada {nombre}"] = decisiones[nombre]

    resultados.to_csv(CARPETA_RESULTADOS / f"metricas_{split}.csv", index=False)
    conteos.to_csv(CARPETA_RESULTADOS / f"conteos_{split}.csv", index=False)
    parasitemias.to_csv(CARPETA_RESULTADOS / f"parasitemia_pacientes_{split}.csv", index=False)
    predicciones.to_csv(CARPETA_RESULTADOS / f"predicciones_{split}.csv", index=False)

    print(f"\nGuardado en {CARPETA_RESULTADOS}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Métricas finales con intervalos de confianza por bootstrap de pacientes.")
    parser.add_argument("split", nargs="?", default="train", choices=["train", "test"])
    parser.add_argument("--congelado", action="store_true",
                        help="confirma que modelos, umbrales y código están fijados; obligatorio para evaluar test")
    argumentos = parser.parse_args()

    if argumentos.split == "test" and not argumentos.congelado:
        parser.error("Test se evalúa una sola vez, con todo fijado. Si es el caso, agregá --congelado.")

    evaluar(argumentos.split)
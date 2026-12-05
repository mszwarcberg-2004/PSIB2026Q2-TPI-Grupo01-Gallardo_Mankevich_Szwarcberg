# Función del archivo: calcula intervalos de confianza del 95 % por bootstrap a nivel de paciente.
# No se corre solo: lo importa evaluar.py.

# Por qué se remuestrean pacientes y no células. Las células de un mismo frotis comparten tinción, iluminación y
# preparación, así que no son observaciones independientes. Si se sortearan células sueltas, el intervalo saldría
# artificialmente angosto: la incertidumbre real depende de cuántos pacientes distintos hay, no de cuántas células.

# Procedimiento (Efron, 1979):
#   1. Se sortean con reposición N pacientes de los N que hay (algunos salen repetidos y otros no salen).
#   2. Se recalcula la métrica sobre las células de los pacientes sorteados.
#   3. Se repite N_REMUESTREOS veces.
#   4. El intervalo es el rango entre los percentiles 2,5 y 97,5 de las métricas obtenidas.

# En algunos remuestreos una métrica no se puede calcular (por ejemplo, si ningún paciente sorteado tiene células
# parasitadas, la sensibilidad queda sin definir). Esos remuestreos se descartan para esa métrica y se informa
# cuántos quedaron (n_validos), para que se note si el intervalo se apoya en pocos.

import numpy as np
import pandas as pd

from common.config import SEED


N_REMUESTREOS = 1000
NIVEL_CONFIANZA = 95   # en porcentaje


# Función intervalo_bootstrap: estima cada métrica y su intervalo de confianza.
# pacientes: identificadores de los pacientes del conjunto (se aceptan repetidos; se usan los únicos).
# calcular: función que recibe un arreglo de pacientes (con repeticiones, como sale del sorteo) y devuelve un
#           diccionario {nombre de la métrica: valor} calculado sobre las células de esos pacientes.
# Devuelve una tabla con una fila por métrica: valor (sobre todos los pacientes, una vez cada uno),
# ic_inf, ic_sup y n_validos.
def intervalo_bootstrap(pacientes, calcular, n_remuestreos=N_REMUESTREOS, semilla=SEED):

    pacientes = np.unique(pacientes)
    rng = np.random.default_rng(semilla)

    valor = calcular(pacientes)
    nombres = list(valor)

    muestras = np.full((n_remuestreos, len(nombres)), np.nan)
    for i in range(n_remuestreos):
        sorteo = rng.choice(pacientes, size=len(pacientes), replace=True)
        resultado = calcular(sorteo)
        muestras[i] = [resultado[nombre] for nombre in nombres]

    alfa = (100 - NIVEL_CONFIANZA) / 2
    filas = []
    for j, nombre in enumerate(nombres):
        validas = muestras[~np.isnan(muestras[:, j]), j]
        filas.append({
            "metrica": nombre,
            "valor": valor[nombre],
            "ic_inf": np.percentile(validas, alfa) if len(validas) else np.nan,
            "ic_sup": np.percentile(validas, 100 - alfa) if len(validas) else np.nan,
            "n_validos": len(validas),
        })

    return pd.DataFrame(filas)
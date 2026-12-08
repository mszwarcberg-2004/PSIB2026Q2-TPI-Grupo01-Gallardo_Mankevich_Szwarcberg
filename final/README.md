# Trabajo final: identificación de células parasitadas por malaria con aprendizaje automático

**Extiende el trabajo práctico de imágenes reemplazando la regla de umbrales por modelos de aprendizaje automático, ampliando la muestra de 8 a 33 pacientes y sumando descriptores de transformada wavelet.**

El algoritmo recibe una imagen de microscopio de un frotis fino teñido con Giemsa y:
1. segmenta todos los eritrocitos, con la segmentación del TP **sin modificar**;
2. calcula las 11 características del TP (color y textura GLCM) y 12 descriptores de **transformada wavelet** por célula;
3. clasifica cada eritrocito como **parasitado o sano** con un **Random Forest** o un **SVM** ajustados por validación cruzada agrupada por paciente;
4. calcula la **parasitemia** del paciente y la compara con el Ground Truth.

Como línea de base se conserva la **regla del TP** (`n_manchas >= 1` y `contrast_d3 >= 0,709`), aplicada sin cambios, para medir cuánto aporta el aprendizaje automático.

**Notas de trabajo, con el criterio detrás de cada decisión y las pruebas intermedias:** [`informe/informe.md`](informe/informe.md). El informe de entrega es el PDF que se envió por mail.

| Bloque | Carpeta | Contenido |
|---|---|---|
| Preparación | `preparacion_datos/` | Descarga del Polygon Set y partición en train y test por paciente. |
| Segmentación | `segmentacion/` | Segmentación (importa el código del TP) y métricas contra el GT. |
| Características | `caracteristicas/` | Las 11 del TP, `n_manchas` y los descriptores wavelet. |
| Modelos | `modelos/` | Comparación de familias, ajuste de hiperparámetros con PCA, umbral de decisión y regla del TP. |
| Evaluación | `evaluacion/` | Métricas de los cinco niveles con intervalos por bootstrap y análisis de errores. |
| Compresión | `compresion/` | Efecto de la compresión JPEG sobre la clasificación. |

> El código del TP se reutiliza **sin modificaciones**: los módulos de `segmentation/`, `texture_eval/` y `color_stain/` se importan tal como estaban. El README del TP está en la [raíz del repositorio](../README.md).

## Guía rápida: qué correr para ver los resultados

Primero hay que instalar las dependencias (sección 2). Después, **desde la carpeta principal del repositorio** (no desde `final/`) y con el entorno activado.

Los CSV de resultados ya están en GitHub, así que se pueden leer **sin correr nada**: ver la sección 4.

**1. Todo el pipeline de una vez** (segmentación, características, modelos, evaluación, compresión y test). Tarda bastante: son 99 imágenes de 5312 × 2988 píxeles.

```bash
python -m final.main_final
```

**2. Figuras del informe** (se generan aparte, a partir de resultados ya guardados).

```bash
python -m final.figuras curva-pr
python -m final.figuras recortes
python -m final.figuras imagenes
python -m final.figuras no-detectadas
```

**3. Imágenes nuevas, sin GT.** Reemplazar `ruta/a/imagen.jpg` por una imagen o por una carpeta con imágenes:

```bash
python -m final.predecir_final ruta/a/imagen.jpg
```

El paso a paso de `main_final.py` está en la sección 3.

## 1. Dataset y partición

**NIH-NLM-ThinBloodSmearsPf, Polygon Set.** Mismo dataset que el TP. JPG RGB de 5312 × 2988 píxeles, tomados con un celular acoplado al ocular de un microscopio con objetivo de 100×. Cada imagen tiene un archivo GT con el polígono y la clase de cada célula: `Parasitized`, `Uninfected` o `White_Blood_Cell`.

Se usaron los **33 pacientes** del Polygon Set, con **3 de las 5 imágenes de cada uno**, elegidas por sorteo con semilla fija: **99 imágenes** y 20.616 eritrocitos, de los cuales el 3,3 % está parasitado.

| Conjunto | Pacientes | Imágenes | Eritrocitos | Parasitados |
|---|---:|---:|---:|---:|
| Train | 25 (8 del TP + 17) | 75 | 15.867 | 613 (3,9 %) |
| Test | 8 (2 sanos, 3 poca, 3 mucha malaria) | 24 | 4.749 | 62 (1,3 %) |

La división es **por paciente**, porque las células de un mismo frotis comparten tinción. Los 8 pacientes del TP quedaron en train, porque con 6 de ellos se ajustó la regla que se usa como línea de base. Los 8 de test se sortearon por estratos de parasitemia, con semilla fija.

**La partición no se vuelve a correr:** se sorteó una sola vez y está en `preparacion_datos/subset_final.csv`, que sí se sube al repositorio. El resto del código la lee con `cargar_particion(split)`.

**Test no se usa para ajustar nada:** se corre una única vez al final, con todo fijo. Ver la sección 5.

## 2. Instalación

Se desarrolló con **Python 3.14**. Desde la carpeta principal del repositorio:

```bash
python3 -m venv .venv
source .venv/bin/activate          # En Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

Es el mismo `requirements.txt` del TP, que ya incluye **PyWavelets**, necesario para los descriptores wavelet del final.

## 3. Cómo ejecutar

**Todo se ejecuta desde la carpeta principal del repositorio**, no desde `final/`. Los scripts se corren como módulo (`python -m final.carpeta.archivo`, sin `.py`). Si no, aparece `ModuleNotFoundError: No module named 'common'`.

### 3.1. Pipeline completo

```bash
python -m final.main_final
```

Corre, en orden: segmentación y características de train, la regla del TP, el entrenamiento de los modelos finales, la evaluación y el análisis de errores de train, el estudio de compresión y, al final, la evaluación de test.

Dos controles al principio del archivo:

- `RECALCULAR_MODELOS = False` (por defecto): usa los hiperparámetros y umbrales ya elegidos, que están guardados en `modelos/resultados/`. En `True` vuelve a hacer la selección de modelos (pasos 4 a 6 de abajo), que **tarda horas**.
- `EVALUACION_FINAL = True`: habilita test. Es el único lugar del código que lo permite.

Las figuras no están en el pipeline: se generan aparte (sección 3.3).

### 3.2. Paso a paso

| Paso | Comando | Qué hace |
|---|---|---|
| 1 | `python -m final.preparacion_datos.descargar_dataset` | Descarga los GT y las 3 imágenes elegidas de cada paciente. Solo la primera vez. |
| 2 | `python -m final.segmentacion.segmentar` | Segmenta train, evalúa contra el GT y le asigna a cada célula su clase. |
| 3 | `python -m final.caracteristicas.caracteristicas` | Calcula las 11 características del TP, `n_manchas` y la wavelet de cada célula. |
| 4 | `python -m final.modelos.comparar` | Compara 6 familias de clasificadores sobre 7 conjuntos de características. |
| 5 | `python -m final.modelos.ajuste` | Ajusta los hiperparámetros de Random Forest y SVM, con el PCA como parámetro más. **Tarda horas.** |
| 6 | `python -m final.modelos.umbral` | Elige el umbral de decisión de cada modelo (máximo F1 con recall ≥ 0,85). |
| 7 | `python -m final.modelos.baseline` | Aplica la regla del TP a la misma tabla, como línea de base. |
| 8 | `python -m final.modelos.guardar` | Entrena los modelos finales con todo train y los guarda con su umbral. |
| 9 | `python -m final.evaluacion.evaluar` | Métricas de los cinco niveles, con intervalos por bootstrap de pacientes. |
| 10 | `python -m final.evaluacion.errores` | Análisis de errores: de dónde vienen y cómo se reparten. |
| 11 | `python -m final.compresion.compresion` | Efecto de la compresión JPEG. Necesita los pasos 2, 5 y 6. |

Chequeo rápido opcional, para ver cuántas células quedaron y qué conjuntos de características hay:

```bash
python -m final.modelos.datos
```

### 3.3. Figuras del informe

Se arman a partir de resultados ya guardados, así que hay que correr antes los pasos 9 y 10. Se guardan en `informe/figuras/`.

```bash
python -m final.figuras curva-pr          # precisión contra recall, con el umbral de cada modelo
python -m final.figuras recortes          # ejemplos al azar de cada tipo de resultado (VP, FP, FN)
python -m final.figuras imagenes          # imágenes completas con cada célula marcada según el resultado
python -m final.figuras no-detectadas     # parasitadas del GT que la segmentación no encontró
```

Opciones: `--split test --congelado` para las figuras de test, `--modelo SVM` para ver el otro modelo, `--n` para cambiar la cantidad de ejemplos y `--mostrar` para abrir la ventana además de guardar el PNG.

### 3.4. Imágenes nuevas, sin GT

```bash
python -m final.predecir_final ruta/a/imagen.jpg            # una imagen
python -m final.predecir_final ruta/a/carpeta/              # todas las imágenes de una carpeta
python -m final.predecir_final ruta/a/carpeta/ --modelo SVM
python -m final.predecir_final ruta/a/carpeta/ --salida otra/carpeta
```

Aplica el mismo algoritmo que se evalúa en test, pero **sin usar el GT ni la partición**: solo necesita la imagen. Requiere haber corrido antes el paso 8, que es el que guarda los modelos entrenados.

Resultados en `data/final/incognita/`:
- `resumen.csv`: una fila por imagen, con eritrocitos, parasitados y parasitemia %;
- una carpeta por imagen con `celulas.csv` (posición, puntaje y decisión de cada célula), `contornos.jpg` (**rojo = parasitada**, **verde = sana**), `mascara_parasitadas.png`, `imagen_parasitadas.png`, y `crops/` y `masks/`.

Los parámetros de la segmentación están ajustados para imágenes del mismo tipo que las del dataset. Con otra resolución o tinción los resultados no son confiables. **Es un trabajo académico, no una herramienta de diagnóstico.**

## 4. Flujo del pipeline

Lo que le pasa a una imagen, de la foto al resultado. Entre corchetes, el bloque de donde sale cada función: **[TP]** es código del trabajo práctico que se importa sin modificar.

```text
cargar la imagen (RGB original)
 [TP] detectar_wbc .......................... núcleos de glóbulos blancos (violeta y oscuro)
 [TP] preprocesar_imagen .................... campo circular + CLAHE en G + gaussiano
      segmentar_otsu_verde .................. máscara binaria
      limpiar_mascara ....................... apertura, cierre, relleno de huecos ≤ 4.086 px
      separar_celulas ....................... Watershed (distancia mínima 0,7 × radio típico)
      excluir_wbc ........................... saca los objetos con ≥ 10 % de núcleo de glóbulo blanco
      filtrar_y_extraer ..................... área 0,6–2,0 × típica, sin borde --> crops/, masks/
 segmentar_una .............................. todo lo anterior, por imagen        (segmentacion/)
 asignar_clase_gt ........................... clase del GT de cada célula (IoU ≥ 0,5); solo si hay GT

una fila por célula, de acá en adelante no se vuelven a abrir las imágenes
 caracteristicas_una ........................ las 11 del TP + n_manchas          (caracteristicas/)
 descriptores_wavelet ....................... DWT 2D: energía, entropía y desvío por nivel
 preparar ................................... arma X, las clases y los pacientes (modelos/datos.py)

 armar_pipeline ............................. escalado --> PCA --> modelo        (modelos/pipeline.py)
 comparar / ajustar / calcular_umbrales ..... selección de modelos, solo con train
 guardar_modelos ............................ entrena con todo train y guarda modelo + umbral
 puntaje >= umbral .......................... parasitada o sana
 aplicar (baseline) ......................... regla del TP, como línea de base   (modelos/baseline.py)

 evaluar .................................... 5 niveles: segmentación, detección, clasificación,
                                              detección final y parasitemia, contra el GT
 bootstrap_pacientes ........................ IC 95 % y comparación pareada contra la regla
 analizar ................................... de dónde viene cada error y cómo se reparte
```

`predecir_final.py` recorre la misma cadena sobre una imagen nueva, salteando todo lo que necesita GT: segmenta, calcula características, aplica el modelo guardado y devuelve la parasitemia.

## 5. Qué genera cada paso y dónde queda

**Sí se suben al repositorio** (se pueden leer sin correr nada):

| Carpeta | Contenido |
|---|---|
| `segmentacion/resultados/` | Métricas de segmentación por imagen y por paciente. |
| `caracteristicas/resultados/` | AUC de cada característica en train. |
| `modelos/resultados/` | `comparacion_train.csv` (las 42 combinaciones del tamizado), `ajuste_pca_train.csv` y `.json` (hiperparámetros elegidos), `umbral_pca_train.csv` y `curva_pr_pca_train.csv` (umbrales y curva), `baseline_train.csv` (regla del TP). |
| `evaluacion/resultados/` | Métricas de los cinco niveles, predicciones célula a célula, conteos, parasitemia por paciente y análisis de errores, para train y para test. |
| `compresion/resultados/` | Calidad de imagen (PSNR, SSIM, ΔE) y clasificación por calidad JPEG. |
| `informe/figuras/` | Las figuras del informe. |

**No se suben** (se generan con los comandos de arriba): todo lo que va a `data/`, porque son miles de recortes y máscaras de células, las tablas de características y los modelos entrenados, que pesan demasiado.

| Carpeta | Contenido |
|---|---|
| `data/raw/` | Imágenes y GT del dataset. Nunca se modifican. |
| `data/final/segmentacion/` | Recorte y máscara de cada eritrocito, y `celulas.csv` con su clase del GT. |
| `data/final/caracteristicas/` | La tabla de características, una fila por célula. |
| `data/final/modelos/` | Random Forest y SVM entrenados, con su umbral (`.joblib`). |
| `data/final/compresion/` | Características recalculadas para cada calidad JPEG. |
| `data/final/incognita/` | Resultados de `predecir_final.py`. |

Los archivos de `joblib` son *pickles*: cargar solo los que generó `guardar.py`, nunca archivos de origen desconocido.

## 6. Test

**Se evaluó una única vez**, con todo fijado en train: características, hiperparámetros, wavelet madre y umbrales. Después de ver test no se modificó nada.

El código tiene tres candados para que no se use por error durante el desarrollo:

- `segmentar.py` y `caracteristicas.py` no aceptan test salvo cuando los llama `main_final.py` con `EVALUACION_FINAL = True`;
- `evaluar.py`, `errores.py` y `figuras.py` exigen la bandera `--congelado` para trabajar sobre test;
- la partición está congelada en `preparacion_datos/subset_final.csv`.

Con la misma semilla (`SEED`, en `common/config.py`) todo da los mismos resultados.

## 7. Archivos

| Archivo | Contenido |
|---|---|
| `main_final.py` | Pipeline completo de punta a punta, incluida la única corrida de test. |
| `predecir_final.py` | Aplica los modelos entrenados a imágenes nuevas sin GT y estima la parasitemia. |
| `figuras.py` | Figuras del informe a partir de los resultados ya guardados. |
| `preparacion_datos/descargar_dataset.py` | Descarga el Polygon Set y sortea las 3 imágenes de cada paciente. |
| `preparacion_datos/particion.py` | Divide los 33 pacientes en train y test, estratificado por parasitemia y con semilla fija. |
| `segmentacion/segmentar.py` | Segmenta importando las funciones del TP sin modificarlas, evalúa contra el GT (IoU, Dice y detección célula a célula) y asigna a cada célula su clase. |
| `caracteristicas/caracteristicas.py` | Tabla de una fila por célula: las 11 del TP, `n_manchas` y los descriptores wavelet. |
| `caracteristicas/wavelet.py` | DWT 2D de cada eritrocito: energía, entropía y desvío por nivel, para Haar, db2 y coif1. |
| `modelos/datos.py` | Carga la tabla, descarta las células sin pareja en el GT y define los siete conjuntos de características. |
| `modelos/comparar.py` | Tamizado de 6 familias de clasificadores sobre los 7 conjuntos, con parámetros por defecto. |
| `modelos/ajuste.py` | Búsqueda aleatoria de hiperparámetros, con el peso de las clases y el PCA como parámetros más. |
| `modelos/umbral.py` | Elige el umbral de decisión de cada modelo sobre los puntajes de la validación cruzada. |
| `modelos/pipeline.py` | Arma el Pipeline de scikit-learn (escalado → PCA → modelo) que comparten todas las etapas. |
| `modelos/guardar.py` | Entrena los modelos finales con todo train y los guarda junto con su umbral. |
| `modelos/baseline.py` | Aplica la regla del TP leyendo sus dos condiciones del archivo donde el TP las dejó guardadas. |
| `evaluacion/evaluar.py` | Métricas de los cinco niveles de evaluación. |
| `evaluacion/bootstrap.py` | Intervalos de confianza del 95 % por bootstrap de pacientes y comparación pareada contra la línea de base. |
| `evaluacion/errores.py` | Descomposición de los errores por etapa y por paciente, y qué corrige cada modelo respecto de la regla. |
| `evaluacion/conteos_gt.py` | Cuenta eritrocitos y parasitadas del GT, por imagen. |
| `compresion/compresion.py` | Recompresión JPEG a seis calidades, PSNR, SSIM y ΔE, y reclasificación con las mismas máscaras. |

## Resultados

Evaluación sobre los **8 pacientes de prueba**, que no intervinieron en ninguna decisión, corrida **una única vez** con todo fijado en train. Entre corchetes, el intervalo de confianza del 95 % por bootstrap de pacientes.

**Segmentación** (común a los tres métodos): IoU 0,817 [0,794–0,832] · Dice 0,899 · F1 de detección de eritrocitos 0,963 [0,934–0,984].

**Clasificación**, F1 sobre las células detectadas con pareja en el GT:

| Método | Train (validación cruzada) | Test |
|---|---|---|
| Random Forest | 0,840 [0,661–0,891] | 0,672 [0,390–0,864] |
| SVM | 0,781 [0,504–0,877] | 0,677 [0,405–0,863] |
| Regla del TP (línea de base) | 0,754 [0,493–0,831] | 0,579 [0,286–0,811] |

**Parasitemia** en los 6 pacientes infectados de test: error absoluto medio de 0,47 pp con el Random Forest, contra 0,65 pp con la regla del TP.

El **Random Forest** es el modelo final: en train supera a la regla con una diferencia que no incluye el cero (ΔF1 +0,086 [0,050; 0,173]) y es el único robusto a la compresión JPEG. En test la mejora se mantiene (+0,093) pero el intervalo [−0,010; 0,171] contiene el cero, así que con 8 pacientes no puede afirmarse.

El detalle de cada decisión y las pruebas intermedias están en las notas de trabajo, [`informe/informe.md`](informe/informe.md).

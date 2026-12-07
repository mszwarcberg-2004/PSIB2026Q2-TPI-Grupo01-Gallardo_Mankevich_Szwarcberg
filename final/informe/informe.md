# Informe final – notas de trabajo

Archivo para ir anotando decisiones, justificaciones y números a medida que avanzamos.
Después se usa como base para redactar el informe y la presentación.
Para correr el código, ver la **Guía de ejecución** al final de este archivo.


## 1. Estado del arte

_Pendiente._

## 2. Problemática

_Pendiente._

## 3. Objetivos y diseño

_Pendiente: objetivos de mínima y de máxima, comparación con otros autores._

## 4. Desarrollo

### 4.1 Dataset

- Dataset: NIH-NLM-ThinBloodSmearsPf, subconjunto **Polygon Set** (imágenes y anotaciones GT con el polígono y la clase de cada célula).
  Link: https://lhncbc.nlm.nih.gov/LHC-research/LHC-projects/image-processing/malaria-datasheet.html
- El Polygon Set tiene **33 pacientes con 5 imágenes cada uno**. Usamos los 33.
- **Selección de imágenes:** 3 de las 5 imágenes de cada paciente, elegidas por sorteo con semilla fija (42). Total: **99 imágenes**.
  - Por qué sorteo: para no elegir a mano imágenes "más fáciles".
  - Por qué semilla fija: para que cualquiera que corra el script obtenga las mismas imágenes.
  - La lista queda guardada en `final/preparacion_datos/imagenes_final.csv`, así no depende del servidor.
- Script: `final/preparacion_datos/descargar_dataset.py` (descarga los GT completos y las 3 imágenes elegidas por paciente, y guarda la lista).

**Números del dataset (GT de las 99 imágenes, sin contar glóbulos blancos):**

- 20.616 eritrocitos: **675 parasitados (3,3 %)** y 19.941 no infectados.
- 9 pacientes sin ninguna célula parasitada y 24 con al menos una.
- Las parasitadas están muy concentradas: **2 pacientes tienen casi el 60 %** de todas. Muchos infectados tienen solo 1 o 2 parasitadas.
- Ojo: la "N" en el nombre de la carpeta del paciente **no** significa "no infectado" (por ejemplo, 208C67P28N tiene parasitadas).

### 4.2 Partición en train y test

**Decisión:**

1. **Por paciente, no por imagen.** Las células de un mismo paciente comparten tinción; si se reparten entre train y test, el resultado sale demasiado optimista.
2. **Los 8 pacientes del TP van a train.** Con 6 se entrenó la regla del baseline y los otros 2 ya los vimos en el test del TP. Si alguno cayera en test, sería data leakage.
3. **Los otros 25 se separan en 3 grupos:** sanos (0 % de parasitemia), poca malaria y mucha malaria. El corte entre poca y mucha es la **mediana de la parasitemia de los infectados**.
4. **Se sortean 8 pacientes para test** (25 % de 33): 2 sanos, 3 con poca malaria y 3 con mucha. Un solo sorteo con semilla fija; el resultado se acepta tal como sale.
   - Por qué 2 / 3 / 3: repartiendo los 8 en proporción al tamaño de cada grupo (8 sanos, 8 con poca malaria, 9 con mucha) da 2,6 / 2,6 / 2,9. Esos tamaños salen de la parasitemia de los 25 pacientes que no son del TP, calculada con el GT de sus 3 imágenes. Al redondear sobra uno, y se le saca a los sanos, porque para medir si el modelo encuentra parasitadas sirven los pacientes infectados.

**Justificación (para la defensa):**

- Dividimos por paciente para que el test mida cómo funciona el algoritmo en pacientes nuevos, con tinciones que no vio.
- Los pacientes del TP quedaron en train para que el baseline no se evalúe con datos que ya conocía.
- Sorteamos por grupos para que el test tenga los tres tipos de paciente y no dependa de la suerte. Un solo sorteo con semilla fija: nadie eligió pacientes a mano.
- No buscamos que train y test tengan el mismo % de parasitadas: con tan pocos pacientes infectados no se puede lograr sin elegir a mano, y solo afecta a la precisión (el recall y el AUC no dependen de ese %).

**Resultado** (corte entre poca y mucha malaria: 1,15 %; detalle por paciente en `final/preparacion_datos/pacientes_final.csv`):

| | Pacientes | Imágenes | Eritrocitos | Parasitados |
|---|---|---|---|---|
| Train | 25 (8 del TP + 17) | 75 | 15.867 | 613 (3,9 %) |
| Test | 8 (2 sanos, 3 poca, 3 mucha) | 24 | 4.749 | 62 (1,3 %) |

*Nota: estos conteos del GT incluyen las células del borde del campo. La evaluación (sección 4.9) usa el GT sin ellas, porque la segmentación las descarta a propósito: en train quedan 596 parasitadas en lugar de 613.*

**Limitaciones (mencionarlas en resultados):**

- El test es chico (8 pacientes, 62 parasitadas): los intervalos de confianza van a ser anchos.
- Train tiene más % de parasitadas que test (3,9 % contra 1,3 %), sobre todo por dos pacientes con mucha malaria que quedaron en train (209, del TP, y 247, por sorteo). La precisión y el F1 del test van a salir más bajos por eso, no necesariamente porque el modelo ande peor.
- En la validación cruzada de train, 209 y 247 tienen casi dos tercios de las parasitadas (398 de 613): hay que cuidar que no caigan en el mismo fold.

### 4.3 Desbalance de clases

En train hay 550 células parasitadas contra 14.263 no infectadas (3,7 % de parasitadas). Con esta proporción, un clasificador que marcara todas las células como sanas acertaría el 96 % de las veces sin detectar un solo parásito, así que la exactitud (accuracy) no sirve como métrica. El desbalance se trata en tres lugares, y en los tres decide train (la validación cruzada) y no un criterio nuestro:

1. **Métrica de selección:** PR-AUC (precisión contra sensibilidad). Cae cuando aparecen falsos positivos aunque haya miles de células sanas, mientras que la ROC-AUC da siempre alto con esta prevalencia (detalle en 4.7).
2. **Peso de las clases:** `class_weight` es un hiperparámetro más de la búsqueda (4.7). La validación cruzada decide si conviene pesar más la clase parasitada: en los dos modelos eligió no pesar (con PR-AUC les convino dejar las clases como están).
3. **Umbral de decisión:** se elige exigiendo una sensibilidad mínima de 0,85 (4.7), para que el desbalance no lleve al modelo a marcar casi nada como parasitada.

No se generan células sintéticas ni se descartan células sanas: cada célula real entra una vez.

Cuidado al leer los resultados: la proporción de parasitadas cambia entre conjuntos (3,9 % en train y 1,3 % en test, sección 4.2). La precisión y el F1 dependen de esa proporción, así que no son comparables entre train y test sin tenerla en cuenta; la sensibilidad no depende de ella.

### 4.4 Preprocesamiento

Se usa el mismo preprocesamiento del TP, sin cambios (justificado en el TP):
1. **Campo circular:** se detecta el círculo del microscopio y se descarta el borde negro.
2. **CLAHE sobre el canal verde:** mejora el contraste local entre eritrocitos y fondo.
3. **Filtro gaussiano 5x5:** suaviza el ruido antes de umbralizar.

Este preprocesamiento se usa solo para segmentar. Los recortes de cada célula se sacan de la imagen original.

**¿Tiene sentido el filtro pasabajos (gaussiano) antes de Otsu?** (pregunta del profesor en el TP). Lo medimos en train:
- **Espectro** del canal verde (una imagen por paciente de train): las células miden ~127 px de diámetro, así que su información está en frecuencias bajas (~0,008 ciclos/px). El gaussiano 5x5 (σ ≈ 1,1 px) solo atenúa detalles de menos de ~6 px; ahí está el 0,008 % de la potencia, y es ruido del sensor y de la compresión JPEG. A la escala de la célula deja pasar el 99,9 %. CLAHE amplifica ese ruido unas 6 veces y el gaussiano lo vuelve a sacar.
- **Prueba en las 75 imágenes de train**, cambiando solo el filtro:

| Variante | IoU | F1 detección |
|---|---|---|
| CLAHE → gaussiano 5x5 (TP) | 0,821 | 0,960 |
| CLAHE sin gaussiano | 0,820 | 0,960 |
| Gaussiano 5x5 → CLAHE | 0,821 | 0,960 |
| CLAHE → gaussiano σ = 3 | 0,819 | 0,959 |
| Sin CLAHE ni gaussiano | 0,807 | 0,948 |

- **Conclusión:** el filtro no suma ni resta (en 23 de 25 pacientes el F1 cambia menos de 0,005); uno más fuerte empeora un poco porque borronea los bordes. Lo dejamos por consistencia con el baseline. Lo que sí importa es CLAHE: sin él empeora en 17 de 25 pacientes (se pierden más células). El filtro solo se usa para segmentar: los recortes de cada célula salen de la imagen original, así que no borra detalle de los parásitos.

### 4.5 Segmentación

Se usa la segmentación del TP sin cambios (justificada en el TP). Sobre la imagen preprocesada:
1. **Otsu sobre el canal verde:** separa eritrocitos de fondo con un umbral calculado en cada imagen.
2. **Limpieza morfológica:** apertura, cierre y relleno de los centros claros de los eritrocitos.
3. **Watershed:** separa células pegadas.
4. **Exclusión de glóbulos blancos:** se sacan los objetos que contienen un núcleo violeta oscuro (detectado por color).
5. **Filtro por área y borde:** se descartan objetos de menos de 0,6 o más de 2 veces el área típica de la imagen, y las células cortadas por el borde del círculo.
6. **Recorte:** de cada célula aceptada se guarda su recorte a color y su máscara.

**¿Generaliza a los pacientes nuevos?** El TP la armó con 6 pacientes. La evaluamos en los 25 pacientes de train (75 imágenes) contra el GT. Una célula se cuenta como detectada si su IoU con la del GT es ≥ 0,5.

| | Pacientes | IoU | Dice | Precisión | Sensibilidad | F1 |
|---|---|---|---|---|---|---|
| Todos | 25 | 0,821 | 0,902 | 0,973 | 0,948 | 0,960 |
| Pacientes del TP | 8 | 0,831 | 0,908 | 0,971 | 0,904 | 0,937 |
| Pacientes nuevos | 17 | 0,816 | 0,898 | 0,974 | 0,967 | 0,971 |

- **Generaliza bien:** en los pacientes nuevos anda incluso un poco mejor que en los del TP. No hace falta ajustarla.
- **Lectura:** de cada 100 eritrocitos encuentra unos 95, y de cada 100 objetos que encuentra unos 97 son eritrocitos. El IoU es más bajo que el F1 porque mide coincidencia píxel a píxel: los bordes nunca coinciden exacto con el polígono del anotador aunque la célula esté bien detectada.
- **Paciente más difícil:** el 231 (F1 0,83, sensibilidad 0,73), como en el TP: es el que más eritrocitos pierde.
- **Parasitadas vs. sanas:** la segmentación pierde un poco más de parasitadas (detecta el 92 %) que de no infectadas (95 %). La diferencia es chica: la parasitemia de train es 3,81 % con las células del GT y 3,71 % con las detectadas. Es una limitación menor: la parasitemia estimada puede quedar levemente por debajo de la real.

**Etiqueta de cada célula.** A cada célula segmentada se le asigna la clase de la célula del GT con la que coincide (IoU ≥ 0,5). En train salen 15.218 células:
- 14.263 no infectadas y 550 parasitadas: son las que se usan para entrenar.
- 405 sin pareja (2,7 %): no coinciden con ninguna célula del GT (por ejemplo, una célula partida en dos por Watershed o dos células que quedaron unidas). No tienen etiqueta, así que no se usan para entrenar.

**Importante para los resultados:** en test, el modelo clasifica *todas* las células segmentadas, también las que no tendrían pareja en el GT, porque con una imagen nueva no sabemos cuáles son. Es lo que pasaría en la práctica. Por eso:
- La **clasificación célula a célula** se evalúa solo sobre las células con pareja en el GT (las únicas con clase conocida).
- La **parasitemia** estimada sí incluye todas las células detectadas, así que esos errores de segmentación pueden afectarla un poco.

Test se segmentó una única vez al final, desde `main_final.py`: IoU 0,817 y F1 de detección 0,963, prácticamente igual que train (sección 5.4).

**Cómo correrlo:** `python -m final.segmentacion.segmentar` (solo train). Deja los recortes y máscaras de cada célula y su lista con la clase del GT en `data/final/segmentacion/train/` (no se suben), y las métricas por imagen y por paciente en `final/segmentacion/resultados/`.

### 4.6 Características

A cada célula segmentada se le calculan dos grupos de características:

**1. Las 11 seleccionadas en el TP (8 de color y 3 de textura), calculadas igual que en el TP.**
- **Color:** `b_rel_p1`, `contraste_G_mancha`, `a_desvio`, `G_hist_0`, `frac_violeta`, `b_desvio`, `b_hist_2` y `a_p95`. Se calculan sobre el recorte normalizado por el fondo (balance de blancos, con la referencia de train del TP).

**Por qué la normalización es por balance de blancos y no de Reinhard.** El anteproyecto preveía usar la normalización de Reinhard en el espacio Lab, y en el TP esta había dado mejor que el balance de blancos (0,884 contra 0,849 de exactitud balanceada). Al implementarla aparecieron tres razones para no hacerlo:

- **Reinhard borra parte de la señal.** Normaliza llevando la media y el desvío Lab de toda la imagen a los de una referencia, y esa imagen incluye las células. Una muestra con mucha parasitemia tiene efectivamente una distribución de color distinta, y Reinhard se la corrige: elimina variabilidad que no es de iluminación sino de lo que se quiere medir. El balance de blancos, en cambio, usa solo el fondo (el plasma), que no contiene información diagnóstica y cuyo color depende únicamente de la luz del microscopio y de la cámara.
- **La ventaja medida en el TP era sobre otra tarea.** El 0,884 contra 0,849 se midió como exactitud balanceada para distinguir eritrocitos de glóbulos blancos, no parasitados de sanos. No es evidencia directa sobre la tarea de este trabajo.
- **Cambiar la normalización rompería el baseline.** Los rangos cromáticos del TP (umbrales de oscuro y violeta, y bordes de los histogramas) se calibraron sobre imágenes normalizadas por el fondo. Con otra normalización habría que recalibrarlos, y eso cambiaría `n_manchas`, que es una de las dos condiciones de la regla del TP. El baseline dejaría de ser la regla original sin modificar, que es justamente lo que lo hace válido como punto de comparación.
- **Textura (GLCM):** `contrast_d3`, `entropy_d2` y `correlation_d1`. Se calculan sobre el canal verde del recorte original.
- **Por qué no se vuelven a seleccionar:** ya se eligieron en el TP por AUC y sacando las redundantes, solo con sus 6 pacientes de train, que en el final también son de train. Ningún paciente de test intervino. Así los modelos usan exactamente las mismas características que el TP y la comparación con el baseline es justa.
- Se calculan importando las funciones del TP sin cambios, y los nombres se leen del archivo del método final del TP. **Comprobación:** en las 1.657 células que el final comparte con el TP, los 11 valores son idénticos a los que guardó el TP.
- Además se guarda `n_manchas`, que no está entre las 11 (el TP la descartó por redundante con `contraste_G_mancha`) pero la necesita el baseline.

**2. Descriptores wavelet (técnica nueva del final).**
- **Idea:** la transformada wavelet discreta (DWT) separa la imagen en detalles de distintos tamaños. Cada nivel mira detalles del doble de tamaño que el anterior. Una célula sana es lisa (poco detalle). Una parasitada tiene un punto o anillo oscuro, que aumenta el detalle en los niveles del tamaño del parásito.
- **DWT y no CWT:** la clase presenta la CWT para analizar señales en el tiempo y la DWT para filtrar, comprimir y extraer características. Además, la DWT da pocos números por célula.
- **Cómo se calcula:**
  - DWT 2D del canal verde del recorte (el mismo canal que la GLCM), con 4 niveles.
  - **4 niveles** cubren detalles de ~2 a ~32 px. La mancha más chica que detecta el TP es de 50 px (~8 px de diámetro); por encima de 32 px ya es la célula entera (~127 px), no el parásito.
  - **Tres descriptores por nivel**, calculados sobre los coeficientes de detalle:
    - **Energía:** promedio de los coeficientes al cuadrado. Cuánto detalle hay a esa escala.
    - **Entropía:** entropía de Shannon de la distribución de energía entre los coeficientes, normalizada por el logaritmo de su cantidad. Dice si el detalle está concentrado en unos pocos puntos (entropía baja, como una mancha de parásito) o repartido por toda la célula (entropía alta, como el ruido).
    - **Desvío estándar:** cuánto varían los coeficientes.
  - **Las tres orientaciones se combinan** (horizontal, vertical y diagonal) en lugar de usarse por separado: la célula puede estar en cualquier orientación, así que distinguir horizontal de vertical sería arbitrario. Es la misma razón por la que la GLCM promedia los cuatro ángulos.
  - **Solo dentro de la célula:** el fondo negro del recorte se rellena con la mediana de la célula (si no, el salto al negro sería el detalle más grande), y se ignoran los 5 px del borde, igual que la máscara de manchas del TP (el borde es más oscuro que el citoplasma).
- **Wavelet madre:** la clase señala que la principal limitación es elegirla bien. Por eso se calculan tres de las que muestra la clase (Haar, Daubechies 2 y Coiflet 1) y se elige una en la etapa de modelos, con train. Son 12 descriptores por wavelet madre, 36 por célula.
- **Limitación menor:** en 34 de las 15.218 células (0,2 %), las de menos de 80 px de lado, el nivel 4 de Coiflet 1 queda influido por el borde del recorte, porque es la wavelet más ancha. Con Haar y db2 no pasa.

**Chequeo antes de entrenar: ¿cada característica separa por sí sola?** AUC de cada característica en las células de train con clase del GT (550 parasitadas y 14.263 no infectadas). 0,5 = no separa, 1 = separa perfecto.

| Características del TP | AUC |
|---|---|
| `b_rel_p1` | 0,972 |
| `contrast_d3` | 0,970 |
| `a_desvio` | 0,966 |
| `contraste_G_mancha` | 0,949 |
| `b_desvio` · `correlation_d1` · `G_hist_0` | 0,90 – 0,91 |
| `frac_violeta` · `entropy_d2` · `a_p95` · `b_hist_2` | 0,79 – 0,87 |

| Wavelet | Descriptor | Nivel 1 | Nivel 2 | Nivel 3 | Nivel 4 |
|---|---|---|---|---|---|
| Haar | energía / desvío | 0,950 | **0,970** | 0,957 | 0,908 |
| | entropía | **0,975** | 0,972 | 0,934 | 0,820 |
| db2 | energía / desvío | 0,873 | 0,939 | **0,960** | 0,959 |
| | entropía | 0,965 | 0,907 | 0,945 | 0,949 |
| coif1 | energía / desvío | 0,865 | 0,916 | 0,957 | **0,963** |
| | entropía | 0,940 | 0,909 | 0,952 | 0,957 |

- **Las del TP siguen separando bien con 25 pacientes** (en el TP: `b_rel_p1` 0,974 y `contrast_d3` 0,984). Tiene sentido reusarlas.
- **La wavelet separa tan bien como las mejores del TP.** La energía y el desvío son siempre mayores en las parasitadas; la entropía, siempre menor, como se esperaba: en una parasitada el detalle se concentra en la mancha en lugar de repartirse.
- **El desvío no aporta nada nuevo: es la raíz cuadrada de la energía.** Los coeficientes de detalle salen de un filtro pasa-altos, así que tienen media cero, y en ese caso el desvío es exactamente la raíz del promedio de cuadrados. La correlación entre ambos es de 0,99999 y por eso tienen el mismo AUC en los 12 casos. Se calcula igual, pero la selección por correlación lo descarta.
- **La entropía sí mide algo distinto.** La energía correlaciona 0,94 con `contrast_d3`: las dos miden cuánto cambia la intensidad entre píxeles cercanos, de modo que la energía repite lo que la GLCM ya aportaba. La entropía correlaciona solo 0,67 con `contrast_d3`, porque no mide cuánto detalle hay sino cómo está repartido.
- **Esto todavía no dice si la wavelet suma al modelo.** Eso se responde comparando el modelo con y sin wavelet (sección 4.7).

**Punto de partida: el baseline en train.** La regla del TP (`n_manchas ≥ 1` y `contrast_d3 ≥ 0,709`), aplicada sin cambios a las células de train:

| | Células | Parasitadas | Precisión | Sensibilidad | F1 |
|---|---|---|---|---|---|
| Pacientes del TP | 4.388 | 285 | 0,908 | 0,800 | 0,851 |
| Pacientes nuevos | 10.425 | 265 | 0,616 | 0,721 | 0,664 |

- Con los pacientes del TP rinde como en el TP (F1 0,865 en el train del TP), pero **con los pacientes nuevos cae a 0,664**.
- La caída es sobre todo por **falsos positivos** (119 contra 23): se concentran en pacientes sanos o con muy pocas parasitadas (por ejemplo, 20 en el 142 y 15 en el 309, que es sano). Es la misma limitación que encontró el TP con el paciente sano de test: los umbrales fijos, elegidos con 6 pacientes, no se adaptan a otras tinciones.
- Esto motiva los modelos: aprenden la combinación de características con 25 pacientes en lugar de 6.

**Cómo correrlo:** `python -m final.caracteristicas.caracteristicas` (solo train, después de segmentar). Guarda una fila por célula con sus características en `data/final/caracteristicas/caracteristicas_train.csv` (no se sube) y el AUC de cada característica en `final/caracteristicas/resultados/auc_train.csv`. Esa tabla es el punto de corte entre el procesamiento de imágenes y el aprendizaje automático: de acá en adelante, todo trabaja sobre la tabla y no vuelve a abrir imágenes.

### 4.7 Modelos

**Qué células entran.** La segmentación devuelve 15.218 objetos en train, pero 405 no coinciden con ninguna célula del GT (IoU < 0,5): son basura, fragmentos o células muy mal delimitadas. No tienen clase real, así que no se pueden usar ni para entrenar ni para medir la clasificación, y quedan afuera. Entrenamos entonces con 14.813 células de 25 pacientes, de las cuales 550 son parasitadas (3,7 %).

Esas 405 no desaparecen del problema: en una imagen nueva el algoritmo las va a detectar igual, y si las clasifica como parasitadas inflan la parasitemia. Por eso se las vuelve a contar en la evaluación final, como falsos positivos. Para dimensionar cuánto pesan, se les aplicó la regla del TP: clasifica como parasitadas a 15 de las 405 (3,7 %), que son 15 de los 157 falsos positivos que comete la regla en train, alrededor del 10 %.

**Agrupación por paciente.** Toda la validación cruzada agrupa las células por paciente. Las de un mismo frotis comparten condiciones de tinción, así que si quedaran repartidas entre entrenamiento y validación el modelo podría estar reconociendo la preparación en lugar del parásito, y el resultado daría mejor de lo que realmente es.

**Qué se compara.** Sobre las mismas células se arman siete conjuntos de características, que se diferencian solo en las columnas que recibe el modelo. Uno son las 11 del TP solas, tres les agregan los 12 descriptores de una wavelet madre, y los últimos tres usan solo los 12 de wavelet, para responder si la wavelet puede reemplazar a las del TP en lugar de complementarlas.

| Conjunto | Características | Para qué sirve |
|---|---|---|
| `tp` | las 11 del TP | punto de comparación: lo mismo que ya se tenía |
| `tp+haar` · `tp+db2` · `tp+coif1` | las 11 + los 12 de una wavelet | ¿suma la wavelet? ¿con qué wavelet madre? |
| `haar` · `db2` · `coif1` | solo los 12 de una wavelet | ¿puede reemplazar a las del TP? |

No entran como características `n_manchas` (no es una de las 11, la usa solo el baseline) ni el área y la circularidad (en el TP el área daba AUC 0,52, o sea que no separa las clases).

**Con qué se mide.** Todo se decide con PR-AUC (precisión contra sensibilidad), no con ROC-AUC ni con F1.
- F1 necesita un umbral, y el umbral se elige al final: compararlo antes sería comparar modelos con un umbral puesto a dedo.
- ROC-AUC se puede calcular, pero con 3,7 % de parasitadas da siempre alto y no distingue: Random Forest da 0,981 y Naive Bayes 0,977, mientras que en PR-AUC son 0,805 y 0,564. La especificidad se reparte entre 14.263 células sanas, así que cien falsos positivos casi no la mueven. La precisión sí los castiga.
- Se reportan las dos, pero se decide por PR-AUC.

**Tamizado: seis familias con sus parámetros por defecto.** Validación cruzada de 5 particiones agrupadas por paciente, sobre los siete conjuntos. PR-AUC medio entre particiones:

| Familia | tp | tp+haar | tp+db2 | tp+coif1 | haar | db2 | coif1 |
|---|---|---|---|---|---|---|---|
| Random Forest | 0,805 | **0,819** | 0,812 | 0,815 | 0,640 | 0,676 | 0,660 |
| SVM | 0,746 | 0,790 | **0,806** | 0,774 | 0,614 | 0,667 | 0,659 |
| Regresión logística | 0,728 | 0,730 | 0,733 | 0,746 | 0,571 | 0,666 | 0,674 |
| K vecinos | 0,670 | 0,695 | 0,706 | 0,707 | 0,534 | 0,591 | 0,560 |
| Naive Bayes | 0,564 | 0,454 | 0,463 | 0,469 | 0,473 | 0,509 | 0,522 |
| Árbol de decisión | 0,382 | 0,380 | 0,397 | 0,405 | 0,323 | 0,342 | 0,330 |

Random Forest gana y SVM queda segundo. Son familias distintas (un ensamble de árboles y un clasificador de máximo margen con kernel), así que se sigue con esas dos. Las dos últimas, Naive Bayes y árbol de decisión solo, quedan muy por debajo: el árbol solo porque un único árbol se sobreajusta a los pacientes que vio, y Naive Bayes porque supone que las características son independientes entre sí, y acá no lo son.

**¿La wavelet suma o reemplaza?**

| | Random Forest | SVM | Regresión logística |
|---|---|---|---|
| Agregar la mejor wavelet a las del TP | +0,014 | +0,060 | +0,018 |
| Usar wavelet sola, sin las del TP | −0,129 | −0,079 | −0,054 |

- **Suma, y en el SVM bastante.** Al SVM le aporta 0,060, que lo lleva de 0,746 a 0,806, casi al nivel de Random Forest. A Random Forest le aporta poco, 0,014.
- **La diferencia entre ambos tiene sentido.** Random Forest arma su frontera con cortes sucesivos sobre una característica por vez, así que puede recuperar por su cuenta buena parte de lo que la wavelet explicita. El SVM construye una frontera global en el espacio transformado por el kernel, y ahí sí le cambia que la información venga dada.
- **No reemplaza.** Con los 12 descriptores de wavelet solos el desempeño cae entre 0,05 y 0,13 según la familia: describen bien la textura, pero sin la información de color del TP no alcanzan.
- **El aporte viene de la entropía, no de la energía.** La energía correlaciona 0,94 con `contrast_d3`, de modo que repite lo que la GLCM ya daba; la entropía correlaciona 0,67 y agrega una dimensión nueva, cuán concentrado está el detalle dentro de la célula.

**Ajuste de hiperparámetros.** Se ajustan los dos modelos sobre tres conjuntos: `tp`, como punto de comparación sin wavelet, y `tp+haar` y `tp+db2`, que fueron los mejores del tamizado (coif1 queda afuera por ser el peor de los tres en ambos modelos). La búsqueda sortea combinaciones del espacio de parámetros en lugar de recorrerlo entero, un procedimiento estándar que encuentra combinaciones tan buenas como la búsqueda exhaustiva con muchas menos pruebas (Bergstra y Bengio, 2012), y usa la misma validación cruzada por paciente y PR-AUC como métrica. El desbalance se trata acá: `class_weight` entra como un parámetro más, de modo que lo decida la validación cruzada y no nosotras. La reducción de dimensionalidad también entra a la búsqueda como un parámetro más (sección 4.8).

Random Forest:

| Parámetro | Valores probados | Qué controla | Elegido (`tp+haar`) |
|---|---|---|---|
| `n_estimators` | 200, 400, 600, 800 | cuántos árboles | 200 |
| `max_depth` | sin límite, 10, 20, 30 | hasta dónde crece cada árbol | sin límite |
| `min_samples_leaf` | 1, 2, 5, 10 | mínimo de células en una hoja | 5 |
| `max_features` | `sqrt`, `log2`, 0,3 | cuántas características mira cada corte | `log2` |
| `class_weight` | ninguno, `balanced`, `balanced_subsample` | cuánto pesa la clase minoritaria | ninguno |

SVM:

| Parámetro | Valores probados | Qué controla | Elegido (`tp+db2`) |
|---|---|---|---|
| `C` | 0,1, 1, 10, 100 | cuánto se penaliza equivocarse | 1 |
| `gamma` | `scale`, `auto`, 0,01, 0,1 | hasta dónde llega la influencia de cada célula | 0,1 |
| `kernel` | `rbf`, `linear` | frontera curva o recta | `rbf` |
| `class_weight` | ninguno, `balanced` | cuánto pesa la clase minoritaria | ninguno |

Resultado del ajuste:

| Conjunto | Random Forest | SVM |
|---|---|---|
| `tp` | 0,811 | 0,764 |
| `tp+haar` | **0,831** | 0,790 |
| `tp+db2` | 0,819 | **0,810** |

- Cada modelo rinde mejor con una wavelet madre distinta: Random Forest con Haar y el SVM con db2. Por eso cada uno se queda con la suya en lugar de forzarlos a compartir conjunto.
- **Con los hiperparámetros ajustados la wavelet sigue sumando**: Random Forest pasa de 0,811 a 0,831 y el SVM de 0,764 a 0,810.
- `class_weight` quedó sin usar en los dos modelos: para PR-AUC les conviene no pesar las clases.

**Umbral de decisión.** Los modelos no dicen "parasitada" o "sana": devuelven un puntaje por célula (Random Forest una probabilidad, el SVM la distancia al margen). Hasta acá no hizo falta fijar un umbral porque PR-AUC resume el desempeño a lo largo de todos los umbrales posibles, pero para clasificar hay que elegir uno.

- **Criterio:** el umbral que maximiza F1 entre los que alcanzan al menos 0,85 de sensibilidad. La restricción es clínica: una parasitada que se pierde es un paciente infectado que no se detecta, mientras que un falso positivo se descarta en una revisión posterior.
- **Sobre qué datos:** sobre las predicciones de validación cruzada, no sobre el modelo entrenado con todo train. Cada célula recibe el puntaje de un modelo que no vio a su paciente. Si el umbral se eligiera sobre predicciones de células que el modelo ya entrenó, quedaría ajustado de más y en test rendiría peor de lo esperado.
- **Por qué 0,85.** Es una decisión de diseño: priorizar no perder parasitadas. No sale de una norma que fije ese número para clasificar células. Como marco de referencia se toma la certificación de microscopistas de malaria de la OMS (*Malaria Microscopy Quality Assurance Manual*, 2016): el nivel 1 (experto) exige detectar parásitos en al menos el 90 % de las láminas y el nivel 2, entre el 80 y el 89 %. El 0,85 pide una sensibilidad del orden de la de un microscopista competente. La OMS mide por lámina y acá se mide por célula, así que la comparación es orientativa.
- **El valor exacto casi no cambia el modelo final.** Con la curva de precisión contra sensibilidad de train (los mismos puntajes de validación cruzada), el mejor F1 con distintas exigencias:

| Sensibilidad mínima | F1 Random Forest | F1 SVM |
|---|---|---|
| sin restricción | 0,845 (en sensibilidad 0,845) | 0,825 (en sensibilidad 0,784) |
| ≥ 0,80 | 0,845 | 0,813 |
| **≥ 0,85 (elegida)** | **0,840** | **0,781** |
| ≥ 0,90 | 0,811 | 0,664 |

  En el Random Forest la restricción casi no actúa: su mejor F1 sin restricción ya está en sensibilidad 0,845, así que exigir 0,85 solo corre un poco el umbral (F1 de 0,845 a 0,840). En el SVM sí actúa: para llegar a 0,85 pierde precisión, y es parte de por qué queda detrás del Random Forest.

**Comparación contra el baseline.** Las tres filas están calculadas sobre las mismas 14.813 células de train y salen de `umbral_pca_train.csv`. La regla del TP se aplica con `baseline.py`, que lee sus dos condiciones (`n_manchas >= 1` y `contrast_d3 >= 0,709`) del archivo donde el TP las dejó guardadas, en lugar de reescribirlas, para que las dos versiones no se desincronicen:

| | Conjunto | Umbral | Parasitadas detectadas | Falsos positivos | Precisión | Sensibilidad | F1 |
|---|---|---|---|---|---|---|---|
| Baseline (regla del TP) | regla fija | — | 419 de 550 | 142 | 0,747 | 0,762 | 0,754 |
| SVM | `tp+db2` | −0,313 | 468 de 550 | 180 | 0,722 | 0,851 | 0,781 |
| Random Forest | `tp+haar` | 0,410 | **468 de 550** | **96** | **0,830** | 0,851 | **0,840** |

- **Random Forest mejora en las dos direcciones a la vez:** detecta 49 parasitadas más que la regla y comete 46 falsos positivos menos. El F1 sube de 0,754 a 0,840.
- **El SVM mejora la sensibilidad pero no la precisión.** Detecta las mismas 468 parasitadas que Random Forest, pero necesita casi el doble de falsos positivos para llegar a esa sensibilidad. Tiene mejor PR-AUC que en los conjuntos sin wavelet, pero en el punto de operación que pide el criterio queda por detrás.
- **La comparación es conservadora:** los umbrales de la regla se ajustaron en el TP con 6 de estos mismos 25 pacientes, así que juega con ventaja, mientras que los modelos están medidos con validación cruzada, es decir sobre pacientes que no vieron. Aun así la regla pierde en las dos métricas.

**Modelo final: Random Forest sobre `tp+haar`.** Es el mejor en PR-AUC (0,831), el de menor desvío entre particiones y el mejor en el punto de operación (F1 0,840). El SVM se conserva como segundo modelo, de una familia distinta, y se reporta junto a él.

**Lo que sigue:** la evaluación completa con intervalos de confianza (secciones 4.9 y 5) y, una única vez al final, la de test.

### 4.8 Reducción de dimensionalidad con PCA

El PCA se incorporó al pipeline de los dos modelos, con el orden escalado → PCA → modelo. Va dentro del pipeline
y no antes porque así se reajusta en cada partición de la validación cruzada: si se ajustara sobre todo train, las
células de validación influirían en los componentes y habría fuga de información. La cantidad de componentes se
trató como un hiperparámetro más de la búsqueda, con "no reducir" como una de las opciones, de modo que sea la
validación cruzada la que decida si conviene reducir y hasta dónde, en lugar de fijarlo de antemano.

Las opciones ofrecidas van de 3 componentes hasta una menos que la cantidad de características. Como el espacio de
búsqueda se multiplica por la cantidad de opciones de PCA, la cantidad de combinaciones sorteadas se aumentó en la
misma proporción: si no, la búsqueda con PCA exploraría una fracción mucho menor del espacio que la búsqueda sin
PCA y la comparación no sería justa.

**Resultado.** Para cada una de las seis búsquedas, el mejor PR-AUC alcanzado sin reducir y el mejor alcanzado con
alguna cantidad de componentes:

| Conjunto | Modelo | Sin reducir | Mejor con PCA | Componentes de esa opción |
|---|---|---|---|---|
| `tp` | Random Forest | **0,811** | 0,798 | 8 de 11 |
| `tp` | SVM | **0,764** | 0,762 | 10 de 11 |
| `tp+haar` | Random Forest | **0,831** | 0,805 | 17 de 23 |
| `tp+haar` | SVM | **0,790** | 0,789 | 22 de 23 |
| `tp+db2` | Random Forest | **0,819** | 0,813 | 22 de 23 |
| `tp+db2` | SVM | 0,806 | **0,810** | 22 de 23 |

- **No reducir gana en cinco de las seis búsquedas.** En las cinco, la diferencia a favor va de 0,001 a 0,026.
- **La única excepción conserva 22 de 23 componentes**, es decir descarta una sola dimensión, y gana por 0,004. Es
  la configuración que quedó para el SVM final, pero en la práctica no reduce nada.
- **Cuantos menos componentes, peor, de forma ordenada.** Con 3 componentes el PR-AUC cae a entre 0,646 y 0,687 en
  las seis búsquedas. El deterioro es monótono y consistente, lo que descarta que los resultados sean casualidad del
  sorteo.

**Por qué no ayuda.** El PCA sirve cuando hay muchas características correlacionadas y la información útil está
concentrada en unas pocas direcciones de máxima varianza. Acá hay entre 11 y 23 características, ya filtradas: las
11 del TP se seleccionaron por AUC descartando las redundantes, y de los descriptores wavelet solo entran los de una
wavelet madre. Además, las direcciones de máxima varianza no tienen por qué ser las que separan parasitadas de
sanas: las parasitadas son el 3,7 % de las células, así que lo que las distingue aporta poca varianza al conjunto y
puede quedar en los componentes que el PCA descarta. Es el mismo motivo por el que al reducir a 3 componentes el
desempeño se derrumba.

**Decisión.** Los dos modelos finales quedan prácticamente sin reducción: Random Forest sin PCA y el SVM con 22 de
23 componentes. El PCA queda documentado como una alternativa evaluada dentro de la misma búsqueda, no descartada
de antemano.

**Implementación.** El pipeline se arma en `final/modelos/pipeline.py` (escalado → PCA → modelo), que comparten
`ajuste.py`, `umbral.py`, `evaluar.py` y `guardar.py`, para que todos construyan exactamente el mismo. La función
`opciones_pca` arma la lista de opciones a partir de la cantidad de características. Se corre
`python -m final.modelos.ajuste` y después `python -m final.modelos.umbral`; los resultados quedan en los archivos
con sufijo `_pca` dentro de `final/modelos/resultados/`.

### 4.9 Evaluación: cómo se mide

Todo se calcula con tres métodos sobre las mismas células segmentadas: el **Random Forest** ajustado, el **SVM** ajustado (el Random Forest sobre `tp+haar` y el SVM sobre `tp+db2`, cada uno con su umbral de la sección 4.7) y la **regla del TP** (baseline). El código está en `final/evaluacion/`.

**De dónde salen los puntajes de cada modelo.**
- **Train:** por validación cruzada agrupada por paciente, con las mismas particiones que usó `umbral.py` para elegir el umbral. Cada célula recibe el puntaje de un modelo que no entrenó con su paciente. Evaluar sobre las células con las que se entrenó daría resultados optimistas.
- **Test:** se entrena un modelo con todas las células de train y se lo aplica a test. Es el mismo modelo que deja guardado `guardar.py` (sección 4.10). El umbral se eligió sobre puntajes de validación cruzada y se aplica a un modelo entrenado con más células: los puntajes son comparables pero no idénticos.
- **Test se evalúa una sola vez**, con todo fijado. Para evitar correrlo por accidente, `evaluar.py` exige el argumento `--congelado`.

**El GT que se usa.** Se cuentan solo los eritrocitos del GT (sin glóbulos blancos) y sin los que tocan el borde del campo circular, porque la segmentación descarta esas células a propósito y contarlas como "no detectadas" sería injusto. Por eso las parasitadas del GT en train son **596** y no las 613 de la sección 4.2, que incluyen las del borde. `conteos_gt.py` hace este conteo por imagen, lo verifica contra TP + FN de la evaluación de la segmentación (tienen que coincidir en todas las imágenes) y lo guarda para no volver a abrir las imágenes.

**Los cinco niveles.** Cada nivel mide una etapa distinta del algoritmo:

| Nivel | Qué mide | Cómo se cuenta |
|---|---|---|
| 1. Segmentación | Qué tan bien coincide la máscara de eritrocitos con la del GT | IoU y Dice por imagen, promediados. Común a los tres métodos. |
| 2. Detección de células | Si cada eritrocito individual se encontró | Acierto = IoU ≥ 0,5 con una célula del GT. Precisión, sensibilidad y F1. Común a los tres métodos. |
| 3. Clasificación | Si una célula ya detectada se clasifica bien | Solo células con pareja en el GT (las únicas con clase real). Precisión, sensibilidad, F1 y matriz de confusión. ROC-AUC solo para los dos modelos: la regla es binaria y no devuelve un puntaje. |
| 4. Detección final de parasitadas | El algoritmo completo, de la imagen a la decisión | Las parasitadas verdaderas son las 596 del GT, se hayan detectado o no. VP: parasitada que el algoritmo marcó. FN: parasitada no marcada, ya sea porque la segmentación nunca la detectó o porque el clasificador la llamó sana. FP: célula marcada que no es parasitada, incluidos los objetos sin pareja en el GT (fragmentos, células mal delimitadas), que en una imagen nueva el modelo también ve. |
| 5. Parasitemia | Si la estimación por paciente se parece a la real | Parasitemia = % de eritrocitos parasitados, sumando las imágenes de cada paciente. Real: parasitadas / eritrocitos del GT. Estimada: células marcadas / células segmentadas, que es lo único que se conoce en una imagen nueva. |

El nivel 4 usa la misma definición que la detección final del TP. La parasitemia se informa en **puntos porcentuales (pp)** y **por separado para pacientes infectados y sanos**, como en el TP, porque mezclarlos daría un número que no describe a ninguno de los dos grupos. En los infectados se informa el error absoluto medio y el sesgo (error con signo: positivo = sobreestima). En los sanos, la parasitemia falsa, ya que la real es 0 %. A diferencia del TP, que promediaba el error por imagen, acá se calcula por paciente.

**Intervalos de confianza.** Todas las métricas llevan un intervalo del 95 % por **bootstrap a nivel de paciente** (Efron, 1979): se sortean con reposición los pacientes, se recalcula la métrica con sus células y se repite 1000 veces, tomando los percentiles 2,5 y 97,5. Se remuestrean pacientes y no células porque las de un mismo frotis comparten tinción, y sortear células sueltas daría un intervalo artificialmente angosto. Si en algún remuestreo una métrica no se puede calcular (por ejemplo, no sale ningún paciente sano), ese remuestreo se descarta para esa métrica y se informa cuántos quedaron (`n_validos`).

**Comparación contra el baseline: bootstrap pareado.** Los intervalos de dos métodos por separado pueden superponerse aunque uno sea mejor, porque los dos se miden sobre los mismos pacientes. Por eso, en los niveles 3 y 4 también se calcula la **diferencia** entre cada modelo y el baseline, usando en cada remuestreo los mismos pacientes para ambos. Si el intervalo de la diferencia no contiene el 0, el modelo se distingue del baseline con esta muestra de pacientes.

**Análisis de errores (`errores.py`).** Separa los errores por etapa (de segmentación o de clasificación), muestra cómo se reparten por paciente y compara cada modelo con el baseline: para cada tipo de error cuenta cuántos comete también el modelo, cuántos corrige y cuántos agrega.

**Cómo correrlo** (desde la carpeta principal del repo, después de `segmentar.py`, `caracteristicas.py`, `ajuste.py` y `umbral.py`):

```
python -m final.evaluacion.conteos_gt     # opcional: evaluar.py lo llama si todavía no está el archivo
python -m final.evaluacion.evaluar        # los cinco niveles, sobre train
python -m final.evaluacion.errores        # análisis de errores, sobre train
```

La primera vez, `conteos_gt` abre las 75 imágenes de train y tarda; las siguientes corridas leen el resultado guardado. Al principio de la salida tiene que decir que los conteos del GT coinciden con TP + FN en todas las imágenes. Para test, ver la sección 5.4.

Todo se guarda en `final/evaluacion/resultados/`:

| Archivo | Contenido |
|---|---|
| `metricas_<split>.csv` | Una fila por nivel, método y métrica, con su intervalo de confianza y `n_validos`. Incluye las diferencias contra el baseline. |
| `conteos_<split>.csv` | VP, FP, FN (y VN en clasificación) de cada nivel y método. |
| `parasitemia_pacientes_<split>.csv` | Parasitemia real y estimada de cada paciente, por método. |
| `predicciones_<split>.csv` | Puntaje y decisión de cada método para cada célula segmentada. Lo reutilizan `errores.py` y `figuras.py`. |
| `conteos_gt_<split>.csv` | Eritrocitos y parasitadas del GT por imagen. |
| `errores_descomposicion_<split>.csv` | Errores de cada método por etapa. |
| `errores_pacientes_<split>.csv` | Errores de cada método por paciente. |
| `errores_comparacion_baseline_<split>.csv` | Qué corrige y qué agrega cada modelo respecto del baseline. |
| `errores_celulas_<split>.csv` | Las células con algún error, con sus puntajes. |

**Configuración que tiene que estar igual en todos los pasos.** `evaluar.py`, `guardar.py` y `figuras.py` leen los hiperparámetros y el umbral con el `SUFIJO` de `umbral.py`. Para los modelos finales tiene que estar `SUFIJO = "_pca"` en `umbral.py`, el mismo que en `ajuste.py` (ver 4.8). Si no, la evaluación apunta a otros archivos.

**Limitaciones del procedimiento.**
- Los intervalos son anchos porque hay pocos pacientes (25 en train, 8 en test).
- `GroupKFold` reparte los pacientes por cantidad de células y no por parasitadas, así que no garantiza que los pacientes 209 y 247 (casi dos tercios de las parasitadas, sección 4.2) caigan en particiones distintas. [Completar con el chequeo de cómo quedaron repartidos.]

### 4.10 Modelos guardados y predicción sobre imágenes nuevas

`ajuste.py` y `umbral.py` guardan hiperparámetros y umbrales, pero no modelos entrenados: `evaluar.py` reentrena cada vez que corre. Para predecir sobre una imagen nueva hace falta un modelo ya entrenado, y tiene que ser el mismo que se evalúa en test. Eso es lo que hace `guardar.py`: entrena el Random Forest y el SVM con todas las células de train que tienen clase en el GT (14.813), con los mismos hiperparámetros y la misma semilla que la evaluación, y guarda cada uno junto con su umbral. Si cambian los hiperparámetros, el umbral o la semilla, hay que volver a correrlo.

Los modelos se guardan en `data/final/modelos/`, que no se sube al repositorio porque son pesados (el Random Forest tiene cientos de árboles): quien clone el repo los genera con `guardar.py`. Cada archivo (`modelo_random_forest.joblib`, `modelo_svm.joblib`) contiene:

- el pipeline ya entrenado (escalado → PCA → modelo; sin PCA, el paso queda como `passthrough`);
- el umbral y cómo pedir el puntaje (`predict_proba` en Random Forest, `decision_function` en SVM);
- las columnas de características que espera, en orden, y el conjunto al que corresponden;
- la cantidad de células con las que se entrenó y la versión de scikit-learn.

Dos precauciones: los archivos de `joblib` son pickles, así que solo hay que cargar los que generó `guardar.py` y nunca archivos de origen desconocido. Y un modelo guardado con una versión de scikit-learn puede comportarse distinto en otra, por eso `cargar_modelo` (en `pipeline.py`) avisa si las versiones no coinciden.

`predecir_final.py` aplica el algoritmo completo a imágenes nuevas, **sin GT y sin la partición**: solo necesita la imagen.
1. Segmentación del TP, sin cambios (se importa `segmentar_una`).
2. Características de cada eritrocito: las 11 del TP y la wavelet (se importa `caracteristicas_una`, la misma función que armó la tabla de entrenamiento).
3. Puntaje del modelo guardado: se marca como parasitada si supera el umbral. Una célula a la que no se le pudo calcular alguna característica no se clasifica, se cuenta como no parasitada y se avisa cuántas fueron.
4. Parasitemia de la imagen = eritrocitos marcados sobre eritrocitos segmentados.

Cómo correrlo:

```
python -m final.modelos.guardar                                   # una vez, después de ajuste.py y umbral.py
python -m final.predecir_final ruta/a/imagen.jpg                  # una imagen
python -m final.predecir_final ruta/a/carpeta/                    # todas las imágenes de una carpeta
python -m final.predecir_final ruta/a/carpeta/ --modelo SVM       # con el SVM en lugar del Random Forest
python -m final.predecir_final ruta/a/carpeta/ --salida otra/carpeta
```

Los resultados quedan en `data/final/incognita/`, una carpeta por imagen con `celulas.csv` (una fila por eritrocito, con su puntaje y decisión), los recortes y máscaras, `mascara_parasitadas.png`, `imagen_parasitadas.png` y `contornos.jpg` (rojo = parasitada, verde = sana), más un `resumen.csv` general.

**Limitaciones.** Los parámetros de la segmentación están ajustados para imágenes del mismo tipo que las del dataset (frotis delgados teñidos con Giemsa, 5312 × 2988 píxeles). Si una imagen tiene otro tamaño, el programa avisa, y con otra resolución o tinción los resultados no son confiables. Es un trabajo académico y no una herramienta de diagnóstico.

### 4.11 Efecto de la compresión

JPEG descarta las frecuencias altas (los detalles finos) de cada bloque de 8 × 8, y el parásito es justamente un detalle chico dentro de la célula. Para ver hasta qué calidad se puede comprimir, las 75 imágenes de train se recomprimieron con calidad 95, 85, 75, 50, 25 y 10, y se recalcularon las características de cada célula con las mismas máscaras (sin volver a segmentar), igual que en la parte C6 del TP. Los modelos se entrenaron con las imágenes originales y se aplicaron sin cambios a las comprimidas, con la misma validación cruzada por paciente de la sección 5.1 (`final/compresion/compresion.py`). La pérdida se midió con PSNR y SSIM en el canal verde y con ΔE CIE76 dentro de los eritrocitos (≈ 2,3 es la menor diferencia de color perceptible).

| Calidad | % del tamaño original | PSNR (dB) | SSIM | ΔE | F1 Random Forest | F1 SVM | F1 regla del TP |
|---|---|---|---|---|---|---|---|
| original | 100 % | — | — | — | 0,840 | 0,780 | 0,754 |
| 85 | 34 % | 47,1 | 0,983 | 0,70 | 0,852 | 0,740 | 0,749 |
| 75 | 22 % | 45,5 | 0,978 | 0,97 | 0,856 | 0,659 | 0,739 |
| 50 | 15 % | 43,5 | 0,972 | 1,45 | 0,850 | 0,360 | 0,727 |
| 25 | 13 % | 40,7 | 0,962 | 2,37 | 0,850 | 0,122 | 0,706 |
| 10 | 12 % | 35,4 | 0,935 | 4,93 | 0,829 | 0,070 | 0,724 |

El Random Forest es robusto: con calidad 75 el archivo pesa la quinta parte y el F1 no baja; recién con calidad 10 la sensibilidad cae por debajo de 0,85. El SVM, en cambio, colapsa desde calidad 75 y termina marcando casi todas las células como parasitadas: depende de la wavelet de nivel 1 (detalles de ~2 píxeles), que es justo lo que JPEG elimina, y con kernel RBF las células que quedan lejos de las de entrenamiento reciben un puntaje por encima del umbral. Es un argumento más a favor del Random Forest como modelo final.

## 5. Resultados

### 5.1 Resultados en train (validación cruzada agrupada por paciente)

Los intervalos son del 95 % por bootstrap a nivel de paciente (sección 4.9). Los 1000 remuestreos fueron válidos en todas las métricas, salvo la parasitemia de los sanos, que quedó con 999 (en uno no salió ningún sano). Las parasitadas del GT son 596 (sin glóbulos blancos ni células del borde). Cada célula de train la puntúa un modelo que no entrenó con su paciente.

**Segmentación y detección de células** (común a los tres métodos):

| Etapa | Resultado |
|---|---|
| 1. Segmentación | IoU 0,821 [0,808–0,834] · Dice 0,902 [0,893–0,909] |
| 2. Detección de células | 14.813 aciertos, 405 de más, 817 sin detectar. Precisión 0,973 [0,969–0,977] · sensibilidad 0,948 [0,919–0,969] · F1 0,960 [0,945–0,972] |

**3. Clasificación** (14.813 células con clase en el GT, 550 parasitadas):

| Método | Precisión | Sensibilidad | F1 | ROC-AUC |
|---|---|---|---|---|
| Random Forest | 0,830 [0,572–0,913] | 0,851 [0,770–0,880] | 0,840 [0,661–0,891] | 0,981 [0,972–0,993] |
| SVM | 0,722 [0,366–0,897] | 0,851 [0,796–0,878] | 0,781 [0,504–0,877] | 0,964 [0,950–0,983] |
| Regla del TP (baseline) | 0,747 [0,397–0,879] | 0,762 [0,622–0,800] | 0,754 [0,493–0,831] | no aplica |

| Método | VP | FP | FN | VN |
|---|---|---|---|---|
| Random Forest | 468 | 96 | 82 | 14.167 |
| SVM | 468 | 180 | 82 | 14.083 |
| Regla del TP | 419 | 142 | 131 | 14.121 |

![Precisión contra sensibilidad en train](figuras/curva_pr_train.png)

*Figura: precisión contra sensibilidad de cada modelo a lo largo de todos los umbrales (puntajes de validación cruzada). Los círculos marcan el umbral elegido, el cuadrado es la regla del TP y la línea punteada la sensibilidad mínima exigida de 0,85.*

**4. Detección final de parasitadas** (algoritmo completo: las 596 parasitadas del GT contra todas las células que el algoritmo marcó, incluidas las 405 sin pareja en el GT):

| Método | Precisión | Sensibilidad | F1 | VP | FP | FN |
|---|---|---|---|---|---|---|
| Random Forest | 0,810 [0,551–0,894] | 0,785 [0,698–0,814] | 0,797 [0,623–0,846] | 468 | 110 | 128 |
| SVM | 0,700 [0,352–0,871] | 0,785 [0,715–0,818] | 0,740 [0,481–0,834] | 468 | 201 | 128 |
| Regla del TP (baseline) | 0,727 [0,389–0,859] | 0,703 [0,566–0,743] | 0,715 [0,463–0,789] | 419 | 157 | 177 |

De las 596 parasitadas, 46 no llegan a segmentarse con pareja, así que la sensibilidad de la detección final no puede superar 0,923 (550 de 596) con ningún clasificador. Los 128 falsos negativos del Random Forest son 46 de segmentación y 82 de clasificación (sección 5.2).

**Diferencia con el baseline** (bootstrap pareado: en cada remuestreo, los mismos pacientes para ambos métodos). Si el intervalo no contiene el 0, la diferencia se distingue con esta muestra de pacientes:

| Nivel | Modelo | Δ precisión | Δ sensibilidad | Δ F1 |
|---|---|---|---|---|
| Clasificación | Random Forest | +0,083 [0,023; 0,182] | +0,089 [0,066; 0,160] | +0,086 [0,050; 0,173] |
| Clasificación | SVM | −0,025 [−0,140; 0,120] | +0,089 [0,062; 0,187] | +0,027 [−0,058; 0,132] |
| Detección final | Random Forest | +0,082 [0,026; 0,173] | +0,082 [0,062; 0,148] | +0,082 [0,050; 0,164] |
| Detección final | SVM | −0,028 [−0,138; 0,107] | +0,082 [0,057; 0,169] | +0,025 [−0,053; 0,119] |

**5. Parasitemia por paciente** (error en puntos porcentuales; 18 pacientes infectados y 7 sanos, por separado como en el TP):

| Método | Infectados: error absoluto medio | Infectados: sesgo | Sanos: parasitemia falsa media |
|---|---|---|---|
| Random Forest | 0,913 [0,524–1,411] | −0,140 [−0,792–0,506] | 0,403 [0,185–0,600] |
| SVM | 1,694 [0,609–3,583] | +0,709 [−0,690–2,819] | 0,478 [0,330–0,653] |
| Regla del TP (baseline) | 1,565 [0,952–2,334] | −0,615 [−1,682–0,372] | 1,076 [0,545–1,561] |

**Lectura.**
1. **El Random Forest mejora al baseline en las dos direcciones**, y la diferencia se distingue en las tres métricas: el intervalo del Δ F1 es [0,050; 0,173], entero por encima de cero. El SVM solo mejora la sensibilidad: en precisión queda por debajo del baseline, y su Δ F1 de +0,027 tiene un intervalo que contiene el cero, así que con esta muestra de pacientes no se puede afirmar que supere a la regla del TP.
2. **Parte de la ventaja en sensibilidad es por construcción:** el umbral de los modelos se eligió exigiendo sensibilidad ≥ 0,85, y la regla del TP tiene umbrales fijos. La evidencia más informativa es que el Random Forest logra más sensibilidad *sin* perder precisión.
3. **Los intervalos de precisión son muy anchos** (por ejemplo [0,572; 0,913] en el Random Forest). Como se ve en 5.2, no es porque los falsos positivos se concentren en pocos pacientes, sino porque las parasitadas sí lo están: dos pacientes aportan el 67 % de los VP.
4. **La regla del TP rinde mucho peor con 25 pacientes que con los 6 del TP:** su F1 de detección final es 0,715, contra 0,841 en los 6 pacientes de train del TP. Sus umbrales fijos no se adaptan a otras tinciones.
5. **Parasitemia:** el baseline tiende a subestimar en los infectados (sesgo −0,615 pp), como ya pasaba en el TP, y el Random Forest no muestra sesgo apreciable. Pero los intervalos de los tres métodos se superponen y la comparación pareada no se calculó para este nivel, así que **con 25 pacientes la mejora en parasitemia no está establecida**. Tampoco es comparable con el error del TP (1,33 pp en train), que se promedió por imagen y no por paciente.
6. Con 3,7 % de parasitadas, la ROC-AUC resulta muy favorable porque la dominan las más de 14.000 células sanas. Precisión, sensibilidad y F1 describen mejor el desempeño.

**Limitaciones.** (1) La sensibilidad mínima de 0,85 se exigió sobre estos mismos puntajes, y los hiperparámetros se eligieron con la misma validación cruzada: la evaluación independiente es la de test. (2) La regla del TP juega con ventaja: sus umbrales se ajustaron con 6 de estos 25 pacientes. (3) Con 25 pacientes los intervalos son anchos.

### 5.2 Análisis de errores (train)

Cada parasitada del GT y cada célula marcada se clasifica según la etapa donde se pierde. Un falso negativo puede ser de segmentación (la parasitada nunca llegó a ser una célula con pareja en el GT) o de clasificación (se detectó, pero se marcó como sana). Un falso positivo puede ser una célula sana marcada como parasitada o un objeto sin pareja en el GT (fragmento o célula mal delimitada) que el clasificador marcó. Se genera con `python -m final.evaluacion.errores`.

| Método | FN de segmentación | FN de clasificación | FP: sanas marcadas | FP: objetos sin pareja |
|---|---|---|---|---|
| Random Forest | 46 | 82 | 96 | 14 |
| SVM | 46 | 82 | 180 | 21 |
| Regla del TP (baseline) | 46 | 131 | 142 | 15 |

**1. La segmentación fija un techo.** De las 596 parasitadas del GT, 46 (7,7 %) nunca se detectan, y ese número es el mismo para los tres métodos porque depende solo de la segmentación. Son el 36 % de los falsos negativos del Random Forest (46 de 128) y el 26 % de los de la regla. Están concentradas: 44 de las 46 pertenecen a cuatro pacientes (209: 19, 231: 13, 247: 6, 208: 6). En el paciente 231 se pierden 13 de 35 (37 %), coherente con que sea el más difícil de segmentar (sección 4.5).

**2. Reparto por paciente.** Los falsos positivos están repartidos: 22 de 25 pacientes tienen al menos uno, y los tres con más (142, 247 y 158) concentran el 38 %. Lo que sí está concentrado son las parasitadas: los pacientes 209 y 247 aportan 315 de los 468 VP del Random Forest (67 %). Esto explica los intervalos anchos de la precisión: en cerca del 12 % de los remuestreos ((23/25)^25) no sale ninguno de los dos pacientes, y la precisión cae a un orden de 0,6 (aproximadamente 153 VP contra unos 90 FP). La precisión depende de cuántos pacientes con muchas parasitadas haya en la muestra más que de la tasa de falsos positivos, que es de alrededor del 0,7 % de las células segmentadas. En test, con 8 pacientes y 62 parasitadas, esta dependencia será mayor.

**3. Pacientes sanos.** Los 7 pacientes sanos de train (5.229 eritrocitos) concentran 22 de los 110 FP del Random Forest (0,42 % de sus eritrocitos), 26 de los 201 del SVM (0,50 %) y 60 de los 157 de la regla (1,15 %). El Random Forest baja la tasa de falsos positivos en pacientes sanos a poco más de un tercio de la de la regla, así que atenúa el problema que el TP encontró con el paciente sano de test, pero no lo elimina.

**4. Qué corrige cada modelo respecto de la regla del TP** (en células):

| Tipo de error | Regla | RF corrige | RF mantiene | RF agrega | SVM corrige | SVM mantiene | SVM agrega |
|---|---|---|---|---|---|---|---|
| FP: sanas marcadas | 142 | 75 | 67 | 29 | 71 | 71 | 109 |
| FP: objetos sin pareja | 15 | 2 | 13 | 1 | 1 | 14 | 7 |
| FN de clasificación | 131 | 61 | 70 | 12 | 60 | 71 | 11 |

El Random Forest corrige algo más de la mitad de los falsos positivos de células sanas de la regla (75 de 142) y casi la mitad de sus falsos negativos de clasificación (61 de 131), a un costo bajo: agrega 29 falsos positivos y 12 falsos negativos nuevos. El SVM corrige una cantidad parecida de errores (71 falsos positivos y 60 falsos negativos), pero agrega 109 falsos positivos nuevos, bastante más de los que corrige. Por eso su precisión termina por debajo de la de la regla.

**5. Objetos sin pareja.** Son el 13 % de los falsos positivos del Random Forest (14 de 110). Ninguno de los tres métodos los resuelve: el modelo corrige 2 de los 15 de la regla. Es esperable, porque esas células se excluyen del entrenamiento por no tener clase y el modelo nunca las vio. Incluirlas como negativas es una mejora posible que no se evaluó.

**6. Causas visuales.** [Completar con las figuras de esta sección: causas probables de los falsos positivos (plaquetas, restos, artefactos de tinción) y de los falsos negativos (parásitos pequeños o poco teñidos, células pegadas), y por qué se pierden en la segmentación las parasitadas de los pacientes 209, 231, 247 y 208.]

![Ejemplos de aciertos y errores del Random Forest](figuras/recortes_random_forest_train.png)

*Figura: ejemplos al azar de cada tipo de resultado, célula por célula (paciente y puntaje del modelo sobre cada recorte).*

![Resultados sobre las imágenes de un paciente](figuras/resultados_209_train.png)

*Figura: imágenes de un paciente con el resultado marcado. Azul: parasitada bien marcada. Naranja: falso positivo. Rosa: parasitada marcada como sana. Amarillo: parasitada del GT que la segmentación no detectó.*

![Parasitadas no detectadas](figuras/no_detectadas_train.png)

*Figura: recortes de las parasitadas del GT que la segmentación no detectó (contorno amarillo = GT).*

### 5.3 Cómo generar las figuras

Las figuras se arman a partir de resultados ya guardados (no corren el pipeline), así que hay que correr antes `evaluar.py` y `errores.py`. Se guardan en `final/informe/figuras/`.

| Comando | Archivo | Qué muestra |
|---|---|---|
| `python -m final.figuras curva-pr` | `curva_pr_train.png` | Precisión contra sensibilidad de cada modelo, con el umbral elegido y la regla del TP. |
| `python -m final.figuras recortes` | `recortes_random_forest_train.png` | Una fila por tipo de resultado (VP, FP de sanas, FP sin pareja, FN), con ejemplos al azar y semilla fija. |
| `python -m final.figuras imagenes` | `resultados_<paciente>_train.png` | Imágenes de tres pacientes elegidos automáticamente (el infectado con más parasitadas, el sano con más FP y el que más parasitadas pierde en la segmentación). |
| `python -m final.figuras imagenes 209 305 231` | ídem | Lo mismo, con los pacientes indicados (por el comienzo de su nombre). |
| `python -m final.figuras no-detectadas` | `no_detectadas_train.png` | Parasitadas del GT que la segmentación no detectó. |

Opciones: `--modelo SVM` (por defecto Random Forest), `--n` (cantidad de recortes), `--mostrar` (abre la ventana además de guardar el PNG). `imagenes` y `no-detectadas` abren imágenes de 5312 × 2988 y tardan; para probar rápido, conviene `imagenes 209`. Las figuras de test solo se generan con `--split test --congelado`.

### 5.4 Resultados en test

Test se evaluó **una única vez**, con todo fijado en train: características, hiperparámetros y umbrales. Cada modelo se entrenó con todas las células de train y se aplicó a test sin cambios, y la regla del TP se aplicó igual que en train. Después de ver test no se modificó nada. Test tiene 8 pacientes que no intervinieron en ninguna decisión: 6 infectados y 2 sanos, con 62 parasitadas en el GT. Los intervalos son del 95 % por bootstrap de pacientes.

**Resultados** (entre paréntesis, el valor de train de la sección 5.1):

| | Random Forest | SVM | Regla del TP |
|---|---|---|---|
| Segmentación (común) | IoU 0,817 [0,794–0,832] (0,821) · detección de células F1 0,963 (0,960) | | |
| Clasificación: precisión | 0,642 [0,300–0,842] (0,830) | 0,667 (0,722) | 0,583 (0,747) |
| Clasificación: sensibilidad | 0,705 [0,462–0,931] (0,851) | 0,689 (0,851) | 0,574 (0,762) |
| Clasificación: **F1** | **0,672** [0,390–0,864] (0,840) | 0,677 [0,405–0,863] (0,781) | 0,579 [0,286–0,811] (0,754) |
| Clasificación: ROC-AUC | 0,865 [0,720–0,999] (0,981) | 0,863 (0,964) | no aplica |
| Detección final: F1 | 0,662 [0,378–0,857] (0,797) | 0,656 (0,740) | 0,565 (0,715) |
| Δ F1 contra la regla (clasificación) | +0,093 [−0,010; 0,171] (+0,086, significativa) | +0,099 [−0,002; 0,181] | — |
| Parasitemia, infectados: error absoluto medio (pp) | 0,47 [0,18–0,92] (0,91) | 0,53 (1,69) | 0,65 (1,56) |
| Parasitemia, sanos: parasitemia falsa (pp) | 1,00 [0,25–1,75] (0,40) | 0,76 (0,48) | 1,23 (1,08) |

**Errores** (`python -m final.evaluacion.errores test`). De las 62 parasitadas, la segmentación pierde solo 1; el resto de los errores es del clasificador. El Random Forest comete 18 falsos negativos y 25 falsos positivos, concentrados en dos pacientes:

| Paciente | Estado | Parasitadas | FN Random Forest | FP Random Forest | FN regla | FP regla |
|---|---|---|---|---|---|---|
| 150C49P10thinF | infectado | 25 | **14** | 5 | 19 | 4 |
| 244C7NthinF | sano | 0 | 0 | **10** | 0 | 9 |
| Los otros 6 | | 37 | 4 | 10 | 7 | 14 |

Respecto de la regla del TP, el Random Forest corrige 9 de sus 26 falsos negativos (agrega 1) y 11 de sus 25 falsos positivos de células sanas (agrega 10).

**Por qué los resultados son estos.**
1. **La segmentación generaliza.** Da lo mismo en test que en train, y pierde una sola parasitada. Todo lo que cambia entre train y test es del clasificador.
2. **La precisión baja por el desbalance, no porque el modelo marque más células sanas.** La tasa de falsos positivos del Random Forest es incluso menor en test (0,55 % de las células sanas) que en train (0,67 %). Lo que cambia es la proporción de parasitadas: 1,4 % en test contra 3,7 % en train, así que cada falso positivo pesa más (sección 4.2). Con la proporción de train, la misma sensibilidad y la misma tasa de falsos positivos darían una precisión de 0,83, igual a la de train.
3. **La sensibilidad sí baja, y casi todo viene de un paciente.** El 150C49P10thinF tiene 25 parasitadas y el modelo detecta 10. Es difícil para cualquier método: la regla del TP detecta solo 5. Sin ese paciente, la sensibilidad del Random Forest es 0,89 (33 de 37), en línea con train. Esto también explica la baja de la ROC-AUC, que no depende del desbalance: el puntaje mediano de las parasitadas de ese paciente es 0,03 (el modelo las ve como claramente sanas), y sin él la ROC-AUC sube a 0,989, igual que en train (0,981). Esas parasitadas tienen algo distinto de las de train, que habría que mirar en las imágenes.
4. **La ventaja sobre la regla del TP se mantiene, pero con 8 pacientes no alcanza para afirmarla.** El Random Forest supera a la regla por +0,093 de F1, lo mismo que en train (+0,086), sobre todo porque detecta más parasitadas. Sin embargo, el intervalo roza el cero ([−0,010; 0,171]). Con 8 pacientes y 62 parasitadas, un solo paciente mueve mucho el resultado, y el intervalo es más ancho que en train.
5. **El SVM empata con el Random Forest en test** (0,677 contra 0,672, una diferencia mínima). No cambia la elección: el modelo final se eligió con train, y la sección 4.11 muestra que el Random Forest es mucho más robusto a la compresión.
6. **Parasitemia.** En los 6 infectados, el Random Forest le erra en promedio 0,47 puntos porcentuales, mejor que la regla (0,65). En los 2 sanos marca una parasitemia falsa del 1 %, casi toda del paciente 244C7NthinF (10 falsos positivos). Ahí también falla la regla (9), lo que sugiere artefactos de tinción en esas imágenes. Con solo 2 sanos, este número es muy incierto: en 86 de los 1000 remuestreos no salió ningún sano.

**Conclusión.** En pacientes nuevos, el algoritmo mantiene el mismo comportamiento que en train: la segmentación es estable, el clasificador marca células sanas en la misma proporción y supera a la regla del TP por un margen similar. Las métricas más bajas se explican por la menor proporción de parasitadas de test (precisión) y por un paciente difícil (sensibilidad). Con 8 pacientes, la ventaja sobre la regla no llega a ser significativa.

**Cómo se corrió** (una sola vez): `EVALUACION_FINAL = True` en `final/main_final.py` y `python -m final.main_final` (segmenta test y calcula sus características); después `python -m final.evaluacion.evaluar test --congelado` y `python -m final.evaluacion.errores test`. Los resultados quedan en `final/evaluacion/resultados/*_test.csv`.


## 6. Conclusión

---

## Guía de ejecución

Todos los comandos se corren **desde la carpeta principal del repo**, con el entorno virtual activado y las dependencias instaladas (`pip install -r requirements.txt`, que incluye PyWavelets para la wavelet). Cada archivo de código tiene arriba una explicación de lo que hace y de lo que genera. Las carpetas `data/` no se suben al repositorio: quien clone el repo las genera con los pasos de abajo.

### Orden para reproducir todo sobre train

| Paso | Comando | Qué hace | Genera |
|---|---|---|---|
| 1 | `python -m final.preparacion_datos.descargar_dataset` | Descarga los GT y las 3 imágenes elegidas por paciente (sección 4.1). Solo una vez. | `data/raw/` |
| 2 | `python -m final.segmentacion.segmentar` | Segmenta train con la segmentación del TP, la evalúa contra el GT y le asigna a cada célula su clase (4.5). | `data/final/segmentacion/train/` y `final/segmentacion/resultados/` |
| 3 | `python -m final.caracteristicas.caracteristicas` | Calcula las 11 características del TP, `n_manchas` y la wavelet de cada célula (4.6). | `data/final/caracteristicas/caracteristicas_train.csv` y `final/caracteristicas/resultados/auc_train.csv` |
| 4 | `python -m final.modelos.datos` | Chequeo rápido (opcional): cuántas células hay y de qué conjuntos de características. | solo imprime |
| 5 | `python -m final.modelos.comparar` | Tamizado de seis familias con parámetros por defecto (4.7). | `final/modelos/resultados/comparacion_train.csv` |
| 6 | `python -m final.modelos.ajuste` | Ajusta los hiperparámetros de Random Forest y SVM (4.7). | `ajuste_pca_train.csv` y `ajuste_pca_train.json` |
| 7 | `python -m final.modelos.umbral` | Elige el umbral de cada modelo (4.7). | `umbral_pca_train.csv` y `curva_pr_pca_train.csv` |
| 8 | `python -m final.modelos.baseline` | Aplica la regla del TP a la tabla (4.7). | `baseline_train.csv` |
| 9 | `python -m final.modelos.guardar` | Entrena los modelos finales con todo train y los guarda (4.10). | `data/final/modelos/` |
| 10 | `python -m final.evaluacion.evaluar` | Los cinco niveles de métricas con intervalos de confianza (4.9). | `final/evaluacion/resultados/` |
| 11 | `python -m final.evaluacion.errores` | Análisis de errores (5.2). | `final/evaluacion/resultados/` |
| 12 | `python -m final.figuras curva-pr` (y las demás figuras de la sección 5.3) | Figuras del informe. | `final/informe/figuras/` |
| 13 | `python -m final.predecir_final ruta/a/imagen.jpg` | Aplica el algoritmo a una imagen nueva, sin GT (4.10). | `data/final/incognita/` |
| 14 | `python -m final.compresion.compresion` | Efecto de la compresión JPEG sobre la clasificación (4.11). Necesita los pasos 2, 6 y 7. | `data/final/compresion/` y `final/compresion/resultados/` |

Notas:
- **La partición no se vuelve a correr.** Se sorteó una sola vez y el resultado está en `final/preparacion_datos/subset_final.csv` (sección 4.2), que sí se sube al repositorio. El resto del código lo lee con `cargar_particion(split)`.
- **Atajo:** `python -m final.main_final` corre todo el pipeline de una vez: segmentación, características, modelos (regla del TP y modelos finales), evaluación y errores de train, compresión, y test (segmentación, características, evaluación y errores). Por defecto usa los hiperparámetros y umbrales ya elegidos; con `RECALCULAR_MODELOS = True` vuelve a correr también los pasos 5 a 7, que tardan horas. Las figuras se generan aparte (paso 12).
- **Test está bloqueado:** `segmentar.py` y `caracteristicas.py` no aceptan test salvo desde `main_final.py` con `EVALUACION_FINAL = True`, y `evaluar.py`, `errores.py` y `figuras.py` exigen `--congelado` para test. Ver la sección 5.4.

### Configuración de los modelos finales

La reducción de dimensionalidad entra a la búsqueda de hiperparámetros como un parámetro más (sección 4.8), así que no hay dos corridas separadas: `ajuste.py` evalúa en la misma pasada las opciones con y sin PCA. Los resultados quedan en los archivos con sufijo `_pca`, que es el que tiene que estar en `ajuste.py` y en `umbral.py` para que todo apunte a los mismos archivos.

`evaluar.py`, `guardar.py` y `figuras.py` leen el `SUFIJO` de `umbral.py`. Los archivos sin sufijo que quedan en `final/modelos/resultados/` corresponden a corridas anteriores y no son los de los modelos finales.

### Si cambia algo, qué hay que volver a correr

Cada paso lee lo que dejó el anterior, así que un cambio obliga a repetir lo que viene después:

| Si cambia... | Hay que volver a correr |
|---|---|
| la segmentación | pasos 2 a 12 |
| las características (o la wavelet) | pasos 3 a 12 |
| los hiperparámetros (`ajuste.py`) | pasos 7 a 12, porque el umbral depende del modelo |
| el criterio del umbral (por ejemplo, la sensibilidad mínima) | pasos 7, 9, 10, 11 y 12 |
| solo las figuras | el paso 12 |

Con la misma semilla (`SEED`, en `common/config.py`) todo da los mismos resultados.


## Archivos de código

| Archivo | Qué hace |
|---|---|
| `final/preparacion_datos/descargar_dataset.py` | Descarga el Polygon Set (GT completos y 3 imágenes por paciente) y guarda la lista de imágenes elegidas. |
| `final/preparacion_datos/imagenes_final.csv` | Lista de las 99 imágenes elegidas (`image_id`, `patient_id`). |
| `final/preparacion_datos/particion.py` | Divide los 33 pacientes en train y test (criterio en la sección 4.2). Tiene también `cargar_particion(split)`, que el resto del código usa para pedir las imágenes de train o de test. |
| `final/preparacion_datos/subset_final.csv` | Una fila por imagen con su conjunto (`image_id`, `patient_id`, `split`). Lo lee el resto del código. |
| `final/preparacion_datos/pacientes_final.csv` | Una fila por paciente: parasitadas, no infectadas, parasitemia, grupo y conjunto. |
| `final/segmentacion/segmentar.py` | Segmenta con las funciones del TP (sin cambios), evalúa contra el GT y le asigna a cada célula su clase del GT. Solo train; test queda bloqueado hasta `main_final.py`. |
| `final/segmentacion/resultados/` | Métricas de segmentación por imagen y por paciente. Los recortes y máscaras van a `data/final/segmentacion/` (no se suben). |
| `final/caracteristicas/wavelet.py` | Descriptores wavelet de cada célula: energía, entropía y desvío por nivel (DWT 2D, 4 niveles, Haar, db2 y coif1). |
| `final/caracteristicas/caracteristicas.py` | Calcula las 11 características del TP (con sus funciones, sin cambios), `n_manchas` y la wavelet de cada célula, y las guarda en una tabla por célula (`data/final/caracteristicas/`, no se sube). Solo train; test queda bloqueado hasta `main_final.py`. |
| `final/caracteristicas/resultados/auc_train.csv` | AUC de cada característica en train (chequeo antes de entrenar). |
| `final/modelos/datos.py` | Carga la tabla de características, saca las células sin pareja en el GT y arma lo que reciben los modelos (X, clases y pacientes). Define también los siete conjuntos de características que se comparan. |
| `final/modelos/comparar.py` | Tamizado: seis familias con parámetros por defecto sobre los siete conjuntos, con validación cruzada por paciente. De acá salen las dos familias con las que se sigue y la respuesta sobre la wavelet. |
| `final/modelos/ajuste.py` | Ajusta los hiperparámetros de Random Forest y SVM sobre `tp`, `tp+haar` y `tp+db2`, por búsqueda aleatoria con la misma validación cruzada. El desbalance entra como un parámetro más (`class_weight`). |
| `final/modelos/umbral.py` | Elige el umbral de decisión de cada modelo sobre las predicciones de validación cruzada, con el criterio de máximo F1 entre los que alcanzan 0,85 de sensibilidad. |
| `final/modelos/baseline.py` | Aplica la regla del TP (`n_manchas >= 1` y `contrast_d3 >= 0,709`) a la tabla de características, con las mismas métricas que los modelos. Lee las dos condiciones del archivo del TP en lugar de reescribirlas. |
| `final/modelos/resultados/` | `comparacion_train.csv` (las 42 combinaciones del tamizado), `ajuste_train.csv` / `.json` (los parámetros elegidos), `umbral_train.csv` (los umbrales y sus métricas), `curva_pr_train.csv` (precisión y sensibilidad a lo largo de los umbrales, para la figura) y `baseline_train.csv` (la regla del TP). Los archivos con sufijo `_pca` son los del estudio del PCA (sección 4.8). |
| `final/modelos/pipeline.py` | Arma el Pipeline escalado → PCA → modelo que comparten `ajuste.py`, `umbral.py`, `evaluar.py` y `guardar.py`. La cantidad de componentes es un hiperparámetro; una opción es no reducir. Tiene también `ruta_modelo` y `cargar_modelo`, que cargan los modelos guardados y avisan si cambió la versión de scikit-learn. |
| `final/modelos/guardar.py` | Entrena los modelos finales con todo train, con los hiperparámetros y el umbral elegidos, y los guarda en `data/final/modelos/` (no se sube). Es el mismo modelo que evalúa `evaluar.py` en test. |
| `final/evaluacion/bootstrap.py` | Intervalos de confianza del 95 % por bootstrap a nivel de paciente (1000 remuestreos, percentiles 2,5 y 97,5). |
| `final/evaluacion/conteos_gt.py` | Cuenta, por imagen, los eritrocitos y las parasitadas del GT (sin glóbulos blancos ni células del borde), incluidas las que la segmentación no detectó. Verifica los conteos contra TP + FN de la segmentación y guarda el resultado para no releer las imágenes. |
| `final/evaluacion/evaluar.py` | Calcula los cinco niveles de métricas (segmentación, detección de células, clasificación, detección final de parasitadas y parasitemia) para los dos modelos y el baseline, con intervalos de confianza y diferencias pareadas contra el baseline. Test exige `--congelado`. |
| `final/evaluacion/errores.py` | Separa los errores por etapa (segmentación o clasificación), los reparte por paciente y compara cada modelo contra el baseline. |
| `final/evaluacion/resultados/` | Métricas, conteos, parasitemia por paciente, predicciones por célula y análisis de errores (detalle en la sección 4.9). |
| `final/figuras.py` | Genera las figuras del informe (curva de precisión contra sensibilidad, recortes de aciertos y errores, resultados sobre las imágenes y parasitadas no detectadas). Se guardan en `final/informe/figuras/`. |
| `final/predecir_final.py` | Aplica el algoritmo completo a imágenes nuevas, sin GT, con el modelo guardado. Los resultados quedan en `data/final/incognita/` (no se sube). |
| `final/compresion/compresion.py` | Recomprime las imágenes de train con seis calidades JPEG, mide tamaño, PSNR, SSIM y ΔE, recalcula las características con las mismas máscaras y clasifica con validación cruzada por paciente (modelos entrenados con las imágenes originales). |
| `final/compresion/resultados/` | Tamaño y pérdida de calidad de cada calidad (`calidad_imagen.csv`) y métricas de clasificación de cada método y calidad (`clasificacion.csv`) (sección 4.11). |
| `final/main_final.py` | Corre el pipeline completo, de la partición a los resultados de test. `EVALUACION_FINAL` habilita test (ya evaluado una única vez) y `RECALCULAR_MODELOS` decide si se vuelven a elegir los hiperparámetros y umbrales o se usan los ya elegidos. |
| `data/final/` | Salidas pesadas que no se suben al repositorio: `segmentacion/` (recortes y máscaras), `caracteristicas/` (tabla por célula), `modelos/` (modelos entrenados), `compresion/` (características de cada calidad JPEG) e `incognita/` (resultados de `predecir_final.py`). Se regeneran con la guía de ejecución. |
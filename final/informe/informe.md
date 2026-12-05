# Informe final – notas de trabajo

Archivo para ir anotando decisiones, justificaciones y números a medida que avanzamos.
Después se usa como base para redactar el informe y la presentación.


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

**Limitaciones (mencionarlas en resultados):**

- El test es chico (8 pacientes, 62 parasitadas): los intervalos de confianza van a ser anchos.
- Train tiene más % de parasitadas que test (3,9 % contra 1,3 %), sobre todo por dos pacientes con mucha malaria que quedaron en train (209, del TP, y 247, por sorteo). La precisión y el F1 del test van a salir más bajos por eso, no necesariamente porque el modelo ande peor.
- En la validación cruzada de train, 209 y 247 tienen casi dos tercios de las parasitadas (398 de 613): hay que cuidar que no caigan en el mismo fold.

### 4.3 Desbalance de clases

-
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

Test no se segmentó todavía: se hace una única vez al final, desde `main_final.py`.

### 4.6 Características

A cada célula segmentada se le calculan dos grupos de características:

**1. Las 11 seleccionadas en el TP (8 de color y 3 de textura), calculadas igual que en el TP.**
- **Color:** `b_rel_p1`, `contraste_G_mancha`, `a_desvio`, `G_hist_0`, `frac_violeta`, `b_desvio`, `b_hist_2` y `a_p95`. Se calculan sobre el recorte normalizado por el fondo (balance de blancos, con la referencia de train del TP).
- **Textura (GLCM):** `contrast_d3`, `entropy_d2` y `correlation_d1`. Se calculan sobre el canal verde del recorte original.
- **Por qué no se vuelven a seleccionar:** ya se eligieron en el TP por AUC y sacando las redundantes, solo con sus 6 pacientes de train, que en el final también son de train. Ningún paciente de test intervino. Así el modelo A usa exactamente lo mismo que el TP y la comparación con el baseline es justa.
- Se calculan importando las funciones del TP sin cambios, y los nombres se leen del archivo del método final del TP. **Comprobación:** en las 1.657 células que el final comparte con el TP, los 11 valores son idénticos a los que guardó el TP.
- Además se guarda `n_manchas`, que no está entre las 11 (el TP la descartó por redundante con `contraste_G_mancha`) pero la necesita el baseline.

**2. Energía wavelet (técnica nueva del final).**
- **Idea:** la transformada wavelet discreta (DWT) separa la imagen en detalles de distintos tamaños. Cada nivel mira detalles del doble de tamaño que el anterior. Una célula sana es lisa (poco detalle). Una parasitada tiene un punto o anillo oscuro, que aumenta el detalle en los niveles del tamaño del parásito.
- **DWT y no CWT:** la clase presenta la CWT para analizar señales en el tiempo y la DWT para filtrar, comprimir y extraer características. Además, la DWT da pocos números por célula.
- **Cómo se calcula:**
  - DWT 2D del canal verde del recorte (el mismo canal que la GLCM), con 4 niveles.
  - **4 niveles** cubren detalles de ~2 a ~32 px. La mancha más chica que detecta el TP es de 50 px (~8 px de diámetro); por encima de 32 px ya es la célula entera (~120 px), no el parásito.
  - **Energía de cada nivel:** promedio de los coeficientes de detalle al cuadrado, sumando las 3 orientaciones (la célula puede estar en cualquier orientación, igual que en la GLCM, que promedia los ángulos). Es un promedio para que no dependa del tamaño de la célula.
  - **Solo dentro de la célula:** el fondo negro del recorte se rellena con la mediana de la célula (si no, el salto al negro sería el detalle más grande), y se ignoran los 5 px del borde, igual que la máscara de manchas del TP (el borde es más oscuro que el citoplasma).
- **Wavelet madre:** la clase señala que la principal limitación es elegirla bien. Por eso se calculan tres de las que muestra la clase (Haar, Daubechies 2 y Coiflet 1) y se elige una en la etapa de modelos, con train.
- **Limitación menor:** en 34 de las 15.218 células (0,2 %), las de menos de 80 px de lado, el nivel 4 de Coiflet 1 queda influido por el borde del recorte, porque es la wavelet más ancha. Con Haar y db2 no pasa.

**Chequeo antes de entrenar: ¿cada característica separa por sí sola?** AUC de cada característica en las células de train con clase del GT (550 parasitadas y 14.263 no infectadas). 0,5 = no separa, 1 = separa perfecto.

| Características del TP | AUC | | Wavelet | Nivel 1 | Nivel 2 | Nivel 3 | Nivel 4 |
|---|---|---|---|---|---|---|---|
| `b_rel_p1` | 0,972 | | Haar | 0,950 | **0,970** | 0,957 | 0,908 |
| `contrast_d3` | 0,970 | | db2 | 0,873 | 0,939 | **0,960** | 0,959 |
| `a_desvio` | 0,966 | | coif1 | 0,865 | 0,916 | 0,957 | **0,963** |
| `contraste_G_mancha` | 0,949 | | | | | | |
| `b_desvio` · `correlation_d1` · `G_hist_0` | 0,90 – 0,91 | | | | | | |
| `frac_violeta` · `entropy_d2` · `a_p95` · `b_hist_2` | 0,79 – 0,87 | | | | | | |

- **Las del TP siguen separando bien con 25 pacientes** (en el TP: `b_rel_p1` 0,974 y `contrast_d3` 0,984). Tiene sentido reusarlas.
- **La wavelet separa tan bien como las mejores del TP**, y siempre es mayor en las parasitadas, como se esperaba.
- **Pero esto no dice si la wavelet suma.** Su correlación con `contrast_d3` es de 0,75 a 0,84: en parte miden lo mismo (cuánto cambia la intensidad entre píxeles cercanos). Si suma o no se responde comparando el modelo con y sin wavelet (sección 4.7).

**Punto de partida: el baseline en train.** La regla del TP (`n_manchas ≥ 1` y `contrast_d3 ≥ 0,709`), aplicada sin cambios a las células de train:

| | Células | Parasitadas | Precisión | Sensibilidad | F1 |
|---|---|---|---|---|---|
| Pacientes del TP | 4.388 | 285 | 0,908 | 0,800 | 0,851 |
| Pacientes nuevos | 10.425 | 265 | 0,616 | 0,721 | 0,664 |

- Con los pacientes del TP rinde como en el TP (F1 0,865 en el train del TP), pero **con los pacientes nuevos cae a 0,664**.
- La caída es sobre todo por **falsos positivos** (119 contra 23): se concentran en pacientes sanos o con muy pocas parasitadas (por ejemplo, 20 en el 142 y 15 en el 309, que es sano). Es la misma limitación que encontró el TP con el paciente sano de test: los umbrales fijos, elegidos con 6 pacientes, no se adaptan a otras tinciones.
- Esto motiva los modelos: aprenden la combinación de características con 25 pacientes en lugar de 6.

### 4.7 Modelos

**Qué células entran.** La segmentación devuelve 15.218 objetos en train, pero 405 no coinciden con ninguna célula del GT (IoU < 0,5): son basura, fragmentos o células muy mal delimitadas. No tienen clase real, así que no se pueden usar ni para entrenar ni para medir la clasificación, y quedan afuera. Entrenamos entonces con 14.813 células de 25 pacientes, de las cuales 550 son parasitadas (3,7 %).

Esas 405 no desaparecen del problema: en una imagen nueva el algoritmo las va a detectar igual, y si las clasifica como parasitadas inflan la parasitemia. Por eso se las vuelve a contar en la evaluación final, como falsos positivos. Para dimensionar cuánto pesan, se les aplicó la regla del TP: clasifica como parasitadas a 15 de las 405 (3,7 %), que son 15 de los 157 falsos positivos que comete la regla en train, alrededor del 10 %.

**Agrupación por paciente.** Toda la validación cruzada agrupa las células por paciente. Las de un mismo frotis comparten condiciones de tinción, así que si quedaran repartidas entre entrenamiento y validación el modelo podría estar reconociendo la preparación en lugar del parásito, y el resultado daría mejor de lo que realmente es.

**Qué se compara.** Sobre las mismas células se arman cuatro conjuntos de características, que se diferencian solo en las columnas que recibe el modelo:

| Conjunto | Características | Para qué sirve |
|---|---|---|
| `tp` | las 11 del TP | punto de comparación: lo mismo que ya se tenía |
| `tp+haar` | las 11 + 4 niveles de Haar | ¿suma la wavelet? ¿con qué madre? |
| `tp+db2` | las 11 + 4 niveles de db2 | ídem |
| `tp+coif1` | las 11 + 4 niveles de coif1 | ídem |

Comparar `tp` contra los otros tres responde las dos preguntas que quedaron abiertas en 4.6: si la energía wavelet aporta algo por encima de las características del TP, y cuál de las tres wavelets madre conviene. Las dos se deciden con train.

No entran como características `n_manchas` (no es una de las 11, la usa solo el baseline) ni el área y la circularidad (en el TP el área daba AUC 0,52, o sea que no separa las clases).

**Con qué se mide.** Todo se decide con PR-AUC (precisión contra sensibilidad), no con ROC-AUC ni con F1.
- F1 necesita un umbral, y el umbral se elige al final: compararlo antes sería comparar modelos con un umbral puesto a dedo.
- ROC-AUC se puede calcular, pero con 3,7 % de parasitadas da siempre alto y no distingue: Random Forest da 0,981 y Naive Bayes 0,977, mientras que en PR-AUC son 0,805 y 0,564. La especificidad se reparte entre 14.263 células sanas, así que cien falsos positivos casi no la mueven. La precisión sí los castiga.
- Se reportan las dos, pero se decide por PR-AUC.

**Tamizado: seis familias con sus parámetros por defecto.** Validación cruzada de 5 particiones agrupadas por paciente, sobre los cuatro conjuntos. PR-AUC medio entre particiones:

| Familia | tp | tp+haar | tp+db2 | tp+coif1 |
|---|---|---|---|---|
| Random Forest | 0,805 | **0,815** | 0,797 | 0,812 |
| SVM | 0,746 | 0,743 | 0,752 | 0,742 |
| Regresión logística | 0,728 | 0,718 | 0,730 | 0,739 |
| K vecinos | 0,670 | 0,682 | 0,696 | 0,700 |
| Naive Bayes | 0,564 | 0,498 | 0,502 | 0,495 |
| Árbol de decisión | 0,382 | 0,402 | 0,415 | 0,380 |

Random Forest gana en los cuatro conjuntos y SVM queda segundo. Son familias distintas (ensamble de árboles contra máximo margen con kernel), así que se sigue con esas dos.

**¿La wavelet suma o reemplaza?** Las dos preguntas que quedaron abiertas en 4.6 se responden comparando conjuntos.

| | Random Forest | SVM | Regresión logística |
|---|---|---|---|
| Agregar wavelet a las del TP | +0,010 | +0,006 | +0,011 |
| Usar wavelet sola, sin las del TP | −0,225 | −0,165 | −0,132 |

- **No suma**: las diferencias son de una centésima, contra un desvío entre particiones de 0,11 a 0,21. Está dentro del ruido.
- **No reemplaza**: con las 4 características de wavelet solas el desempeño cae más de 0,13 en todas las familias.
- **Por qué**: la energía wavelet correlaciona 0,75–0,84 con `contrast_d3` (sección 4.6). Las dos miden cuánto cambia la intensidad entre píxeles cercanos, así que la wavelet repite información que la GLCM ya aportaba, en lugar de agregar una nueva.

**Ajuste de hiperparámetros.** Se ajustan los dos modelos sobre los dos conjuntos extremos de la pregunta anterior: `tp` (sin wavelet) y `tp+haar` (la mejor de las tres wavelets). Búsqueda aleatoria con la misma validación cruzada por paciente y PR-AUC como métrica. Se sortean combinaciones en lugar de probarlas todas porque el espacio es grande y el SVM es lento con 14.813 células. El desbalance se trata acá: `class_weight` entra como un parámetro más, de modo que lo decida la validación cruzada y no nosotras.

Random Forest, 30 combinaciones sorteadas:

| Parámetro | Valores probados | Qué controla | Elegido (`tp+haar`) |
|---|---|---|---|
| `n_estimators` | 200, 400, 600, 800 | cuántos árboles | 600 |
| `max_depth` | sin límite, 10, 20, 30 | hasta dónde crece cada árbol | 30 |
| `min_samples_leaf` | 1, 2, 5, 10 | mínimo de células en una hoja | 5 |
| `max_features` | `sqrt`, `log2`, 0,3 | cuántas características mira cada corte | `sqrt` |
| `class_weight` | ninguno, `balanced`, `balanced_subsample` | cuánto pesa la clase minoritaria | `balanced` |

SVM, 20 combinaciones sorteadas:

| Parámetro | Valores probados | Qué controla | Elegido (`tp+haar`) |
|---|---|---|---|
| `C` | 0,1, 1, 10, 100 | cuánto se penaliza equivocarse | 0,1 |
| `gamma` | `scale`, `auto`, 0,01, 0,1 | hasta dónde llega la influencia de cada célula | `scale` |
| `kernel` | `rbf`, `linear` | frontera curva o recta | `rbf` |
| `class_weight` | ninguno, `balanced` | cuánto pesa la clase minoritaria | ninguno |

Dos observaciones sobre lo que eligió el SVM. Tomó el `C` más chico del rango, es decir la frontera más suave, lo que sugiere que podrían convenir valores todavía menores; y eligió los mismos parámetros en los dos conjuntos. Además dejó `class_weight` sin usar en ambos: para PR-AUC le conviene no pesar las clases, al contrario que a Random Forest.

| Conjunto | Modelo | PR-AUC | Desvío | Por defecto |
|---|---|---|---|---|
| tp+haar | Random Forest | **0,825** | **0,110** | 0,815 (+0,010) |
| tp | Random Forest | 0,809 | 0,133 | 0,805 (+0,004) |
| tp+haar | SVM | 0,768 | 0,154 | 0,743 (+0,025) |
| tp | SVM | 0,764 | 0,172 | 0,746 (+0,018) |

- El ajuste aporta poco en Random Forest (+0,004 y +0,010) y algo más en SVM (+0,018 y +0,025), lo esperable: Random Forest rinde bien con los parámetros por defecto.
- **Con los hiperparámetros ya ajustados la wavelet sigue sin mejorar de forma significativa**: +0,016 en Random Forest y +0,004 en SVM, contra desvíos de 0,11 y 0,15.

**Qué se elige y por qué.** Los dos modelos finales son Random Forest y SVM sobre `tp+haar`. La mejora de la wavelet está dentro del ruido, pero fue positiva en las cuatro comparaciones (dos con parámetros por defecto y dos ajustados), `tp+haar` tiene el menor desvío entre particiones de las cuatro combinaciones, y el costo son 4 características más. Se deja constancia de que la diferencia con `tp` no es significativa: un modelo con las 11 características del TP habría dado prácticamente lo mismo.

**Umbral de decisión.** Los modelos no dicen "parasitada" o "sana": devuelven un puntaje por célula (Random Forest una probabilidad, el SVM la distancia al margen). Hasta acá no hizo falta fijar un umbral porque PR-AUC resume el desempeño a lo largo de todos los umbrales posibles, pero para clasificar hay que elegir uno.

- **Criterio:** el umbral que maximiza F1 entre los que alcanzan al menos 0,85 de sensibilidad. La restricción es clínica: una parasitada que se pierde es un paciente infectado que no se detecta, mientras que un falso positivo se descarta en una revisión posterior.
- **Sobre qué datos:** sobre las predicciones de validación cruzada, no sobre el modelo entrenado con todo train. Cada célula recibe el puntaje de un modelo que no vio a su paciente. Si el umbral se eligiera sobre predicciones de células que el modelo ya entrenó, quedaría ajustado de más y en test rendiría peor de lo esperado.

**Comparación contra el baseline.** Las tres filas están calculadas sobre las mismas 14.813 células de train y salen de `umbral_train.csv`. La regla del TP se aplica con `baseline.py`, que lee sus dos condiciones (`n_manchas >= 1` y `contrast_d3 >= 0,709`) del archivo donde el TP las dejó guardadas, en lugar de reescribirlas, para que las dos versiones no se desincronicen:

| | Umbral | Parasitadas detectadas | Falsos positivos | Precisión | Sensibilidad | F1 |
|---|---|---|---|---|---|---|
| Baseline (regla del TP) | fijo | 419 de 550 | 142 | 0,747 | 0,762 | 0,754 |
| SVM | −0,491 | 469 de 550 | 145 | 0,764 | 0,853 | 0,806 |
| Random Forest | 0,687 | **475 de 550** | **108** | **0,815** | **0,864** | **0,838** |

- **Random Forest mejora en las dos direcciones a la vez:** detecta 56 parasitadas más que la regla y comete 34 falsos positivos menos. El F1 sube de 0,754 a 0,838.
- El SVM detecta 50 parasitadas más que la regla, pero con la misma cantidad de falsos positivos: mejora la sensibilidad sin mejorar la precisión.
- **La comparación es conservadora:** los umbrales de la regla se ajustaron en el TP con 6 de estos mismos 25 pacientes, así que juega con ventaja, mientras que los modelos están medidos con validación cruzada, es decir sobre pacientes que no vieron. Aun así la regla pierde en las dos métricas.

**Lo que sigue:** evaluar una única vez en test, con los dos modelos y el baseline, y con intervalos de confianza.

### Reducción de dimensionalidad con PCA

Se incorporó PCA al pipeline de los dos modelos, con el orden escalado → PCA → modelo. Va dentro del pipeline y
no antes porque así se reajusta en cada partición de la validación cruzada: si se ajustara sobre todo train, las
células de validación influirían en los componentes y habría fuga de información. La cantidad de componentes se
trató como un hiperparámetro más de la búsqueda aleatoria, junto con la opción de no reducir.

| Conjunto | Modelo | PR-AUC sin PCA | PR-AUC con PCA en la búsqueda | Componentes elegidos |
|---|---|---|---|---|
| tp+haar | Random Forest | 0,825 | 0,822 | sin reducir |
| tp+haar | SVM | 0,768 | 0,747 | 6 de 15 (92,3 % de la varianza) |
| tp | Random Forest | 0,809 | 0,807 | sin reducir |
| tp | SVM | 0,764 | 0,701 | sin reducir |

El PCA no mejoró ningún modelo. Random Forest eligió no reducir en los dos conjuntos. El SVM, que era el
candidato más probable por ser sensible a la dimensión, eligió 6 componentes solo con tp+haar, y su PR-AUC
(0,747) quedó por debajo del que alcanzó sin PCA (0,768). Con 15 características, la información útil no está
concentrada en pocas direcciones que el modelo no pueda aprovechar por sí solo, igual que ocurrió con la wavelet.

Con el umbral reelegido, el SVM con 6 componentes detecta 468 de 550 parasitadas con 398 falsos positivos (F1 0,661). SVM sin PCA detecta 469 de 550 parasitadas con 145 falsos positivos (F1 0.8058). El Random Forest de esa corrida, que no redujo,
detecta 468 de 550 con 88 falsos positivos (F1 0,846), contra 475 con 108 (F1 0,838) en la corrida sin PCA.
Esa diferencia proviene de los hiperparámetros sorteados y no del PCA, por lo que no se interpreta como mejora.

Limitación: la búsqueda es aleatoria y al incluir el PCA el espacio crece unas seis veces con las mismas
iteraciones, de modo que la comparación entre corridas no es controlada. El ruido del procedimiento (hasta 0,06
de PR-AUC en el SVM sin usar PCA) y el desvío entre particiones (0,10 a 0,16) superan cualquier efecto atribuible
al PCA.

Decisión: se mantienen los modelos ajustados sin PCA, que tuvieron mayor PR-AUC en validación cruzada. El
PCA queda documentado como una alternativa evaluada y descartada.

## 5. Resultados



## 6. Conclusión

---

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
| `final/caracteristicas/wavelet.py` | Energía wavelet de cada célula (DWT 2D, 4 niveles, Haar, db2 y coif1). |
| `final/caracteristicas/caracteristicas.py` | Calcula las 11 características del TP (con sus funciones, sin cambios), `n_manchas` y la wavelet de cada célula, y las guarda en una tabla por célula (`data/final/caracteristicas/`, no se sube). Solo train; test queda bloqueado hasta `main_final.py`. |
| `final/caracteristicas/resultados/auc_train.csv` | AUC de cada característica en train (chequeo antes de entrenar). |
| `final/modelos/datos.py` | Carga la tabla de características, saca las células sin pareja en el GT y arma lo que reciben los modelos (X, clases y pacientes). Define también los siete conjuntos de características que se comparan. |
| `final/modelos/comparar.py` | Tamizado: seis familias con parámetros por defecto sobre los siete conjuntos, con validación cruzada por paciente. De acá salen las dos familias con las que se sigue y la respuesta sobre la wavelet. |
| `final/modelos/ajuste.py` | Ajusta los hiperparámetros de Random Forest y SVM sobre `tp` y `tp+haar`, por búsqueda aleatoria con la misma validación cruzada. El desbalance entra como un parámetro más (`class_weight`). |
| `final/modelos/umbral.py` | Elige el umbral de decisión de cada modelo sobre las predicciones de validación cruzada, con el criterio de máximo F1 entre los que alcanzan 0,85 de sensibilidad. |
| `final/modelos/baseline.py` | Aplica la regla del TP (`n_manchas >= 1` y `contrast_d3 >= 0,709`) a la tabla de características, con las mismas métricas que los modelos. Lee las dos condiciones del archivo del TP en lugar de reescribirlas. |
| `final/modelos/resultados/` | `comparacion_train.csv` (las 42 combinaciones del tamizado), `ajuste_train.csv` / `.json` (los parámetros elegidos), `umbral_train.csv` (los umbrales y sus métricas) y `curva_pr_train.csv` (precisión y sensibilidad a lo largo de los umbrales, para la figura). |

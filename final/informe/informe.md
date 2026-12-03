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

### 4.7 Modelos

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

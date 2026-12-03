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


### 4.5 Segmentación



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
| `final/preparacion_datos/particion.py` | Divide los 33 pacientes en train y test (criterio en la sección 4.2). |
| `final/preparacion_datos/subset_final.csv` | Una fila por imagen con su conjunto (`image_id`, `patient_id`, `split`). Lo lee el resto del código. |
| `final/preparacion_datos/pacientes_final.csv` | Una fila por paciente: parasitadas, no infectadas, parasitemia, grupo y conjunto. |

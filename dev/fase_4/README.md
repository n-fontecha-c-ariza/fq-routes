# Fase 4. Implementación de los métodos

## Objetivo

Implementar los tres métodos de identificación de rutas frecuentes bajo las mismas condiciones, calibrar sus parámetros sin la verdad terreno y entregar las rutas frecuentes de cada uno en un formato común.

| Método | Idea |
|---|---|
| DTW con DBSCAN | Matriz de distancias DTW normalizadas entre trayectorias remuestreadas y agrupamiento por densidad |
| SPRV | Polígono alrededor de la polilínea de cada viaje, coincidencia con el índice de Jaccard y enlace completo, sin red vial |
| DTCD | Autoencoder LSTM secuencia a secuencia y DBSCAN sobre los embeddings |

El código de cada método está en `src/fqroutes/metodos/`, en `dtw_dbscan.py`, `sprv.py` y `dtcd.py`. `control.py` es el método de control que usa el notebook 04. Cada módulo expone `ejecutar`, que es lo que llama `fqroutes.correr`. La descripción de cada archivo está en `dev/README.md`.

Los tres solo comparan viajes del mismo ámbito. Para los viajes no circulares el ámbito es el grupo de la Fase 3, y para los circulares su zona de origen. Solo se procesan los ámbitos con 3 viajes o más, 2.323 ámbitos con 34.633 viajes.

## Insumos

- `fase_3/outputs/dataset_preparado/`, el único insumo de los métodos.
- `fase_1/data/`, viajes reales de los pares con 3 viajes o más, para contrastar los umbrales con viajes reales que se repiten. Solo se publican distribuciones.
- `fase_2/outputs/muestra_sintetica/verdad_terreno*`, solo para el diagnóstico. Ningún método la lee.

Los notebooks 01 a 03 necesitan la muestra real a través de `fase_1/data`. El notebook 04 corre con lo publicado.

## Notebooks

Se ejecutan en orden desde `fase_4/notebooks`. Cada notebook de método calibra sus parámetros y lanza la corrida medida en procesos nuevos con `fqroutes.correr.lanzar`, con 3 repeticiones y 4 hilos. En el equipo de las autoras la fase completa tardó cerca de 3 horas.

| Notebook | Qué hace | Guarda |
|---|---|---|
| `01_dtw_dbscan` | Distancia de remuestreo, eps, sensibilidad, corrida medida y diagnóstico | `outputs/dtw_dbscan/` y `outputs/01_*` |
| `02_sprv` | Ancho del polígono, coincidencia mínima, sensibilidad, corrida medida y diagnóstico | `outputs/sprv/` y `outputs/02_*` |
| `03_dtcd` | Puntos por secuencia, tamaño del autoencoder, eps sobre los embeddings, sensibilidad, corrida medida y diagnóstico | `outputs/dtcd/`, `outputs/03_*` y `data/03_autoencoder.pt` |
| `04_salidas_y_metadatos` | Verificación de la medición con un método de control, verificación del formato común y comparación descriptiva | `outputs/04_*` |

Una corrida medida suelta, desde `dev`.

```
PYTHONPATH=src .venv/Scripts/python.exe -m fqroutes.correr --config fase_4/config.yaml --metodo dtw_dbscan --salida fase_4/data/prueba
```

Las cifras de tiempo, RAM y CPU de esta fase fueron reemplazadas por las de la Fase 6, que corrige la medición. Volver a ejecutar estos notebooks da las mismas rutas, pero otros tiempos según el equipo.

## Parámetros principales del config

| Método | Parámetros |
|---|---|
| DTW con DBSCAN | Distancia de remuestreo de 25 m, eps de 70 m y min_pts de 3 |
| SPRV | Polígono de 30 m y coincidencia mínima de 0,40 |
| DTCD | 64 puntos por viaje, LSTM de 128, embedding de 32 y eps de 0,16 |

El eps de DTW con DBSCAN y de DTCD sale del valle de la densidad del logaritmo de la k-distancia, y la coincidencia mínima de SPRV del codo de su curva.

## Salidas de cada método, outputs/metodo

| Archivo | Una fila por | Contenido |
|---|---|---|
| `asignaciones.parquet` | Viaje, 45.357 | `trip_id`, `ambito`, `procesado` y `ruta_id`, con -1 para ruido o no procesado |
| `rutas.geojson` | Ruta frecuente | `metodo`, `ruta_id`, `ambito`, `n_viajes` y `trip_id_medoide`, con la polilínea del viaje medoide |
| `metadatos.json` | Corrida | Parámetros, entorno, medición de cada repetición y su mediana, condiciones del equipo y huellas del resultado |
| `serie.json` | Muestra cada 0,1 s | Perfil de RAM y CPU de la última repetición |

Las repeticiones completas quedan en `data/metodo/rep_k/`.

## Otras salidas

| Archivo | Contenido |
|---|---|
| `01_*`, `02_*` y `03_*` | Barridos de calibración, sensibilidad y resumen de cada método |
| `04_metadatos.csv` y `04_etapas.csv` | Medición de los tres métodos, total y por etapa |
| `04_salidas_y_metadatos.json` | Verificaciones, comparación entre métodos y diagnóstico |
| `figuras/` | 11 figuras |

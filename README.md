# fq-routes
 
Análisis comparativo de métodos de identificación de rutas frecuentes en flotas vehiculares a partir de datos GPS.<br>Trabajo de grado de la Maestría en Ciencia de Datos y Analítica de la UNAD.

## Pregunta

¿Qué diferencias, en términos de desempeño, precisión y aplicabilidad en escenarios de uso concretos, presentan los principales métodos de identificación de rutas frecuentes sobre datos GPS de flotas vehiculares?

## Métodos comparados

| Método | Idea | Parámetros principales |
|---|---|---|
| DTW con DBSCAN | Distancia DTW normalizada entre viajes remuestreados y agrupamiento por densidad | Distancia de remuestreo de 25 m, eps de 70 m, min_pts de 3 |
| SPRV, Superposición de Polígonos de Recorrido Vial | Polígono alrededor de la polilínea de cada viaje, coincidencia con el índice de Jaccard y enlace completo | Polígono de 30 m, coincidencia mínima de 0,40 |
| DTCD | Autoencoder LSTM secuencia a secuencia y DBSCAN sobre los embeddings | 64 puntos por viaje, LSTM de 128 y embedding de 32, eps de 0,16 |

Los tres métodos solo comparan viajes del mismo ámbito, el par de zona de origen a zona de destino con zonas de 2 km. La ruta representativa de cada ruta frecuente es su medoide.

## Resultados principales

Evaluación sobre la muestra sintética, contra 621 pares frecuentes de la verdad terreno. Las cifras salen de `dev/fase_6/outputs/05_matriz.csv`.

| Métrica | DTW con DBSCAN | SPRV | DTCD |
|---|---|---|---|
| Precisión geométrica | 0,573 | 0,807 | 0,728 |
| Pares frecuentes recuperados | 63,9 % | 87,6 % | 78,4 % |
| Silueta con distancia de Fréchet | 0,453 | 0,320 | 0,554 |
| Tiempo de reloj del año completo | 1,9 min | 4,0 min | 14,5 min |
| RAM pico del proceso | 930 MB | 787 MB | 1.243 MB |
| Tiempo de CPU | 7,3 min | 15,2 min | 57,3 min |
| Índice de eficiencia relativa | 1,000 | 0,790 | 0,123 |

SPRV es el más preciso, DTCD forma los grupos más compactos y DTW con DBSCAN es el de menor costo. Los tiempos, la RAM y la CPU dependen del equipo donde se midieron.

## Cadena de datos

| Fase | Qué hace | Resultado |
|---|---|---|
| 1 | Exploración y limpieza de la muestra real | Parámetros de calibración de 735 viajes reales válidos |
| 2 | Generación de la muestra sintética | 46.346 viajes de 20 vehículos en 2027 y su verdad terreno |
| 3 | Preparación y limpieza de la muestra sintética | 45.357 viajes agrupados por ámbito |
| 4 | Implementación de los tres métodos | Rutas frecuentes de 34.633 viajes en 2.323 ámbitos |
| 5 | Exploración de resultados | Revisión de 4.770 rutas y mapas de 30 ámbitos |
| 6 | Evaluación con precisión, desempeño y aplicabilidad | Matriz de resultados |
| 7 | Análisis comparativo y recomendaciones | Matriz con intervalos de confianza y árbol de decisión de 8 preguntas |

## Estructura

| Ruta | Contenido |
|---|---|
| `org_samples/` | Muestra real, privada, solo se publica su README |
| `dev/README.md` | Convenciones, módulos y orden de ejecución |
| `dev/requirements.txt` y `dev/requirements-lock.txt` | Dependencias de Python |
| `dev/src/fqroutes/` | Código compartido entre fases |
| `dev/recursos/osm/` | Red vial de OpenStreetMap |
| `dev/fase_1/` a `dev/fase_7/` | Una carpeta por fase, cada una con su README |

## Instalación

Requiere Python 3.13. Desde la carpeta `dev`.

```
python -m venv .venv
```

```
.venv/Scripts/python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-lock.txt
```

`requirements-lock.txt` tiene las versiones exactas con las que se ejecutaron las fases, con PyTorch solo CPU. `requirements.txt` tiene las versiones mínimas. En Linux o macOS la ruta del intérprete es `.venv/bin/python`.

## Insumos que no se incluyen

| Insumo | Motivo | Detalle |
|---|---|---|
| `org_samples/history_kc.csv` y `org_samples/trips_kc.csv` | Muestra real de viajes e historial | Esquema en [org_samples/README.md](org_samples/README.md) |
| `dev/recursos/osm/colombia-latest.osm.pbf` | Pesa más que el límite de GitHub | Descarga en [dev/recursos/osm/README.md](dev/recursos/osm/README.md) |

Los intermedios de `dev/fase_1/data` tampoco se publican porque tienen datos reales, y se regeneran con los notebooks de la Fase 1 a partir de la muestra real. `dev/fase_2/data/puntos_sinteticos.parquet` no se incluye por tamaño, y la misma muestra está comprimida en `dev/fase_2/outputs/muestra_sintetica/historial_sintetico.csv.gz`.

## Qué se puede ejecutar con lo publicado

- Sin la muestra real corren completos los notebooks 01 y 03 de la Fase 3, el notebook 04 de la Fase 4, las Fases 5 y 6 y los notebooks 01, 02 y 04 de la Fase 7.
- Con la muestra real corren además la Fase 1, la Fase 2, el notebook 02 de la Fase 3, los notebooks 01 a 03 de la Fase 4 y el notebook 03 de la Fase 7.
- Quien tenga datos propios con el mismo esquema de `org_samples` puede ejecutar todo el experimento con ellos.

## Privacidad

La muestra real no se publica. Las salidas de la Fase 1 solo tienen agregados, sin coordenadas. Todo lo de las Fases 2 a 7 es sintético, coordenadas incluidas, y sus lugares están a más de 500 m de los lugares habituales del vehículo real.

## Red vial

Datos de OpenStreetMap, colaboradores de OpenStreetMap.

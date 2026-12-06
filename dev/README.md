# Desarrollo

Código, notebooks y resultados del experimento. Cada fase tiene su carpeta `fase_N` y se ejecuta en orden.

## Convenciones

| Elemento | Uso |
|---|---|
| `fase_N/config.yaml` | Todos los parámetros y umbrales de la fase. Las rutas son relativas a la carpeta de la fase |
| `fase_N/notebooks/` | Notebooks numerados en el orden de ejecución, guardados con sus salidas |
| `fase_N/data/` | Intermedios. En la Fase 1 tienen datos reales y no se publican |
| `fase_N/outputs/` | Resultados en JSON y CSV |
| `fase_N/outputs/figuras/` | Figuras en PNG |

Los notebooks agregan el paquete compartido al path con `sys.path.insert(0, str(Path("../../src").resolve()))`, así que se ejecutan desde su carpeta `notebooks`.

## Orden de ejecución y dependencias

Cada fase lee sobre todo las salidas de la anterior. Las lecturas que saltan fases son estas.

| Fase | Lee además |
|---|---|
| 2 | `fase_1/data` y `org_samples`, para calibrar con los viajes reales |
| 3 | `fase_1/config.yaml`, umbrales de limpieza, y `fase_1/data/viajes_od.parquet`, dispersión de los extremos reales |
| 4 | `fase_1/data`, para contrastar los umbrales con viajes reales repetidos |
| 6 | `fase_4/config.yaml`, parámetros de los métodos, `fase_4/data/03_autoencoder.pt` y `fase_5/outputs/01_revision_rutas.csv` |
| 7 | Salidas de las Fases 2 a 6, `fase_4/data/03_autoencoder.pt` y `fase_1/data` para la prueba con la muestra real |

Para ejecutar una fase completa sin abrir Jupyter, desde `dev`, cambiando el número de la fase.

```
for nb in fase_3/notebooks/0*.ipynb; do .venv/Scripts/python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$nb"; done
```

Ese comando reemplaza las salidas guardadas en cada notebook. Las Fases 4 y 6 miden tiempo, RAM y CPU, y sus cifras cambian con el equipo.

## Paquete compartido, src/fqroutes

| Módulo | Contenido |
|---|---|
| `io.py` | Carga de configuración y de los CSV de la muestra, guardado de JSON |
| `geo.py` | Distancia haversine, proyección local, longitud, radio de giro, distancias de Fréchet y de Hausdorff |
| `cleaning.py` | Duplicados, marcas de tiempo repetidas, área, picos y saltos de velocidad |
| `trips.py` | Asignación de puntos a viajes, métricas por viaje y tiempo detenido |
| `places.py` | Lugares por enlace completo y pares origen destino |
| `calibration.py` | Ajuste de distribuciones, cuantiles, σ robusta del ruido GPS, k-distancias, valle y codo |
| `network.py` | Red vial de OpenStreetMap leída del extracto local y distancia de los puntos a la red |
| `routing.py` | Grafo dirigido, A* con perturbación del costo por vía y variantes de ruta |
| `synth.py` | Flota sintética con lugares, rutinas, jornadas y recorridos diarios |
| `trayectorias.py` | Carga del dataset preparado, ámbitos, trayectorias en metros, remuestreo y viajes reales repetidos |
| `medicion.py` | Medición de tiempo, RAM y CPU, entorno, hilos y monitor del equipo |
| `salidas.py` | Medoide, formato común de salida y sus verificaciones |
| `correr.py` | Corrida medida de un método en un proceso nuevo, con repeticiones |
| `metodos/dtw_dbscan.py` | DTW con DBSCAN. Remuestreo por distancia, DTW normalizada por el largo del camino de alineación, DBSCAN con la matriz precalculada y medoide |
| `metodos/sprv.py` | SPRV. Polígono alrededor de la polilínea cruda, coincidencia con el índice de Jaccard, enlace completo y medoide |
| `metodos/dtcd.py` | DTCD. Remuestreo a un número fijo de puntos, normalización por ámbito, autoencoder LSTM, DBSCAN sobre los embeddings y medoide |
| `metodos/control.py` | Método de control con consumo conocido de RAM y CPU para verificar la medición. No es uno de los tres métodos |
| `metodos/control_transitorio.py` | Método de control con picos cortos de RAM, más breves que el intervalo de muestreo del monitor |
| `diagnostico.py` | Diagnóstico de las rutas con la verdad terreno |
| `revision.py` | Distancia de Fréchet discreta por lotes, tolerancia de variabilidad, ARI por ámbito y muestra estratificada |
| `mapas.py` | Mapa interactivo de las rutas de un ámbito |
| `protocolo.py` | Plan de corridas medidas en bloques aleatorizados, chequeo previo y pausas por temperatura |
| `evaluacion.py` | Ruta base por par, recuperación, cobertura, precisión geométrica, clasificación de rutas, silueta e índice de eficiencia |
| `incremental.py` | Costo incremental por viaje y costo de procesar un ámbito |
| `comparacion.py` | Bootstrap pareado, empates, índice generalizado, cruces por volumen y árbol de decisión |

## Entorno

Python 3.13 con las dependencias de `requirements-lock.txt`, versiones exactas, o de `requirements.txt`, versiones mínimas. La instalación está en el README de la raíz.

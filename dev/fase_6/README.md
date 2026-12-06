# Fase 6. Evaluación de resultados

## Objetivo

Evaluar los tres métodos con tres criterios.

| Criterio | Métricas |
|---|---|
| Precisión | Precisión geométrica de la ruta representativa frente a la ruta base de cada par frecuente, y coeficiente de silueta con distancia de Fréchet |
| Desempeño | Tiempo de reloj, RAM y CPU bajo las mismas condiciones y con distintos volúmenes de datos |
| Aplicabilidad | Índice de eficiencia relativa, la precisión dividida por el tiempo y la RAM normalizados al máximo de los tres métodos |

Antes de medir se corrigen dos problemas de la medición de la Fase 4, y la medición de esta fase reemplaza a la de la Fase 4. Ningún parámetro de los métodos cambia.

## Insumos

- `fase_3/outputs/dataset_preparado/`.
- `fase_4/config.yaml`, de donde se toman los parámetros de los métodos con `paths.parametros_de`, sin copiarlos.
- `fase_4/outputs/metodo/` y `fase_4/data/03_autoencoder.pt`, el modelo de DTCD para el costo incremental.
- `fase_5/outputs/01_revision_rutas.csv`, para clasificar las rutas que no son de un par frecuente.
- `fase_2/outputs/muestra_sintetica/verdad_terreno*`, la referencia de la evaluación. La ruta base de cada par es su variante más usada.

Toda la fase corre con lo publicado. No lee ningún dato real.

## Medición completa

Desde `dev`, con el equipo conectado a la corriente, sin navegadores ni otras aplicaciones abiertas y sin usarlo mientras corre. En el equipo de las autoras tardó cerca de 4,5 horas.

```
.venv/Scripts/python.exe fase_6/medicion_completa.py
```

El lanzador hace el chequeo previo y no empieza si algo falla. Después borra las corridas anteriores y ejecuta los notebooks en orden, primero el 01, el 02 con `protocolo.relanzar` en true y el 03, y luego el 02, el 04 y el 05 con `relanzar` en false. Mientras corre le pide a Windows que no suspenda el equipo. El avance queda en `data/medicion_completa.log`.

## Notebooks

También se pueden ejecutar uno por uno desde `fase_6/notebooks`. Con `relanzar` en false, el valor del config, el notebook 02 solo lee y valida las corridas guardadas. Los notebooks 01 y 03 sí miden, así que necesitan las mismas condiciones del equipo.

| Notebook | Qué hace | Guarda |
|---|---|---|
| `01_correccion_y_control` | Corrección del cálculo de matrices por ámbito, controles de RAM, condiciones del equipo, regla de descarte y ventanas de tiempo | `outputs/01_control.json`, `data/ventanas/`, `data/verificacion/` y `data/control/` |
| `02_corridas_medidas` | Corridas medidas en bloques aleatorizados, o solo lectura y validación | `data/corridas/` y `outputs/02_*` |
| `03_desempeno` | Año completo, comparación con la Fase 4, escala con los viajes, costo por ámbito y costo incremental | `outputs/03_*` |
| `04_precision` | Ruta base, piso, precisión geométrica y sus sensibilidades, clasificación de rutas, silueta y semillas de DTCD | `outputs/04_*` y `data/04_silueta_viajes.parquet` |
| `05_aplicabilidad_y_matriz` | Índice y su sensibilidad, métricas por tramo de distancia, extrapolación y matriz de resultados | `outputs/05_*` |

## Precisión geométrica

El puntaje de cada par frecuente es 1 menos el exceso dividido por d_ref, limitado entre 0 y 1. El exceso es la distancia de Fréchet entre la ruta del método y la ruta base menos un piso, y nunca es negativo. El piso es la mediana de la distancia de Fréchet de los viajes del par a su ruta base, y d_ref vale 500 m.

## Salidas

| Archivo | Contenido |
|---|---|
| `05_matriz.csv` | Matriz de resultados, insumo de la Fase 7 |
| `01_control.json` | Corrección, controles de RAM, condiciones del equipo y regla de descarte |
| `02_corridas.csv` y `02_corridas.json` | Medición de cada corrida vigente, condiciones del equipo y validación |
| `03_desempeno_anio.csv` | Medianas del año completo por método |
| `03_escala.csv` | Tiempo, CPU y RAM por método y ventana de tiempo |
| `03_incremental.csv` y `03_costo_ambito.csv` | Costo incremental por viaje y costo de procesar un ámbito |
| `04_precision_pares.csv` | Precisión por método y par frecuente, 621 pares |
| `04_rutas_tipo.csv` | Clasificación de cada ruta |
| `05_indice_sensibilidad.csv` | Índice con sus componentes en cada variante |
| `05_tramos.csv` | Métricas por tramo de distancia |
| `05_extrapolacion.csv` | Costo estimado con 2 y 5 veces los viajes |
| `0N_*.json` | Resumen de cada notebook |
| `figuras/` | 9 figuras |

`data/` guarda las ventanas de tiempo, las corridas con sus salidas y metadatos, los controles, el registro de la medición y la silueta por viaje. Todo es de la muestra sintética.

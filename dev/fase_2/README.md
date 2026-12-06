# Fase 2. Generación de la muestra sintética

## Objetivo

Generar los viajes de una flota sintética de un año, con el mismo esquema que la muestra real, calibrados con los parámetros de la Fase 1 y validados contra ella con la prueba de Kolmogorov-Smirnov. La fase genera también la verdad terreno con la que se evalúan los métodos.

## Insumos

- `fase_1/outputs/calibration_params.json`, `distribuciones_empiricas.csv` e `intervalos_muestreo.csv`.
- `fase_1/data/viajes_od.parquet` y `puntos_limpios.parquet`, intermedios reales de la Fase 1. Los leen los ocho notebooks.
- `org_samples/`, la muestra real, que lee el notebook 07 para copiar los intervalos de transmisión.
- `recursos/osm/`, la red vial.

Esta fase necesita la muestra real, a través de `fase_1/data`, en todos sus notebooks. Nada de lo que publica tiene fechas, coordenadas ni lugares reales.

## Notebooks

Se ejecutan en orden desde `fase_2/notebooks`. En el equipo de las autoras la fase completa tardó cerca de hora y media, casi todo en los notebooks 04 y 05.

| Notebook | Qué hace | Guarda |
|---|---|---|
| `01_verificacion_tipo_dia` | Compara viajes laborables y no laborables y ajusta el factor de duración por tipo de día | `outputs/01_*` |
| `02_red_y_grafo` | Grafo dirigido para A*, conectividad, velocidad por clase de vía y función de costo | `data/red_dirigida.parquet` y `outputs/02_*` |
| `03_lugares_y_matriz` | Calendario de 2027, bases, rutinas, recorridos diarios encadenados y calibración de las distancias | `data/lugares.parquet`, `data/plan_viajes.parquet`, `data/rutinas.parquet` y `outputs/03_*` |
| `04_calibracion_perturbacion` | Desvío real respecto a la ruta óptima y barrido de la σ de perturbación por tipo de par | `outputs/04_*` |
| `05_rutas_base` | Variantes de los pares frecuentes y rutas de los viajes atípicos y circulares con A* | `data/rutas.parquet`, `data/plan_rutas.parquet`, `data/pares_frecuentes.parquet` y `outputs/05_rutas.json` |
| `06_calendario_y_viajes` | Duración, detenciones, jornadas y hora de cada viaje | `data/viajes_tiempos.parquet` y `outputs/06_horarios.json` |
| `07_puntos_gps` | Puntos GPS con ruido e intervalos reales, muestra sintética y verdad terreno | `outputs/muestra_sintetica/`, `data/puntos_sinteticos.parquet` y `outputs/07_puntos.json` |
| `08_validacion` | Prueba de Kolmogorov-Smirnov contra la muestra real, variabilidad de ruta y plausibilidad | `outputs/08_*` |

## Parámetros principales del config

| Parámetro | Valor |
|---|---|
| Vehículos y año | 20 vehículos en 2027 |
| σ de perturbación del costo de las vías, `perturbacion.sigma` | 0,6 en pares frecuentes y 0,8 en atípicos |
| Semilla | 42 |

El notebook 04 se detiene si su calibración no coincide con la σ de perturbación del config.

## Salidas

| Archivo | Contenido |
|---|---|
| `muestra_sintetica/` | Muestra sintética y verdad terreno, descritas en su propio README |
| `08_validacion_ks.csv` | Resultado de la prueba de Kolmogorov-Smirnov por variable |
| `01_*` a `08_*` | Resultados de cada notebook |
| `figuras/` | 8 figuras |

`data/` guarda los intermedios sintéticos. `puntos_sinteticos.parquet` no se publica por tamaño y ningún notebook posterior lo lee. La misma muestra está en `muestra_sintetica/historial_sintetico.csv.gz`.

# Fase 1. Exploración de la muestra real

## Objetivo

Limpiar la muestra real, validar sus viajes y extraer los parámetros que la Fase 2 necesita para generar la muestra sintética.

## Insumos

- `org_samples/history_kc.csv` y `org_samples/trips_kc.csv`, la muestra real. No se publica, su esquema está en `org_samples/README.md`.
- `recursos/osm/`, la red vial, solo para la σ del ruido GPS del notebook 05.

Esta fase necesita la muestra real en todos sus notebooks.

## Notebooks

Se ejecutan en orden desde `fase_1/notebooks`. Cada uno lee lo que el anterior guardó en `data`.

| Notebook | Qué hace | Guarda |
|---|---|---|
| `01_calidad_datos` | Diagnóstico de calidad sin modificar los datos | `outputs/01_diagnostico_calidad.json` |
| `02_asignacion_y_limpieza` | Descarta viajes traslapados, limpia los puntos, los asigna a los viajes y calcula métricas por viaje | `data/puntos_limpios.parquet`, `data/viajes_metricas.parquet` y `outputs/02_*` |
| `03_calibracion_umbrales` | Velocidad máxima plausible, artefactos, viajes circulares, viaje mínimo y detención en los extremos | `data/viajes_marcados.parquet` y `outputs/03_*` |
| `04_lugares_y_pares_od` | Lugares por enlace completo, matriz origen destino y pares frecuentes | `data/viajes_od.parquet` y `outputs/04_*` |
| `05_parametros_calibracion` | Distancia y duración, intervalo de muestreo, ruido GPS, variabilidad de ruta y patrón temporal | `outputs/calibration_params.json`, `outputs/distribuciones_empiricas.csv` y `outputs/intervalos_muestreo.csv` |

## Parámetros principales del config

| Parámetro | Valor |
|---|---|
| Velocidad máxima plausible | 160 km/h |
| Diámetro máximo de un lugar | 500 m |
| Viajes mínimos de un par frecuente | 3 |
| Viaje mínimo útil | Se calibra con los escenarios de `min_trip` y se aplica en la Fase 3 con 300 m y 8 puntos |

## Salidas

| Archivo | Contenido |
|---|---|
| `calibration_params.json` | Parámetros que usa la Fase 2 |
| `distribuciones_empiricas.csv` | Valores por viaje, sin coordenadas, para la prueba de Kolmogorov-Smirnov de la Fase 2 |
| `intervalos_muestreo.csv` | Intervalos entre transmisiones dentro de los viajes |
| `04_pares_od.csv` | Pares origen destino con identificadores anónimos |
| `01_*` a `05_*` | Diagnóstico, registro de limpieza, barridos de umbrales y sensibilidades |
| `figuras/` | 18 figuras, ninguna con coordenadas |

## Datos privados

`data/` guarda los intermedios con coordenadas reales y no se publica. Se regenera con los notebooks 02 a 04. `data/revision_privada/` guarda figuras de trayectorias reales para la revisión visual, que tampoco se publican. Las salidas de esta carpeta solo tienen agregados.

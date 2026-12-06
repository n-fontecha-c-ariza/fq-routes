# Fase 3. Preparación y limpieza de los datos

## Objetivo

Dejar la muestra sintética lista para los tres métodos. Se limpia con la misma cadena de la Fase 1, como si fueran datos reales de una flota, se aplica el viaje mínimo y se reparten los viajes en grupos de comparación por zonas, para que los métodos no comparen todos los pares.

## Insumos

- `fase_2/outputs/muestra_sintetica/historial_sintetico.csv.gz` y `viajes_sinteticos.csv`.
- `fase_1/config.yaml`, la única fuente de los umbrales de limpieza y de artefactos.
- `fase_1/data/viajes_od.parquet`, extremos de los viajes reales, para medir en el notebook 02 cuánto se dispersa un mismo lugar. Solo se publica la distribución.
- `fase_2/outputs/muestra_sintetica/verdad_terreno.csv`, solo para el diagnóstico al final de cada notebook.

El notebook 02 necesita la muestra real a través de `fase_1/data`. Los notebooks 01 y 03 corren con lo publicado.

## Notebooks

Se ejecutan en orden desde `fase_3/notebooks`.

| Notebook | Qué hace | Guarda |
|---|---|---|
| `01_limpieza` | Viajes traslapados, limpieza de puntos, artefactos, viaje mínimo y tabla en cascada | `data/viajes_limpios.parquet`, `data/puntos_limpios.parquet` y `outputs/01_*` |
| `02_zonas` | Enlace completo sobre los extremos, barrido del diámetro de zona y elección | `data/zonas_por_viaje.parquet` y `outputs/02_*` |
| `03_dataset_preparado` | Reúne viajes, puntos y grupos, los verifica y resume tamaños y costo | `outputs/dataset_preparado/` y `outputs/03_dataset_preparado.json` |

## Parámetros principales del config

| Parámetro | Valor |
|---|---|
| Viaje mínimo | 300 m y 8 puntos |
| Diámetro de zona, `zonas.diametro_km` | 2 km |

El notebook 02 se detiene si su barrido elige otro diámetro.

## Dataset preparado, entrada de la Fase 4

| Archivo de outputs/dataset_preparado | Una fila por | Columnas principales |
|---|---|---|
| `viajes.parquet` | Viaje, 45.357 | `trip_id`, `vehicle_id`, fechas, distancia, duración, puntos, extremos, lugares, zonas, `circular` y `grupo` |
| `puntos.parquet` | Punto, 2.583.595 | `trip_id`, `vehicle_id`, `ts`, `lat`, `lng` y `speed`, ordenados por viaje y hora |
| `grupos.parquet` | Grupo | `grupo`, zonas, viajes, vehículos, puntos y costo de comparación |

`grupo` es el par dirigido de zona de origen a zona de destino para toda la flota. El grupo -1 reúne los viajes circulares.

## Salidas

| Archivo | Contenido |
|---|---|
| `01_cascada_limpieza.csv` | Lo eliminado y lo que queda tras cada paso |
| `01_limpieza.json` | Cascada, artefactos, viaje mínimo y diagnóstico |
| `02_barrido_zonas.csv` | Métricas por diámetro de zona |
| `02_zonas.json` | Dispersión de los extremos reales, elección del diámetro y diagnóstico |
| `03_dataset_preparado.json` | Tamaños, grupos, costo y verificaciones del dataset |
| `figuras/` | 3 figuras |

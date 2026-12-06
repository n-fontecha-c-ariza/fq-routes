# Muestra real

Esta carpeta guarda la muestra GPS real con la que se calibró la generación sintética. Para ejecutar las Fases 1 y 2 hay que poner aquí dos archivos con estos nombres exactos, que son los que esperan `dev/fase_1/config.yaml` y `dev/fase_2/config.yaml`.

| Archivo | Contenido | Filas de la muestra original |
|---|---|---|
| `history_kc.csv` | Historial GPS, una fila por transmisión | 93.053 |
| `trips_kc.csv` | Viajes que delimita la plataforma, una fila por viaje | 766 |

## Formato

Los dos archivos son CSV en UTF-8, separados por coma y con encabezado. Los textos con comas van entre comillas. Las fechas tienen el formato `AAAA-MM-DD HH:MM:SS`, en hora local de Colombia y sin zona horaria. Los tipos son los que fija `dev/src/fqroutes/io.py`.

## history_kc.csv

| Campo | Tipo | Descripción |
|---|---|---|
| `vehicle_id` | texto | Identificador del vehículo |
| `generateTime` | fecha y hora | Momento de la transmisión. El código lo renombra a `ts` |
| `lat` | decimal | Latitud en grados WGS84 |
| `lng` | decimal | Longitud en grados WGS84 |
| `address` | texto | Dirección aproximada que entrega la plataforma |
| `mileage` | decimal | Odómetro en km, con resolución de 0,1 km |
| `speed` | decimal | Velocidad reportada en km/h |

## trips_kc.csv

| Campo | Tipo | Descripción |
|---|---|---|
| `vehicle_id` | texto | Identificador del vehículo |
| `trip_id` | entero | Identificador único del viaje |
| `started_on` | fecha y hora | Inicio del viaje |
| `ended_on` | fecha y hora | Fin del viaje |
| `start_latitude` | decimal | Latitud del inicio |
| `end_latitude` | decimal | Latitud del fin |
| `start_longitude` | decimal | Longitud del inicio |
| `end_longitude` | decimal | Longitud del fin |
| `start_address` | texto | Dirección aproximada del inicio |
| `end_address` | texto | Dirección aproximada del fin |
| `elapsed_time_seconds` | decimal | Duración total en segundos, incluye el motor encendido detenido en los extremos |
| `idle_time_seconds` | decimal | Tiempo detenido con el motor encendido, en segundos |
| `distance` | decimal | Distancia reportada por la plataforma en km |

El historial no tiene columna de viaje. La función `assign_trip_ids` de `dev/src/fqroutes/trips.py` asigna cada punto al viaje cuyo intervalo entre `started_on` y `ended_on` lo contiene, en el notebook 02 de la Fase 1.

## Usar datos propios

Cualquier par de archivos con este esquema sirve para ejecutar el experimento completo. La muestra sintética publicada tiene el mismo formato y sirve de ejemplo. `dev/fase_2/outputs/muestra_sintetica/historial_sintetico.csv.gz` tiene el esquema de `history_kc.csv` y `viajes_sinteticos.csv` el de `trips_kc.csv`, con las direcciones vacías.

Los umbrales del área válida y de la red vial están en `dev/fase_1/config.yaml`. Con datos de otra región hay que ajustar los rectángulos de `network` y volver a extraer la red vial.

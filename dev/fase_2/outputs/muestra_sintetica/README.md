# Muestra sintética

Conjunto de datos público del experimento, generado por la Fase 2. Simula una flota laboral de 20 vehículos durante 2027 sobre la red vial de OpenStreetMap. Sus lugares están a más de 500 m de los lugares habituales del vehículo real, así que no revela datos personales.

| Archivo | Una fila por | Filas |
|---|---|---|
| `historial_sintetico.csv.gz` | Punto GPS | 3.243.427 |
| `viajes_sinteticos.csv` | Viaje | 46.346 |
| `verdad_terreno.csv` | Viaje | 46.346 |
| `verdad_terreno_rutas_frecuentes.geojson` | Variante de ruta de un par frecuente | 1.216 |

Los dos primeros archivos tienen el mismo esquema que la muestra real, descrito en `org_samples/README.md`, y son la entrada de la Fase 3. Las direcciones van vacías. El historial está comprimido con gzip y pandas lo lee directamente.

## Verdad terreno

Los métodos no leen la verdad terreno. Solo se usa para diagnosticar en las Fases 3 a 5 y para evaluar en las Fases 6 y 7.

| Campo de verdad_terreno.csv | Descripción |
|---|---|
| `trip_id` | Identificador del viaje, el mismo de `viajes_sinteticos.csv` |
| `vehicle_id` | Vehículo, de `SV01` a `SV20` |
| `fecha` | Día del viaje |
| `tipo_dia` | `laborable`, `sabado` o `domingo_festivo` |
| `frecuente` | Verdadero si el viaje pertenece a un par frecuente |
| `circular` | Verdadero si el viaje sale y vuelve al mismo lugar |
| `lugar_origen` y `lugar_destino` | Identificadores de los lugares sintéticos |
| `par` | Par de lugares de origen a destino |
| `par_frecuente_id` | Identificador del par frecuente, -1 en los viajes atípicos |
| `variante` | Número de la variante de ruta dentro del par |
| `rutina_id` | Rutina que genera el viaje, -1 en los atípicos |
| `periodicidad` | `semanal`, `quincenal` o `mensual`, vacía en los atípicos |
| `route_id` | Ruta usada. Las de los pares frecuentes están en el GeoJSON |

| Campo de verdad_terreno_rutas_frecuentes.geojson | Descripción |
|---|---|
| `route_id` | Identificador de la ruta |
| `par_frecuente_id` | Par frecuente al que pertenece |
| `variante` | Número de la variante dentro del par |
| `viajes` | Viajes que usan esa variante |
| `geometry` | Polilínea de la ruta en coordenadas WGS84 |

La verdad terreno tiene 621 pares frecuentes. La ruta base de cada par en la evaluación es su variante más usada.

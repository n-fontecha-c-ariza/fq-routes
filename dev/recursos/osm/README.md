# Red vial de OpenStreetMap

La red vial del experimento sale del extracto de Colombia de OpenStreetMap que publica Geofabrik. Se lee de un archivo local, sin consultar ningún servicio externo.

## Archivos

| Archivo | Se publica | Contenido |
|---|---|---|
| `colombia-latest.osm.pbf` | No, pesa unos 317 MB | Extracto completo de Colombia |
| `aristas_bogota.parquet` | Sí | 284.265 aristas de Bogotá con todas las vías vehiculares |
| `aristas_region.parquet` | Sí | 194.475 aristas de la región solo con vías principales |

## Descarga del extracto

Página de Geofabrik con el extracto de Colombia.

https://download.geofabrik.de/south-america/colombia.html

Archivo directo.

https://download.geofabrik.de/south-america/colombia-latest.osm.pbf

Se guarda en esta carpeta, `dev/recursos/osm/`, con el nombre exacto `colombia-latest.osm.pbf`, que es el que esperan los config de las Fases 1, 2 y 5. Desde la carpeta `dev`.

```
curl -L -o recursos/osm/colombia-latest.osm.pbf https://download.geofabrik.de/south-america/colombia-latest.osm.pbf
```

El extracto que se usó en el experimento se descargó el 2026-10-13.

## Cachés de aristas

La función `get_edges` de `dev/src/fqroutes/network.py` usa primero las dos cachés. Solo si falta una la extrae del pbf con `pyrosm` y la guarda aquí.

| Caché | Recorte | Vías |
|---|---|---|
| `aristas_bogota.parquet` | `network.bogota_bbox` del config de la Fase 1 | Todas las vías vehiculares |
| `aristas_region.parquet` | `network.region_bbox` del config de la Fase 1 | Las clases de `network.region_highways`, vías principales |

Las dos tienen las columnas `id`, `u`, `v`, `highway`, `oneway` y `geometry`, en coordenadas WGS84. `get_edges` las proyecta a UTM 18N al leerlas. Cada fila es una arista entre dos nodos de la red, la unidad que usa A* en la Fase 2.

## Cuándo hace falta el pbf

- Las Fases 2 y 5 corren solo con las cachés.
- El notebook 05 de la Fase 1 revisa si existe el pbf antes de calcular la σ del ruido GPS. Sin el archivo deja ese cálculo como pendiente.
- Para regenerar las cachés o usar otra región.

Un extracto descargado en otra fecha tiene cambios en la red. Si se borran las cachés y se regeneran con un extracto nuevo, la red vial y los resultados de las Fases 2 a 7 cambian. Para reproducir el experimento hay que conservar las cachés publicadas.

## Créditos

Datos de OpenStreetMap, colaboradores de OpenStreetMap, disponibles bajo la licencia Open Database License.

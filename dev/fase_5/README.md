# Fase 5. Exploración de resultados

## Objetivo

Comprobar, antes de la evaluación formal, que las salidas de los tres métodos tienen sentido. Se revisan las rutas frecuentes de cada método en mapas y con pruebas automáticas, y los metadatos de ejecución para detectar picos de consumo o tiempos desproporcionados. No se vuelve a ejecutar ningún método.

## Insumos

- `fase_4/outputs/metodo/`, asignaciones, rutas, metadatos y series de RAM y CPU.
- `fase_4/data/metodo/rep_k/`, las 3 repeticiones de cada método.
- `fase_3/outputs/dataset_preparado/`.
- `recursos/osm/`, las cachés de la red vial.
- `fase_2/outputs/muestra_sintetica/verdad_terreno*`, solo para el diagnóstico y una capa apagada de los mapas.

Toda la fase corre con lo publicado. No lee ningún dato real.

## Notebooks

Se ejecutan en orden desde `fase_5/notebooks`.

| Notebook | Qué hace | Guarda |
|---|---|---|
| `01_rutas` | Revisión automática de los 4.770 medoides, sensibilidad, muestra estratificada de 30 ámbitos, mapas y diagnóstico | `outputs/01_*`, `outputs/mapas/` y `data/01_frechet_viajes.parquet` |
| `02_metadatos` | Repeticiones, etapas, perfiles de RAM y CPU, reglas de comportamiento atípico y variación de DTCD | `outputs/02_metadatos.json` |

Las reglas para marcar casos están en `config.yaml` y se fijaron antes de calcular.

## Salidas

| Archivo | Una fila por | Contenido |
|---|---|---|
| `01_revision_rutas.csv` | Ruta, 4.770 | Longitudes, cuota del par de lugares, fracción fuera de la red, distancia de Fréchet al medoide y marcas |
| `01_sensibilidad_marcas.csv` | Umbral | Rutas marcadas por método con otros umbrales |
| `01_muestra_ambitos.csv` | Ámbito de la muestra, 30 | Estrato, viajes, distancia, ARI medio, rutas por método y marcas |
| `01_rutas.json` | Resumen | Resumen del notebook 01 |
| `02_metadatos.json` | Resumen | Repeticiones, perfiles, reglas, picos de RAM y variación de DTCD |
| `mapas/index.html` | Índice | Enlaces a los 30 mapas |
| `mapas/ambito_id.html` | Ámbito de la muestra | Mapa interactivo con una capa por método y la capa de la verdad terreno apagada |
| `figuras/` | | 5 figuras |

Los mapas cargan las teselas de OpenStreetMap desde internet al abrirlos.

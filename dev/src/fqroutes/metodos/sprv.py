"""SPRV, Superposición de Polígonos de Recorrido Vial, el método 2 de la Fase 4.

1. El polígono de cada viaje es un buffer de ancho_m metros alrededor de su polilínea
   cruda en metros, es decir los puntos limpios sin remuestrear ni red vial.
2. La coincidencia geométrica entre dos viajes del mismo ámbito es el índice de Jaccard de sus
   polígonos, área de la intersección / área de la unión. La distancia es 1 - coincidencia.
3. Agrupamiento jerárquico de enlace completo en cada ámbito, cortado en
   1 - coincidencia_min, así todos los viajes de un agrupamiento coinciden entre sí al
   menos en esa fracción. Los agrupamientos con >= min_pts viajes son rutas frecuentes y los
   demás viajes son ruido.
4. La ruta representativa es el medoide según 1 - coincidencia.

Las intersecciones usan las funciones vectorizadas de shapely sobre GEOS, que liberan el GIL,
en 4 hilos. La construcción de los polígonos en poligonos corre en un solo hilo, unos
15 s con el año completo, cerca del 5 % del tiempo del método. Es un costo de esta
implementación, que se podría paralelizar por bloques como las intersecciones.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import shapely
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from ..salidas import medoide
from ..trayectorias import matrices_por_ambito, pares_por_ambito, trayectorias_xy

# Segmentos por cuarto de círculo en las esquinas redondeadas del buffer, shapely usa 8 por
# defecto. Con 4 el área de un círculo queda a < 2,6 % de la exacta y el polígono es la mitad
# de pesado.
QUAD_SEGS = 4


def poligonos(viajes: pd.DataFrame, puntos: pd.DataFrame, ancho_m: float, comun: dict) -> np.ndarray:
    """Buffer de cada polilínea cruda, en el orden de viajes."""
    tray = trayectorias_xy(puntos, viajes["trip_id"], comun["proyeccion_lat0"], comun["proyeccion_lon0"])
    trays = [tray[t] for t in viajes["trip_id"]]
    idx = np.repeat(np.arange(len(trays)), [len(t) for t in trays])
    lineas = shapely.linestrings(np.vstack(trays), indices=idx)
    return shapely.buffer(lineas, ancho_m, quad_segs=QUAD_SEGS)


def _interseccion(polys, ia, ib):
    return shapely.area(shapely.intersection(polys[ia], polys[ib]))


def coincidencias(polys: np.ndarray, ia: np.ndarray, ib: np.ndarray, hilos: int, bloque: int = 20000) -> np.ndarray:
    """Jaccard de cada par ia[k], ib[k]. Los pares cuyos rectángulos no se tocan valen 0."""
    area = shapely.area(polys)
    b = shapely.bounds(polys)
    toca = ((b[ia, 0] <= b[ib, 2]) & (b[ib, 0] <= b[ia, 2]) & (b[ia, 1] <= b[ib, 3]) & (b[ib, 1] <= b[ia, 3]))
    inter = np.zeros(len(ia))
    sel = np.flatnonzero(toca)
    trozos = [sel[k:k + bloque] for k in range(0, len(sel), bloque)]
    with ThreadPoolExecutor(hilos) as ex:
        for t, v in zip(trozos, ex.map(lambda t: _interseccion(polys, ia[t], ib[t]), trozos)):
            inter[t] = v
    return inter / (area[ia] + area[ib] - inter)


def distancias(viajes: pd.DataFrame, puntos: pd.DataFrame, ancho_m: float, comun: dict, hilos: int):
    polys = poligonos(viajes, puntos, ancho_m, comun)
    amb = viajes["ambito"].to_numpy()
    ia, ib = pares_por_ambito(amb)
    d = 1.0 - coincidencias(polys, ia, ib, hilos)
    return amb, ia, ib, d


def agrupar(viajes: pd.DataFrame, mats: dict, coincidencia_min: float, min_pts: int):
    """Enlace completo por ámbito, corte en 1 - coincidencia_min, y medoide de cada ruta."""
    trip = viajes["trip_id"].to_numpy()
    etiquetas = np.full(len(viajes), -1, dtype=np.int64)
    medoides, siguiente = {}, 0
    for a in sorted(mats):
        idx, D = mats[a]
        lab = fcluster(linkage(squareform(D, checks=False), method="complete"), 1.0 - coincidencia_min, criterion="distance")
        for k in np.unique(lab):
            miembros = np.flatnonzero(lab == k)
            if len(miembros) < min_pts:
                continue
            etiquetas[idx[miembros]] = siguiente
            medoides[siguiente] = int(trip[idx[miembros[medoide(D[np.ix_(miembros, miembros)])]]])
            siguiente += 1
    return pd.Series(etiquetas, index=trip), medoides


def ejecutar(viajes, puntos, params, comun, med, todos=None):
    with med.etapa("poligonos_y_coincidencias"):
        amb, ia, ib, d = distancias(viajes, puntos, params["ancho_m"], comun, comun["hilos"])
        mats = matrices_por_ambito(amb, ia, ib, d)
    with med.etapa("agrupamiento_y_medoides"):
        etiquetas, medoides = agrupar(viajes, mats, params["coincidencia_min"], comun["min_pts"])
    return etiquetas, medoides, {"pares": int(len(d)), "pares_sin_contacto": int((d == 1.0).sum())}

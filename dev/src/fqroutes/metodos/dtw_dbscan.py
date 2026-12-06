"""DTW+DBSCAN, el método 1 de la Fase 4.

1. Cada viaje se proyecta a metros y se remuestrea con un punto cada paso_m metros de
   recorrido.
2. Dentro de cada ámbito se calcula la DTW entre todos los pares de viajes, **normalizada por
   la longitud del camino de alineación**. Es la distancia media en metros entre los puntos
   alineados, así un mismo eps sirve para viajes cortos y largos.
3. DBSCAN con la matriz precalculada, eps_m y min_pts en cada ámbito.
4. La ruta representativa de cada agrupamiento es su medoide según la DTW.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit, prange
from sklearn.cluster import DBSCAN

from ..salidas import medoide
from ..trayectorias import concatenar, matrices_por_ambito, pares_por_ambito, remuestrear_paso, trayectorias_xy


@njit(cache=True)
def dtw_normalizada(a: np.ndarray, b: np.ndarray) -> float:
    """DTW con distancia euclidiana, dividida por el número de pasos del camino óptimo.

    Usa programación dinámica por filas con memoria O(m). En empates de costo se prefiere la
    diagonal, que da el camino más corto.
    """
    n, m = a.shape[0], b.shape[0]
    inf = np.inf
    pc = np.full(m + 1, inf)
    pl = np.zeros(m + 1, dtype=np.int64)
    cc = np.full(m + 1, inf)
    cl = np.zeros(m + 1, dtype=np.int64)
    pc[0] = 0.0
    for i in range(1, n + 1):
        cc[0] = inf
        ax, ay = a[i - 1, 0], a[i - 1, 1]
        for j in range(1, m + 1):
            dx = ax - b[j - 1, 0]
            dy = ay - b[j - 1, 1]
            d = np.sqrt(dx * dx + dy * dy)
            best, lb = pc[j - 1], pl[j - 1]  # diagonal
            if pc[j] < best:  # arriba
                best, lb = pc[j], pl[j]
            if cc[j - 1] < best:  # izquierda
                best, lb = cc[j - 1], cl[j - 1]
            cc[j] = d + best
            cl[j] = lb + 1
        pc, cc = cc, pc
        pl, cl = cl, pl
        pc[0] = inf
    return pc[m] / pl[m]


@njit(parallel=True, cache=True)
def dtw_pares(coords: np.ndarray, inicio: np.ndarray, fin: np.ndarray, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    """DTW normalizada de cada par ia[k], ib[k], con las trayectorias concatenadas en coords."""
    out = np.empty(ia.shape[0])
    for k in prange(ia.shape[0]):
        i, j = ia[k], ib[k]
        out[k] = dtw_normalizada(coords[inicio[i]:fin[i]], coords[inicio[j]:fin[j]])
    return out


def preparar(params: dict, comun: dict) -> None:
    """Compila los núcleos de numba con datos mínimos, fuera de la medición."""
    c = np.zeros((4, 2))
    dtw_pares(c, np.array([0, 2]), np.array([2, 4]), np.array([0]), np.array([1]))


def distancias(viajes: pd.DataFrame, puntos: pd.DataFrame, paso_m: float | None, comun: dict):
    """Trayectorias remuestreadas, pares y DTW normalizada. paso_m=None usa los puntos crudos."""
    tray = trayectorias_xy(puntos, viajes["trip_id"], comun["proyeccion_lat0"], comun["proyeccion_lon0"])
    trays = [tray[t] if paso_m is None else remuestrear_paso(tray[t], paso_m) for t in viajes["trip_id"]]
    coords, ini, fin = concatenar(trays)
    amb = viajes["ambito"].to_numpy()
    ia, ib = pares_por_ambito(amb)
    d = dtw_pares(coords, ini, fin, ia, ib)
    return amb, ia, ib, d, int(sum(len(t) for t in trays))


def agrupar(viajes: pd.DataFrame, mats: dict, eps_m: float, min_pts: int):
    """DBSCAN por ámbito y medoide de cada agrupamiento. Ids de ruta únicos en el método."""
    trip = viajes["trip_id"].to_numpy()
    etiquetas = np.full(len(viajes), -1, dtype=np.int64)
    medoides, siguiente = {}, 0
    for a in sorted(mats):
        idx, D = mats[a]
        lab = DBSCAN(eps=eps_m, min_samples=min_pts, metric="precomputed").fit_predict(D)
        for k in range(lab.max() + 1):
            miembros = np.flatnonzero(lab == k)
            etiquetas[idx[miembros]] = siguiente
            medoides[siguiente] = int(trip[idx[miembros[medoide(D[np.ix_(miembros, miembros)])]]])
            siguiente += 1
    return pd.Series(etiquetas, index=trip), medoides


def ejecutar(viajes, puntos, params, comun, med, todos=None):
    with med.etapa("distancias"):
        amb, ia, ib, d, n_puntos = distancias(viajes, puntos, params["paso_m"], comun)
        mats = matrices_por_ambito(amb, ia, ib, d)
    with med.etapa("agrupamiento_y_medoides"):
        etiquetas, medoides = agrupar(viajes, mats, params["eps_m"], comun["min_pts"])
    return etiquetas, medoides, {"pares": int(len(d)), "puntos_remuestreados": n_puntos}

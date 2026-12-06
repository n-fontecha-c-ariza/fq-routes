"""Costo incremental por viaje y costo por ámbito de los tres métodos, medidos en la Fase 6.

Ninguno de los tres métodos está descrito como incremental. Aquí se aplica cada uno a un
viaje nuevo de la forma más directa, solo para medir el costo.

- Asignación. El viaje nuevo se compara con los viajes de su ámbito y toma una ruta
  existente o queda como ruido, sin reagrupar.
  - En DTW+DBSCAN se calcula la distancia DTW contra los viajes del ámbito y se toma la ruta
    del punto núcleo más cercano a menos de eps, que es la regla de DBSCAN para un punto frontera.
  - En SPRV se calculan el polígono y la coincidencia con los viajes del ámbito, y se toma la
    ruta con la que coincide al menos en coincidencia_min con todos sus viajes, que es el
    criterio del enlace completo.
  - En DTCD el codificador ya entrenado da su embedding y se aplica la misma regla que en DTW+DBSCAN.
- Reagrupamiento del ámbito. Incluye las distancias del viaje nuevo y volver a agrupar todo
  su ámbito y calcular los medoides. En DTCD no incluye reentrenar el modelo.

El estado previo, que es el ámbito sin el viaje y ya agrupado, se prepara fuera de la medición.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import shapely
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import DBSCAN

from .metodos import dtw_dbscan, sprv
from .salidas import medoide
from .trayectorias import remuestrear_n, remuestrear_paso


def _medoides(D: np.ndarray, lab: np.ndarray) -> dict:
    return {k: int(np.flatnonzero(lab == k)[medoide(D[np.ix_(lab == k, lab == k)])]) for k in np.unique(lab[lab >= 0])}


def asignar_nucleo(d_nuevo: np.ndarray, lab: np.ndarray, nucleo: np.ndarray, eps: float) -> int:
    """Ruta del punto núcleo más cercano a menos de eps, o -1."""
    cand = np.flatnonzero(nucleo & (d_nuevo <= eps))
    return int(lab[cand[np.argmin(d_nuevo[cand])]]) if len(cand) else -1


def asignar_completo(c_nuevo: np.ndarray, lab: np.ndarray, coincidencia_min: float) -> int:
    """Ruta con la que el viaje coincide al menos coincidencia_min con todos sus viajes, eligiendo
    la de mayor coincidencia mínima, o -1."""
    mejor, ruta = -1.0, -1
    for k in np.unique(lab[lab >= 0]):
        c = c_nuevo[lab == k].min()
        if c >= coincidencia_min and c > mejor:
            mejor, ruta = c, int(k)
    return ruta


def _dbscan(D, eps, min_pts):
    db = DBSCAN(eps=eps, min_samples=min_pts, metric="precomputed").fit(D)
    nucleo = np.zeros(len(D), dtype=bool)
    nucleo[db.core_sample_indices_] = True
    return db.labels_, nucleo


def _completo(D, coincidencia_min, min_pts):
    lab = fcluster(linkage(squareform(D, checks=False), method="complete"), 1.0 - coincidencia_min, criterion="distance")
    tam = pd.Series(lab).map(pd.Series(lab).value_counts()).to_numpy()
    return np.where(tam >= min_pts, lab, -1)


# --- DTW+DBSCAN ----------------------------------------------------------------------------
def dtw_ambito(xy_amb: list[np.ndarray], paso_m: float):
    """Matriz de distancias DTW normalizadas de un ámbito, a partir de trayectorias crudas en metros."""
    trays = [remuestrear_paso(x, paso_m) for x in xy_amb]
    coords, ini, fin = dtw_dbscan.concatenar(trays)
    n = len(trays)
    r, c = np.triu_indices(n, k=1)
    d = dtw_dbscan.dtw_pares(coords, ini, fin, r, c)
    D = np.zeros((n, n))
    D[r, c] = d
    D[c, r] = d
    return D, trays


def previo_dtw(xy_amb: list[np.ndarray], params: dict):
    """Matriz y trayectorias de todo el ámbito, el estado previo calculado fuera de la medición."""
    return dtw_ambito(xy_amb, params["paso_m"])


def incremental_dtw(xy_amb: list[np.ndarray], k: int, params: dict, min_pts: int, previo=None) -> dict:
    """Agrega el viaje k a su ámbito, con los demás ya agrupados. Devuelve tiempos y ruta.

    previo es el resultado de previo_dtw, para no recalcularlo en cada viaje del mismo ámbito.
    """
    D, trays = previo or previo_dtw(xy_amb, params)
    otros = np.delete(np.arange(len(xy_amb)), k)
    lab, nucleo = _dbscan(D[np.ix_(otros, otros)], params["eps_m"], min_pts)
    t0 = time.perf_counter()
    t_nuevo = remuestrear_paso(xy_amb[k], params["paso_m"])
    coords, ini, fin = dtw_dbscan.concatenar([t_nuevo] + [trays[i] for i in otros])
    d = dtw_dbscan.dtw_pares(coords, ini, fin, np.zeros(len(otros), dtype=np.int64), np.arange(1, len(otros) + 1))
    ruta = asignar_nucleo(d, lab, nucleo, params["eps_m"])
    t_asig = time.perf_counter() - t0
    Dn = np.zeros((len(xy_amb), len(xy_amb)))
    Dn[np.ix_(otros, otros)] = D[np.ix_(otros, otros)]
    Dn[k, otros] = d
    Dn[otros, k] = d
    labn, _ = _dbscan(Dn, params["eps_m"], min_pts)
    _medoides(Dn, labn)
    t_reag = time.perf_counter() - t0
    return {"asignacion_s": t_asig, "reagrupamiento_s": t_reag, "ruta_otros": ruta,
            "miembros": otros[lab == ruta] if ruta >= 0 else np.array([], dtype=int)}


# --- SPRV ----------------------------------------------------------------------------------
def previo_sprv(xy_amb: list[np.ndarray], params: dict, hilos: int):
    """Matriz y polígonos de todo el ámbito, el estado previo calculado fuera de la medición."""
    n = len(xy_amb)
    polys = shapely.buffer(shapely.linestrings(np.vstack(xy_amb), indices=np.repeat(np.arange(n), [len(x) for x in xy_amb])),
                           params["ancho_m"], quad_segs=sprv.QUAD_SEGS)
    r, c = np.triu_indices(n, k=1)
    dd = 1.0 - sprv.coincidencias(polys, r, c, hilos)
    D = np.zeros((n, n))
    D[r, c] = dd
    D[c, r] = dd
    return D, polys


def incremental_sprv(xy_amb: list[np.ndarray], k: int, params: dict, min_pts: int, hilos: int, previo=None) -> dict:
    n = len(xy_amb)
    D, polys = previo or previo_sprv(xy_amb, params, hilos)
    otros = np.delete(np.arange(n), k)
    lab = _completo(D[np.ix_(otros, otros)], params["coincidencia_min"], min_pts)
    t0 = time.perf_counter()
    p = shapely.buffer(shapely.linestrings(xy_amb[k]), params["ancho_m"], quad_segs=sprv.QUAD_SEGS)
    pol = np.concatenate([[p], polys[otros]])
    d = 1.0 - sprv.coincidencias(pol, np.zeros(len(otros), dtype=np.int64), np.arange(1, len(otros) + 1), hilos)
    ruta = asignar_completo(1.0 - d, lab, params["coincidencia_min"])
    t_asig = time.perf_counter() - t0
    Dn = np.zeros((n, n))
    Dn[np.ix_(otros, otros)] = D[np.ix_(otros, otros)]
    Dn[k, otros] = d
    Dn[otros, k] = d
    labn = _completo(Dn, params["coincidencia_min"], min_pts)
    _medoides(Dn, labn)
    t_reag = time.perf_counter() - t0
    return {"asignacion_s": t_asig, "reagrupamiento_s": t_reag, "ruta_otros": ruta,
            "miembros": otros[lab == ruta] if ruta >= 0 else np.array([], dtype=int)}


# --- DTCD ----------------------------------------------------------------------------------
def normalizacion_ambito(xy_amb: list[np.ndarray], n_puntos: int) -> tuple[np.ndarray, float]:
    """Centro y escala del ámbito, como en fqroutes.metodos.dtcd.secuencias."""
    X = np.stack([remuestrear_n(x, n_puntos) for x in xy_amb])
    centro = X.reshape(-1, 2).mean(axis=0)
    escala = max(float(np.sqrt(((X - centro) ** 2).sum() / (len(X) * n_puntos) / 2)), 1.0)
    return centro, escala


def previo_dtcd(xy_amb: list[np.ndarray], modelo, params: dict, centro: np.ndarray, escala: float):
    """Embeddings de todo el ámbito, calculados fuera de la medición."""
    from .metodos.dtcd import codificar

    X = np.stack([(remuestrear_n(x, params["n_puntos"]) - centro) / escala for x in xy_amb]).astype(np.float32)
    return codificar(modelo, X)


def incremental_dtcd(xy_amb: list[np.ndarray], k: int, modelo, params: dict, min_pts: int,
                     centro: np.ndarray, escala: float, previo=None) -> dict:
    """centro y escala son la normalización del ámbito usada en el entrenamiento."""
    import torch

    n = len(xy_amb)
    Z = previo if previo is not None else previo_dtcd(xy_amb, modelo, params, centro, escala)
    otros = np.delete(np.arange(n), k)
    Zo = Z[otros]
    Do = np.linalg.norm(Zo[:, None, :] - Zo[None, :, :], axis=2)
    lab, nucleo = _dbscan(Do, params["eps"], min_pts)
    t0 = time.perf_counter()
    x = ((remuestrear_n(xy_amb[k], params["n_puntos"]) - centro) / escala).astype(np.float32)
    with torch.no_grad():
        z = modelo.codificar(torch.from_numpy(x[None])).numpy()[0]
    d = np.linalg.norm(Zo - z, axis=1)
    ruta = asignar_nucleo(d, lab, nucleo, params["eps"])
    t_asig = time.perf_counter() - t0
    Zn = np.vstack([Zo, z])
    Dn = np.linalg.norm(Zn[:, None, :] - Zn[None, :, :], axis=2)
    labn, _ = _dbscan(Dn, params["eps"], min_pts)
    _medoides(Dn, labn)
    t_reag = time.perf_counter() - t0
    return {"asignacion_s": t_asig, "reagrupamiento_s": t_reag, "ruta_otros": ruta,
            "miembros": otros[lab == ruta] if ruta >= 0 else np.array([], dtype=int)}


# --- Costo por ámbito, todo el ámbito desde cero -------------------------------------------
def costo_ambito_dtw(xy_amb, params, min_pts) -> float:
    t0 = time.perf_counter()
    D, _ = dtw_ambito(xy_amb, params["paso_m"])
    lab, _ = _dbscan(D, params["eps_m"], min_pts)
    _medoides(D, lab)
    return time.perf_counter() - t0


def costo_ambito_sprv(xy_amb, params, min_pts, hilos) -> float:
    t0 = time.perf_counter()
    n = len(xy_amb)
    polys = shapely.buffer(shapely.linestrings(np.vstack(xy_amb), indices=np.repeat(np.arange(n), [len(x) for x in xy_amb])),
                           params["ancho_m"], quad_segs=sprv.QUAD_SEGS)
    r, c = np.triu_indices(n, k=1)
    dd = 1.0 - sprv.coincidencias(polys, r, c, hilos)
    D = np.zeros((n, n))
    D[r, c] = dd
    D[c, r] = dd
    lab = _completo(D, params["coincidencia_min"], min_pts)
    _medoides(D, lab)
    return time.perf_counter() - t0


def costo_ambito_dtcd(xy_amb, modelo, params, min_pts, centro, escala) -> float:
    from .metodos.dtcd import codificar

    t0 = time.perf_counter()
    X = np.stack([(remuestrear_n(x, params["n_puntos"]) - centro) / escala for x in xy_amb]).astype(np.float32)
    Z = codificar(modelo, X)
    D = np.linalg.norm(Z[:, None, :] - Z[None, :, :], axis=2)
    lab, _ = _dbscan(D, params["eps"], min_pts)
    _medoides(D, lab)
    return time.perf_counter() - t0

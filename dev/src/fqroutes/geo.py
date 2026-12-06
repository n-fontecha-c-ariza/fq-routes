"""Utilidades geométricas sobre coordenadas WGS84 y trayectorias."""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import directed_hausdorff

EARTH_RADIUS_M = 6_371_008.8


def haversine_m(lat1, lon1, lat2, lon2):
    """Distancia de gran círculo en metros, vectorizada."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


def to_local_xy(lat, lon, lat0=None, lon0=None):
    """Proyección equirectangular local en metros alrededor del punto lat0, lon0.

    Suficiente para comparar formas de trayectorias de decenas de km.
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    lat0 = np.mean(lat) if lat0 is None else lat0
    lon0 = np.mean(lon) if lon0 is None else lon0
    x = np.radians(lon - lon0) * EARTH_RADIUS_M * np.cos(np.radians(lat0))
    y = np.radians(lat - lat0) * EARTH_RADIUS_M
    return np.column_stack([x, y])


def path_length_m(lat, lon) -> float:
    lat = np.asarray(lat)
    lon = np.asarray(lon)
    if len(lat) < 2:
        return 0.0
    return float(haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:]).sum())


def radius_of_gyration_m(lat, lon) -> float:
    """Raíz de la distancia cuadrática media de los puntos a su centroide."""
    xy = to_local_xy(lat, lon)
    return float(np.sqrt(((xy - xy.mean(axis=0)) ** 2).sum(axis=1).mean()))


def resample_polyline(xy: np.ndarray, n: int) -> np.ndarray:
    """Remuestrea una polilínea a n puntos equiespaciados por longitud de arco."""
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] == 0:
        return np.repeat(xy[:1], n, axis=0)
    t = np.linspace(0, s[-1], n)
    return np.column_stack([np.interp(t, s, xy[:, 0]), np.interp(t, s, xy[:, 1])])


def discrete_frechet(p: np.ndarray, q: np.ndarray) -> float:
    """Distancia de Fréchet discreta de Eiter y Mannila, 1994, con costo O(n × m)."""
    n, m = len(p), len(q)
    d = np.linalg.norm(p[:, None, :] - q[None, :, :], axis=2)
    ca = np.empty((n, m))
    ca[0, 0] = d[0, 0]
    for i in range(1, n):
        ca[i, 0] = max(ca[i - 1, 0], d[i, 0])
    for j in range(1, m):
        ca[0, j] = max(ca[0, j - 1], d[0, j])
    for i in range(1, n):
        prev = ca[i - 1]
        row = ca[i]
        for j in range(1, m):
            row[j] = max(min(prev[j], prev[j - 1], row[j - 1]), d[i, j])
    return float(ca[-1, -1])


def hausdorff(p: np.ndarray, q: np.ndarray) -> float:
    return float(max(directed_hausdorff(p, q)[0], directed_hausdorff(q, p)[0]))


def point_to_polyline_m(points: np.ndarray, line: np.ndarray) -> np.ndarray:
    """Distancia en metros de cada punto al segmento más cercano de una polilínea en xy."""
    a = line[:-1][None, :, :]
    b = line[1:][None, :, :]
    p = points[:, None, :]
    ab = b - a
    denom = (ab ** 2).sum(axis=2)
    denom[denom == 0] = 1e-12
    t = np.clip(((p - a) * ab).sum(axis=2) / denom, 0, 1)
    proj = a + t[..., None] * ab
    return np.linalg.norm(p - proj, axis=2).min(axis=1)

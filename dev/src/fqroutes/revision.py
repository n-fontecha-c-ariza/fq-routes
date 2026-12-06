"""Revisión de las rutas frecuentes de los métodos, usada en la Fase 5.

- Fréchet discreta compilada con numba entre lotes de polilíneas remuestreadas al mismo
  número de puntos. Es la distancia común de la variabilidad de ruta de la Fase 1 y del
  límite de perturbación de la Fase 2. La Fase 6 usa la misma frechet_discreta sobre
  polilíneas de largo variable, con un punto cada 50 m, en evaluacion.frechet_pares.
- Marcas por ruta sin la verdad terreno, que revisan plausibilidad vial, longitud, extremos y
  variabilidad frente al límite de diseño de las variantes.
- Acuerdo entre métodos por ámbito y muestra estratificada de ámbitos para los mapas.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit, prange
from sklearn.metrics import adjusted_rand_score

from .geo import resample_polyline


@njit(cache=True)
def frechet_discreta(p: np.ndarray, q: np.ndarray) -> float:
    """Fréchet discreta de Eiter y Mannila, 1994, calculada por filas con memoria O(m). Da lo
    mismo que fqroutes.geo.discrete_frechet."""
    n, m = p.shape[0], q.shape[0]
    prev = np.empty(m)
    cur = np.empty(m)
    for i in range(n):
        for j in range(m):
            dx = p[i, 0] - q[j, 0]
            dy = p[i, 1] - q[j, 1]
            d = np.sqrt(dx * dx + dy * dy)
            if i == 0 and j == 0:
                c = d
            elif i == 0:
                c = max(cur[j - 1], d)
            elif j == 0:
                c = max(prev[0], d)
            else:
                c = max(min(prev[j], prev[j - 1], cur[j - 1]), d)
            cur[j] = c
        prev, cur = cur, prev
    return prev[m - 1]


@njit(parallel=True, cache=True)
def frechet_lote(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fréchet discreta de cada par a[k], b[k], con a y b de forma (k, n, 2)."""
    out = np.empty(a.shape[0])
    for k in prange(a.shape[0]):
        out[k] = frechet_discreta(a[k], b[k])
    return out


def remuestrear_lote(trays: dict[int, np.ndarray], ids, n: int) -> np.ndarray:
    """Polilíneas de los viajes pedidos remuestreadas a n puntos, en un arreglo (k, n, 2)."""
    return np.stack([resample_polyline(trays[i], n) for i in ids])


def longitud(xy: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())


def tolerancia_frechet(largo_m, rel_max: float, max_m: float, factor: float, margen_m: float):
    """Fréchet máxima esperada entre dos viajes del mismo par. Es factor veces el límite de
    diseño de las variantes, min(rel_max × L, max_m), más el margen del muestreo."""
    return factor * np.minimum(rel_max * np.asarray(largo_m), max_m) + margen_m


def ari_por_ambito(asign: dict[str, pd.DataFrame]) -> pd.Series:
    """Media de los ARI entre pares de métodos en cada ámbito procesado con >= 1 ruta.

    asign asocia a cada método sus asignaciones con trip_id, ambito, procesado y ruta_id,
    todas con el mismo orden de filas. Cada viaje de ruido cuenta como un grupo propio.
    """
    metodos = list(asign)
    base = asign[metodos[0]]
    proc = base["procesado"].to_numpy()
    amb = base["ambito"].to_numpy()[proc]
    etiq = {}
    for m in metodos:
        r = asign[m]["ruta_id"].to_numpy()[proc].astype(np.int64).copy()
        ruido = r < 0
        r[ruido] = -np.arange(1, ruido.sum() + 1)
        etiq[m] = r
    con_ruta = np.zeros(len(amb), dtype=bool)
    for m in metodos:
        con_ruta |= etiq[m] >= 0
    out = {}
    orden = np.argsort(amb, kind="stable")
    cortes = np.flatnonzero(np.diff(amb[orden])) + 1
    for idx in np.split(orden, cortes):
        if not con_ruta[idx].any():
            continue
        vals = [adjusted_rand_score(etiq[a][idx], etiq[b][idx])
                for i, a in enumerate(metodos) for b in metodos[i + 1:]]
        out[int(amb[idx[0]])] = float(np.mean(vals))
    return pd.Series(out, name="ari_medio").rename_axis("ambito")


def sortear_muestra(ambitos: pd.DataFrame, n_total: int, n_marcados: int, n_circulares: int,
                    semilla: int) -> pd.DataFrame:
    """Muestra estratificada de ámbitos para los mapas.

    ambitos tiene una fila por ámbito elegible, con las columnas marcas, el conjunto de
    tipos de marca de sus rutas en cualquier método, circular, cuartil de 1 a 4 y
    acuerdo, "alto" o "bajo". Se sortea en este orden. Primero los marcados, repartidos
    por turnos entre los tipos de marca, después los circulares y, con el resto, partes
    iguales de las celdas cuartil × acuerdo. Devuelve las filas elegidas con la columna
    estrato.
    """
    rng = np.random.default_rng(semilla)
    elegidos: dict[int, str] = {}

    def tomar(cands, k, estrato):
        cands = [a for a in cands if a not in elegidos]
        for a in rng.permutation(cands)[:k]:
            elegidos[int(a)] = estrato

    tipos = sorted({t for s in ambitos["marcas"] for t in s})
    pendientes = n_marcados
    while pendientes > 0 and tipos:
        avance = 0
        for t in tipos:
            if pendientes == 0:
                break
            antes = len(elegidos)
            tomar(ambitos.index[ambitos["marcas"].map(lambda s: t in s)].tolist(), 1, f"marcado: {t}")
            if len(elegidos) > antes:
                pendientes -= 1
                avance += 1
        if avance == 0:
            break
    tomar(ambitos.index[ambitos["circular"]].tolist(), n_circulares, "circular")
    celdas = [(q, a) for q in (1, 2, 3, 4) for a in ("bajo", "alto")]
    resto = n_total - len(elegidos)
    cuotas = [resto // len(celdas) + (1 if i < resto % len(celdas) else 0) for i in range(len(celdas))]
    no_circ = ambitos[~ambitos["circular"]]
    for (q, a), k in zip(celdas, cuotas):
        sel = no_circ.index[(no_circ["cuartil"] == q) & (no_circ["acuerdo"] == a)].tolist()
        tomar(sel, k, f"Q{q} · acuerdo {a}")
    out = ambitos.loc[list(elegidos)].copy()
    out["estrato"] = pd.Series(elegidos)
    return out

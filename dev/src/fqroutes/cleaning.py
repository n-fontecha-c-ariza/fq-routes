"""Reglas de limpieza de puntos GPS. Cada regla devuelve los datos y un registro de su efecto."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .geo import haversine_m


def _log(rule: str, before: int, after: int, unit: str = "puntos", note: str = "") -> dict:
    return {"regla": rule, "unidad": unit, "antes": before, "despues": after,
            "eliminados": before - after, "nota": note}


def drop_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    out = df.drop_duplicates().reset_index(drop=True)
    return out, _log("duplicados_exactos", len(df), len(out))


def resolve_same_timestamp(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Entre registros con la misma marca de tiempo conserva el más coherente con sus vecinos.

    El dispositivo emite a veces varios registros en el mismo segundo con posiciones
    distintas, por ejemplo una posición retenida del último estacionamiento. Se conserva el
    registro que minimiza la suma de distancias al punto anterior y al siguiente con
    marca de tiempo distinta.
    """
    df = df.sort_values(["vehicle_id", "ts"], kind="stable").reset_index(drop=True)
    # posición representativa por marca de tiempo única, la mediana del grupo, y sus vecinos
    rep = df.groupby(["vehicle_id", "ts"], sort=True)[["lat", "lng"]].median()
    nb = pd.concat({"prev": rep.groupby(level=0).shift(1),
                    "next": rep.groupby(level=0).shift(-1)}, axis=1)
    nb.columns = [f"{col}_{side}" for side, col in nb.columns]
    dup = df[df.duplicated(["vehicle_id", "ts"], keep=False)]
    cand = dup.join(nb, on=["vehicle_id", "ts"])
    cost = np.zeros(len(cand))
    for side in ("prev", "next"):
        d = haversine_m(cand["lat"].values, cand["lng"].values,
                        cand[f"lat_{side}"].values, cand[f"lng_{side}"].values)
        cost += np.nan_to_num(d, nan=0.0)
    cand = cand.assign(_cost=cost)
    best = cand.groupby(["vehicle_id", "ts"])["_cost"].idxmin()
    drop_idx = cand.index.difference(best.values)
    out = df.drop(index=drop_idx).reset_index(drop=True)
    return out, _log("misma_marca_de_tiempo", len(df), len(out),
                     note="se conserva el registro más coherente con sus vecinos")


def drop_out_of_area(df: pd.DataFrame, area: dict) -> tuple[pd.DataFrame, dict]:
    ok = (df["lat"].between(area["lat_min"], area["lat_max"])
          & df["lng"].between(area["lng_min"], area["lng_max"])
          & ~((df["lat"] == 0) & (df["lng"] == 0)))
    out = df[ok].reset_index(drop=True)
    return out, _log("fuera_de_area", len(df), len(out))


def segment_speeds_kmh(g: pd.DataFrame, min_dt_s: float) -> np.ndarray:
    """Velocidad calculada entre puntos consecutivos de una secuencia ordenada.

    El intervalo se acota por debajo con min_dt_s para que el error de posición
    en intervalos muy cortos no produzca velocidades espurias.
    """
    d = haversine_m(g["lat"].values[:-1], g["lng"].values[:-1],
                    g["lat"].values[1:], g["lng"].values[1:])
    dt = np.diff(g["ts"].values).astype("timedelta64[ms]").astype(float) / 1000
    return d / np.maximum(dt, min_dt_s) * 3.6


def drop_speed_spikes(df: pd.DataFrame, group_col: str, max_speed_kmh: float,
                      min_dt_s: float, max_iter: int = 5) -> tuple[pd.DataFrame, dict]:
    """Elimina puntos aislados cuya llegada y salida implican velocidades imposibles.

    Un punto es un pico si la velocidad desde el anterior Y hacia el siguiente superan
    el máximo plausible. El vehículo "salta" y "regresa", lo cual solo explica un error
    de posición. Se itera porque eliminar un pico puede revelar otro.
    """
    before = len(df)
    df = df.sort_values([group_col, "ts"], kind="stable").reset_index(drop=True)
    for _ in range(max_iter):
        drop = np.zeros(len(df), dtype=bool)
        for _, g in df.groupby(group_col, sort=False):
            if len(g) < 3:
                continue
            v = segment_speeds_kmh(g, min_dt_s)
            spike = (v[:-1] > max_speed_kmh) & (v[1:] > max_speed_kmh)
            drop[g.index[1:-1][spike]] = True
        if not drop.any():
            break
        df = df[~drop].reset_index(drop=True)
    return df, _log("picos_de_velocidad", before, len(df),
                    note=f"velocidad > {max_speed_kmh} km/h hacia y desde el punto")


def _speed(g: pd.DataFrame, i: int, j: int, min_dt_s: float) -> float:
    d = haversine_m(g["lat"].iat[i], g["lng"].iat[i], g["lat"].iat[j], g["lng"].iat[j])
    dt = (g["ts"].iat[j] - g["ts"].iat[i]).total_seconds()
    return d / max(dt, min_dt_s) * 3.6


def drop_jump_outliers(df: pd.DataFrame, group_col: str, max_speed_kmh: float,
                       min_dt_s: float, max_passes: int = 3) -> tuple[pd.DataFrame, dict, pd.Series]:
    """Resuelve saltos imposibles de un solo lado, que no son picos, eliminando el punto atípico.

    Para un salto entre los puntos a y b se prueba qué eliminación deja la secuencia
    coherente. Quitar a es válido si a es el primer punto o si el tramo de a-1 a b es
    plausible. Quitar b es válido si b es el último punto o si el tramo de a a b+1 es
    plausible. Si ambas lo son se elimina b, el caso típico de una marca de tiempo
    desfasada. Si solo una lo es, se elimina esa, y el caso típico de a es una posición de
    estacionamiento retenida al inicio del viaje. Si ninguna resuelve el salto, no se elimina
    nada y el viaje queda marcado, así la regla nunca se encadena eliminando un tramo completo.
    """
    before = len(df)
    df = df.sort_values([group_col, "ts"], kind="stable").reset_index(drop=True)
    unresolved = pd.Series(0, index=pd.Index(df[group_col].unique(), name=group_col))
    for _ in range(max_passes):
        drop = []
        unresolved[:] = 0
        for key, g in df.groupby(group_col, sort=False):
            if len(g) < 2:
                continue
            v = segment_speeds_kmh(g, min_dt_s)
            n = len(g)
            removed = set()
            for k in np.flatnonzero(v > max_speed_kmh):
                a, b = k, k + 1
                if a in removed or b in removed:
                    continue
                ok_a = a == 0 or _speed(g, a - 1, b, min_dt_s) <= max_speed_kmh
                ok_b = b == n - 1 or _speed(g, a, b + 1, min_dt_s) <= max_speed_kmh
                if ok_b:
                    removed.add(b)
                elif ok_a:
                    removed.add(a)
                else:
                    unresolved[key] += 1
            drop.extend(g.index[sorted(removed)])
        if not drop:
            break
        df = df.drop(index=drop).reset_index(drop=True)
    return df, _log("saltos_de_un_lado", before, len(df),
                    note=f"salto > {max_speed_kmh} km/h, se elimina el punto que deja la secuencia coherente"), unresolved

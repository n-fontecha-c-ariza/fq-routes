"""Carga del dataset preparado, ámbitos de comparación y trayectorias en metros para la Fase 4."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .geo import resample_polyline, to_local_xy


def cargar_dataset(path: str | Path, columnas_puntos=("trip_id", "lat", "lng")) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Viajes y puntos del dataset preparado de la Fase 3, con los puntos ordenados por viaje y hora."""
    path = Path(path)
    viajes = pd.read_parquet(path / "viajes.parquet")
    puntos = pd.read_parquet(path / "puntos.parquet", columns=list(columnas_puntos))
    return viajes, puntos


def asignar_ambitos(viajes: pd.DataFrame) -> pd.Series:
    """Ámbito de comparación de cada viaje.

    Los no circulares conservan su grupo de la Fase 3, el par dirigido de zona de origen a
    zona de destino. Los circulares, con grupo -1, se reparten por zona de origen, con
    identificadores a continuación del último grupo, para que solo se comparen viajes que
    salen y vuelven a la misma zona.
    """
    amb = viajes["grupo"].astype("int64").copy()
    circ = viajes["circular"].to_numpy()
    zonas = np.sort(viajes.loc[circ, "zona_o"].unique())
    base = int(viajes["grupo"].max()) + 1
    amb[circ] = base + np.searchsorted(zonas, viajes.loc[circ, "zona_o"].to_numpy())
    return amb.rename("ambito")


def ambitos_procesables(viajes: pd.DataFrame, min_viajes: int) -> pd.DataFrame:
    """Viajes de los ámbitos con al menos min_viajes viajes. Los demás son ruido para todos."""
    n = viajes.groupby("ambito")["trip_id"].transform("size")
    return viajes[n >= min_viajes]


def trayectorias_xy(puntos: pd.DataFrame, trip_ids, lat0: float, lon0: float) -> dict[int, np.ndarray]:
    """Polilínea en metros de cada viaje pedido, en una proyección local con origen fijo."""
    sel = puntos[puntos["trip_id"].isin(trip_ids)]
    xy = to_local_xy(sel["lat"].to_numpy(), sel["lng"].to_numpy(), lat0, lon0)
    ids = sel["trip_id"].to_numpy()
    cortes = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    inicios = np.concatenate([[0], cortes])
    return dict(zip(ids[inicios].tolist(), np.split(xy, cortes)))


def remuestrear_paso(xy: np.ndarray, paso_m: float) -> np.ndarray:
    """Remuestrea una polilínea con puntos cada paso_m metros de recorrido, incluidos ambos extremos.

    Quita el efecto del intervalo de muestreo y de las detenciones, como los puntos repetidos
    en un semáforo, y solo queda la forma del recorrido.
    """
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    largo = float(seg.sum())
    n = max(2, int(np.ceil(largo / paso_m)) + 1)
    return resample_polyline(xy, n)


def remuestrear_n(xy: np.ndarray, n: int) -> np.ndarray:
    """Remuestrea una polilínea a n puntos equiespaciados por longitud de arco."""
    return resample_polyline(xy, n)


def cargar_reales_repetidos(fase1_data: str | Path, min_viajes: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """PRIVADO. Viajes reales de la Fase 1 en pares de lugares con >= min_viajes viajes.

    Sirve para contrastar umbrales con viajes reales que se repiten. El par de lugares hace
    de ámbito. Excluye circulares y artefactos. Solo se deben publicar
    distribuciones calculadas con ellos, nunca coordenadas.
    """
    fase1_data = Path(fase1_data)
    o = pd.read_parquet(fase1_data / "viajes_od.parquet", columns=["trip_id", "od_pair", "is_loop", "artefacto"])
    o = o[~o["is_loop"] & ~o["artefacto"] & o["od_pair"].notna()]
    o = o[o.groupby("od_pair")["trip_id"].transform("size") >= min_viajes].copy()
    o["ambito"] = pd.factorize(o["od_pair"])[0]
    p = pd.read_parquet(fase1_data / "puntos_limpios.parquet", columns=["trip_id", "ts", "lat", "lng"])
    p = p[p["trip_id"].isin(o["trip_id"])].sort_values(["trip_id", "ts"]).reset_index(drop=True)
    return o[["trip_id", "ambito"]].reset_index(drop=True), p


def concatenar(trays: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    largos = np.array([len(t) for t in trays], dtype=np.int64)
    fin = np.cumsum(largos)
    return np.ascontiguousarray(np.vstack(trays)), fin - largos, fin


def pares_por_ambito(ambitos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Todos los pares i < j de viajes del mismo ámbito, con índices en el orden dado.

    Se barajan con semilla fija para repartir la carga entre hilos, porque sin barajar los
    ámbitos grandes y los viajes largos quedarían juntos en un solo bloque.
    """
    ia, ib = [], []
    orden = np.argsort(ambitos, kind="stable")
    cortes = np.flatnonzero(np.diff(ambitos[orden])) + 1
    for idx in np.split(orden, cortes):
        r, c = np.triu_indices(len(idx), k=1)
        ia.append(idx[r])
        ib.append(idx[c])
    ia, ib = np.concatenate(ia), np.concatenate(ib)
    perm = np.random.default_rng(0).permutation(len(ia))
    return ia[perm], ib[perm]


def matrices_por_ambito(ambitos: np.ndarray, ia: np.ndarray, ib: np.ndarray, d: np.ndarray) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Índices de los viajes y matriz de distancias de cada ámbito, a partir de la lista de pares.

    Tiene costo O(viajes + pares) porque ordena los viajes y los pares por ámbito una sola
    vez, como se corrigió en la Fase 6. La versión de la Fase 4 recorría todos los pares en
    cada ámbito.
    """
    out = {}
    pos = np.empty(len(ambitos), dtype=np.int64)
    orden = np.argsort(ambitos, kind="stable")
    for idx in np.split(orden, np.flatnonzero(np.diff(ambitos[orden])) + 1):
        if len(idx) == 0:
            continue
        pos[idx] = np.arange(len(idx))
        out[int(ambitos[idx[0]])] = (idx, np.zeros((len(idx), len(idx))))
    amb_par = ambitos[ia]
    op = np.argsort(amb_par, kind="stable")
    amb_ord = amb_par[op]
    claves = np.array(sorted(out), dtype=amb_ord.dtype)
    ini = np.searchsorted(amb_ord, claves, side="left")
    fin = np.searchsorted(amb_ord, claves, side="right")
    for a, i0, i1 in zip(claves.tolist(), ini, fin):
        if i1 == i0:
            continue
        sel = op[i0:i1]
        idx, D = out[a]
        r, c = pos[ia[sel]], pos[ib[sel]]
        D[r, c] = d[sel]
        D[c, r] = d[sel]
    return out

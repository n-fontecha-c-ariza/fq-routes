"""Generación de los lugares, rutinas y recorridos diarios de la flota sintética de la Fase 2."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree

Q_GRID = np.linspace(0, 1, 201)


class QuantileSampler:
    """Muestreo de distancias por su función cuantil, interpolada en escala logarítmica.

    Se inicializa con los valores reales y se puede calibrar. Si al generar recorridos
    los tramos salen con otra distribución, por la geometría de la red o por el tramo de
    regreso, se corrige la función cuantil de la propuesta con la razón entre los
    cuantiles reales y los sintéticos.
    """

    def __init__(self, values_km, min_km: float):
        v = np.asarray(values_km, dtype=float)
        self.min_km = min_km
        self.logq = np.quantile(np.log(np.maximum(v, min_km)), Q_GRID)

    def sample(self, rng: np.random.Generator, n: int | None = None):
        u = rng.random(n)
        d = np.exp(np.interp(u, Q_GRID, self.logq))
        return float(d) if n is None else d

    def correct(self, real_km, synth_km, damping: float = 1.0) -> None:
        """Multiplica la función cuantil por (cuantil real / cuantil sintético)^damping."""
        r = np.quantile(np.log(real_km), Q_GRID)
        s = np.quantile(np.log(synth_km), Q_GRID)
        self.logq = np.maximum.accumulate(self.logq + damping * (r - s))
        self.logq = np.maximum(self.logq, np.log(self.min_km))


@dataclass
class PlaceFactory:
    """Crea lugares sintéticos sobre nodos de la red a una distancia dada de otro lugar.

    Un lugar propuesto se acepta si el nodo más cercano está a menos de la tolerancia de
    ajuste, necesaria porque fuera de Bogotá la red solo tiene vías principales y los
    rectángulos no cubren todas las direcciones. Además debe quedar lejos de los lugares
    reales excluidos por privacidad y, ya ajustado al nodo, a no menos de min_sep_m del
    lugar de partida.
    """
    node_ids: np.ndarray
    node_xy: np.ndarray
    excluded_xy: np.ndarray
    exclusion_m: float
    snap_min_m: float
    snap_frac: float
    min_sep_m: float = 0.0
    places: list = field(default_factory=list)

    def __post_init__(self):
        self.tree = cKDTree(self.node_xy)
        self.excl = cKDTree(self.excluded_xy) if len(self.excluded_xy) else None
        self.intentos = 0
        self.rechazos = 0

    def _ok(self, xy) -> bool:
        return self.excl is None or self.excl.query(xy)[0] >= self.exclusion_m

    def _add(self, node_i: int, tipo: str, vehicle) -> int:
        pid = len(self.places)
        x, y = self.node_xy[node_i]
        self.places.append({"place_id": pid, "node": self.node_ids[node_i], "ni": node_i, "x": x, "y": y,
                            "tipo": tipo, "vehicle_id": vehicle})
        return pid

    def copy_place(self, other: "PlaceFactory", pid: int, tipo: str, vehicle) -> int:
        """Agrega a esta fábrica un lugar creado en otra con los mismos nodos."""
        return self._add(other.places[pid]["ni"], tipo, vehicle)

    def xy(self, pid: int) -> np.ndarray:
        p = self.places[pid]
        return np.array([p["x"], p["y"]])

    def random_in(self, mask: np.ndarray, rng, tipo: str, vehicle=None) -> int:
        cand = np.flatnonzero(mask)
        while True:
            i = int(rng.choice(cand))
            if self._ok(self.node_xy[i]):
                return self._add(i, tipo, vehicle)

    def _snap(self, target_xy, dist_m, origin_xy):
        self.intentos += 1
        d, i = self.tree.query(target_xy)
        if (d <= max(self.snap_min_m, self.snap_frac * dist_m) and self._ok(self.node_xy[i])
                and np.linalg.norm(self.node_xy[i] - origin_xy) >= self.min_sep_m):
            return int(i)
        self.rechazos += 1
        return None

    def at_distance(self, origin_xy, dist_m, rng, tipo, vehicle, tries: int = 30):
        """Lugar a dist_m en línea recta de origin_xy, en una dirección al azar."""
        for _ in range(tries):
            th = rng.uniform(0, 2 * np.pi)
            i = self._snap(origin_xy + dist_m * np.array([np.cos(th), np.sin(th)]), dist_m, origin_xy)
            if i is not None:
                return self._add(i, tipo, vehicle)
        return None


def circuit(factory: PlaceFactory, base: int, n_legs: int, sampler: QuantileSampler, rng, tipo,
            vehicle, min_sep_km: float) -> list[int]:
    """Recorrido cerrado con n_legs tramos que sale de la base, pasa por p1 hasta p_{n-1} y
    vuelve a la base.

    Cada parada se ubica a una distancia sorteada de la anterior, y si en esa dirección no hay
    red, se sortea otra distancia. El tramo de regreso a la base queda determinado por la
    geometría, y la calibración de sampler compensa su efecto sobre la distribución."""
    stops = [base]
    for _ in range(n_legs - 1):
        p = None
        while p is None:
            p = factory.at_distance(factory.xy(stops[-1]), sampler.sample(rng) * 1000, rng, tipo, vehicle)
            if p is not None and np.linalg.norm(factory.xy(p) - factory.xy(base)) < min_sep_km * 1000:
                factory.places.pop()  # parada pegada a la base, el tramo de regreso sería un no-viaje
                p = None
        stops.append(p)
    return stops + [base]


def legs_km(factory: PlaceFactory, stops: list[int]) -> np.ndarray:
    xy = np.array([factory.xy(p) for p in stops])
    return np.linalg.norm(np.diff(xy, axis=0), axis=1) / 1000


def calendar(year: int, holidays_set) -> pd.DataFrame:
    """Días del año simulado con su tipo, que puede ser laborable, sábado o domingo o festivo."""
    d = pd.DataFrame({"fecha": pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")})
    dow = d["fecha"].dt.dayofweek
    fest = d["fecha"].dt.date.map(lambda x: x in holidays_set)
    d["tipo_dia"] = np.select([fest | (dow == 6), dow == 5], ["domingo_festivo", "sabado"], "laborable")
    d["dia_semana"] = dow
    d["semana"] = d["fecha"].dt.isocalendar().week.astype(int)
    # n-ésima ocurrencia de ese día de la semana en el mes, de 1 a 5
    d["ocurrencia_mes"] = (d["fecha"].dt.day - 1) // 7 + 1
    return d


def weighted_ks(values, weights, ref) -> float:
    """Estadístico KS entre una muestra ponderada y una muestra de referencia."""
    o = np.argsort(values)
    v, w = np.asarray(values)[o], np.asarray(weights, dtype=float)[o]
    cdf_v = np.cumsum(w) / w.sum()
    ref = np.sort(ref)
    grid = np.concatenate([v, ref])
    f_v = np.concatenate([[0], cdf_v])[np.searchsorted(v, grid, side="right")]
    f_r = np.searchsorted(ref, grid, side="right") / len(ref)
    return float(np.abs(f_v - f_r).max())


def select_greedy(slots_weights, pool_legs, ref, rng, k_candidates: int) -> list[int]:
    """Asigna un circuito del conjunto de candidatos a cada espacio de rutina.

    Los espacios se recorren de mayor a menor peso, que es el número de repeticiones al año.
    Para cada uno se prueban k_candidates circuitos no usados y se elige el que deja la
    distribución ponderada de los tramos más cerca de la referencia real según KS. pool_legs[i] son las
    distancias de los tramos del circuito i."""
    usados, vals, wts, elegido = set(), [], [], [None] * len(slots_weights)
    for s in np.argsort(slots_weights)[::-1]:
        libres = [i for i in range(len(pool_legs)) if i not in usados]
        cand = rng.choice(libres, size=min(k_candidates, len(libres)), replace=False)
        w = slots_weights[s]
        mejor = min(cand, key=lambda i: weighted_ks(np.concatenate([vals, pool_legs[i]]),
                                                     np.concatenate([wts, np.full(len(pool_legs[i]), w)]), ref))
        usados.add(int(mejor))
        elegido[s] = int(mejor)
        vals = np.concatenate([vals, pool_legs[mejor]])
        wts = np.concatenate([wts, np.full(len(pool_legs[mejor]), w)])
    return elegido


class DetourModel:
    """Rodeo de la red, la razón entre la longitud de la ruta A* y la distancia en línea recta,
    medida en una muestra de tramos sintéticos y agrupada por rango de distancia en línea
    recta. Permite estimar la distancia por la red de un tramo sin calcular su ruta."""

    def __init__(self, recta_km, ruta_km, bins_km):
        self.bins = np.asarray(bins_km, dtype=float)
        k = np.clip(np.digitize(recta_km, self.bins) - 1, 0, len(self.bins) - 2)
        self.ratios = {b: np.asarray(ruta_km)[k == b] / np.asarray(recta_km)[k == b] for b in range(len(self.bins) - 1)}
        for b in self.ratios:  # un rango sin muestra usa el vecino más cercano con datos
            if len(self.ratios[b]) == 0:
                cerca = min((c for c in self.ratios if len(self.ratios[c])), key=lambda c: abs(c - b))
                self.ratios[b] = self.ratios[cerca]

    def network_km(self, recta_km, rng) -> np.ndarray:
        r = np.atleast_1d(np.asarray(recta_km, dtype=float))
        k = np.clip(np.digitize(r, self.bins) - 1, 0, len(self.bins) - 2)
        return np.array([x * rng.choice(self.ratios[b]) for x, b in zip(r, k)])


def ks(a, b) -> tuple[float, float]:
    r = stats.ks_2samp(a, b)
    return float(r.statistic), float(r.pvalue)

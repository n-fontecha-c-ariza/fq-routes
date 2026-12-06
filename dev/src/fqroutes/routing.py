"""Grafo dirigido de la red vial y rutas con A*, usados en la Fase 2."""
from __future__ import annotations

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree


def directed_edges(edges: gpd.GeoDataFrame, excluded_highways: list[str]) -> gpd.GeoDataFrame:
    """Aristas dirigidas a partir de las aristas de OSM, una por vía y segmento u-v.

    pyrosm entrega cada segmento una sola vez, en el sentido en que se dibujó la vía. Las
    vías de doble sentido, con oneway vacío o "no", se duplican en sentido contrario, y las de
    oneway="-1" se invierten. Las aristas que están en la red de Bogotá y en la regional se
    conservan una sola vez. edges debe estar en un CRS métrico.
    """
    e = edges[~edges["highway"].isin(excluded_highways)].drop_duplicates(["u", "v"]).copy()
    e["oneway"] = e["oneway"].fillna("").astype(str)
    e["length_m"] = e.geometry.length

    def invertir(df):
        df = df.copy()
        df["u"], df["v"] = df["v"].to_numpy(), df["u"].to_numpy()
        df["geometry"] = shapely.reverse(df.geometry.values)
        return df

    ida = e[e["oneway"] != "-1"]
    vuelta = invertir(e[e["oneway"].isin(["", "no"])])
    contraria = invertir(e[e["oneway"] == "-1"])
    out = pd.concat([ida, vuelta, contraria], ignore_index=True).drop_duplicates(["u", "v"])
    out = gpd.GeoDataFrame(out, geometry="geometry", crs=edges.crs).reset_index(drop=True)
    out.index.name = "eid"
    return out


def node_coords(de: gpd.GeoDataFrame) -> pd.DataFrame:
    """Coordenadas x, y de cada nodo, tomadas del primer vértice de sus aristas salientes y del
    último de las entrantes."""
    first = shapely.get_point(de.geometry.values, 0)
    last = shapely.get_point(de.geometry.values, -1)
    n = pd.concat([pd.DataFrame({"node": de["u"].to_numpy(), "x": shapely.get_x(first), "y": shapely.get_y(first)}),
                   pd.DataFrame({"node": de["v"].to_numpy(), "x": shapely.get_x(last), "y": shapely.get_y(last)})])
    return n.drop_duplicates("node").set_index("node")


def build_graph(de: pd.DataFrame, weight_cols: list[str]) -> nx.DiGraph:
    """DiGraph con el índice eid de la arista y las columnas de costo como atributos."""
    G = nx.DiGraph()
    attrs = de[weight_cols].to_dict("records")
    G.add_edges_from((u, v, {"eid": i, **a}) for i, u, v, a in zip(de.index, de["u"], de["v"], attrs))
    return G


def largest_scc(G: nx.DiGraph) -> nx.DiGraph:
    """Componente fuertemente conexo más grande, donde desde cualquier nodo se llega a cualquier
    otro respetando los sentidos de las vías."""
    comp = max(nx.strongly_connected_components(G), key=len)
    return G.subgraph(comp).copy()


class NodeIndex:
    """Nodo del grafo más cercano a un punto x, y."""

    def __init__(self, coords: pd.DataFrame):
        self.nodes = coords.index.to_numpy()
        self.xy = coords[["x", "y"]].to_numpy()
        self.tree = cKDTree(self.xy)

    def nearest(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d, i = self.tree.query(np.atleast_2d(xy))
        return self.nodes[i], d


def astar(G: nx.DiGraph, pos: dict, o, d, weight: str, cost_per_m_min: float) -> list:
    """Ruta de menor costo con A*. pos asocia cada nodo a sus coordenadas x, y. La heurística
    es la distancia en línea recta por el menor costo por metro de la red, de modo que nunca
    sobreestima el costo real, es admisible y A* encuentra la ruta óptima."""
    tx, ty = pos[d]

    def h(n, _):
        x, y = pos[n]
        return ((x - tx) ** 2 + (y - ty) ** 2) ** 0.5 * cost_per_m_min

    return nx.astar_path(G, o, d, heuristic=h, weight=weight)


def path_edges(G: nx.DiGraph, path: list) -> np.ndarray:
    """Índices eid de las aristas recorridas por una ruta de nodos."""
    return np.array([G[a][b]["eid"] for a, b in zip(path[:-1], path[1:])])


def path_line(de: gpd.GeoDataFrame, eids: np.ndarray) -> np.ndarray:
    """Polilínea x, y de la ruta, uniendo la geometría de sus aristas."""
    parts = [shapely.get_coordinates(g) for g in de.geometry.loc[eids].values]
    return np.vstack([parts[0]] + [p[1:] for p in parts[1:]])


def way_factors(n_ways: int, sigma: float, rng: np.random.Generator, z_max: float = 2.0) -> np.ndarray:
    """Factor multiplicativo de costo por vía OSM, exp(σ × Z), con Z normal truncada a ±z_max.

    Se perturba la calle o avenida completa y no cada segmento, porque un conductor prefiere
    o evita vías enteras. Perturbar segmentos de pocas decenas de metros se promedia a lo
    largo de la ruta y casi no cambia el camino. El truncamiento acota el
    factor mínimo y mantiene admisible la heurística de A*."""
    if sigma == 0:
        return np.ones(n_ways)
    z = np.clip(rng.standard_normal(n_ways), -z_max, z_max)
    return np.exp(sigma * z)


def astar_weights(G: nx.DiGraph, pos: dict, o, d, w: np.ndarray, cost_per_m_min: float) -> list:
    """A* con el costo perturbado de cada arista tomado de w[eid]."""
    tx, ty = pos[d]

    def h(n, _):
        x, y = pos[n]
        return ((x - tx) ** 2 + (y - ty) ** 2) ** 0.5 * cost_per_m_min

    return nx.astar_path(G, o, d, heuristic=h, weight=lambda u, v, a: w[a["eid"]])


def coverage(line_xy: np.ndarray, ref: shapely.LineString, step_m: float, tol_m: float) -> float:
    """Fracción de la longitud de una ruta que pasa a ≤ tol_m de una ruta de referencia,
    con puntos cada step_m a lo largo de la ruta."""
    ls = shapely.LineString(line_xy)
    n = max(int(ls.length // step_m), 1)
    pts = shapely.line_interpolate_point(ls, np.linspace(0, ls.length, n + 1))
    return float((shapely.distance(pts, ref) <= tol_m).mean())


class Router:
    """Red lista para calcular rutas con A*, con o sin perturbación por vía.

    Se carga desde red_dirigida.parquet, que genera el notebook 02. En los procesos paralelos
    cada proceso carga su propia copia una sola vez con router_from_cache."""

    def __init__(self, path):
        self.de = gpd.read_parquet(path)
        self.G = build_graph(self.de, ["time_s"])
        co = node_coords(self.de)
        self.pos = {n: (x, y) for n, x, y in zip(co.index, co["x"], co["y"])}
        self.way_code, ways = pd.factorize(self.de["id"])
        self.n_ways = len(ways)
        self.t_base = self.de["time_s"].to_numpy()
        self.vmax_ms = self.de["vel_kmh"].max() / 3.6

    def route(self, o, d, sigma: float = 0.0, rng=None, z_max: float = 2.0) -> np.ndarray:
        """Aristas eid de la ruta A* de menor tiempo, con los costos de cada vía multiplicados
        por un factor exp(σ × Z). Con σ = 0 no hay perturbación."""
        if sigma == 0:
            w = self.t_base
        else:
            w = self.t_base * way_factors(self.n_ways, sigma, rng, z_max)[self.way_code]
        path = astar_weights(self.G, self.pos, o, d, w.tolist(), np.exp(-z_max * sigma) / self.vmax_ms)
        return path_edges(self.G, path)

    def line(self, eids: np.ndarray) -> np.ndarray:
        return path_line(self.de, eids)


_ROUTERS: dict = {}


def router_from_cache(path) -> Router:
    key = str(path)
    if key not in _ROUTERS:
        _ROUTERS[key] = Router(path)
    return _ROUTERS[key]


def route_chunk(path, tareas: list[tuple], z_max: float = 2.0) -> list[tuple]:
    """Calcula un lote de rutas. Cada tarea trae id, nodo_origen, nodo_destino, sigma y semilla,
    y se devuelve id con sus eids. La semilla por tarea hace el resultado reproducible sin
    importar cómo se repartan los lotes entre procesos."""
    r = router_from_cache(path)
    return [(i, r.route(o, d, s, np.random.default_rng(seed), z_max)) for i, o, d, s, seed in tareas]


def route_parallel(path, tareas: list[tuple], n_jobs: int = -1, chunk: int = 200, z_max: float = 2.0) -> dict:
    """Rutas de muchas tareas en paralelo con joblib. Devuelve un dict de id a eids."""
    from joblib import Parallel, delayed

    lotes = [tareas[i:i + chunk] for i in range(0, len(tareas), chunk)]
    res = Parallel(n_jobs=n_jobs, max_nbytes=None)(delayed(route_chunk)(str(path), l, z_max) for l in lotes)
    return {i: e for lote in res for i, e in lote}


def frechet_lines(a: np.ndarray, b: np.ndarray, n: int = 60) -> float:
    """Fréchet discreta entre dos polilíneas remuestreadas a n puntos, con el mismo criterio que
    la variabilidad de ruta de la Fase 1."""
    from .geo import discrete_frechet, resample_polyline

    return discrete_frechet(resample_polyline(a, n), resample_polyline(b, n))


def pair_variants(r: Router, o, d, k: int, sigma: float, seed: int, sep_m: float, max_rel: float,
                  tries: int, z_max: float = 2.0, max_abs_m: float = np.inf) -> tuple[list[np.ndarray], int]:
    """Hasta k variantes de ruta para un par, cada una de A* con una perturbación distinta.

    La primera es la variante principal. Una nueva variante se acepta si su Fréchet a todas
    las ya aceptadas es de al menos sep_m, para que cuente como ruta distinta con el
    criterio de la Fase 1, y si no se aleja de la principal más de min(max_rel × longitud,
    max_abs_m), que limita la perturbación acumulada. Devuelve las variantes y los
    intentos usados."""
    rng = np.random.default_rng(seed)
    first = r.route(o, d, sigma, rng, z_max)
    variantes, lineas = [first], [r.line(first)]
    largo = shapely.LineString(lineas[0]).length
    intentos = 0
    while len(variantes) < k and intentos < tries:
        intentos += 1
        e = r.route(o, d, sigma, rng, z_max)
        ln = r.line(e)
        fr = [frechet_lines(ln, l) for l in lineas]
        if min(fr) >= sep_m and fr[0] <= min(max_rel * largo, max_abs_m):
            variantes.append(e)
            lineas.append(ln)
    return variantes, intentos


def variants_chunk(path, tareas: list[tuple], sigma: float, sep_m: float, max_rel: float, tries: int,
                   z_max: float = 2.0, max_abs_m: float = np.inf) -> list[tuple]:
    """Lote de pares, donde cada tarea trae id, nodo_origen, nodo_destino, k y semilla."""
    r = router_from_cache(path)
    out = []
    for i, o, d, k, seed in tareas:
        v, n = pair_variants(r, o, d, k, sigma, seed, sep_m, max_rel, tries, z_max, max_abs_m)
        out.append((i, v, n))
    return out


def variants_parallel(path, tareas, sigma, sep_m, max_rel, tries, n_jobs=-1, chunk=20, z_max=2.0,
                      max_abs_m=np.inf) -> dict:
    """Variantes de muchos pares en paralelo. Devuelve un dict de id a sus variantes e intentos."""
    from joblib import Parallel, delayed

    lotes = [tareas[i:i + chunk] for i in range(0, len(tareas), chunk)]
    res = Parallel(n_jobs=n_jobs, max_nbytes=None)(delayed(variants_chunk)(str(path), l, sigma, sep_m, max_rel, tries, z_max,
                                                                         max_abs_m) for l in lotes)
    return {i: (v, n) for lote in res for i, v, n in lote}

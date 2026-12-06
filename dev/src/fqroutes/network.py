"""Red vial de OpenStreetMap leída de un extracto local y distancia de puntos a la red."""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd

UTM_18N = 32618


def _extract_edges(pbf: Path, bbox: list[float], highways: list[str] | None) -> gpd.GeoDataFrame:
    from pyrosm import OSM

    osm = OSM(str(pbf), bounding_box=list(bbox))
    # con nodes=True las vías se parten en segmentos entre nodos, las aristas u-v, que son la
    # unidad de la red que usará A* en la Fase 2
    _, edges = osm.get_network(network_type="driving", nodes=True)
    if highways:
        edges = edges[edges["highway"].isin(highways)]
    return edges[["id", "u", "v", "highway", "oneway", "geometry"]].reset_index(drop=True)


def get_edges(cfg: dict) -> gpd.GeoDataFrame:
    """Aristas de la red de Bogotá, con todas las vías vehiculares, y de la red regional, con
    las vías principales, proyectadas a UTM 18N.

    Se leen del extracto de Colombia de Geofabrik descargado localmente, sin consultar
    ningún servicio externo. El resultado se guarda en caché en parquet junto al extracto.
    """
    net = cfg["network"]
    pbf = Path(cfg["paths"]["osm_pbf"])
    cache_dir = pbf.parent
    parts = []
    specs = {"bogota": (net["bogota_bbox"], None),
             "region": (net["region_bbox"], net["region_highways"])}
    for name, (bbox, hw) in specs.items():
        f = cache_dir / f"aristas_{name}.parquet"
        if f.exists():
            e = gpd.read_parquet(f)
        else:
            e = _extract_edges(pbf, bbox, hw)
            e.to_parquet(f)
        e = e.copy()
        e["red"] = name
        parts.append(e)
    e = pd.concat(parts, ignore_index=True)
    return gpd.GeoDataFrame(e, geometry="geometry", crs="EPSG:4326").to_crs(UTM_18N)


def distance_to_network(points: pd.DataFrame, edges: gpd.GeoDataFrame,
                        max_dist_m: float) -> pd.DataFrame:
    """Distancia de cada punto a la arista más cercana, su segmento u-v y su vía OSM o way.

    La vía OSM, una calle o avenida, es la unidad útil para comparar rutas. Con muestreo de
    unos 24 s, dos viajes por la misma avenida caen en segmentos u-v distintos de decenas de
    metros, pero en la misma vía.

    Los puntos sin arista a menos de max_dist_m quedan con distancia NaN porque están fuera
    de la red extraída, como parqueaderos, vías no mapeadas o vías secundarias fuera de Bogotá.
    """
    gp = gpd.GeoDataFrame(index=points.index,
                          geometry=gpd.points_from_xy(points["lng"], points["lat"]),
                          crs="EPSG:4326").to_crs(UTM_18N)
    j = gpd.sjoin_nearest(gp, edges[["id", "u", "v", "red", "geometry"]], how="left",
                          max_distance=max_dist_m, distance_col="dist_red_m")
    j = j[~j.index.duplicated(keep="first")]
    out = pd.DataFrame(index=points.index)
    out["dist_red_m"] = j["dist_red_m"]
    out["edge"] = (j["u"].astype("Int64").astype(str) + "-" + j["v"].astype("Int64").astype(str)
                   + "-" + j["red"].astype(str)).where(j["u"].notna())
    out["way"] = j["id"].astype("Int64")
    return out

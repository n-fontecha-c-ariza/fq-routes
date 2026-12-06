"""Agrupación de extremos de viaje en lugares y construcción de pares origen-destino."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import haversine_distances

from .geo import EARTH_RADIUS_M


def cluster_places(lat, lng, max_diameter_m: float) -> np.ndarray:
    """Agrupación jerárquica de enlace completo con distancia haversine.

    El enlace completo garantiza que dos extremos de un mismo lugar nunca estén a más de
    max_diameter_m. Se descartó DBSCAN con min_samples=1 porque equivale a enlace simple y
    encadena extremos vecinos, de modo que en esta muestra el lugar principal llegaba a
    2,1 km de diámetro y absorbía viajes entre lugares distintos del mismo barrio.
    """
    X = np.radians(np.column_stack([lat, lng]))
    D = haversine_distances(X) * EARTH_RADIUS_M
    return AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="complete",
                                   distance_threshold=max_diameter_m).fit_predict(D)


def assign_places(trips: pd.DataFrame, max_diameter_m: float) -> pd.DataFrame:
    """Agrupa inicios y fines juntos, porque un mismo lugar puede ser origen y destino.

    Usa los extremos según los puntos limpios, start_lat y end_lat de trip_metrics.
    """
    n = len(trips)
    lat = np.concatenate([trips["start_lat"].values, trips["end_lat"].values])
    lng = np.concatenate([trips["start_lng"].values, trips["end_lng"].values])
    labels = cluster_places(lat, lng, max_diameter_m)
    # renumerar por frecuencia, el lugar 0 es el más visitado
    order = pd.Series(labels).value_counts().index
    remap = {old: new for new, old in enumerate(order)}
    labels = np.vectorize(remap.get)(labels)
    out = trips.copy()
    out["origin_place"] = labels[:n]
    out["dest_place"] = labels[n:]
    out["od_pair"] = out["origin_place"].astype(str) + "->" + out["dest_place"].astype(str)
    return out


def eps_sensitivity(trips: pd.DataFrame, diameters_m, min_trips: int) -> pd.DataFrame:
    rows = []
    for dmax in diameters_m:
        t = assign_places(trips, dmax)
        visits = pd.concat([t["origin_place"], t["dest_place"]]).value_counts()
        od = t["od_pair"].value_counts()
        rows.append({
            "diametro_m": dmax,
            "lugares": len(visits),
            "lugares_recurrentes": int((visits >= 2).sum()),
            "pares_od": len(od),
            f"pares_od_>={min_trips}_viajes": int((od >= min_trips).sum()),
            f"viajes_en_pares_>={min_trips}": int(od[od >= min_trips].sum()),
            "viajes_mismo_lugar": int((t["origin_place"] == t["dest_place"]).sum()),
        })
    return pd.DataFrame(rows)

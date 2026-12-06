"""Asignación de puntos a viajes, métricas por viaje y señales de artefacto."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .cleaning import segment_speeds_kmh
from .geo import haversine_m, path_length_m, radius_of_gyration_m


def drop_overlapping_trips(trips: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Entre viajes que se traslapan conserva el que empezó primero y descarta los demás,
    sin importar el tamaño del traslape.

    Un viaje se descarta si empieza antes de que termine un viaje conservado. Se compara
    solo contra viajes conservados. En una cadena A-B-C donde B se traslapa con A y C solo
    con B, se descarta B y se conserva C. Dos viajes que se tocan, cuando uno empieza
    exactamente cuando el otro termina, no se consideran traslapados.
    """
    t = trips.sort_values(["started_on", "ended_on"]).reset_index(drop=True)
    keep = np.ones(len(t), dtype=bool)
    last_end = None
    for i, (s, e) in enumerate(zip(t["started_on"], t["ended_on"])):
        if last_end is not None and s < last_end:
            keep[i] = False
        else:
            last_end = e
    return t[keep].reset_index(drop=True), t[~keep].reset_index(drop=True)


def assign_trip_ids(points: pd.DataFrame, trips: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Asigna a cada punto el viaje cuyo intervalo [started_on, ended_on] lo contiene.

    Se espera recibir viajes sin traslapes, como los que deja drop_overlapping_trips. En
    viajes contiguos, si un punto cae en el fin de un viaje y el inicio del siguiente, se
    asigna al siguiente. Así ningún punto pertenece a dos viajes.
    """
    t = trips.sort_values("started_on").reset_index(drop=True)
    starts = t["started_on"].values
    ends = t["ended_on"].values
    ts = points["ts"].values
    idx = np.searchsorted(starts, ts, side="right") - 1
    valid = idx >= 0
    inside = np.zeros(len(points), dtype=bool)
    inside[valid] = ts[valid] <= ends[idx[valid]]
    # puntos en el borde exacto entre un viaje y el anterior, en viajes contiguos
    prev = idx - 1
    in_prev = np.zeros(len(points), dtype=bool)
    ok = inside & (prev >= 0)
    in_prev[ok] = (ts[ok] >= starts[prev[ok]]) & (ts[ok] <= ends[prev[ok]])

    out = points.copy()
    out["trip_id"] = pd.array(np.where(inside, t["trip_id"].values[np.clip(idx, 0, None)], 0),
                              dtype="Int64")
    out.loc[~inside, "trip_id"] = pd.NA
    stats = {
        "puntos": len(points),
        "puntos_en_viajes": int(inside.sum()),
        "puntos_fuera_de_viajes": int((~inside).sum()),
        "puntos_en_borde_de_viajes_contiguos": int(in_prev.sum()),
        "viajes_que_se_traslapan": int(((t["started_on"].shift(-1) - t["ended_on"])
                                        .dt.total_seconds() < 0).sum()),
    }
    return out, stats


def stopped_time_s(g: pd.DataFrame, stop_speed_kmh: float, stop_disp_m: float) -> float:
    """Tiempo detenido calculado con los puntos, no con idle_time_seconds.

    Un intervalo entre dos puntos consecutivos cuenta como detenido si la velocidad
    reportada en ambos extremos es <= stop_speed_kmh y el desplazamiento es < stop_disp_m.
    """
    if len(g) < 2:
        return 0.0
    dt = np.diff(g["ts"].values).astype("timedelta64[ms]").astype(float) / 1000
    disp = haversine_m(g["lat"].values[:-1], g["lng"].values[:-1],
                       g["lat"].values[1:], g["lng"].values[1:])
    sp = g["speed"].values
    stopped = (sp[:-1] <= stop_speed_kmh) & (sp[1:] <= stop_speed_kmh) & (disp < stop_disp_m)
    return float(dt[stopped].sum())


def trip_metrics(points: pd.DataFrame, trips: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Métricas de consistencia y forma por viaje, a partir de los puntos asignados."""
    st = cfg["stops"]
    min_dt = cfg["cleaning"]["min_dt_for_speed_s"]
    rows = []
    pts = points.dropna(subset=["trip_id"]).sort_values(["trip_id", "ts"])
    groups = dict(tuple(pts.groupby("trip_id")))
    for tr in trips.itertuples(index=False):
        g = groups.get(tr.trip_id)
        r = {"trip_id": tr.trip_id}
        dur = tr.elapsed_time_seconds
        if g is None or len(g) == 0:
            r.update(n_points=0)
            rows.append(r)
            continue
        dt = np.diff(g["ts"].values).astype("timedelta64[ms]").astype(float) / 1000
        v = segment_speeds_kmh(g, min_dt) if len(g) > 1 else np.array([0.0])
        stopped = stopped_time_s(g, st["stop_speed_kmh"], st["stop_disp_m"])
        # tiempo detenido al inicio y al final, hasta el último punto detenido antes del
        # primer punto en movimiento y desde el primer punto detenido después del último.
        # Con muestreo espaciado el vehículo ya se mueve antes del primer punto en
        # movimiento, así que cortar ahí subestimaría la duración en ruta.
        mov = (g["speed"] > st["stop_speed_kmh"]).to_numpy()
        if mov.any():
            i0, i1 = int(mov.argmax()), len(g) - 1 - int(mov[::-1].argmax())
            head = (g["ts"].iloc[i0 - 1] - tr.started_on).total_seconds() if i0 > 0 else 0.0
            tail = (tr.ended_on - g["ts"].iloc[i1 + 1]).total_seconds() if i1 < len(g) - 1 else 0.0
        else:
            head, tail = dur, 0.0
        r.update(
            head_stop_s=head,
            tail_stop_s=tail,
            duration_core_s=max(dur - head - tail, 0.0),
            n_points=len(g),
            path_len_km=path_length_m(g["lat"], g["lng"]) / 1000,
            mileage_delta_km=float(g["mileage"].iloc[-1] - g["mileage"].iloc[0]),
            mileage_decreases=int((np.diff(g["mileage"].values) < -0.05).sum()),
            start_offset_m=float(haversine_m(tr.start_latitude, tr.start_longitude,
                                             g["lat"].iloc[0], g["lng"].iloc[0])),
            end_offset_m=float(haversine_m(tr.end_latitude, tr.end_longitude,
                                           g["lat"].iloc[-1], g["lng"].iloc[-1])),
            # extremos según los puntos limpios, porque el extremo reportado puede ser una
            # posición retenida. Se usan para lugares y pares origen-destino
            start_lat=float(g["lat"].iloc[0]), start_lng=float(g["lng"].iloc[0]),
            end_lat=float(g["lat"].iloc[-1]), end_lng=float(g["lng"].iloc[-1]),
            od_straight_km=float(haversine_m(g["lat"].iloc[0], g["lng"].iloc[0],
                                             g["lat"].iloc[-1], g["lng"].iloc[-1])) / 1000,
            od_straight_reported_km=float(haversine_m(tr.start_latitude, tr.start_longitude,
                                                      tr.end_latitude, tr.end_longitude)) / 1000,
            first_point_lag_s=(g["ts"].iloc[0] - tr.started_on).total_seconds(),
            last_point_lead_s=(tr.ended_on - g["ts"].iloc[-1]).total_seconds(),
            max_gap_s=float(dt.max()) if len(dt) else np.nan,
            median_dt_s=float(np.median(dt)) if len(dt) else np.nan,
            radius_gyration_m=radius_of_gyration_m(g["lat"], g["lng"]),
            max_reported_speed_kmh=float(g["speed"].max()),
            max_calc_speed_kmh=float(v.max()),
            stopped_time_s=stopped,
            moving_time_s=max(dur - stopped, 0.0),
            moving_fraction=float((g["speed"] > st["stop_speed_kmh"]).mean()),
        )
        rows.append(r)
    m = pd.DataFrame(rows)
    out = trips.merge(m, on="trip_id", how="left")
    out["duration_s"] = out["elapsed_time_seconds"]
    out["avg_speed_kmh"] = out["distance"] / (out["duration_s"] / 3600)
    out["moving_speed_kmh"] = out["distance"] / (out["moving_time_s"].clip(lower=1) / 3600)
    out["core_speed_kmh"] = out["distance"] / (out["duration_core_s"].clip(lower=1) / 3600)
    # viaje circular, con origen y destino dentro del mismo radio de lugar
    out["is_loop"] = out["od_straight_km"] < cfg["places"]["loop_radius_m"] / 1000
    return out

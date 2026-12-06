"""Carga de configuración y de los datasets de la muestra real."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

HISTORY_DTYPES = {
    "vehicle_id": "string",
    "lat": "float64",
    "lng": "float64",
    "address": "string",
    "mileage": "float64",
    "speed": "float64",
}

TRIPS_DTYPES = {
    "vehicle_id": "string",
    "trip_id": "int64",
    "start_latitude": "float64",
    "end_latitude": "float64",
    "start_longitude": "float64",
    "end_longitude": "float64",
    "start_address": "string",
    "end_address": "string",
    "elapsed_time_seconds": "float64",
    "idle_time_seconds": "float64",
    "distance": "float64",
}


def load_config(path: str | Path) -> dict:
    """Lee el YAML y resuelve las rutas relativas a la carpeta del archivo."""
    path = Path(path).resolve()
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    base = path.parent
    cfg["paths"] = {k: (base / v).resolve() for k, v in cfg["paths"].items()}
    cfg["_config_path"] = path
    for key in ("data_dir", "outputs_dir", "figures_dir"):
        cfg["paths"][key].mkdir(parents=True, exist_ok=True)
    return cfg


def load_history(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=HISTORY_DTYPES, parse_dates=["generateTime"])
    return df.rename(columns={"generateTime": "ts"})


def load_trips(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=TRIPS_DTYPES, parse_dates=["started_on", "ended_on"])


def save_json(obj, path: str | Path) -> None:
    def default(o):
        if hasattr(o, "item"):
            return o.item()
        if isinstance(o, (datetime, pd.Timestamp)):
            return o.isoformat()
        raise TypeError(type(o))

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=default)

"""Formato común de salida de los tres métodos de la Fase 4 y su verificación.

Cada método deja tres archivos en outputs/<metodo>/.

- asignaciones.parquet tiene una fila por cada viaje del dataset, con trip_id,
  ambito, procesado, que indica si su ámbito tiene >= min_viajes_ambito viajes, y
  ruta_id, que vale -1 para ruido o viaje no procesado.
- rutas.geojson tiene una ruta frecuente por agrupamiento, con las propiedades
  metodo, ruta_id, ambito, n_viajes y trip_id_medoide. La geometría es
  la polilínea limpia del viaje medoide en lng, lat.
- metadatos.json guarda parámetros, entorno, medición de cada repetición y su mediana.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .io import save_json

COLUMNAS_ASIGNACIONES = ["trip_id", "ambito", "procesado", "ruta_id"]
CLAVES_MEDICION = ["reloj_s", "cpu_s", "cpu_pct", "ram_pico_mb", "ram_base_mb", "ram_incremento_mb"]


def medoide(D: np.ndarray) -> int:
    """Índice del elemento con menor suma de distancias a los demás. En un empate gana el primero."""
    return int(np.argmin(np.asarray(D).sum(axis=1)))


def tabla_asignaciones(viajes: pd.DataFrame, etiquetas: pd.Series, min_viajes: int) -> pd.DataFrame:
    """Asignación de todos los viajes. etiquetas da el ruta_id por trip_id de los viajes procesados."""
    n = viajes.groupby("ambito")["trip_id"].transform("size")
    a = viajes[["trip_id", "ambito"]].copy()
    a["procesado"] = (n >= min_viajes).to_numpy()
    a["ruta_id"] = a["trip_id"].map(etiquetas).fillna(-1).astype("int64")
    return a.reset_index(drop=True)


def tabla_rutas(asign: pd.DataFrame, medoides: dict[int, int], puntos: pd.DataFrame, metodo: str) -> dict:
    """FeatureCollection con la ruta representativa de cada agrupamiento, que es su viaje medoide."""
    rutas = asign[asign["ruta_id"] >= 0].groupby("ruta_id").agg(ambito=("ambito", "first"), n_viajes=("trip_id", "size"))
    pts = puntos[puntos["trip_id"].isin(list(medoides.values()))].groupby("trip_id")
    feats = []
    for rid, fila in rutas.iterrows():
        tid = int(medoides[rid])
        g = pts.get_group(tid)
        feats.append({
            "type": "Feature",
            "properties": {"metodo": metodo, "ruta_id": int(rid), "ambito": int(fila["ambito"]),
                           "n_viajes": int(fila["n_viajes"]), "trip_id_medoide": tid},
            "geometry": {"type": "LineString",
                         "coordinates": np.column_stack([g["lng"], g["lat"]]).round(7).tolist()},
        })
    return {"type": "FeatureCollection", "features": feats}


def guardar_salidas(carpeta: str | Path, asign: pd.DataFrame, rutas: dict, metadatos: dict) -> None:
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    asign[COLUMNAS_ASIGNACIONES].to_parquet(carpeta / "asignaciones.parquet", index=False)
    with open(carpeta / "rutas.geojson", "w", encoding="utf-8") as f:
        json.dump(rutas, f, ensure_ascii=False)
    save_json(metadatos, carpeta / "metadatos.json")


def leer_salidas(carpeta: str | Path) -> tuple[pd.DataFrame, dict, dict]:
    carpeta = Path(carpeta)
    asign = pd.read_parquet(carpeta / "asignaciones.parquet")
    with open(carpeta / "rutas.geojson", encoding="utf-8") as f:
        rutas = json.load(f)
    with open(carpeta / "metadatos.json", encoding="utf-8") as f:
        meta = json.load(f)
    return asign, rutas, meta


def verificar_salidas(carpeta: str | Path, viajes: pd.DataFrame, min_pts: int) -> dict[str, bool]:
    """Verificaciones del formato común. viajes es el dataset completo con la columna ambito."""
    asign, rutas, meta = leer_salidas(carpeta)
    props = pd.DataFrame([f["properties"] for f in rutas["features"]])
    en_ruta = asign[asign["ruta_id"] >= 0]
    por_ruta = en_ruta.groupby("ruta_id")
    ok = {
        "columnas": list(asign.columns) == COLUMNAS_ASIGNACIONES,
        "todos_los_viajes_una_vez": asign["trip_id"].is_unique and set(asign["trip_id"]) == set(viajes["trip_id"]),
        "ambito_coincide": asign.set_index("trip_id")["ambito"].equals(
            viajes.set_index("trip_id")["ambito"].reindex(asign["trip_id"])),
        "no_procesados_sin_ruta": bool((asign.loc[~asign["procesado"], "ruta_id"] == -1).all()),
        "ruta_en_un_solo_ambito": bool((por_ruta["ambito"].nunique() == 1).all()),
        "rutas_con_min_pts": bool((por_ruta.size() >= min_pts).all()),
        "una_geometria_por_ruta": len(props) == en_ruta["ruta_id"].nunique()
        and set(props.get("ruta_id", [])) == set(en_ruta["ruta_id"]),
        "geometrias_con_2_puntos": all(len(f["geometry"]["coordinates"]) >= 2 for f in rutas["features"]),
        "metadatos_completos": all(k in meta.get("medicion_mediana", {}) for k in CLAVES_MEDICION),
    }
    if len(props):
        p = props.set_index("ruta_id")
        dueno = asign.set_index("trip_id")["ruta_id"].reindex(p["trip_id_medoide"]).to_numpy()
        ok["medoide_dentro_de_su_ruta"] = bool((dueno == p.index.to_numpy()).all())
        ok["n_viajes_coincide"] = bool((p["n_viajes"] == por_ruta.size().reindex(p.index)).all())
    return ok

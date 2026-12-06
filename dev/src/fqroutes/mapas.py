"""Mapas interactivos con folium de las rutas frecuentes de un ámbito, usados en la Fase 5.

Una capa por método, con el medoide resaltado y los viajes de cada ruta en trazo fino, una
capa con todos los viajes del ámbito y una capa DIAGNÓSTICA con las variantes de la verdad
terreno, apagada por defecto.
"""
from __future__ import annotations

import html

import folium
import numpy as np
import pandas as pd

COLORES = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b",
           "#e377c2", "#bcbd22", "#7f7f7f"]


def _latlng(lnglat: np.ndarray, dec: int = 5) -> list[list[float]]:
    return np.round(np.asarray(lnglat)[:, ::-1], dec).tolist()


def mapa_ambito(ambito: int, titulo: str, metodos: dict[str, dict], lineas: dict[int, np.ndarray],
                viajes_ambito: list[int], verdad: pd.DataFrame | None, max_viajes: int,
                semilla: int) -> folium.Map:
    """Mapa de un ámbito.

    metodos asocia a cada nombre de método un diccionario con tres entradas. "rutas" es un
    DataFrame con ruta_id, n_viajes, trip_id_medoide y marcas. "asign" es el DataFrame con
    trip_id y ruta_id del ámbito. "medoides" asocia a cada ruta_id su polilínea en lng, lat.
    lineas tiene la polilínea en lng, lat de cada viaje del ámbito.
    verdad tiene las variantes de los pares frecuentes del ámbito, con par_frecuente_id,
    variante, viajes y geometry en lng, lat, o es None.
    """
    rng = np.random.default_rng(semilla)
    todos = np.vstack([lineas[t] for t in viajes_ambito])
    m = folium.Map(tiles="OpenStreetMap", control_scale=True)
    m.fit_bounds([[todos[:, 1].min(), todos[:, 0].min()], [todos[:, 1].max(), todos[:, 0].max()]])
    m.get_root().html.add_child(folium.Element(
        '<div style="position:fixed;bottom:28px;left:10px;z-index:9999;background:white;padding:6px 10px;'
        'border:1px solid #888;border-radius:4px;font:13px sans-serif;max-width:420px">'
        f"{titulo}</div>"))

    fg = folium.FeatureGroup(name=f"Todos los viajes del ámbito ({len(viajes_ambito)})", show=False)
    for t in viajes_ambito:
        folium.PolyLine(_latlng(lineas[t]), color="#555555", weight=1, opacity=0.5).add_to(fg)
    fg.add_to(m)

    # Se enciende la capa del primer método que tenga rutas en el ámbito
    encendida = next((n for n, d in metodos.items() if len(d["rutas"])), None)
    for nombre, d in metodos.items():
        rutas = d["rutas"]
        fg = folium.FeatureGroup(name=f"{nombre}: {len(rutas)} rutas", show=(nombre == encendida))
        for i, r in enumerate(rutas.itertuples()):
            color = COLORES[i % len(COLORES)]
            ids = d["asign"].loc[d["asign"]["ruta_id"] == r.ruta_id, "trip_id"].to_numpy()
            if len(ids) > max_viajes:
                ids = rng.choice(ids, max_viajes, replace=False)
            for t in ids:
                folium.PolyLine(_latlng(lineas[t]), color=color, weight=1.5, opacity=0.45).add_to(fg)
            marcas = ", ".join(sorted(r.marcas)) if len(r.marcas) else "ninguna"
            info = (f"<b>{html.escape(nombre)}</b> · ruta {r.ruta_id}<br>{r.n_viajes} viajes<br>"
                    f"medoide: viaje {r.trip_id_medoide}<br>marcas: {html.escape(marcas)}")
            folium.PolyLine(_latlng(d["medoides"][r.ruta_id]), color=color, weight=5, opacity=0.95,
                            dash_array="8 6" if len(r.marcas) else None,
                            tooltip=folium.Tooltip(info), popup=folium.Popup(info, max_width=300)).add_to(fg)
            ini, fin = d["medoides"][r.ruta_id][0], d["medoides"][r.ruta_id][-1]
            folium.CircleMarker([ini[1], ini[0]], radius=5, color=color, fill=True, fill_opacity=1,
                                tooltip="inicio del medoide").add_to(fg)
            folium.CircleMarker([fin[1], fin[0]], radius=5, color="black", fill=True, fill_color=color,
                                fill_opacity=1, tooltip="fin del medoide").add_to(fg)
        fg.add_to(m)

    if verdad is not None and len(verdad):
        fg = folium.FeatureGroup(name="DIAGNÓSTICO · verdad terreno (variantes de los pares frecuentes)", show=False)
        for r in verdad.itertuples():
            folium.PolyLine(_latlng(np.asarray(r.geometry.coords)), color="black", weight=3, opacity=0.8,
                            dash_array="2 6",
                            tooltip=f"par frecuente {r.par_frecuente_id} · variante {r.variante} · {r.viajes} viajes"
                            ).add_to(fg)
        fg.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    return m

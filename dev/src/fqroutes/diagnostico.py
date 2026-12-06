"""Diagnóstico de las salidas de la Fase 4 con la verdad terreno.

Es solo diagnóstico. Se usa al final de los notebooks, después de fijar los parámetros, y no
cambia ninguno. Las métricas formales, la precisión geométrica y la silueta, son de la Fase 6.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def cargar_verdad(carpeta: str | Path) -> pd.DataFrame:
    t = pd.read_csv(Path(carpeta) / "verdad_terreno.csv",
                    usecols=["trip_id", "frecuente", "par_frecuente_id", "variante"])
    return t


def diagnostico(asign: pd.DataFrame, verdad: pd.DataFrame) -> dict:
    """Recuperación de los pares frecuentes de la generación.

    - El par mayoritario de una ruta es el par más frecuente entre sus viajes, por pluralidad,
      y los atípicos cuentan como "ninguno". Los empates se resuelven por el orden de los datos.
      La pureza es la fracción de sus viajes de ese par. La Fase 6 usa la misma regla con un
      desempate explícito en evaluacion.par_por_ruta.
    - Un par recuperado es el par mayoritario de al menos una ruta.
    - La cobertura es la fracción de los viajes frecuentes del dataset que quedan en una ruta
      cuyo par mayoritario es el suyo.
    """
    a = asign.merge(verdad, on="trip_id", how="left")
    a["par"] = a["par_frecuente_id"].where(a["frecuente"], -1)
    r = a[a["ruta_id"] >= 0]
    rutas = r.groupby("ruta_id")["par"].agg(lambda s: s.value_counts().idxmax()).rename("par_mayoritario")
    pureza = r.groupby("ruta_id")["par"].agg(lambda s: s.value_counts(normalize=True).iloc[0])
    con_par = rutas[rutas >= 0]
    r = r.join(rutas, on="ruta_id")
    pares_dataset = a.loc[a["par"] >= 0, "par"].nunique()
    rutas_por_par = con_par.value_counts()
    frecuentes = a[a["par"] >= 0]
    cubiertos = r[(r["par"] >= 0) & (r["par"] == r["par_mayoritario"])]
    return {
        "rutas": int(len(rutas)),
        "rutas_de_par_frecuente": int(len(con_par)),
        "rutas_de_atipicos": int((rutas < 0).sum()),
        "pureza_mediana": float(pureza.median()),
        "pureza_media_ponderada": float((pureza * r.groupby("ruta_id").size()).sum() / len(r)) if len(r) else None,
        "pares_frecuentes_en_dataset": int(pares_dataset),
        "pares_recuperados": int(con_par.nunique()),
        "pares_recuperados_pct": 100 * con_par.nunique() / pares_dataset,
        "rutas_por_par_recuperado_media": float(rutas_por_par.mean()) if len(rutas_por_par) else None,
        "cobertura_viajes_frecuentes_pct": 100 * len(cubiertos) / len(frecuentes),
        "atipicos_en_rutas_pct": 100 * ((r["par"] < 0).sum()) / max(1, (a["par"] < 0).sum()),
    }

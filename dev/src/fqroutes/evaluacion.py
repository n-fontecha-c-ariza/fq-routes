"""Evaluación de los métodos con criterios definidos en la Fase 6.

- Fréchet discreta por pares de polilíneas de largo variable, compilada y en paralelo,
  sobre trayectorias remuestreadas con un paso fijo y, para la silueta, un tope de puntos.
- Precisión geométrica. La ruta más grande de cada par frecuente frente a su ruta base,
  que es la variante más usada del par, menos el piso de ruido del par, pasada a puntaje con
  d_ref.
- Silueta con la misma Fréchet, dentro de cada ámbito, sin el ruido.
- Clasificación de las rutas en par frecuente, visita repetida legítima, mezcla del
  mismo corredor o recorridos distintos.
- Índice de eficiencia relativa.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit, prange
from sklearn.metrics import silhouette_samples

from .geo import resample_polyline
from .revision import frechet_discreta
from .trayectorias import concatenar  # noqa: F401  los notebooks de la Fase 6 la usan como ev.concatenar


# --- Fréchet ---------------------------------------------------------------------------
def remuestrear(xy: np.ndarray, paso_m: float, tope: int | None = None) -> np.ndarray:
    """Un punto cada paso_m metros de recorrido, con ambos extremos incluidos y a lo sumo
    tope puntos. En los recorridos largos el paso efectivo crece."""
    largo = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
    n = max(2, int(np.ceil(largo / paso_m)) + 1)
    if tope is not None:
        n = min(n, tope)
    return resample_polyline(xy, n)


@njit(parallel=True, cache=True)
def frechet_pares(coords: np.ndarray, inicio: np.ndarray, fin: np.ndarray, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    """Fréchet discreta de cada par ia[k], ib[k], con las trayectorias concatenadas en coords."""
    out = np.empty(ia.shape[0])
    for k in prange(ia.shape[0]):
        i, j = ia[k], ib[k]
        out[k] = frechet_discreta(coords[inicio[i]:fin[i]], coords[inicio[j]:fin[j]])
    return out


def frechet_lista(a: list[np.ndarray], b: list[np.ndarray]) -> np.ndarray:
    """Fréchet de cada par a[k], b[k] de polilíneas de largo variable."""
    coords, ini, fin = concatenar(list(a) + list(b))
    n = len(a)
    return frechet_pares(coords, ini, fin, np.arange(n), np.arange(n, 2 * n))


# --- Emparejamiento con la verdad terreno ----------------------------------------------
def par_por_ruta(asign: pd.DataFrame, verdad: pd.DataFrame, pureza_min: float | None = None) -> pd.DataFrame:
    """Par mayoritario, pureza y número de viajes de cada ruta.

    - Par mayoritario es el par más frecuente entre los viajes de la ruta, por pluralidad, y
      los atípicos cuentan como el par -1. En un empate gana un par frecuente sobre -1 y,
      entre pares frecuentes, el de menor id. fqroutes.diagnostico, usado en las Fases 4 y 5,
      aplica la misma pluralidad pero resuelve los empates por el orden de los datos.
    - Pureza es la fracción de los viajes de la ruta que son de su par mayoritario.
    - pureza_min sirve para la sensibilidad. Una ruta cuyo par mayoritario no reúne al menos
      esa fracción de sus viajes no se asigna a ningún par frecuente y queda en -1. Con 0,5 exige
      al menos la mitad de los viajes, lo que en los config y salidas se llama "mayoría estricta".
    """
    v = verdad.set_index("trip_id")
    par = v["par_frecuente_id"].where(v["frecuente"], -1)
    a = asign.loc[asign["ruta_id"] >= 0, ["trip_id", "ambito", "ruta_id"]].copy()
    a["par"] = a["trip_id"].map(par).fillna(-1).astype("int64")
    n = a.groupby("ruta_id").size()
    c = a.groupby(["ruta_id", "par"]).size().rename("viajes").reset_index()
    # primero más viajes, y en empate el par frecuente antes que -1 y el de menor id
    c["atipico"] = c["par"] < 0
    c = c.sort_values(["ruta_id", "viajes", "atipico", "par"], ascending=[True, False, True, True])
    top = c.groupby("ruta_id").first()
    out = pd.DataFrame({
        "ambito": a.groupby("ruta_id")["ambito"].first(),
        "n_viajes": n,
        "par_mayoritario": top["par"],
        "pureza": top["viajes"] / n,
    })
    if pureza_min is not None:
        out.loc[out["pureza"] < pureza_min, "par_mayoritario"] = -1
    return out


def ruta_base_por_par(verdad: pd.DataFrame, pares, regla: str = "mas_usada") -> dict[int, int]:
    """Variante que hace de ruta base de cada par frecuente.

    - "mas_usada" toma la variante con más viajes del par, y en empate la de menor número.
    - "variante_0" toma la primera variante generada, y si ningún viaje del par la usa, la más usada.
    """
    fr = verdad[verdad["frecuente"]]
    uso = fr.groupby(["par_frecuente_id", "variante"]).size().rename("viajes").reset_index()
    uso = uso.sort_values(["par_frecuente_id", "viajes", "variante"], ascending=[True, False, True])
    mas_usada = uso.groupby("par_frecuente_id")["variante"].first().astype(int)
    if regla == "mas_usada":
        return {int(p): int(mas_usada.get(p, 0)) for p in pares}
    con_v0 = set(uso.loc[uso["variante"] == 0, "par_frecuente_id"])
    return {int(p): 0 if p in con_v0 or p not in mas_usada.index else int(mas_usada[p]) for p in pares}


def recuperacion(asign: pd.DataFrame, verdad: pd.DataFrame, rutas: pd.DataFrame) -> dict:
    """Pares frecuentes recuperados y cobertura con el par mayoritario de par_por_ruta.

    - Un par está recuperado si es el par mayoritario de al menos una ruta.
    - La cobertura es la fracción de los viajes frecuentes que quedan en una ruta cuyo par
      mayoritario es el suyo.
    """
    v = verdad.set_index("trip_id")
    par = v["par_frecuente_id"].where(v["frecuente"], -1)
    a = asign[["trip_id", "ruta_id"]].copy()
    a["par"] = a["trip_id"].map(par).fillna(-1).astype("int64")
    a["par_ruta"] = a["ruta_id"].map(rutas["par_mayoritario"])
    frec = a[a["par"] >= 0]
    con_par = rutas.loc[rutas["par_mayoritario"] >= 0, "par_mayoritario"]
    total = int(par[par >= 0].nunique())
    en_ruta = a[a["ruta_id"] >= 0].join(rutas["pureza"], on="ruta_id")
    return {"pares_frecuentes": total, "pares_recuperados": int(con_par.nunique()),
            "pares_recuperados_pct": 100 * con_par.nunique() / total,
            "cobertura_viajes_frecuentes_pct": 100 * float((frec["par_ruta"] == frec["par"]).mean()),
            "rutas": int(len(rutas)), "rutas_por_par_recuperado": float(con_par.value_counts().mean()),
            "pureza_media_ponderada": float(en_ruta["pureza"].mean())}


def ruta_mas_grande(rutas: pd.DataFrame) -> pd.Series:
    """ruta_id de la ruta con más viajes de cada par recuperado, y en empate la de menor id."""
    r = rutas[rutas["par_mayoritario"] >= 0].reset_index().sort_values(["par_mayoritario", "n_viajes", "ruta_id"],
                                                                        ascending=[True, False, True])
    return r.groupby("par_mayoritario")["ruta_id"].first()


def puntaje(exceso_m, d_ref_m: float):
    """Puntaje de precisión, 1 si la ruta coincide con la base y 0 desde d_ref."""
    return np.clip(1.0 - np.asarray(exceso_m, dtype=float) / d_ref_m, 0.0, 1.0)


def clasificar_rutas(rutas: pd.DataFrame, cuota_lugares_n: pd.Series, marca_frechet: pd.Series,
                     min_viajes_visita: int) -> pd.Series:
    """Tipo de cada ruta.

    - par frecuente si su par mayoritario es un par frecuente de la generación.
    - visita repetida si es de atípicos con >= min_viajes_visita viajes al mismo par de
      lugares de 500 m de la Fase 3. Es una ruta frecuente legítima.
    - recorridos distintos si es de atípicos y tiene la marca de Fréchet de la Fase 5. Junta
      recorridos que se apartan más de lo que se apartan dos variantes de un par.
    - mismo corredor para el resto, visitas atípicas a lugares cercanos por el mismo
      corredor. Es variabilidad esperada.
    """
    tipo = pd.Series("mismo corredor", index=rutas.index)
    atip = rutas["par_mayoritario"] < 0
    visita = atip & (cuota_lugares_n.reindex(rutas.index).fillna(0) >= min_viajes_visita)
    distinta = atip & ~visita & marca_frechet.reindex(rutas.index).fillna(False).astype(bool)
    tipo[~atip] = "par frecuente"
    tipo[visita] = "visita repetida"
    tipo[distinta] = "recorridos distintos"
    return tipo


# --- Silueta -----------------------------------------------------------------------------
def silueta(ambito: np.ndarray, etiquetas: np.ndarray, D_por_ambito: dict[int, tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    """Silueta de cada viaje en ruta, dentro de su ámbito, en los ámbitos con >= 2 rutas.

    ambito y etiquetas van por viaje, alineados, con -1 para el ruido. D_por_ambito
    asocia a cada ámbito los índices de sus viajes en el arreglo común y la matriz de Fréchet
    entre ellos, y debe contener a todos los viajes en ruta de los ámbitos evaluados.
    """
    filas = []
    for a, (idx, D) in D_por_ambito.items():
        lab = etiquetas[idx]
        en = lab >= 0
        if len(np.unique(lab[en])) < 2:
            continue
        sub = np.flatnonzero(en)
        s = silhouette_samples(D[np.ix_(sub, sub)], lab[sub], metric="precomputed")
        filas.append(pd.DataFrame({"i": idx[sub], "ambito": a, "ruta_id": lab[sub], "silueta": s}))
    return pd.concat(filas, ignore_index=True) if filas else pd.DataFrame(columns=["i", "ambito", "ruta_id", "silueta"])


# --- Índice de eficiencia relativa -------------------------------------------------------
def indice(precision: pd.Series, tiempo: pd.Series, ram: pd.Series, forma: str = "producto") -> pd.DataFrame:
    """Índice = precisión / (tiempo × RAM), con tiempo y RAM normalizados al máximo y el índice también.

    forma = "raiz" usa la raíz del producto, solo como sensibilidad para ver cuánto pesa el tiempo.
    """
    t, r = tiempo / tiempo.max(), ram / ram.max()
    costo = t * r if forma == "producto" else np.sqrt(t * r)
    i = precision / costo
    return pd.DataFrame({"precision": precision, "tiempo_norm": t, "ram_norm": r, "indice": i / i.max()})

"""Ajuste de distribuciones y resúmenes empíricos para calibrar la generación sintética."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

CANDIDATES = {
    "lognorm": stats.lognorm,
    "gamma": stats.gamma,
    "weibull_min": stats.weibull_min,
    "expon": stats.expon,
}


def fit_distributions(x, candidates=CANDIDATES) -> pd.DataFrame:
    """Ajusta distribuciones positivas con loc fijo en 0 y las ordena por AIC.

    Se reporta también el estadístico KS como medida de bondad de ajuste. El p-valor
    es solo indicativo porque los parámetros se estiman con los mismos datos.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    rows = []
    for name, dist in candidates.items():
        try:
            params = dist.fit(x, floc=0)
        except Exception:  # noqa: BLE001 - un ajuste fallido simplemente se omite
            continue
        ll = np.sum(dist.logpdf(x, *params))
        k = len(params) - 1  # loc fijo
        ks = stats.kstest(x, dist.cdf, args=params)
        rows.append({"distribucion": name, "params": [float(p) for p in params],
                     "aic": 2 * k - 2 * ll, "ks_stat": ks.statistic, "ks_p": ks.pvalue,
                     "n": len(x)})
    return pd.DataFrame(rows).sort_values("aic").reset_index(drop=True)


def best_fit(x) -> dict:
    df = fit_distributions(x)
    r = df.iloc[0]
    return {"distribucion": r["distribucion"], "params": r["params"],
            "ks_stat": float(r["ks_stat"]), "n": int(r["n"])}


def quantiles(x, qs=(0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)) -> dict:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return {f"p{int(q * 100):02d}": float(np.quantile(x, q)) for q in qs} | {
        "media": float(x.mean()), "desv": float(x.std(ddof=1)), "n": int(len(x))}


def robust_sigma_halfnormal(d) -> float:
    """σ de un ruido gaussiano 1D a partir de distancias perpendiculares |N(0,σ)|.

    La mediana de una half-normal es σ × Φ⁻¹(0.75) ≈ 0.6745σ. Usar la mediana hace la
    estimación robusta a puntos asignados a la arista equivocada.
    """
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    return float(np.median(d) / stats.norm.ppf(0.75))


def holm(pvalues) -> np.ndarray:
    """Valores p ajustados por Holm-Bonferroni, que controla el error de familia en pruebas
    múltiples."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    adj = np.empty(m)
    acum = 0.0
    for k, i in enumerate(np.argsort(p)):
        acum = max(acum, min(1.0, (m - k) * p[i]))
        adj[i] = acum
    return adj


def k_distancias(D: np.ndarray, k: int) -> np.ndarray:
    """Distancia de cada elemento a su k-ésimo vecino más cercano, sin contarse a sí mismo.

    Con min_pts = 3 de DBSCAN, que cuenta el propio punto, k = 2. Un viaje es núcleo si su
    2.º vecino está a eps o menos.
    """
    return np.sort(D, axis=1)[:, k]


def antimodo_log(x, factor_banda: float = 1.0, malla: int = 512, escala: str = "log") -> dict:
    """Valle entre el primer modo y el resto de la densidad de log10(x), usado en la Fase 4.

    Las k-distancias de los viajes de un ámbito son una mezcla. Los viajes que se repiten
    tienen un vecino muy cercano, que forma el primer modo, y los demás quedan lejos. El
    umbral es el primer mínimo local de la densidad a la derecha del primer modo. La densidad
    es una KDE gaussiana con banda de Scott × factor_banda.

    escala="lineal" usa x sin logaritmo, para distancias acotadas como 1 - coincidencia
    de SPRV. Los valores de log10 del resultado están entonces en escala lineal.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    lx = np.log10(x) if escala == "log" else x
    kde = stats.gaussian_kde(lx, bw_method=lambda s: s.scotts_factor() * factor_banda)
    g = np.linspace(lx.min(), lx.max(), malla)
    f = kde(g)
    maximos = np.flatnonzero((f[1:-1] > f[:-2]) & (f[1:-1] >= f[2:])) + 1
    minimos = np.flatnonzero((f[1:-1] < f[:-2]) & (f[1:-1] <= f[2:])) + 1
    modo = maximos[0]
    valle = minimos[minimos > modo]
    a_x = (lambda u: 10 ** u) if escala == "log" else (lambda u: u)
    if len(valle) == 0:
        return {"umbral": None, "modo": float(a_x(g[modo])), "log10": g, "densidad": f}
    v = valle[0]
    return {"umbral": float(a_x(g[v])), "modo": float(a_x(g[modo])),
            "densidad_valle_sobre_modo": float(f[v] / f[modo]), "log10": g, "densidad": f}


def codo(x) -> dict:
    """Codo de la curva de k-distancias ordenadas con el método Kneedle de Satopää et al., 2011.

    Es la heurística clásica para el eps de DBSCAN de Ester et al., 1996. Se ordenan las
    k-distancias de menor a mayor, se normalizan rango y valor a [0, 1] y el codo es el punto
    de mayor distancia por debajo de la diagonal, porque la curva es convexa y creciente. Se
    usa cuando la densidad no tiene un valle.
    """
    y = np.sort(np.asarray(x, dtype=float)[np.isfinite(x)])
    xn = np.linspace(0, 1, len(y))
    yn = (y - y[0]) / (y[-1] - y[0])
    k = int(np.argmax(xn - yn))
    return {"umbral": float(y[k]), "fraccion_bajo_umbral": float(xn[k]), "curva_x": xn, "curva_y": y}

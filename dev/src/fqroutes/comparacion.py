"""Análisis comparativo y árbol de decisión de la Fase 7.

- Incertidumbre y empates. Bootstrap pareado de una métrica sobre sus unidades, sean pares
  frecuentes, ámbitos o viajes, o independiente por método cuando las unidades son rutas. Dos
  métodos empatan si el IC de su diferencia contiene el 0, o si los rangos de sus repeticiones
  se solapan.
- Orden por criterio, 1 + número de métodos mejores sin empate, y valor relativo al mejor.
- Índice generalizado, precisión / (tiempo × RAM)^alfa, y el alfa en que cambia el primero.
- Cruces por volumen, con la RAM interpolada entre ventanas y el tiempo extrapolado con pendientes.
- Árbol de decisión. Preguntas binarias que descartan métodos, enumeración de todos los
  escenarios, árbol compacto que respeta el orden de las preguntas, figura del árbol por
  descarte con dibujar_cascada y fuente Mermaid.
"""
from __future__ import annotations

import itertools
import textwrap
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# --- Incertidumbre y empates ------------------------------------------------------------
def bootstrap(f: Callable[[np.ndarray], np.ndarray], n: int, remuestras: int, semilla: int) -> np.ndarray:
    """Bootstrap pareado. f recibe los índices remuestreados y da los valores de los k métodos.
    Devuelve un arreglo de B filas por k columnas."""
    rng = np.random.default_rng(semilla)
    return np.array([f(rng.integers(0, n, n)) for _ in range(remuestras)])


def bootstrap_independiente(valores: list[np.ndarray], f: Callable[[np.ndarray], float], remuestras: int,
                            semilla: int) -> np.ndarray:
    """Bootstrap por separado de cada método, cuando sus unidades son distintas, como sus rutas.
    Devuelve un arreglo de B filas por k columnas."""
    rng = np.random.default_rng(semilla)
    out = np.empty((remuestras, len(valores)))
    for b in range(remuestras):
        for k, v in enumerate(valores):
            out[b, k] = f(v[rng.integers(0, len(v), len(v))])
    return out


def empates_ic(muestras: np.ndarray, nivel: float) -> np.ndarray:
    """Matriz k × k, True si el IC percentil de la diferencia entre i y j contiene el 0."""
    k = muestras.shape[1]
    a = (1 - nivel) / 2
    emp = np.eye(k, dtype=bool)
    for i, j in itertools.combinations(range(k), 2):
        lo, hi = np.nanquantile(muestras[:, i] - muestras[:, j], [a, 1 - a])
        emp[i, j] = emp[j, i] = lo <= 0 <= hi
    return emp


def empates_rango(rangos: list[tuple[float, float]]) -> np.ndarray:
    """Matriz k × k, True si los rangos [min, max] de dos métodos se solapan."""
    k = len(rangos)
    emp = np.eye(k, dtype=bool)
    for i, j in itertools.combinations(range(k), 2):
        emp[i, j] = emp[j, i] = rangos[i][0] <= rangos[j][1] and rangos[j][0] <= rangos[i][1]
    return emp


def descarte_peor(valores, mayor_es_mejor: bool, empate: np.ndarray) -> int | None:
    """Índice del método de peor valor si no empata con el mejor, según la regla del árbol, y None si empata."""
    v = np.asarray(valores, dtype=float)
    peor, mejor = (np.argmin(v), np.argmax(v)) if mayor_es_mejor else (np.argmax(v), np.argmin(v))
    return None if peor == mejor or empate[peor, mejor] else int(peor)


def ic(muestras: np.ndarray, nivel: float) -> np.ndarray:
    """IC percentil de cada método, en un arreglo de k filas por 2 columnas."""
    a = (1 - nivel) / 2
    return np.nanquantile(muestras, [a, 1 - a], axis=0).T


def orden(valores, mayor_es_mejor: bool, empate: np.ndarray) -> np.ndarray:
    """Orden por criterio, 1 + número de métodos estrictamente mejores y sin empate."""
    v = np.asarray(valores, dtype=float)
    mejor = (v[None, :] > v[:, None]) if mayor_es_mejor else (v[None, :] < v[:, None])
    return 1 + (mejor & ~empate).sum(axis=1)


def relativo_al_mejor(valores, mayor_es_mejor: bool) -> np.ndarray:
    """Valor frente al mejor, que vale 1. Cuando menor es mejor, se usa mejor / valor."""
    v = np.asarray(valores, dtype=float)
    if mayor_es_mejor:
        return v / v.max()
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(v == v.min(), 1.0, v.min() / v)  # en 0 / 0, como con 0 falsos positivos, el mejor vale 1


# --- Índice generalizado -----------------------------------------------------------------
def indice_alfa(precision, tiempo, ram, alfa: float) -> np.ndarray:
    """precisión / (tiempo × RAM)^alfa, con tiempo, RAM e índice normalizados al máximo."""
    p, t, r = (np.asarray(x, dtype=float) for x in (precision, tiempo, ram))
    i = p / ((t / t.max()) * (r / r.max())) ** alfa
    return i / i.max()


def alfa_cruce(p_a, c_a, p_b, c_b) -> float:
    """Alfa en que dos métodos empatan en el índice generalizado, con c = tiempo × RAM normalizados.

    Si cae fuera de [0, 1] o no hay solución, el orden entre los dos no cambia en el rango estudiado.
    """
    if np.isclose(c_a, c_b):
        return np.nan
    return float(np.log(p_a / p_b) / np.log(c_a / c_b))


# --- Cruces por volumen ------------------------------------------------------------------
def cruce_loglog(x, ya, yb) -> float | None:
    """Primer x en que ya - yb cambia de signo, con interpolación log-log entre puntos medidos."""
    x, ya, yb = (np.asarray(v, dtype=float) for v in (x, ya, yb))
    d = np.log(ya) - np.log(yb)
    for k in range(len(x) - 1):
        if d[k] == 0:
            return float(x[k])
        if d[k] * d[k + 1] < 0:
            lx = np.log(x[k]) + (np.log(x[k + 1]) - np.log(x[k])) * d[k] / (d[k] - d[k + 1])
            return float(np.exp(lx))
    return None


def factor_cruce(y_rapido: float, b_rapido: float, y_lento: float, b_lento: float) -> float:
    """Factor de volumen k en que y_rapido × k^b_rapido = y_lento × k^b_lento, o inf si no se cruzan."""
    if b_rapido <= b_lento:
        return np.inf
    return float((y_lento / y_rapido) ** (1.0 / (b_rapido - b_lento)))


# --- Árbol de decisión ---------------------------------------------------------------------
def aplicar(respuestas: dict[str, bool], claves: list[str], metodos: list[str],
            filtros: dict[str, Callable[[dict], tuple[set, str]]], notas: dict[str, dict[str, str]],
            prioridad: Callable[[dict, list[str]], list[str]]) -> dict:
    """Recomendación para un escenario.

    En el orden de claves, cada pregunta respondida "sí" con un filtro descarta los métodos
    que devuelve el filtro. Si el descarte dejaría sin métodos, no se aplica y queda como
    advertencia de conflicto. Los que quedan se ordenan con prioridad, y notas agrega
    advertencias por método para las preguntas respondidas "sí".
    """
    quedan, descartes, advertencias = list(metodos), [], []
    for c in claves:
        if not respuestas[c] or c not in filtros:
            continue
        desc, motivo = filtros[c](respuestas)
        nuevo = [m for m in quedan if m not in desc]
        if desc & set(quedan) and not nuevo:
            advertencias.append(f"conflicto en {c}, {motivo}, no se descarta porque ningún método cumpliría todo")
        elif desc & set(quedan):
            descartes += [(m, c, motivo) for m in quedan if m in desc]
            quedan = nuevo
    ordenados = prioridad(respuestas, quedan)
    for c in claves:
        if respuestas[c]:
            for m in ordenados:
                if m in notas.get(c, {}):
                    advertencias.append(f"{m}, {notas[c][m]}")
    return {"principal": ordenados[0], "alternativa": ordenados[1] if len(ordenados) > 1 else None,
            "quedan": ordenados, "descartes": descartes, "advertencias": advertencias}


def escenarios(claves: list[str], **kw) -> pd.DataFrame:
    """Las 2^k combinaciones de respuestas con su recomendación."""
    filas = []
    for combo in itertools.product([False, True], repeat=len(claves)):
        r = dict(zip(claves, combo))
        out = aplicar(r, claves, **kw)
        filas.append({**r, "principal": out["principal"], "alternativa": out["alternativa"],
                      "quedan": " > ".join(out["quedan"]),
                      "descartados": ", ".join(f"{m} por {c}" for m, c, _ in out["descartes"]),
                      "advertencias": ". ".join(out["advertencias"])})
    return pd.DataFrame(filas)


def arbol_compacto(tabla: pd.DataFrame, claves: list[str], salida: str = "principal") -> dict:
    """Árbol binario que respeta el orden de las preguntas y omite las que no cambian salida.

    En cada nodo se pregunta la primera clave, en orden, de la que depende la salida dentro del
    subconjunto de escenarios. Si la salida es única, el nodo es una hoja. Reproduce la tabla
    exactamente por construcción.
    """
    def relevante(t, c):
        otras = [k for k in claves if k != c]
        g = t.groupby(otras)[salida].nunique() if otras else pd.Series([t[salida].nunique()])
        return (g > 1).any()

    def nodo(t, usadas):
        if t[salida].nunique() == 1:
            return {"hoja": t[salida].iloc[0], "escenarios": len(t), "filas": t}
        c = next(k for k in claves if k not in usadas and relevante(t, k))
        return {"pregunta": c, "si": nodo(t[t[c]], usadas | {c}), "no": nodo(t[~t[c]], usadas | {c})}

    return nodo(tabla, set())


def hojas(arbol: dict) -> list[dict]:
    if "hoja" in arbol:
        return [arbol]
    return hojas(arbol["si"]) + hojas(arbol["no"])


def profundidad(arbol: dict) -> int:
    return 0 if "hoja" in arbol else 1 + max(profundidad(arbol["si"]), profundidad(arbol["no"]))


def dibujar_arbol(arbol: dict, textos: dict[str, str], etiqueta_hoja: Callable[[dict], str], colores: dict[str, str],
                  titulo: str, nota: str, ancho_texto: int = 28):
    """Figura del árbol, con las preguntas en recuadros grises y las hojas con el color del método principal."""
    pos, k = {}, [0]

    def ubicar(n, d):
        if "hoja" in n:
            pos[id(n)] = (k[0], d)
            k[0] += 1
        else:
            ubicar(n["no"], d + 1)
            ubicar(n["si"], d + 1)
            pos[id(n)] = ((pos[id(n["no"])][0] + pos[id(n["si"])][0]) / 2, d)

    ubicar(arbol, 0)
    n_hojas, prof = k[0], profundidad(arbol)
    fig, ax = plt.subplots(figsize=(max(10, 2.1 * n_hojas), 1.9 * (prof + 1) + 1))
    ax.set_xlim(-0.6, n_hojas - 0.4)
    ax.set_ylim(-(prof + 0.6), 0.7)
    ax.axis("off")

    def caja(x, y, texto, color, borde):
        lineas = "\n".join(textwrap.wrap(texto, ancho_texto))
        ax.text(x, y, lineas, ha="center", va="center", fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.35", fc=color, ec=borde, lw=1))

    def trazar(n):
        x, d = pos[id(n)]
        if "hoja" in n:
            caja(x, -d, etiqueta_hoja(n), colores.get(n["hoja"], "white"), "black")
            return
        for rama, txt in (("no", "No"), ("si", "Sí")):
            xh, dh = pos[id(n[rama])]
            ax.annotate("", xy=(xh, -dh + 0.28), xytext=(x, -d - 0.28),
                        arrowprops=dict(arrowstyle="->", color="0.4", lw=0.9))
            ax.text((x + xh) / 2, -(d + dh) / 2, txt, fontsize=7, ha="center", va="center", color="0.25",
                    bbox=dict(fc="white", ec="none", pad=0.5))
            trazar(n[rama])
        caja(x, -d, textos[n["pregunta"]], "0.92", "0.5")

    trazar(arbol)
    ax.set_title(titulo, fontsize=10)
    fig.text(0.5, 0.01, nota, ha="center", fontsize=7.5, style="italic", wrap=True)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def dibujar_cascada(pasos: list[tuple[str, str]], final: pd.DataFrame, colores: dict[str, str], titulo: str, nota: str):
    """Árbol por descarte. En cada pregunta binaria el Sí descarta un método y el No sigue, y al
    final una tabla da la recomendación según los métodos que quedan y la prioridad.

    Cada elemento de pasos es la pregunta y el texto de la rama "Sí". final tiene las
    columnas quedan, precision y compacidad, con el método recomendado en cada prioridad.
    """
    n = len(pasos)
    alto = 1.15 * n + 0.6 * len(final) + 1.8
    fig, ax = plt.subplots(figsize=(11, alto))
    ax.set_xlim(0, 11)
    ax.set_ylim(-alto, 0.4)
    ax.axis("off")
    y = 0.55
    for k, (preg, si) in enumerate(pasos):
        y -= 1.15
        ax.text(3.2, y, f"{k + 1}. " + "\n".join(textwrap.wrap(preg, 46)), ha="center", va="center", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.4", fc="0.93", ec="0.5"))
        ax.annotate("", xy=(6.6, y), xytext=(5.85, y), arrowprops=dict(arrowstyle="->", color="0.35"))
        ax.text(6.22, y + 0.13, "Sí", fontsize=7.5, ha="center", color="0.25")
        descarte = si.startswith("descarta")
        ax.text(6.7, y, "\n".join(textwrap.wrap(si, 52)), ha="left", va="center", fontsize=7.8,
                bbox=dict(boxstyle="round,pad=0.35", fc="#fde0dc" if descarte else "0.97", ec="#c0504d" if descarte else "0.5"))
        ax.annotate("", xy=(3.2, y - 0.78), xytext=(3.2, y - 0.38), arrowprops=dict(arrowstyle="->", color="0.35"))
        ax.text(3.35, y - 0.6, "No / después del descarte", fontsize=7, color="0.3", va="center")
    y -= 1.2
    ax.text(3.2, y, "Métodos que quedan → recomendación según la prioridad final", ha="center", va="center", fontsize=8.5,
            fontweight="bold")
    y -= 0.45
    xs = [0.6, 4.6, 7.8]
    for x, t in zip(xs, ["Quedan", "Prioridad: precisión geométrica", "Prioridad: compacidad"]):
        ax.text(x, y, t, fontsize=8, fontweight="bold", va="center")
    for _, f in final.iterrows():
        y -= 0.6
        ax.text(xs[0], y, f["quedan"], fontsize=8, va="center")
        for x, c in zip(xs[1:], ["precision", "compacidad"]):
            ax.text(x, y, f[c], fontsize=8, va="center", bbox=dict(boxstyle="round,pad=0.3", fc=colores.get(f[c].split(" ")[0], "white"), ec="0.6"))
    ax.set_title(titulo, fontsize=10)
    fig.text(0.5, 0.005, "\n".join(textwrap.wrap(nota, 150)), ha="center", va="bottom", fontsize=7.5, style="italic")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    return fig


def mermaid(arbol: dict, textos: dict[str, str], etiqueta_hoja: Callable[[dict], str]) -> str:
    """Fuente Mermaid del árbol, como flowchart."""
    lineas, cont = ["flowchart TD"], [0]

    def limpio(s):
        return s.replace('"', "'")

    def nodo(n):
        i = f"N{cont[0]}"
        cont[0] += 1
        if "hoja" in n:
            lineas.append(f'    {i}(["{limpio(etiqueta_hoja(n))}"])')
            return i
        lineas.append(f'    {i}{{"{limpio(textos[n["pregunta"]])}"}}')
        si, no = nodo(n["si"]), nodo(n["no"])
        lineas.append(f"    {i} -- Sí --> {si}")
        lineas.append(f"    {i} -- No --> {no}")
        return i

    nodo(arbol)
    return "\n".join(lineas)

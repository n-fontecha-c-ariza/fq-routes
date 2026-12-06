"""DTCD, Deep Trajectory Clustering basado en Densidad, el método 3 de la Fase 4.

Adopta el aprendizaje de representaciones del autoencoder secuencia a secuencia de C. Wang
et al., 2022, y reemplaza su agrupamiento, un k-means continuo optimizado junto con el
autoencoder, por DBSCAN sobre los embeddings.

1. Cada viaje se remuestrea a n_puntos puntos equiespaciados y sus coordenadas se
   normalizan por ámbito, con el centro y la escala de los puntos del ámbito, para que el
   embedding distinga recorridos dentro de un mismo ámbito y no se gaste en la posición
   absoluta.
2. Autoencoder LSTM codificador-decodificador entrenado por reconstrucción con MSE y con
   todos los viajes del dataset, porque es no supervisado y trabaja por viaje. El
   embedding es una proyección lineal del último estado oculto del codificador.
3. DBSCAN con eps y min_pts sobre los embeddings, dentro de cada ámbito procesable.
4. La ruta representativa es el medoide según la distancia euclidiana entre embeddings.

El entrenamiento forma parte del costo del método y se mide como una etapa propia.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import DBSCAN
from torch import nn

from ..salidas import medoide
from ..trayectorias import remuestrear_n, trayectorias_xy


class Autoencoder(nn.Module):
    def __init__(self, oculto: int, embedding: int):
        super().__init__()
        self.cod = nn.LSTM(2, oculto, batch_first=True)
        self.a_emb = nn.Linear(oculto, embedding)
        self.de_emb = nn.Linear(embedding, oculto)
        self.dec = nn.LSTM(oculto, oculto, batch_first=True)
        self.salida = nn.Linear(oculto, 2)

    def codificar(self, x):
        _, (h, _) = self.cod(x)
        return self.a_emb(h[-1])

    def forward(self, x):
        z = self.codificar(x)
        entrada = self.de_emb(z).unsqueeze(1).expand(-1, x.shape[1], -1)
        y, _ = self.dec(entrada)
        return self.salida(y), z


def secuencias(viajes: pd.DataFrame, puntos: pd.DataFrame, n_puntos: int, comun: dict):
    """Secuencias de forma viajes × n_puntos × 2 normalizadas por ámbito, y la escala en metros de cada viaje."""
    tray = trayectorias_xy(puntos, viajes["trip_id"], comun["proyeccion_lat0"], comun["proyeccion_lon0"])
    X = np.stack([remuestrear_n(tray[t], n_puntos) for t in viajes["trip_id"]])
    amb = viajes["ambito"].to_numpy()
    _, inv = np.unique(amb, return_inverse=True)
    k = inv.max() + 1
    cnt = np.bincount(inv) * n_puntos
    centro = np.column_stack([np.bincount(inv, X[:, :, c].sum(axis=1), k) / cnt for c in (0, 1)])
    dif = X - centro[inv][:, None, :]
    escala = np.sqrt(np.bincount(inv, (dif ** 2).sum(axis=(1, 2)), k) / cnt / 2)
    escala = np.maximum(escala, 1.0)  # evita dividir por 0 en un ámbito de un solo punto repetido
    Xn = dif / escala[inv][:, None, None]
    return Xn.astype(np.float32), escala[inv]


def entrenar(X: np.ndarray, params: dict, semilla: int, registro: list | None = None) -> Autoencoder:
    """Entrena el autoencoder con Adam y se detiene cuando la pérdida de validación deja de bajar."""
    torch.manual_seed(semilla)
    rng = np.random.default_rng(semilla)
    perm = rng.permutation(len(X))
    n_val = int(len(X) * params["fraccion_validacion"])
    val, tr = torch.from_numpy(X[perm[:n_val]]), torch.from_numpy(X[perm[n_val:]])
    modelo = Autoencoder(params["oculto"], params["embedding"])
    opt = torch.optim.Adam(modelo.parameters(), lr=params["tasa_aprendizaje"])
    perdida = nn.MSELoss()
    gen = torch.Generator().manual_seed(semilla)
    mejor, sin_mejora, estado = np.inf, 0, None
    for epoca in range(params["epocas_max"]):
        modelo.train()
        orden = torch.randperm(len(tr), generator=gen)
        for k in range(0, len(tr), params["lote"]):
            xb = tr[orden[k:k + params["lote"]]]
            opt.zero_grad()
            y, _ = modelo(xb)
            loss = perdida(y, xb)
            loss.backward()
            opt.step()
        modelo.eval()
        with torch.no_grad():
            lv = float(np.mean([perdida(modelo(val[k:k + 2048])[0], val[k:k + 2048]).item() for k in range(0, len(val), 2048)]))
        if registro is not None:
            registro.append({"epoca": epoca + 1, "perdida_validacion": lv})
        if lv < mejor * (1 - params["mejora_min"]):
            mejor, sin_mejora = lv, 0
            estado = {k: v.clone() for k, v in modelo.state_dict().items()}
        else:
            sin_mejora += 1
            if sin_mejora >= params["paciencia"]:
                break
    modelo.load_state_dict(estado)
    modelo.eval()
    return modelo


@torch.no_grad()
def codificar(modelo: Autoencoder, X: np.ndarray, lote: int = 2048) -> np.ndarray:
    return np.vstack([modelo.codificar(torch.from_numpy(X[k:k + lote])).numpy() for k in range(0, len(X), lote)])


@torch.no_grad()
def error_reconstruccion_m(modelo: Autoencoder, X: np.ndarray, escala: np.ndarray, lote: int = 2048) -> np.ndarray:
    """Distancia media en metros entre los puntos de cada secuencia y su reconstrucción."""
    err = []
    for k in range(0, len(X), lote):
        xb = torch.from_numpy(X[k:k + lote])
        err.append(torch.linalg.norm(modelo(xb)[0] - xb, dim=2).mean(dim=1).numpy())
    return np.concatenate(err) * escala


def agrupar(viajes: pd.DataFrame, Z: np.ndarray, eps: float, min_pts: int):
    """DBSCAN por ámbito sobre los embeddings Z, alineados con viajes, y medoides."""
    trip = viajes["trip_id"].to_numpy()
    amb = viajes["ambito"].to_numpy()
    etiquetas = np.full(len(viajes), -1, dtype=np.int64)
    medoides, siguiente = {}, 0
    orden = np.argsort(amb, kind="stable")
    for idx in np.split(orden, np.flatnonzero(np.diff(amb[orden])) + 1):
        Za = Z[idx]
        D = np.linalg.norm(Za[:, None, :] - Za[None, :, :], axis=2)
        lab = DBSCAN(eps=eps, min_samples=min_pts, metric="precomputed").fit_predict(D)
        for k in range(lab.max() + 1):
            miembros = np.flatnonzero(lab == k)
            etiquetas[idx[miembros]] = siguiente
            medoides[siguiente] = int(trip[idx[miembros[medoide(D[np.ix_(miembros, miembros)])]]])
            siguiente += 1
    return pd.Series(etiquetas, index=trip), medoides


def ejecutar(viajes, puntos, params, comun, med, todos=None):
    """viajes son los procesables. El autoencoder se entrena con todos los viajes del dataset, que llegan en todos."""
    with med.etapa("secuencias"):
        X, _ = secuencias(todos, puntos, params["n_puntos"], comun)
    with med.etapa("entrenamiento"):
        registro = []
        modelo = entrenar(X, params, comun["semilla"], registro)
    with med.etapa("embeddings_agrupamiento_y_medoides"):
        pos = pd.Series(np.arange(len(todos)), index=todos["trip_id"].to_numpy())
        Z = codificar(modelo, X[pos.loc[viajes["trip_id"]].to_numpy()])
        etiquetas, medoides = agrupar(viajes, Z, params["eps"], comun["min_pts"])
    return etiquetas, medoides, {"epocas": len(registro), "perdida_validacion_final": registro[-1]["perdida_validacion"],
                                 "viajes_entrenamiento": len(todos)}

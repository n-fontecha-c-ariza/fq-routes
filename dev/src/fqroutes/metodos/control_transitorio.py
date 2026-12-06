"""Control de picos cortos de la Fase 6, con picos de RAM más breves que el intervalo de muestreo.

Reserva y toca MB megabytes, los libera de inmediato y repite VECES veces con pausas
de 0,3 s. Cada pico dura unas decenas de ms. El muestreo cada 0,1 s casi nunca lo ve entero,
y el pico del proceso que registra Windows sí.
"""
import time

import numpy as np
import pandas as pd

MB = 300
VECES = 5


def ejecutar(viajes, puntos, params, comun, med, todos=None):
    with med.etapa("picos"):
        for _ in range(VECES):
            a = np.ones((MB, 2**17))  # 1 MB por fila
            del a
            time.sleep(0.3)
    rid = viajes.groupby("ambito").ngroup()
    etiquetas = pd.Series(rid.to_numpy(), index=viajes["trip_id"].to_numpy())
    medoides = viajes.groupby(rid)["trip_id"].first().to_dict()
    return etiquetas, medoides, {"nota": "control de picos cortos", "mb": MB, "veces": VECES}

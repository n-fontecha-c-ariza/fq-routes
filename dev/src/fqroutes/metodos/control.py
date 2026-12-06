"""Método de control con consumo conocido para verificar la medición. No es uno de los tres métodos.

Reserva 500 MB, multiplica matrices con BLAS usando el presupuesto de hilos y asigna todos los
viajes de cada ámbito a una sola ruta, con el primer viaje como medoide. El notebook 04
comprueba que la medición registre esos consumos y que las salidas pasen las verificaciones.
"""
import numpy as np
import pandas as pd

MB_RESERVADOS = 500


def ejecutar(viajes, puntos, params, comun, med, todos=None):
    with med.etapa("memoria"):
        a = np.ones((MB_RESERVADOS, 2**17))  # 2**17 float64 = 1 MB por fila
        a.sum()
        del a
    with med.etapa("cpu"):
        m = np.random.default_rng(comun["semilla"]).random((2500, 2500))
        for _ in range(15):
            m = m @ m
            m /= np.abs(m).max()
    with med.etapa("agrupar"):
        rid = viajes.groupby("ambito").ngroup()
        etiquetas = pd.Series(rid.to_numpy(), index=viajes["trip_id"].to_numpy())
        medoides = viajes.groupby(rid)["trip_id"].first().to_dict()
    return etiquetas, medoides, {"nota": "método de control"}

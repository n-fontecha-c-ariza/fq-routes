"""Corrida medida de un método en un proceso nuevo, con la medición uniforme de la Fase 4.

Se ejecuta desde dev/ con src en PYTHONPATH.

    .venv/Scripts/python.exe -m fqroutes.correr --config fase_4/config.yaml --metodo dtw_dbscan --salida <carpeta>

Los notebooks usan lanzar, que repite la corrida, verifica que todas den el mismo
resultado y consolida las salidas.

Cada método, en el módulo fqroutes.metodos.<nombre>, cumple este contrato.

- preparar(params, comun) es opcional y corre fuera de la medición. Hace la compilación JIT
  con datos mínimos, para que la primera repetición no pague la compilación y las demás no.
- ejecutar(viajes, puntos, params, comun, med, todos) devuelve etiquetas, medoides e info.
  Recibe los viajes procesables con su ambito, todos los puntos y, en todos, todos los
  viajes del dataset, con los que entrena DTCD. comun incluye hilos. etiquetas es una
  Serie ruta_id por trip_id, con -1 para el ruido e ids únicos en todo el método,
  medoides un dict de ruta_id a trip_id e info un dict con datos de la corrida.
  Marca sus etapas con med.etapa(...).

El tiempo y la CPU se miden desde que el método recibe los datos cargados hasta que devuelve
sus rutas. La carga del dataset y la escritura de las salidas no se miden, porque son iguales
para los tres. La RAM de la Fase 6 es el pico del proceso, que sí incluye la carga, y la
corrida nula mide ese piso.

En la Fase 6 el config puede tomar comun y los parámetros de los métodos de otro config,
indicado en paths.parametros_de, para medir con los valores de la Fase 4 sin copiarlos. Se
puede cambiar el dataset con --dataset, por ejemplo para las ventanas de tiempo, y la semilla
con --semilla, y hacer una corrida nula con --nulo, que carga el dataset, importa el
método y lo prepara, pero no lo ejecuta. Su pico de RAM es el piso que la carga deja en el pico
del proceso.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

from .medicion import Medicion, entorno, fijar_hilos_entorno

METODOS = ("dtw_dbscan", "sprv", "dtcd")


def _funcion(metodo: str, funcion: str | None):
    """Módulo del método, o un 'paquete.modulo' alternativo para pruebas."""
    return importlib.import_module(funcion or f"fqroutes.metodos.{metodo}")


def correr(config: str | Path, metodo: str, salida: str | Path, modulo: str | None = None,
           dataset: str | Path | None = None, semilla: int | None = None, nulo: bool = False) -> dict:
    with open(config, encoding="utf-8") as f:
        hilos = yaml.safe_load(f)["medicion"]["hilos"]
    fijar_hilos_entorno(hilos)

    import numpy as np  # noqa: F401  se importa después de fijar los hilos
    from threadpoolctl import threadpool_limits

    from .io import load_config
    from .salidas import guardar_salidas, tabla_asignaciones, tabla_rutas
    from .trayectorias import ambitos_procesables, asignar_ambitos, cargar_dataset

    cfg = load_config(config)
    base = load_config(cfg["paths"]["parametros_de"]) if "parametros_de" in cfg["paths"] else cfg
    comun, params = dict(base["comun"], hilos=hilos), base.get(metodo) or {}
    if semilla is not None:
        comun["semilla"] = int(semilla)
    mod = _funcion(metodo, modulo)
    if "torch" in sys.modules:
        sys.modules["torch"].set_num_threads(hilos)
    if "numba" in sys.modules:
        sys.modules["numba"].set_num_threads(hilos)

    viajes, puntos = cargar_dataset(dataset or cfg["paths"]["dataset"])
    viajes["ambito"] = asignar_ambitos(viajes)
    proc = ambitos_procesables(viajes, comun["min_viajes_ambito"]).copy()
    if hasattr(mod, "preparar"):
        mod.preparar(params, comun)
    cond = entorno()  # se lee antes de medir e incluye la carga del sistema en ese momento
    gc.collect()

    with threadpool_limits(hilos), Medicion(cfg["medicion"]["intervalo_muestreo_s"]) as med:
        if nulo:
            import pandas as pd

            etiquetas, medoides, info = pd.Series(dtype="int64"), {}, {"nota": "corrida nula"}
        else:
            etiquetas, medoides, info = mod.ejecutar(proc, puntos, params, comun, med, todos=viajes)

    asign = tabla_asignaciones(viajes, etiquetas, comun["min_viajes_ambito"])
    rutas = tabla_rutas(asign, medoides, puntos, metodo)
    meta = {
        "metodo": metodo,
        "nulo": nulo,
        "dataset": str(dataset or cfg["paths"]["dataset"]),
        "viajes_dataset": int(len(viajes)),
        "params": params,
        "comun": comun,
        "hilos": hilos,
        "medicion": med.resultado(),
        "entorno": cond,
        "info": info,
        "rutas": len(rutas["features"]),
        "viajes_procesados": int(asign["procesado"].sum()),
        "viajes_en_rutas": int((asign["ruta_id"] >= 0).sum()),
    }
    guardar_salidas(salida, asign, rutas, meta)
    with open(Path(salida) / "serie.json", "w", encoding="utf-8") as f:
        json.dump(med.serie(), f)
    return meta


def huella(carpeta: str | Path) -> str:
    """Huella de las asignaciones y los medoides, para comparar repeticiones."""
    import pandas as pd

    a = pd.read_parquet(Path(carpeta) / "asignaciones.parquet").sort_values("trip_id")
    with open(Path(carpeta) / "rutas.geojson", encoding="utf-8") as f:
        med = sorted((x["properties"]["ruta_id"], x["properties"]["trip_id_medoide"]) for x in json.load(f)["features"])
    h = hashlib.sha256(a[["trip_id", "ruta_id"]].to_numpy().tobytes())
    h.update(json.dumps(med).encode())
    return h.hexdigest()[:16]


def lanzar(config: str | Path, metodo: str, repeticiones: int, carpeta_reps: str | Path,
           carpeta_final: str | Path, modulo: str | None = None) -> dict:
    """Repite la corrida en procesos nuevos, verifica que den el mismo resultado y consolida.

    Cada repetición queda en carpeta_reps/rep_k. La salida final es la de la última
    repetición, con la medición de todas y su mediana, y queda en carpeta_final.
    """
    import shutil

    import numpy as np

    from .salidas import CLAVES_MEDICION, leer_salidas, guardar_salidas

    config = Path(config).resolve()
    src = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(src) + os.pathsep + os.environ.get("PYTHONPATH", ""),
               PYTHONIOENCODING="utf-8")
    metas, huellas = [], []
    for k in range(1, repeticiones + 1):
        out = Path(carpeta_reps) / f"rep_{k}"
        if out.exists():
            shutil.rmtree(out)
        cmd = [sys.executable, "-m", "fqroutes.correr", "--config", str(config), "--metodo", metodo, "--salida", str(out)]
        if modulo:
            cmd += ["--modulo", modulo]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8")
        if r.returncode != 0:
            raise RuntimeError(f"repetición {k} de {metodo} falló\n{r.stderr[-3000:]}")
        metas.append(leer_salidas(out)[2])
        huellas.append(huella(out))
    asign, rutas, meta = leer_salidas(out)
    meta["repeticiones"] = [m["medicion"] for m in metas]
    meta["condiciones_repeticiones"] = [
        {k: m["entorno"][k] for k in ("fecha", "carga_cpu_sistema_pct", "ram_disponible_gb_inicio", "conectado_a_corriente")}
        for m in metas]
    meta["huellas"] = huellas
    meta["resultado_identico_en_repeticiones"] = len(set(huellas)) == 1
    meta["medicion_mediana"] = {c: float(np.median([m["medicion"][c] for m in metas])) for c in CLAVES_MEDICION}
    etapas = metas[0]["medicion"]["etapas"].keys()
    meta["etapas_mediana"] = {e: {c: float(np.median([m["medicion"]["etapas"][e][c] for m in metas]))
                                  for c in ("reloj_s", "cpu_s", "ram_pico_mb")} for e in etapas}
    guardar_salidas(carpeta_final, asign, rutas, meta)
    shutil.copyfile(out / "serie.json", Path(carpeta_final) / "serie.json")
    return meta


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True)
    p.add_argument("--metodo", required=True)
    p.add_argument("--salida", required=True)
    p.add_argument("--modulo", default=None, help="módulo alternativo de pruebas con preparar y ejecutar")
    p.add_argument("--dataset", default=None, help="carpeta del dataset, por defecto la del config")
    p.add_argument("--semilla", type=int, default=None, help="semilla en lugar de comun.semilla")
    p.add_argument("--nulo", action="store_true", help="corrida nula que carga y prepara sin ejecutar")
    a = p.parse_args(argv)
    meta = correr(a.config, a.metodo, a.salida, a.modulo, a.dataset, a.semilla, a.nulo)
    m = meta["medicion"]
    print(f"{a.metodo}, {meta['rutas']} rutas, {m['reloj_s']:.1f} s, CPU {m['cpu_pct']:.0f} %, "
          f"RAM pico {m['ram_pico_mb']:.0f} MB")


if __name__ == "__main__":
    main()

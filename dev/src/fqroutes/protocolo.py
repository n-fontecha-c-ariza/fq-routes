"""Protocolo de las corridas medidas de la Fase 6.

- Plan en bloques aleatorizados. Cada bloque corre una vez cada combinación de método y
  ventana que todavía necesita repeticiones, en un orden sorteado con semilla fija. Así la
  deriva del equipo durante la noche, por temperatura o procesos de fondo, se reparte entre
  los métodos y no castiga al último.
- Corridas nulas, una por método y ventana, en el primer bloque. Cargan el dataset e
  importan el método sin ejecutarlo, con fqroutes.correr --nulo.
- Semillas extra de DTCD al final, fuera de los bloques. No entran en las cifras de
  desempeño.
- Cada corrida es un proceso nuevo de fqroutes.correr. El proceso que lanza registra
  las condiciones del equipo con medicion.MonitorEquipo y no corre si el equipo no está
  conectado a la corriente.
- Chequeo previo al empezar el plan. Exige el equipo conectado, RAM libre suficiente y
  ninguna de las aplicaciones de procesos_prohibidos abierta, como navegadores,
  videollamadas o reproductores. Si falla, el plan no arranca.
- Otros procesos. Antes de cada corrida, la CPU de los demás procesos durante
  chequeo_previo_s debe quedar en su nivel de reposo + otros_cpu_delta_pct, y si no, se
  espera hasta espera_otros_max_s. Durante la corrida se registra también, para la regla
  de descarte.
- Pausas. pausa_corta_s después de una corrida corta. Después de una larga, al menos
  pausa_larga_min_s y hasta que la temperatura vuelva a temperatura_reposo_k + delta,
  con tope pausa_larga_max_s.
- Reanudable. Una corrida que ya tiene metadatos.json no se repite.
- Equipo despierto. Mientras corre el plan, el proceso que lanza le pide a Windows con
  SetThreadExecutionState que no suspenda el equipo ni apague la pantalla. No consume CPU
  ni cambia la configuración del sistema, y se libera al terminar.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

from .medicion import MonitorEquipo, plan_energia

ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x00000001, 0x00000002


def mantener_despierto(activar: bool = True) -> bool:
    """Pide a Windows que no suspenda el equipo ni apague la pantalla, o libera esa petición."""
    if sys.platform != "win32":
        return False
    import ctypes

    estado = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED if activar else 0)
    return bool(ctypes.windll.kernel32.SetThreadExecutionState(estado))


def carpeta_corrida(base: str | Path, fila) -> Path:
    """Carpeta data/corridas/<ventana>/<metodo>/<hoja>, donde la hoja es rep_k, nulo o semilla_s."""
    if fila["tipo"] == "nula":
        hoja = "nulo"
    elif fila["tipo"] == "semilla":
        hoja = f"semilla_{int(fila['semilla'])}"
    else:
        hoja = f"rep_{int(fila['rep'])}"
    return Path(base) / fila["ventana"] / fila["metodo"] / hoja


def plan_corridas(metodos, repeticiones: dict[str, int], semilla_orden: int,
                  semillas_extra: dict[str, list[int]] | None = None, ventana_semillas: str | None = None) -> pd.DataFrame:
    """Orden de las corridas en bloques aleatorizados, con las nulas en el primero y las semillas al final.

    repeticiones asocia cada ventana a su número de repeticiones. semillas_extra asocia
    cada método a su lista de semillas, que se corren con ventana_semillas.
    """
    rng = np.random.default_rng(semilla_orden)
    filas = []
    for b in range(max(repeticiones.values())):
        bloque = [{"tipo": "medida", "metodo": m, "ventana": v, "rep": b + 1, "semilla": None}
                  for v, r in repeticiones.items() if r > b for m in metodos]
        if b == 0:
            bloque += [{"tipo": "nula", "metodo": m, "ventana": v, "rep": None, "semilla": None}
                       for v in repeticiones for m in metodos]
        for k in rng.permutation(len(bloque)):
            filas.append(dict(bloque[k], bloque=b + 1))
    for m, semillas in (semillas_extra or {}).items():
        for s in semillas:
            filas.append({"tipo": "semilla", "metodo": m, "ventana": ventana_semillas, "rep": None,
                          "semilla": int(s), "bloque": None})
    plan = pd.DataFrame(filas)
    plan.insert(0, "orden", np.arange(1, len(plan) + 1))
    return plan


def reposo(segundos: float = 60, intervalo_s: float = 1.0) -> dict:
    """Medianas de la temperatura y de la CPU de los demás procesos con el equipo en reposo."""
    with MonitorEquipo(intervalo_s) as mon:
        time.sleep(segundos)
    r = mon.resumen()
    return {"temperatura_reposo_k": None if r["temperatura_k"] is None else r["temperatura_k"]["mediana"],
            "otros_cpu_reposo_pct": r["otros_cpu_pct"]["mediana"],
            "otros_cpu_reposo_p90_pct": float(np.quantile([m["otros_cpu_pct"] for m in mon.serie], 0.9))}


def chequeo_previo(prot: dict) -> dict:
    """Condiciones para empezar, que son equipo conectado, RAM libre y ninguna aplicación prohibida abierta."""
    b = psutil.sensors_battery()
    prohibidos = {n.lower() for n in prot["procesos_prohibidos"]}
    abiertos = sorted({p.info["name"] for p in psutil.process_iter(["name"])
                       if (p.info["name"] or "").lower() in prohibidos})
    ram = psutil.virtual_memory().available / 2**30
    r = {"conectado": b is None or b.power_plugged, "ram_disponible_gb": round(ram, 1),
         "aplicaciones_prohibidas_abiertas": abiertos}
    r["ok"] = bool(r["conectado"] and ram >= prot["ram_libre_min_gb"] and not abiertos)
    return r


def _esperar_otros(prot: dict, ref_otros: float | None, registro) -> dict:
    """Espera a que la CPU de los demás procesos vuelva a su nivel de reposo + delta."""
    t0 = time.time()
    while True:
        with MonitorEquipo() as mon:
            time.sleep(prot["chequeo_previo_s"])
        otros = mon.resumen()["otros_cpu_pct"]["mediana"]
        if ref_otros is None or otros <= ref_otros + prot["otros_cpu_delta_pct"]:
            return {"otros_previo_pct": otros, "espera_otros_s": time.time() - t0}
        if time.time() - t0 > prot["espera_otros_max_s"]:
            registro(f"    otros procesos en {otros:.0f} % tras {prot['espera_otros_max_s']} s, se corre y se marca")
            return {"otros_previo_pct": otros, "espera_otros_s": time.time() - t0}
        time.sleep(30)


def _esperar_corriente(registro) -> float:
    """Espera a que el equipo esté conectado y devuelve los segundos esperados."""
    t0 = time.time()
    avisado = False
    while True:
        b = psutil.sensors_battery()
        if b is None or b.power_plugged:
            return time.time() - t0
        if not avisado:
            registro("equipo a batería, se espera a que se conecte para seguir")
            avisado = True
        time.sleep(30)


def _pausa(reloj_s: float, prot: dict, temp_reposo: float | None, registro) -> dict:
    t0 = time.time()
    if reloj_s < prot["umbral_corrida_larga_s"]:
        time.sleep(prot["pausa_corta_s"])
        return {"pausa_s": time.time() - t0, "motivo": "corta"}
    time.sleep(prot["pausa_larga_min_s"])
    mon = MonitorEquipo()
    motivo = "tope"
    while time.time() - t0 < prot["pausa_larga_max_s"]:
        t = mon.leer()["temperatura_k"]
        if temp_reposo is None or t is None:
            motivo = "sin temperatura"
            time.sleep(max(0.0, prot["pausa_larga_max_s"] - (time.time() - t0)))
            break
        if t <= temp_reposo + prot["delta_temperatura_k"]:
            motivo = "temperatura de reposo"
            break
        time.sleep(10)
    return {"pausa_s": time.time() - t0, "motivo": motivo}


def ejecutar_plan(plan: pd.DataFrame, config: str | Path, carpeta: str | Path, datasets: dict[str, str | Path],
                  prot: dict, ref: dict, registro=print) -> pd.DataFrame:
    """Corre el plan en orden y devuelve el registro, que también queda en carpeta/registro.csv.

    datasets asocia cada ventana a la carpeta de su dataset. prot trae las claves de la
    sección protocolo del config. ref es el resultado de reposo, con la
    temperatura y la CPU de los demás procesos en reposo.
    """
    chk = chequeo_previo(prot)
    if not chk["ok"]:
        raise RuntimeError(f"no se cumplen las condiciones para medir {chk}")
    temp_reposo, ref_otros = ref["temperatura_reposo_k"], ref["otros_cpu_reposo_pct"]
    config = Path(config).resolve()
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(src) + os.pathsep + os.environ.get("PYTHONPATH", ""),
               PYTHONIOENCODING="utf-8")
    ruta_reg = carpeta / "registro.csv"
    filas = []
    plan_e = plan_energia()
    mantener_despierto(True)
    try:
        _correr_filas(plan, carpeta, config, env, datasets, prot, temp_reposo, ref_otros, registro, ruta_reg, filas, plan_e)
    finally:
        mantener_despierto(False)
    return pd.read_csv(ruta_reg) if ruta_reg.exists() else pd.DataFrame(filas)


def _correr_filas(plan, carpeta, config, env, datasets, prot, temp_reposo, ref_otros, registro, ruta_reg, filas, plan_e):
    for _, f in plan.iterrows():
        out = carpeta_corrida(carpeta, f)
        if (out / "metadatos.json").exists():
            continue
        espera = _esperar_corriente(registro)
        previo = _esperar_otros(prot, ref_otros, registro)
        cmd = [sys.executable, "-m", "fqroutes.correr", "--config", str(config), "--metodo", f["metodo"],
               "--salida", str(out), "--dataset", str(Path(datasets[f["ventana"]]).resolve())]
        if f["tipo"] == "nula":
            cmd.append("--nulo")
        if f["tipo"] == "semilla":
            cmd += ["--semilla", str(int(f["semilla"]))]
        registro(f"[{f['orden']}/{len(plan)}] {f['tipo']} {f['metodo']} {f['ventana']} "
                 f"{'' if pd.isna(f['rep']) else 'rep ' + str(int(f['rep']))}, {time.strftime('%H:%M:%S')}")
        with MonitorEquipo() as mon:
            proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
            mon.pid_medido = proc.pid
            _, err = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"corrida {f['orden']} falló\n{err[-3000:]}")
        with open(out / "metadatos.json", encoding="utf-8") as fh:
            meta = json.load(fh)
        eq = {"plan_energia": plan_e, "espera_corriente_s": espera, **previo, "resumen": mon.resumen(), "serie": mon.serie}
        with open(out / "equipo.json", "w", encoding="utf-8") as fh:
            json.dump(eq, fh)
        m = meta["medicion"]
        pausa = _pausa(m["reloj_s"], prot, temp_reposo, registro) if f["tipo"] != "nula" else {"pausa_s": 0.0, "motivo": "nula"}
        res = mon.resumen()
        fila = {**f.to_dict(), "carpeta": str(out.relative_to(carpeta)), "fecha": meta["entorno"]["fecha"],
                "reloj_s": m["reloj_s"], "cpu_s": m["cpu_s"], "ram_pico_proceso_mb": m["ram_pico_proceso_mb"],
                "conectado": meta["entorno"]["conectado_a_corriente"],
                "rendimiento_mediana_pct": (res["rendimiento_pct"] or {}).get("mediana"),
                "temperatura_max_k": (res["temperatura_k"] or {}).get("max"),
                "otros_cpu_mediana_pct": (res["otros_cpu_pct"] or {}).get("mediana"), **previo, **pausa}
        filas.append(fila)
        pd.DataFrame([fila]).to_csv(ruta_reg, mode="a", header=not ruta_reg.exists(), index=False)
        registro(f"    {m['reloj_s']:.0f} s, RAM {m['ram_pico_proceso_mb']:.0f} MB, "
                 f"rendimiento {fila['rendimiento_mediana_pct'] or float('nan'):.0f} %, pausa {pausa['pausa_s']:.0f} s")

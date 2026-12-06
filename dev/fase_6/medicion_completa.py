"""Medición completa de la Fase 6 en una sola ejecución, lanzada desde dev/ así.

    .venv/Scripts/python.exe fase_6/medicion_completa.py

1. Hace el chequeo previo de equipo conectado, RAM libre y sin aplicaciones prohibidas. Si
   falla, no empieza.
2. Borra las corridas anteriores en data/corridas/ y pone protocolo.relanzar en true.
3. Ejecuta el notebook 01 de controles. Si la regla de descarte X que propone difiere de la del
   config, la escribe en el config antes de medir, así X sale de los controles y no de los
   métodos.
4. Ejecuta el notebook 02 con las corridas medidas, unas 4,2 h, y el 03 de desempeño y costo
   incremental.
5. Pone relanzar en false y ejecuta los notebooks 02, que solo lee y valida, 04 y 05. Así
   los cinco quedan ejecutados desde cero, en orden, con el config final.

Mientras corre, le pide a Windows que no suspenda el equipo. El avance queda en
data/medicion_completa.log.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

FASE = Path(__file__).resolve().parent
DEV = FASE.parent
sys.path.insert(0, str(DEV / "src"))

from fqroutes.io import load_config  # noqa: E402
from fqroutes.protocolo import chequeo_previo, mantener_despierto  # noqa: E402

CONFIG = FASE / "config.yaml"
LOG = FASE / "data" / "medicion_completa.log"


def log(msg: str) -> None:
    linea = f"{time.strftime('%Y-%m-%d %H:%M:%S')} - {msg}"
    print(linea, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(linea + "\n")


def fijar(clave: str, valor) -> None:
    """Cambia una clave de protocolo en el config, sin tocar los comentarios."""
    txt = CONFIG.read_text(encoding="utf-8")
    nuevo, n = re.subn(rf"^(  {clave}: ).*$", rf"\g<1>{valor}", txt, flags=re.M)
    assert n == 1, clave
    CONFIG.write_text(nuevo, encoding="utf-8")


def notebook(nombre: str) -> None:
    log(f"inicio {nombre}")
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                        "--ExecutePreprocessor.timeout=-1", str(FASE / "notebooks" / f"{nombre}.ipynb")],
                       cwd=DEV, capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        log(f"ERROR en {nombre}\n{r.stderr[-4000:]}")
        raise SystemExit(1)
    log(f"fin {nombre} en {(time.time() - t0) / 60:.1f} min")


def main() -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    cfg = load_config(CONFIG)
    chk = chequeo_previo(cfg["protocolo"])
    log(f"chequeo previo {chk}")
    if not chk["ok"]:
        log("no se cumplen las condiciones para medir, no se empieza")
        raise SystemExit(1)
    mantener_despierto(True)
    try:
        corr = cfg["paths"]["data_dir"] / "corridas"
        if corr.exists():
            shutil.rmtree(corr)
            log("corridas anteriores borradas")
        fijar("relanzar", "true")
        notebook("01_correccion_y_control")
        x = json.load(open(cfg["paths"]["outputs_dir"] / "01_control.json", encoding="utf-8"))["equipo"]["caida_rendimiento_max_pct_propuesta"]
        if x != cfg["protocolo"]["caida_rendimiento_max_pct"]:
            fijar("caida_rendimiento_max_pct", int(x) if float(x).is_integer() else x)
            log(f"regla de descarte fijada con los controles, X = {x} %")
        notebook("02_corridas_medidas")
        notebook("03_desempeno")
        fijar("relanzar", "false")
        for nb in ("02_corridas_medidas", "04_precision", "05_aplicabilidad_y_matriz"):
            notebook(nb)
        log("medición completa terminada")
    finally:
        fijar("relanzar", "false")
        mantener_despierto(False)


if __name__ == "__main__":
    main()

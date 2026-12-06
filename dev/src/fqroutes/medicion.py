"""Medición uniforme de tiempo, RAM y CPU de los métodos, definida en la Fase 4.

Se mide el proceso actual. Los métodos paralelizan con hilos de numba, PyTorch o Python con
shapely, no con procesos hijos, así que todo su consumo queda en este proceso.
Si aparecieran procesos hijos, se suman y se reporta cuántos hubo.
"""
from __future__ import annotations

import os
import platform
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime

import psutil

VARIABLES_HILOS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")


def fijar_hilos_entorno(n: int) -> None:
    """Fija el presupuesto de hilos en las variables de entorno. Llamar antes de importar numpy."""
    for var in VARIABLES_HILOS:
        os.environ[var] = str(n)


def _cpu_s(proc: psutil.Process) -> float:
    t = proc.cpu_times()
    return t.user + t.system


class Medicion:
    """Mide el tiempo de reloj, el tiempo de CPU y la RAM de un bloque, en total y por etapa.

    Ejemplo de uso.

        with Medicion() as med:
            with med.etapa("distancias"):
                ...
        med.resultado()

    - El tiempo se mide con time.perf_counter.
    - La CPU es el tiempo de usuario más el de sistema del proceso y de sus hijos, si los hay.
      cpu_pct = CPU / reloj × 100, donde 100 % es un núcleo lógico ocupado.
    - La RAM es la memoria residente, el working set en Windows, muestreada cada intervalo_s
      en un hilo aparte. ram_pico_mb es el máximo durante el bloque y ram_base_mb la del
      inicio, con librerías y datos ya cargados. También se guarda el pico de toda la vida del
      proceso que reporta Windows, peak_wset, que incluye la carga previa.
    - Desde la Fase 6 la cifra de RAM es ese pico del sistema operativo, leído al cerrar el
      bloque y antes de escribir las salidas, en la clave ram_pico_proceso_mb de
      resultado. No depende del muestreo, que no ve los picos más cortos que el
      intervalo. ram_pico_mb sigue siendo el pico muestreado de la Fase 4. Se guarda también
      el pico de memoria comprometida, ram_comprometida_pico_mb, que no baja si Windows
      recorta la memoria residente.
    """

    def __init__(self, intervalo_s: float = 0.1):
        self.intervalo_s = intervalo_s
        self.proc = psutil.Process()
        self.etapas: dict[str, dict] = {}
        self.muestras: list[tuple[float, float, float]] = []  # t_s, rss_mb, cpu_s
        self._hijos: dict[int, tuple[float, float]] = {}  # última lectura de cpu_s y rss_mb por pid
        self._max_hijos = 0
        self._vivos: list[psutil.Process] = []
        self._parar = threading.Event()

    # --- lecturas ---------------------------------------------------------------------
    def _leer(self, buscar_hijos: bool = True) -> tuple[float, float]:
        """RAM en MB y CPU en segundos del proceso más sus hijos vivos o ya vistos.

        Buscar hijos recorre la tabla de procesos de Windows y es caro, así que el hilo de
        muestreo solo lo hace cada CADA_HIJOS muestras.
        """
        rss = self.proc.memory_info().rss
        cpu = _cpu_s(self.proc)
        if buscar_hijos:
            try:
                self._vivos = self.proc.children(recursive=True)
            except psutil.Error:
                self._vivos = []
            self._max_hijos = max(self._max_hijos, len(self._vivos))
        rss_hijos = 0.0
        for h in self._vivos:
            try:
                c, r = _cpu_s(h), h.memory_info().rss
            except psutil.Error:
                continue
            self._hijos[h.pid] = (c, r)
            rss_hijos += r
        cpu += sum(c for c, _ in self._hijos.values())
        return (rss + rss_hijos) / 2**20, cpu

    CADA_HIJOS = 20

    def _muestrear(self) -> None:
        k = 0
        while not self._parar.wait(self.intervalo_s):
            k += 1
            rss, cpu = self._leer(buscar_hijos=k % self.CADA_HIJOS == 0)
            self.muestras.append((time.perf_counter() - self._t0, rss, cpu))

    # --- bloque -----------------------------------------------------------------------
    def __enter__(self):
        self.ram_base_mb, self._cpu0 = self._leer()
        self._t0 = time.perf_counter()
        self.muestras.append((0.0, self.ram_base_mb, self._cpu0))
        self._hilo = threading.Thread(target=self._muestrear, daemon=True)
        self._hilo.start()
        return self

    def __exit__(self, *exc):
        self.reloj_s = time.perf_counter() - self._t0
        rss, cpu = self._leer()
        self._parar.set()
        self._hilo.join()
        self.muestras.append((self.reloj_s, rss, cpu))
        self.cpu_s = cpu - self._cpu0
        self.ram_pico_mb = max(m[1] for m in self.muestras)
        self._mem_fin = self.proc.memory_info()
        self.ram_disponible_fin_gb = psutil.virtual_memory().available / 2**30
        return False

    @contextmanager
    def etapa(self, nombre: str):
        rss0, cpu0 = self._leer()
        t0 = time.perf_counter()
        i0 = len(self.muestras)
        try:
            yield
        finally:
            reloj = time.perf_counter() - t0
            rss1, cpu1 = self._leer()
            pico = max([rss0, rss1] + [m[1] for m in self.muestras[i0:]])
            self.etapas[nombre] = {
                "reloj_s": reloj,
                "cpu_s": cpu1 - cpu0,
                "cpu_pct": 100 * (cpu1 - cpu0) / reloj if reloj > 0 else 0.0,
                "ram_pico_mb": pico,
            }

    def resultado(self) -> dict:
        mi = self._mem_fin
        return {
            "reloj_s": self.reloj_s,
            "cpu_s": self.cpu_s,
            "cpu_pct": 100 * self.cpu_s / self.reloj_s if self.reloj_s > 0 else 0.0,
            "ram_pico_mb": self.ram_pico_mb,
            "ram_base_mb": self.ram_base_mb,
            "ram_incremento_mb": self.ram_pico_mb - self.ram_base_mb,
            "ram_pico_proceso_mb": getattr(mi, "peak_wset", mi.rss) / 2**20,
            "ram_comprometida_pico_mb": getattr(mi, "peak_pagefile", mi.vms) / 2**20,
            "ram_disponible_fin_gb": self.ram_disponible_fin_gb,
            "procesos_hijos_max": self._max_hijos,
            "intervalo_muestreo_s": self.intervalo_s,
            "muestras": len(self.muestras),
            "etapas": self.etapas,
        }

    def serie(self) -> list[dict]:
        """Muestras de tiempo, RAM y % de CPU en cada intervalo, para graficar el perfil de la corrida."""
        out = []
        for (t0, _, c0), (t1, r1, c1) in zip(self.muestras[:-1], self.muestras[1:]):
            dt = t1 - t0
            out.append({"t_s": t1, "ram_mb": r1, "cpu_pct": 100 * (c1 - c0) / dt if dt > 0 else 0.0})
        return out


def _nombre_procesador() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor()


def entorno(librerias=("numpy", "pandas", "scipy", "scikit-learn", "shapely", "numba", "torch")) -> dict:
    """Equipo, sistema y versiones, para dejar constancia de las condiciones de la corrida.

    Las versiones se leen de los metadatos instalados, sin importar las librerías. Importar
    torch cargaría unos 200 MB en el proceso y alteraría la RAM base de los demás métodos.
    """
    from importlib.metadata import PackageNotFoundError, version

    versiones = {}
    for nombre in librerias:
        try:
            versiones[nombre] = version(nombre)
        except PackageNotFoundError:
            versiones[nombre] = None
    bateria = psutil.sensors_battery()
    frec = psutil.cpu_freq()
    return {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "procesador": _nombre_procesador(),
        "nucleos_fisicos": psutil.cpu_count(logical=False),
        "nucleos_logicos": psutil.cpu_count(logical=True),
        "frecuencia_max_mhz": frec.max if frec else None,
        "ram_total_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "ram_disponible_gb_inicio": round(psutil.virtual_memory().available / 2**30, 1),
        # Carga de los demás procesos del equipo en el segundo previo a la corrida, 100 es todo ocupado
        "carga_cpu_sistema_pct": psutil.cpu_percent(interval=1.0),
        "sistema": platform.platform(),
        "python": platform.python_version(),
        "conectado_a_corriente": None if bateria is None else bateria.power_plugged,
        "hilos_entorno": {v: os.environ.get(v) for v in VARIABLES_HILOS},
        "versiones": versiones,
    }


# --- Condiciones del equipo durante la corrida, agregadas en la Fase 6 ---------------------
# Contadores de rendimiento PDH de Windows por su nombre en inglés, para que no dependan del
# idioma del sistema. No requieren permisos de administrador. Se leen desde el proceso que
# lanza las corridas, no desde el medido, para no sumarle consumo.
CONTADORES = {
    "rendimiento_pct": r"\Processor Information(_Total)\% Processor Performance",  # frecuencia efectiva sobre la nominal
    "limite_rendimiento_pct": r"\Processor Information(_Total)\% Performance Limit",
    "utilidad_pct": r"\Processor Information(_Total)\% Processor Utility",  # uso de todo el equipo
    "temperatura_k": r"\Thermal Zone Information(*)\Temperature",
}


class MonitorEquipo:
    """Registra cada intervalo_s la frecuencia efectiva, el límite de rendimiento, el uso
    de CPU de todo el equipo y la temperatura en kelvin de la primera zona térmica ACPI.

    También registra otros_cpu_pct, la CPU de los demás procesos del equipo, donde 100
    es un núcleo lógico ocupado. Es la CPU de todo el equipo menos la del proceso medido,
    pid_medido, que se puede fijar después de entrar al bloque, y menos la del propio monitor.
    Un proceso de fondo comparte los núcleos físicos con los hilos del método y lo frena sin
    bajar la frecuencia, por eso se vigila aparte.

    Ejemplo de uso.

        with MonitorEquipo() as mon:
            mon.pid_medido = proceso.pid
            ...
        mon.serie   # lista de dicts con t_s y cada contador, None si no está disponible
    """

    def __init__(self, intervalo_s: float = 1.0, pid_medido: int | None = None):
        self.intervalo_s = intervalo_s
        self.pid_medido = pid_medido
        self.serie: list[dict] = []
        self._parar = threading.Event()
        self._pdh = None
        if sys.platform == "win32":
            try:
                self._abrir()
            except OSError:
                self._pdh = None

    def _abrir(self):
        import ctypes
        from ctypes import wintypes

        class Valor(ctypes.Structure):
            _fields_ = [("estado", wintypes.DWORD), ("_relleno", wintypes.DWORD), ("valor", ctypes.c_double)]

        class Item(ctypes.Structure):
            _fields_ = [("nombre", wintypes.LPWSTR), ("valor", Valor)]

        self._ct, self._Valor, self._Item = ctypes, Valor, Item
        self._pdh = ctypes.WinDLL("pdh")
        self._q = wintypes.HANDLE()
        if self._pdh.PdhOpenQueryW(None, 0, ctypes.byref(self._q)) != 0:
            raise OSError("PdhOpenQuery")
        self._h = {}
        for clave, ruta in CONTADORES.items():
            h = wintypes.HANDLE()
            if self._pdh.PdhAddEnglishCounterW(self._q, ruta, 0, ctypes.byref(h)) == 0:
                self._h[clave] = h
        self._pdh.PdhCollectQueryData(self._q)

    PDH_FMT_DOUBLE, PDH_FMT_NOCAP100 = 0x200, 0x8000

    def leer(self) -> dict:
        out = {c: None for c in CONTADORES}
        if self._pdh is None:
            return out
        ct, fmt = self._ct, self.PDH_FMT_DOUBLE | self.PDH_FMT_NOCAP100
        self._pdh.PdhCollectQueryData(self._q)
        for clave, h in self._h.items():
            if clave == "temperatura_k":  # contador con comodín, se toma la primera instancia
                tam, n = ct.c_ulong(0), ct.c_ulong(0)
                self._pdh.PdhGetFormattedCounterArrayW(h, fmt, ct.byref(tam), ct.byref(n), None)
                if tam.value == 0:
                    continue
                buf = ct.create_string_buffer(tam.value)
                if self._pdh.PdhGetFormattedCounterArrayW(h, fmt, ct.byref(tam), ct.byref(n), buf) == 0 and n.value:
                    out[clave] = ct.cast(buf, ct.POINTER(self._Item))[0].valor.valor
            else:
                v = self._Valor()
                if self._pdh.PdhGetFormattedCounterValue(h, fmt, None, ct.byref(v)) == 0:
                    out[clave] = v.valor
        return out

    @staticmethod
    def _cpu_equipo_s() -> float:
        """Segundos de CPU ocupados de todo el equipo, sumando los núcleos lógicos."""
        t = psutil.cpu_times()
        return sum(t) - t.idle

    def _cpu_medido_s(self) -> float:
        """CPU del proceso medido y de sus hijos. En Windows, el Python de un entorno virtual es
        un lanzador que abre el intérprete real como hijo, y el trabajo está en el hijo."""
        if self.pid_medido is None:
            return 0.0
        try:
            if self._proc_medido is None or self._proc_medido.pid != self.pid_medido:
                self._proc_medido = psutil.Process(self.pid_medido)
            for h in [self._proc_medido] + self._proc_medido.children(recursive=True):
                try:
                    self._cpu_vistos[h.pid] = _cpu_s(h)
                except psutil.Error:
                    pass
        except psutil.Error:
            pass  # si terminó, se usan sus últimas lecturas
        return sum(self._cpu_vistos.values())

    def leer_otros(self) -> float:
        """CPU de los demás procesos desde la lectura anterior, donde 100 es un núcleo lógico."""
        ahora = time.perf_counter()
        eq, med, yo = self._cpu_equipo_s(), self._cpu_medido_s(), _cpu_s(self._yo)
        dt = ahora - self._t_prev
        otros = 100 * ((eq - self._eq_prev) - (med - self._med_prev) - (yo - self._yo_prev)) / dt if dt > 0 else 0.0
        self._t_prev, self._eq_prev, self._med_prev, self._yo_prev = ahora, eq, med, yo
        return max(0.0, otros)

    def _iniciar_otros(self):
        self._yo = psutil.Process()
        self._proc_medido, self._cpu_vistos = None, {}
        self._t_prev, self._eq_prev = time.perf_counter(), self._cpu_equipo_s()
        self._med_prev, self._yo_prev = self._cpu_medido_s(), _cpu_s(self._yo)

    def _bucle(self):
        pid_prev = self.pid_medido
        while not self._parar.wait(self.intervalo_s):
            if self.pid_medido != pid_prev:  # el proceso medido empezó y su CPU parte de 0
                pid_prev = self.pid_medido
                self._cpu_vistos = {}
                self._med_prev = 0.0
            self.serie.append({"t_s": time.perf_counter() - self._t0, **self.leer(), "otros_cpu_pct": self.leer_otros()})

    def __enter__(self):
        self.leer()  # los contadores de tasa necesitan una lectura previa
        self._iniciar_otros()
        self._t0 = time.perf_counter()
        self._hilo = threading.Thread(target=self._bucle, daemon=True)
        self._hilo.start()
        return self

    def __exit__(self, *exc):
        self._parar.set()
        self._hilo.join()
        return False

    def resumen(self) -> dict:
        """Mediana, mínimo y máximo de cada contador durante el bloque."""
        import statistics

        out = {}
        for c in (*CONTADORES, "otros_cpu_pct"):
            v = [m[c] for m in self.serie if m.get(c) is not None]
            out[c] = {"mediana": statistics.median(v), "min": min(v), "max": max(v)} if v else None
        return out


def plan_energia() -> str | None:
    """Plan de energía activo de Windows, leído con powercfg /getactivescheme."""
    import subprocess

    if sys.platform != "win32":
        return None
    try:
        r = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, timeout=10)
        return r.stdout.decode("cp850", errors="replace").strip()
    except (OSError, subprocess.SubprocessError):
        return None

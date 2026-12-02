# -*- coding: utf-8 -*-
"""
modelo.py -- MODELO del Laboratorio del Oscilador Subamortiguado (patron MVC).

Resuelve  x'' + 2*zeta*wn*x' + wn^2*x + beta*x^3 = 0   (beta = 0 -> lineal; beta != 0 -> Duffing)

Convencion de comentarios para el reporte: cada propiedad vista en clase lleva una
etiqueta  # [Un-TEMA]  (n = unidad).  Se listan con:  python indice_etiquetas.py

  U1 = Prototipado y vectorizacion      U2 = Analisis algoritmico, memoria y recursividad
  U3 = Arquitectura GUI / MVC / eventos U4 = Entornos y despliegue

Este archivo solo usa NumPy + biblioteca estandar y NO importa Tk ni matplotlib.
# [U3-MVC] El Modelo es "ciego" a la interfaz: nunca conoce la Vista ni el Controlador.
Compatible con Python >= 3.10 y NumPy >= 1.24 (probado tambien con NumPy 2.x).
"""
from __future__ import annotations

import gc
import json
import logging
import math
import sys
import time
import tracemalloc
from dataclasses import asdict, dataclass, replace
from typing import Callable, Optional

import numpy as np

log = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------
# Constantes del dominio fisico y limites de seguridad
# ----------------------------------------------------------------------------------
N_MIN = 2
N_MAX = 10_000_000            # tope del reto de la practica anterior (10 a 10^7 puntos)
N_MAX_NO_LINEAL = 2_000_000   # el integrador RK4 es escalar (Python puro): se acota
NYQUIST_RECOMENDADO = 10.0    # fs/f_d >= 10 para que la onda "se vea" bien (Nyquist es 2)
VERSION_ESTADO = 1


# ----------------------------------------------------------------------------------
# Excepciones propias  [U3-DEFENSIVA]
# ----------------------------------------------------------------------------------
class ErrorModelo(Exception):
    """Base de los errores controlados del Modelo (el Controlador los captura)."""


class ParametroInvalido(ErrorModelo, ValueError):
    """Valor fuera del dominio fisico o de tipo incorrecto."""


class ErrorMuestreo(ErrorModelo):
    """Se viola el criterio de Nyquist-Shannon (fs <= 2*f_max): habria aliasing."""


class ErrorNumerico(ErrorModelo):
    """Aparecio NaN/Inf durante el calculo (p. ej. divergencia del integrador)."""


class EstadoCorrupto(ErrorModelo):
    """El archivo de estado guardado esta danado o es de otra version."""


class Cancelado(ErrorModelo):
    """El usuario cancelo un calculo largo (hilo secundario)."""


# ----------------------------------------------------------------------------------
# Validacion defensiva  [U3-DEFENSIVA]
# ----------------------------------------------------------------------------------
def _como_real(nombre: str, valor) -> float:
    """Convierte a float rechazando bool, texto, NaN e Inf (np.isnan / np.isinf)."""
    if isinstance(valor, bool) or not isinstance(valor, (int, float, np.integer, np.floating)):
        raise ParametroInvalido(f"{nombre} debe ser numerico (recibido: {type(valor).__name__}).")
    v = float(valor)
    if math.isnan(v) or math.isinf(v):          # [U3-DEFENSIVA] valores indeterminados (NaN/Inf)
        raise ParametroInvalido(f"{nombre} no puede ser NaN ni infinito.")
    return v


# [U2-SLOTS] __slots__ elimina el __dict__ por instancia (como un struct de C).
# [U3-BOVEDA] frozen=True: la "boveda de estado" es inmutable; solo se reemplaza completa
#             (evita mutaciones accidentales entre eventos de la GUI).
@dataclass(frozen=True, slots=True)
class Parametros:
    zeta: float = 0.2          # factor de amortiguamiento (subamortiguado: 0 < zeta < 1)
    wn: float = 5.0            # frecuencia natural [rad/s]
    n: int = 2000              # numero de muestras
    t_max: float = 10.0        # duracion [s]
    x0: float = 1.0            # posicion inicial
    v0: float = 0.0            # velocidad inicial
    beta: float = 0.0          # coeficiente no lineal de Duffing (0 = lineal)

    def __post_init__(self) -> None:
        # Se validan y normalizan los tipos; object.__setattr__ porque la clase es frozen.
        zeta = _como_real("zeta", self.zeta)
        wn = _como_real("wn", self.wn)
        t_max = _como_real("t_max", self.t_max)
        x0 = _como_real("x0", self.x0)
        v0 = _como_real("v0", self.v0)
        beta = _como_real("beta", self.beta)
        if isinstance(self.n, bool) or not isinstance(self.n, (int, np.integer)):
            raise ParametroInvalido("n debe ser un entero.")
        n = int(self.n)
        # [U3-DEFENSIVA] factor de dominio fisico: restringe zeta al regimen subamortiguado
        if not (0.0 < zeta < 1.0):
            raise ParametroInvalido(
                f"zeta={zeta:g} fuera del regimen subamortiguado: se requiere 0 < zeta < 1.")
        if wn <= 0.0:
            raise ParametroInvalido("wn debe ser positiva.")
        if t_max <= 0.0:
            raise ParametroInvalido("t_max debe ser positivo.")
        if not (N_MIN <= n <= N_MAX):
            raise ParametroInvalido(f"n debe estar entre {N_MIN} y {N_MAX:,}.")
        if abs(beta) > 1e3:
            raise ParametroInvalido("|beta| no puede exceder 1000.")
        for nombre, val in (("zeta", zeta), ("wn", wn), ("t_max", t_max), ("x0", x0),
                            ("v0", v0), ("beta", beta)):
            object.__setattr__(self, nombre, val)
        object.__setattr__(self, "n", n)

    # --- magnitudes derivadas -------------------------------------------------------
    @property
    def wd(self) -> float:
        """Frecuencia amortiguada wd = wn*sqrt(1 - zeta^2) [rad/s]."""
        return self.wn * math.sqrt(1.0 - self.zeta ** 2)

    @property
    def f_d(self) -> float:
        """Frecuencia de la oscilacion amortiguada [Hz]."""
        return self.wd / (2.0 * math.pi)

    @property
    def dt(self) -> float:
        return self.t_max / (self.n - 1)

    @property
    def fs(self) -> float:
        """Frecuencia de muestreo [Hz]."""
        return 1.0 / self.dt


# ----------------------------------------------------------------------------------
# Criterio de Nyquist-Shannon  [U3-NYQUIST]
# ----------------------------------------------------------------------------------
def verificar_nyquist(p: Parametros) -> float:
    """[U3-NYQUIST] Exige fs > 2*f_max. Devuelve fs/f_d (veces sobre la frecuencia de la senal).

    Si fs <= 2*f_d la senal muestreada tendria aliasing: la FFT mostraria una frecuencia falsa.
    """
    razon = p.fs / p.f_d
    if p.fs <= 2.0 * p.f_d:
        raise ErrorMuestreo(
            f"Nyquist violado: fs={p.fs:.3g} Hz <= 2*f_d={2 * p.f_d:.3g} Hz. "
            f"Aumente n o reduzca t_max (aliasing).")
    return razon


def frecuencia_alias(f: float, fs: float) -> float:
    """[U3-NYQUIST] Frecuencia aparente (0..fs/2) con que se vera una senal de frecuencia f."""
    return abs(f - fs * round(f / fs))


# ----------------------------------------------------------------------------------
# Motores de calculo de la respuesta lineal  y(t) = e^{-s t}[x0 cos(wd t) + B sin(wd t)]
# s = zeta*wn,  B = (v0 + s*x0)/wd   (solucion exacta con condiciones iniciales x0, v0)
# El ejemplo de clase usa cos(wn*t); aqui se usa la frecuencia amortiguada wd (exacta).
# ----------------------------------------------------------------------------------
def eje_tiempo(p: Parametros) -> np.ndarray:
    # [U2-NDARRAY] bloque contiguo de float64: 8 bytes/elemento, sin PyObject por dato
    return np.linspace(0.0, p.t_max, p.n)


def _coef(p: Parametros):
    sigma = p.zeta * p.wn
    wd = p.wd
    return sigma, wd, (p.v0 + sigma * p.x0) / wd


def y_vectorizado(p: Parametros, t: np.ndarray) -> np.ndarray:
    """[U1-VECT] Sin bucles: operaciones de bloque (SIMD / bibliotecas C de NumPy).

    [U2-ESPACIAL] Se reutilizan buffers con out=: solo 2 arreglos auxiliares (y, tmp) y
    ningun temporal oculto de tamano N (a diferencia de la expresion en una sola linea).
    """
    sigma, wd, B = _coef(p)
    y = np.empty_like(t)
    tmp = np.empty_like(t)
    np.multiply(t, wd, out=tmp)
    np.cos(tmp, out=y)
    y *= p.x0
    if B != 0.0:
        np.sin(tmp, out=tmp)
        tmp *= B
        y += tmp
    np.multiply(t, -sigma, out=tmp)
    np.exp(tmp, out=tmp)
    y *= tmp
    return y


def y_iterativo(p: Parametros, t: np.ndarray) -> np.ndarray:
    """[U1-ESCALAR] Procesamiento escalar: un elemento por iteracion (bucle for).

    [U2-STRIDES] memoryview = vista sin copia del buffer de NumPy: acceso escalar rapido
    y sin crear la lista de PyObject (32 B/elemento) que costaria t.tolist().
    """
    sigma, wd, B = _coef(p)
    y = np.empty_like(t)
    mt, my = memoryview(t), memoryview(y)
    x0 = p.x0
    exp, cos, sin = math.exp, math.cos, math.sin
    for i in range(len(mt)):
        ti = mt[i]
        w = wd * ti
        my[i] = exp(-sigma * ti) * (x0 * cos(w) + B * sin(w))
    return y


def y_recursivo(p: Parametros, t: np.ndarray, rastro: Optional[list] = None) -> np.ndarray:
    """[U2-RECURSION] Divide y venceras: el arreglo se parte por la mitad en cada llamada.

    [U2-CASO-BASE] ini == fin: un solo punto -> se calcula y se detiene la recursion.
    [U2-MAESTRO]  T(n) = 2T(n/2) + O(1)  ->  T(n) = O(n)  (caso 1 del Teorema Maestro).
                  Se hacen 2n-1 llamadas, pero la pila solo llega a ceil(log2 n)+1 marcos.
    [U2-STACK]    Una recursion lineal f(n)->f(n-1) necesitaria n marcos (ver
                  demostrar_desbordamiento); esta variante mantiene la profundidad logaritmica.
    `rastro` = [profundidad_maxima, numero_de_llamadas] (opcional) para medir la pila y el
    numero real de llamadas (debe ser 2n-1).
    """
    sigma, wd, B = _coef(p)
    y = np.empty_like(t)
    mt, my = memoryview(t), memoryview(y)
    x0 = p.x0
    exp, cos, sin = math.exp, math.cos, math.sin

    def rec(ini: int, fin: int, prof: int) -> None:
        if rastro is not None:
            rastro[1] += 1
            if prof > rastro[0]:
                rastro[0] = prof
        if ini == fin:                                  # caso base
            ti = mt[ini]
            w = wd * ti
            my[ini] = exp(-sigma * ti) * (x0 * cos(w) + B * sin(w))
            return
        mitad = (ini + fin) // 2                        # dividir
        rec(ini, mitad, prof + 1)                       # mitad izquierda
        rec(mitad + 1, fin, prof + 1)                   # mitad derecha

    if len(mt) > 0:
        rec(0, len(mt) - 1, 1)
    return y


MOTORES: dict[str, Callable] = {
    "vectorizado": y_vectorizado,
    "iterativo": y_iterativo,
    "recursivo": y_recursivo,
}


def demostrar_desbordamiento(n: int = 10_000) -> dict:
    """[U2-STACK] Recursion LINEAL f(n)->f(n-1): provoca RecursionError de forma controlada.

    [U2-TCO] CPython NO optimiza llamadas en cola (se conservan los marcos para tener
    trazas de error completas), asi que la profundidad crece O(n) hasta el limite.
    [U3-TRYCATCH] El error se captura: el programa sigue vivo y reporta la profundidad.
    """
    contador = [0]

    def lineal(k: int) -> int:
        contador[0] += 1
        if k == 0:                                      # caso base
            return 0
        return 1 + lineal(k - 1)                        # caso recursivo (no es llamada en cola)

    try:
        lineal(n)
        return {"desbordo": False, "profundidad": contador[0], "limite": sys.getrecursionlimit()}
    except RecursionError:
        return {"desbordo": True, "profundidad": contador[0], "limite": sys.getrecursionlimit()}


# ----------------------------------------------------------------------------------
# Tiempo de asentamiento por busqueda binaria recursiva
# ----------------------------------------------------------------------------------
def tiempo_asentamiento(p: Parametros, umbral: float = 0.02) -> Optional[dict]:
    """Primer instante en que la envolvente e^{-s t} <= umbral (por defecto 2 %).

    [U2-MAESTRO] Busqueda binaria: T(n) = T(n/2) + O(1)  (a=1, b=2, f(n)=O(1)) -> O(log n),
                 caso 2 del Teorema Maestro. La envolvente es monotona decreciente, por lo
                 que se puede descartar la mitad del espacio en cada llamada.
    Devuelve None si no se asienta dentro de t_max.
    """
    u = _como_real("umbral", umbral)
    if not (0.0 < u < 1.0):
        raise ParametroInvalido("umbral debe estar en (0, 1).")
    sigma = p.zeta * p.wn
    dt = p.dt
    n = p.n

    def env(i: int) -> float:                           # O(1): no se materializa arreglo alguno
        return math.exp(-sigma * i * dt)

    if env(n - 1) > u:
        return None
    rastro = [0]

    def buscar(lo: int, hi: int, prof: int) -> int:
        rastro[0] = max(rastro[0], prof)
        if lo == hi:                                    # [U2-CASO-BASE]
            return lo
        mid = (lo + hi) // 2
        if env(mid) <= u:
            return buscar(lo, mid, prof + 1)
        return buscar(mid + 1, hi, prof + 1)

    idx = buscar(0, n - 1, 1)
    return {"t_s": idx * dt, "indice": idx, "profundidad": rastro[0],
            "analitico": -math.log(u) / sigma, "umbral": u}


# ----------------------------------------------------------------------------------
# Extension no lineal: oscilador de Duffing integrado con RK4 (NumPy + math, sin SciPy)
# ----------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True, eq=False)
class ResultadoNoLineal:
    t: np.ndarray
    x: np.ndarray
    v: np.ndarray
    parametros: Parametros


def integrar_duffing(p: Parametros, progreso: Optional[Callable[[float], None]] = None,
                     cancelar: Optional[Callable[[], bool]] = None,
                     bloque: int = 4096) -> ResultadoNoLineal:
    """Integra x'' = -2*zeta*wn*x' - wn^2*x - beta*x^3 con Runge-Kutta de 4.o orden.

    [U3-HILO] Pensado para ejecutarse en un hilo secundario: no toca ninguna interfaz;
              avisa el avance con `progreso(fraccion)` y revisa `cancelar()` por bloques.
    [U3-DEFENSIVA] Cada `bloque` pasos se verifica que x, v sean finitos; si no -> ErrorNumerico.
    """
    if p.n > N_MAX_NO_LINEAL:
        raise ParametroInvalido(f"La integracion no lineal admite n <= {N_MAX_NO_LINEAL:,}.")
    n, h = p.n, p.dt
    a, w2, b = 2.0 * p.zeta * p.wn, p.wn ** 2, p.beta
    t = eje_tiempo(p)
    xs, vs = np.empty(n), np.empty(n)
    mx, mv = memoryview(xs), memoryview(vs)
    x, v = p.x0, p.v0
    mx[0], mv[0] = x, v
    for i in range(1, n):
        k1x = v
        k1v = -a * v - w2 * x - b * x * x * x
        x2, v2 = x + 0.5 * h * k1x, v + 0.5 * h * k1v
        k2x = v2
        k2v = -a * v2 - w2 * x2 - b * x2 * x2 * x2
        x3, v3 = x + 0.5 * h * k2x, v + 0.5 * h * k2v
        k3x = v3
        k3v = -a * v3 - w2 * x3 - b * x3 * x3 * x3
        x4, v4 = x + h * k3x, v + h * k3v
        k4x = v4
        k4v = -a * v4 - w2 * x4 - b * x4 * x4 * x4
        x += h * (k1x + 2.0 * k2x + 2.0 * k3x + k4x) / 6.0
        v += h * (k1v + 2.0 * k2v + 2.0 * k3v + k4v) / 6.0
        mx[i], mv[i] = x, v
        if i % bloque == 0:
            if not (math.isfinite(x) and math.isfinite(v)):
                raise ErrorNumerico(f"El integrador divergio (NaN/Inf) en el paso {i}. "
                                    f"Revise beta, x0 y t_max.")
            if cancelar is not None and cancelar():
                raise Cancelado("Calculo cancelado por el usuario.")
            if progreso is not None:
                progreso(i / (n - 1))
    if not (math.isfinite(x) and math.isfinite(v)):
        raise ErrorNumerico("El integrador divergio (NaN/Inf) al final del calculo.")
    if progreso is not None:
        progreso(1.0)
    return ResultadoNoLineal(t=t, x=xs, v=vs, parametros=p)


def energia(p: Parametros, x: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Energia mecanica E = v^2/2 + wn^2 x^2/2 + beta x^4/4 (no creciente si hay amortiguamiento)."""
    return 0.5 * v * v + 0.5 * p.wn ** 2 * x * x + 0.25 * p.beta * x ** 4


# ----------------------------------------------------------------------------------
# Analisis de la senal: mascaras booleanas, espectro y vistas
# ----------------------------------------------------------------------------------
def picos(y: np.ndarray) -> np.ndarray:
    """[U2-MASCARA] Maximos locales con indexacion logica (sin for): compara vistas desplazadas."""
    centro, izq, der = y[1:-1], y[:-2], y[2:]            # vistas (strides), sin copiar datos
    mascara = (centro > izq) & (centro >= der) & (centro > 0.0)
    return np.flatnonzero(mascara) + 1


def estimar_zeta_por_decremento(y: np.ndarray) -> Optional[float]:
    """Valida el modelo: zeta a partir del decremento logaritmico de los picos.

    delta = ln(A_k / A_{k+1})  ->  zeta = delta / sqrt(4*pi^2 + delta^2).
    """
    idx = picos(y)                                       # [U2-MASCARA]
    if idx.size < 2:
        return None
    amp = y[idx]
    delta = float(np.mean(np.log(amp[:-1] / amp[1:])))
    return delta / math.sqrt(4.0 * math.pi ** 2 + delta ** 2)


def decimar(a: np.ndarray, max_puntos: int) -> np.ndarray:
    """[U2-STRIDES] Devuelve una VISTA con paso fijo (a[::k]): graficar sin copiar memoria."""
    paso = max(1, -(-len(a) // max(1, int(max_puntos))))
    return a[::paso]


def espectro_fft(p: Parametros, y: np.ndarray):
    """Espectro de amplitud unilateral. Devuelve (frecuencias [Hz], amplitud, f_pico [Hz]).

    [U2-ESPACIAL] rfft devuelve solo n/2+1 coeficientes (la mitad que fft) y la magnitud se
                  escala en sitio (`*=`), sin crear mas arreglos grandes.
    """
    n = len(y)
    X = np.fft.rfft(y)
    mag = np.abs(X)
    mag *= 2.0 / n
    frec = np.fft.rfftfreq(n, d=p.dt)
    k = int(np.argmax(mag[1:])) + 1                      # se ignora la componente de continua
    return frec, mag, float(frec[k])


# ----------------------------------------------------------------------------------
# Cache de simulaciones  [U2-HASH]
# ----------------------------------------------------------------------------------
class CacheSimulaciones:
    """[U2-HASH] dict (tabla hash): busqueda e insercion O(1) promedio a costa de RAM.

    Intercambio espacio-tiempo: no se recalcula una simulacion ya hecha, pero se limita la
    memoria total (max_bytes) expulsando las entradas mas antiguas (orden de insercion del dict).
    """
    __slots__ = ("_tabla", "_bytes", "_max_bytes", "aciertos", "fallos")

    def __init__(self, max_bytes: int = 256 * 1024 ** 2) -> None:
        self._tabla: dict = {}
        self._bytes = 0
        self._max_bytes = int(max_bytes)
        self.aciertos = 0
        self.fallos = 0

    def obtener(self, clave):
        if clave in self._tabla:
            self.aciertos += 1
            return self._tabla[clave][0]
        self.fallos += 1
        return None

    def guardar(self, clave, valor, nbytes: int) -> None:
        if nbytes > self._max_bytes:                     # no cabe ni vacia: no se guarda
            return
        if clave in self._tabla:
            self._bytes -= self._tabla.pop(clave)[1]
        while self._tabla and self._bytes + nbytes > self._max_bytes:
            vieja = next(iter(self._tabla))              # la mas antigua
            self._bytes -= self._tabla.pop(vieja)[1]
        self._tabla[clave] = (valor, nbytes)
        self._bytes += nbytes

    def __len__(self) -> int:
        return len(self._tabla)

    @property
    def bytes_usados(self) -> int:
        return self._bytes


@dataclass(frozen=True, slots=True, eq=False)
class ResultadoLineal:
    t: np.ndarray
    y: np.ndarray
    motor: str
    parametros: Parametros
    razon_nyquist: Optional[float]


# ----------------------------------------------------------------------------------
# Cronometria y memoria  [U1-CRONO] [U2-BIGO] [U2-ESPACIAL]
# ----------------------------------------------------------------------------------
def pendiente_loglog(ns, tiempos) -> float:
    """[U2-BIGO] Pendiente de log(t) vs log(n): ~1 => O(n); ~2 => O(n^2); ~0 => O(1)."""
    ns, tiempos = np.asarray(ns, dtype=float), np.asarray(tiempos, dtype=float)
    ok = (ns > 0) & (tiempos > 0)
    if ok.sum() < 2:
        raise ParametroInvalido("Se necesitan al menos 2 mediciones positivas.")
    return float(np.polyfit(np.log(ns[ok]), np.log(tiempos[ok]), 1)[0])


def bytes_por_elemento(n: int = 100_000) -> dict:
    """[U2-NDARRAY] Mide con tracemalloc lista de floats (PyObject) vs ndarray contiguo."""
    gc.collect()
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    lista = [0.0] * n
    for i in range(n):
        lista[i] = i * 0.5                               # un objeto float distinto por elemento
    b_lista = tracemalloc.get_traced_memory()[0] - base
    del lista
    base = tracemalloc.get_traced_memory()[0]
    arr = np.linspace(0.0, 1.0, n)
    b_arr = tracemalloc.get_traced_memory()[0] - base
    del arr
    tracemalloc.stop()
    return {"n": n, "lista_B_por_elem": b_lista / n, "ndarray_B_por_elem": b_arr / n,
            "razon": b_lista / b_arr}


def benchmark(motores=("iterativo", "recursivo", "vectorizado"),
              ns=(10, 100, 1_000, 10_000, 100_000, 1_000_000),
              n_max_lento: int = 1_000_000,
              progreso: Optional[Callable[[float], None]] = None,
              cancelar: Optional[Callable[[], bool]] = None) -> list[dict]:
    """Compara motores para n creciente. Tiempo y memoria en pasadas SEPARADAS.

    [U1-CRONO] time.perf_counter() con gc.collect() previo; tracemalloc se activa solo en la
               pasada de memoria (si no, inflaria los tiempos).
    [U1-ALLCLOSE] Cada motor se compara contra el vectorizado con np.allclose.
    [U2-STACK] Para el recursivo se registra la profundidad maxima real de la pila.
    Los motores escalares se omiten para n > n_max_lento (tardarian minutos).
    """
    filas: list[dict] = []
    total = len(ns) * len(motores)
    hecho = 0
    for n in ns:
        p = Parametros(n=int(n))
        t = eje_tiempo(p)
        ref = y_vectorizado(p, t) if n <= n_max_lento else None
        for nombre in motores:
            if cancelar is not None and cancelar():
                raise Cancelado("Benchmark cancelado por el usuario.")
            hecho += 1
            if progreso is not None:
                progreso(hecho / total)
            if nombre != "vectorizado" and n > n_max_lento:
                continue
            f = MOTORES[nombre]
            gc.collect()                                  # pasada 1: tiempo puro
            t0 = time.perf_counter()
            y = f(p, t)
            ms = (time.perf_counter() - t0) * 1000.0
            coincide = bool(np.allclose(y, ref, rtol=1e-9, atol=1e-12)) if ref is not None else None
            del y
            gc.collect()                                  # pasada 2: memoria pico y pila
            rastro = [0, 0]
            tracemalloc.start()
            if nombre == "recursivo":
                y2 = f(p, t, rastro)
            else:
                y2 = f(p, t)
            pico = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            del y2
            filas.append({"n": int(n), "motor": nombre, "tiempo_ms": ms,
                          "memoria_mb": pico / 1024 ** 2,
                          "profundidad": rastro[0] if nombre == "recursivo" else None,
                          "llamadas": rastro[1] if nombre == "recursivo" else None,
                          "coincide": coincide})
    return filas


# ----------------------------------------------------------------------------------
# Modelo observable con boveda de estado privada
# ----------------------------------------------------------------------------------
class OsciladorModelo:
    """Fachada del Modelo: guarda el estado, calcula y avisa a los observadores.

    [U3-BOVEDA]      el estado vive en un atributo privado (`_estado`), sin variables globales.
    [U3-OBSERVADOR]  patron observador: la Vista/Controlador se suscriben con un callable;
                     el Modelo solo invoca callbacks genericos (no conoce a nadie).
    [U2-SLOTS]       __slots__: sin diccionario por instancia.
    """
    __slots__ = ("_estado", "_observadores", "_cache")

    def __init__(self, parametros: Optional[Parametros] = None,
                 max_cache_bytes: int = 256 * 1024 ** 2) -> None:
        self._estado: Parametros = parametros if parametros is not None else Parametros()
        self._observadores: list[Callable] = []
        self._cache = CacheSimulaciones(max_cache_bytes)

    # --- estado -------------------------------------------------------------------
    @property
    def parametros(self) -> Parametros:
        return self._estado                              # inmutable: se puede compartir sin riesgo

    @property
    def cache(self) -> CacheSimulaciones:
        return self._cache

    def actualizar(self, **cambios) -> Parametros:
        """Reemplaza el estado validando TODO antes (si falla, el estado anterior se conserva)."""
        nuevo = replace(self._estado, **cambios)         # replace() vuelve a ejecutar __post_init__
        if nuevo != self._estado:
            self._estado = nuevo
            self._notificar("parametros")
        return self._estado

    # --- patron observador ---------------------------------------------------------
    def suscribir(self, callback: Callable[[str, Parametros], None]) -> Callable[[], None]:
        self._observadores.append(callback)
        return lambda: self._observadores.remove(callback) if callback in self._observadores else None

    def _notificar(self, evento: str) -> None:
        for cb in list(self._observadores):
            try:
                cb(evento, self._estado)
            except Exception:                            # [U3-TRYCATCH] un observador roto no
                log.exception("Observador fallo")        # debe tumbar al Modelo

    # --- calculos ------------------------------------------------------------------
    def simular_lineal(self, motor: str = "vectorizado", verificar: bool = True) -> ResultadoLineal:
        if motor not in MOTORES:
            raise ParametroInvalido(f"Motor desconocido: {motor!r}.")
        p = self._estado
        razon = verificar_nyquist(p) if verificar else None
        clave = (p, motor)                                # Parametros es hashable (frozen)
        hit = self._cache.obtener(clave)
        if hit is not None:
            return hit
        t = eje_tiempo(p)
        y = MOTORES[motor](p, t)
        if not np.isfinite(y).all():                      # [U3-DEFENSIVA] NaN/Inf en la salida
            raise ErrorNumerico("La respuesta contiene valores no finitos.")
        res = ResultadoLineal(t=t, y=y, motor=motor, parametros=p, razon_nyquist=razon)
        self._cache.guardar(clave, res, t.nbytes + y.nbytes)
        self._notificar("simulacion")
        return res

    def simular_duffing(self, progreso=None, cancelar=None) -> ResultadoNoLineal:
        p = self._estado
        clave = (p, "duffing")
        hit = self._cache.obtener(clave)
        if hit is not None:
            return hit
        res = integrar_duffing(p, progreso=progreso, cancelar=cancelar)
        self._cache.guardar(clave, res, res.t.nbytes + res.x.nbytes + res.v.nbytes)
        self._notificar("simulacion_no_lineal")
        return res

    # --- persistencia de la boveda de estado ---------------------------------------
    def guardar_estado(self, ruta: str) -> None:
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump({"version": VERSION_ESTADO, "parametros": asdict(self._estado)}, f, indent=2)

    def cargar_estado(self, ruta: str) -> Parametros:
        """[U3-TRYCATCH] Archivo ausente/danado -> excepciones propias, no un traceback crudo."""
        try:
            with open(ruta, "r", encoding="utf-8") as f:
                datos = json.load(f)
        except FileNotFoundError as e:
            raise EstadoCorrupto(f"No existe el archivo de estado: {ruta}") from e
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
            raise EstadoCorrupto(f"Archivo de estado ilegible: {e}") from e
        if not isinstance(datos, dict) or datos.get("version") != VERSION_ESTADO \
                or not isinstance(datos.get("parametros"), dict):
            raise EstadoCorrupto("Formato o version de estado no reconocidos.")
        campos = set(Parametros.__dataclass_fields__)
        extra = set(datos["parametros"]) - campos
        if extra:
            raise EstadoCorrupto(f"Campos desconocidos en el estado: {sorted(extra)}")
        nuevo = Parametros(**datos["parametros"])         # valida el dominio fisico (ParametroInvalido)
        if nuevo != self._estado:
            self._estado = nuevo
            self._notificar("parametros")
        return self._estado

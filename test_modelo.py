# -*- coding: utf-8 -*-
"""
test_modelo.py -- Pruebas unitarias del MODELO (sin interfaz grafica).

[U3-MVC]  Estas pruebas instancian el Modelo SIN Tk ni matplotlib: es la prueba de que el
          calculo esta aislado de la Vista (ventaja del desacoplamiento vista en clase).
[U4-PRUEBAS] Ejecutar:  python -m unittest -v test_modelo      (solo biblioteca estandar)
"""
import gc
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import tracemalloc
import unittest
from dataclasses import FrozenInstanceError

import numpy as np

import modelo as m


def analitica(p, t):
    """Solucion exacta de referencia, escrita aparte (no reutiliza el codigo del Modelo)."""
    s, wd = p.zeta * p.wn, p.wn * math.sqrt(1 - p.zeta ** 2)
    return np.exp(-s * t) * (p.x0 * np.cos(wd * t) + (p.v0 + s * p.x0) / wd * np.sin(wd * t))


class TestValidacionDefensiva(unittest.TestCase):
    """[U3-DEFENSIVA] El Modelo rechaza entradas invalidas con errores controlados."""

    def test_valores_validos(self):
        m.Parametros(zeta=0.01, wn=0.1, n=2, t_max=1e-3, beta=-5)
        m.Parametros(zeta=0.999, wn=1e4, n=m.N_MAX)

    def test_zeta_fuera_del_regimen_subamortiguado(self):
        for z in (0.0, 1.0, -0.1, 1.5, 10):
            with self.assertRaises(m.ParametroInvalido, msg=f"zeta={z}"):
                m.Parametros(zeta=z)

    def test_nan_e_inf(self):
        for campo in ("zeta", "wn", "t_max", "x0", "v0", "beta"):
            for malo in (float("nan"), float("inf"), float("-inf"), np.nan):
                with self.assertRaises(m.ParametroInvalido, msg=f"{campo}={malo}"):
                    m.Parametros(**{campo: malo})

    def test_tipos_invalidos(self):
        for malo in ("0.5", None, [0.5], True):
            with self.assertRaises(m.ParametroInvalido):
                m.Parametros(zeta=malo)
        for malo in (10.5, "10", True, None):
            with self.assertRaises(m.ParametroInvalido):
                m.Parametros(n=malo)

    def test_limites(self):
        for kw in ({"n": 1}, {"n": 0}, {"n": -5}, {"n": m.N_MAX + 1}, {"wn": 0.0}, {"wn": -1.0},
                   {"t_max": 0.0}, {"t_max": -3.0}, {"beta": 1e4}):
            with self.assertRaises(m.ParametroInvalido, msg=str(kw)):
                m.Parametros(**kw)

    def test_actualizar_atomico(self):
        """Si un cambio es invalido, el estado anterior se conserva intacto."""
        mod = m.OsciladorModelo()
        antes = mod.parametros
        with self.assertRaises(m.ParametroInvalido):
            mod.actualizar(zeta=0.5, wn=-1.0)           # zeta valido + wn invalido
        self.assertIs(mod.parametros, antes)

    def test_errores_son_valueerror(self):
        self.assertTrue(issubclass(m.ParametroInvalido, ValueError))
        self.assertTrue(issubclass(m.ParametroInvalido, m.ErrorModelo))


class TestBovedaDeEstadoYSlots(unittest.TestCase):
    def test_parametros_inmutables(self):                # [U3-BOVEDA]
        p = m.Parametros()
        with self.assertRaises(FrozenInstanceError):
            p.zeta = 0.9

    def test_sin_dict_por_instancia(self):               # [U2-SLOTS]
        self.assertFalse(hasattr(m.Parametros(), "__dict__"))
        self.assertFalse(hasattr(m.OsciladorModelo(), "__dict__"))
        self.assertFalse(hasattr(m.CacheSimulaciones(), "__dict__"))

    def test_estado_privado_sin_globales(self):
        a, b = m.OsciladorModelo(), m.OsciladorModelo()
        a.actualizar(zeta=0.5)
        self.assertEqual(b.parametros.zeta, 0.2)          # dos instancias no comparten estado


class TestMotoresVectorizacion(unittest.TestCase):
    """[U1-VECT] [U1-ESCALAR] [U1-ALLCLOSE] Los tres motores calculan lo mismo."""

    CASOS = [m.Parametros(), m.Parametros(zeta=0.05, wn=20.0, n=3000, t_max=5.0, x0=2.0, v0=-3.0),
             m.Parametros(zeta=0.9, wn=1.0, n=777, t_max=30.0, x0=-1.0, v0=4.0), m.Parametros(n=2),
             m.Parametros(n=3)]

    def test_allclose_entre_motores(self):
        for p in self.CASOS:
            t = m.eje_tiempo(p)
            ref = m.y_vectorizado(p, t)
            for nombre in ("iterativo", "recursivo"):
                y = m.MOTORES[nombre](p, t)
                self.assertTrue(np.allclose(y, ref, rtol=1e-12, atol=1e-14), f"{nombre} {p}")

    def test_coincide_con_solucion_analitica(self):
        for p in self.CASOS:
            t = m.eje_tiempo(p)
            self.assertTrue(np.allclose(m.y_vectorizado(p, t), analitica(p, t), rtol=1e-12, atol=1e-14))

    def test_condiciones_iniciales(self):
        p = m.Parametros(x0=1.5, v0=-2.0, n=200001, t_max=1.0)
        t = m.eje_tiempo(p)
        y = m.y_vectorizado(p, t)
        self.assertAlmostEqual(y[0], 1.5, places=12)
        self.assertAlmostEqual((y[1] - y[0]) / p.dt, -2.0, delta=1e-2)   # derivada inicial = v0

    def test_envolvente_decae(self):
        p = m.Parametros(zeta=0.3, wn=4.0, n=50001, t_max=20.0)
        y = m.y_vectorizado(p, m.eje_tiempo(p))
        env = np.exp(-p.zeta * p.wn * m.eje_tiempo(p))
        self.assertTrue(np.all(np.abs(y) <= 1.5 * env + 1e-12))           # |y| acotado por la envolvente

    def test_vectorizado_es_mucho_mas_rapido(self):
        p = m.Parametros(n=50_000)
        t = m.eje_tiempo(p)
        t0 = time.perf_counter(); m.y_vectorizado(p, t); tv = time.perf_counter() - t0
        t0 = time.perf_counter(); m.y_iterativo(p, t); ti = time.perf_counter() - t0
        self.assertLess(tv * 5, ti)                       # holgado: en la practica ~50-100x


class TestMemoria(unittest.TestCase):
    """[U2-ESPACIAL] [U2-NDARRAY] [U2-STRIDES]"""

    def _pico(self, f, *a):
        gc.collect(); tracemalloc.start()
        f(*a)
        pico = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        return pico

    def test_vectorizado_solo_dos_arreglos_auxiliares(self):
        n = 400_000
        p = m.Parametros(n=n); t = m.eje_tiempo(p)
        pico = self._pico(m.y_vectorizado, p, t)
        self.assertLessEqual(pico, 2 * 8 * n + 200_000)    # y + tmp, sin temporales ocultos

    def test_iterativo_no_copia_la_entrada(self):
        n = 200_000
        p = m.Parametros(n=n); t = m.eje_tiempo(p)
        pico = self._pico(m.y_iterativo, p, t)
        self.assertLessEqual(pico, 8 * n + 200_000)        # solo el arreglo de salida (memoryview)

    def test_decimar_es_vista(self):
        a = np.arange(1_000_000, dtype=float)
        v = m.decimar(a, 1000)
        self.assertTrue(np.shares_memory(a, v))
        self.assertLessEqual(len(v), 1000)
        self.assertEqual(v.strides[0], a.strides[0] * (-(-len(a) // 1000)))
        self.assertEqual(len(m.decimar(a[:10], 1000)), 10)

    def test_lista_vs_ndarray(self):
        r = m.bytes_por_elemento(100_000)
        self.assertAlmostEqual(r["ndarray_B_por_elem"], 8.0, delta=0.2)
        self.assertAlmostEqual(r["lista_B_por_elem"], 32.0, delta=1.5)    # 8 B puntero + 24 B float
        self.assertAlmostEqual(r["razon"], 4.0, delta=0.3)

    def test_picos_con_mascara(self):
        y = np.array([0, 1, 0, -1, 0, 2, 0, 1.0])
        self.assertEqual(list(m.picos(y)), [1, 5])

    def test_picos_ignora_maximos_locales_negativos(self):
        self.assertEqual(list(m.picos(np.array([-3.0, -1.0, -3.0, -2.0, -5.0]))), [])
        self.assertEqual(list(m.picos(np.array([-3.0, -1.0, -3.0, 2.0, 5.0, 1.0]))), [4])

    def test_estimar_zeta_por_decremento_logaritmico(self):
        for z in (0.02, 0.1, 0.3, 0.6):
            p = m.Parametros(zeta=z, wn=10.0, n=400_001, t_max=40.0 / (z * 10.0) / 4, x0=1.0, v0=0.0)
            y = m.y_vectorizado(p, m.eje_tiempo(p))
            est = m.estimar_zeta_por_decremento(y)
            self.assertIsNotNone(est)
            self.assertAlmostEqual(est, z, delta=0.01 * z + 1e-4, msg=f"zeta={z}")


class TestCacheTablaHash(unittest.TestCase):
    """[U2-HASH]"""

    def test_aciertos_y_fallos(self):
        mod = m.OsciladorModelo()
        r1 = mod.simular_lineal()
        r2 = mod.simular_lineal()
        self.assertIs(r1, r2)
        self.assertEqual((mod.cache.fallos, mod.cache.aciertos), (1, 1))
        mod.actualizar(zeta=0.4)
        r3 = mod.simular_lineal()
        self.assertIsNot(r1, r3)

    def test_expulsion_por_memoria(self):
        c = m.CacheSimulaciones(max_bytes=1000)
        for k in range(5):
            c.guardar(k, f"v{k}", 400)
        self.assertLessEqual(c.bytes_usados, 1000)
        self.assertEqual(len(c), 2)
        self.assertIsNone(c.obtener(0))                    # la mas antigua fue expulsada
        self.assertEqual(c.obtener(4), "v4")
        c.guardar("enorme", "x", 5000)                     # no cabe: no se guarda ni rompe nada
        self.assertIsNone(c.obtener("enorme"))

    def test_clave_distingue_motor(self):
        mod = m.OsciladorModelo()
        self.assertIsNot(mod.simular_lineal("vectorizado"), mod.simular_lineal("iterativo"))


class TestRecursionYStack(unittest.TestCase):
    """[U2-RECURSION] [U2-CASO-BASE] [U2-STACK] [U2-TCO] [U2-MAESTRO]"""

    def test_profundidad_logaritmica(self):
        for n in (2, 3, 10, 1000, 12345, 100_000):
            p = m.Parametros(n=n); t = m.eje_tiempo(p)
            rastro = [0, 0]
            m.y_recursivo(p, t, rastro)
            self.assertEqual(rastro[0], math.ceil(math.log2(n)) + 1, f"n={n}")

    def test_numero_de_llamadas_2n_menos_1(self):
        """Recurrencia T(n)=2T(n/2)+O(1): el arbol tiene n hojas y 2n-1 nodos (medido en el Modelo)."""
        for n in (2, 3, 10, 5000, 65537):
            p = m.Parametros(n=n); t = m.eje_tiempo(p)
            rastro = [0, 0]
            m.y_recursivo(p, t, rastro)
            self.assertEqual(rastro[1], 2 * n - 1, f"n={n}")

    def test_recursion_lineal_desborda_la_pila(self):
        r = m.demostrar_desbordamiento(10_000)
        self.assertTrue(r["desbordo"])
        self.assertLessEqual(r["profundidad"], r["limite"])
        self.assertGreater(r["profundidad"], 0.9 * r["limite"] - 50)
        self.assertEqual(sys.getrecursionlimit(), r["limite"])             # no se modifico el limite
        self.assertEqual(m.demostrar_desbordamiento(50)["desbordo"], False)

    def test_el_programa_sigue_vivo_tras_el_desbordamiento(self):
        m.demostrar_desbordamiento(10_000)
        self.assertEqual(m.demostrar_desbordamiento(10)["profundidad"], 11)

    def test_busqueda_binaria_tiempo_de_asentamiento(self):
        for z, wn, u in ((0.2, 5.0, 0.02), (0.05, 3.0, 0.05), (0.8, 10.0, 0.01)):
            p = m.Parametros(zeta=z, wn=wn, n=100_001, t_max=200.0)
            r = m.tiempo_asentamiento(p, u)
            self.assertIsNotNone(r)
            self.assertAlmostEqual(r["t_s"], r["analitico"], delta=p.dt * 1.01)
            self.assertLessEqual(r["profundidad"], math.ceil(math.log2(p.n)) + 1)   # O(log n)
            self.assertGreaterEqual(r["t_s"], r["analitico"] - 1e-12)               # primer indice que cumple

    def test_no_se_asienta_si_t_max_es_corto(self):
        p = m.Parametros(zeta=0.01, wn=1.0, t_max=5.0)
        self.assertIsNone(m.tiempo_asentamiento(p, 0.02))

    def test_umbral_invalido(self):
        for u in (0.0, 1.0, -1, 2, float("nan"), "x"):
            with self.assertRaises(m.ParametroInvalido):
                m.tiempo_asentamiento(m.Parametros(), u)


class TestEspectroYNyquist(unittest.TestCase):
    """[U3-NYQUIST]"""

    def test_pico_en_la_frecuencia_amortiguada(self):
        p = m.Parametros(zeta=0.02, wn=2 * math.pi * 5.0, n=200_001, t_max=200.0)
        y = m.y_vectorizado(p, m.eje_tiempo(p))
        frec, mag, f_pico = m.espectro_fft(p, y)
        self.assertAlmostEqual(f_pico, p.f_d, delta=0.05)
        self.assertEqual(len(frec), len(mag))
        self.assertEqual(len(mag), p.n // 2 + 1)

    def test_verificar_nyquist_acepta_y_rechaza(self):
        ok = m.Parametros(zeta=0.2, wn=5.0, n=2000, t_max=10.0)
        self.assertGreater(m.verificar_nyquist(ok), 100)
        mal = m.Parametros(zeta=0.2, wn=5.0, n=10, t_max=10.0)          # fs ~ 0.9 Hz < 2*f_d ~ 1.56 Hz
        with self.assertRaises(m.ErrorMuestreo):
            m.verificar_nyquist(mal)
        with self.assertRaises(m.ErrorMuestreo):
            m.OsciladorModelo(mal).simular_lineal()
        m.OsciladorModelo(mal).simular_lineal(verificar=False)         # se puede forzar (benchmark)

    def test_frontera_de_nyquist(self):
        """f_d = 1 Hz: fs = 1.998 Hz (< 2 f_d) se rechaza; fs = 2.002 Hz (> 2 f_d) se acepta."""
        wn = 2 * math.pi / math.sqrt(1 - 0.2 ** 2)             # => wd = 2*pi => f_d = 1 Hz
        justo_abajo = m.Parametros(zeta=0.2, wn=wn, n=1999, t_max=1000.0)    # fs = 1.998
        justo_arriba = m.Parametros(zeta=0.2, wn=wn, n=2003, t_max=1000.0)   # fs = 2.002
        self.assertAlmostEqual(justo_abajo.f_d, 1.0, places=12)
        with self.assertRaises(m.ErrorMuestreo):
            m.verificar_nyquist(justo_abajo)
        self.assertAlmostEqual(m.verificar_nyquist(justo_arriba), 2.002, places=3)

    def test_igualdad_exacta_fs_igual_2fd_se_rechaza(self):
        """Nyquist-Shannon exige fs > 2 f_max (estricto): con fs == 2 f_d aun hay aliasing."""
        from types import SimpleNamespace
        with self.assertRaises(m.ErrorMuestreo):
            m.verificar_nyquist(SimpleNamespace(fs=2.0, f_d=1.0))
        self.assertAlmostEqual(m.verificar_nyquist(SimpleNamespace(fs=2.0000001, f_d=1.0)), 2.0, places=3)

    def test_aliasing_produce_frecuencia_falsa(self):
        """Una senal de 9 Hz muestreada a 10 Hz se ve como 1 Hz: la FFT 'reconstruye' mal."""
        fs, f = 10.0, 9.0
        t = np.arange(0, 20, 1 / fs)
        x = np.sin(2 * np.pi * f * t)
        frec = np.fft.rfftfreq(len(x), 1 / fs)
        pico = frec[np.argmax(np.abs(np.fft.rfft(x)))]
        self.assertAlmostEqual(pico, m.frecuencia_alias(f, fs), delta=0.06)
        self.assertAlmostEqual(m.frecuencia_alias(f, fs), 1.0, places=9)
        self.assertAlmostEqual(m.frecuencia_alias(3.0, 10.0), 3.0, places=9)   # sin aliasing


class TestDuffingNoLineal(unittest.TestCase):
    """Integrador RK4: validacion contra la solucion exacta y fisica (energia)."""

    def test_beta_cero_coincide_con_la_solucion_analitica(self):
        p = m.Parametros(zeta=0.15, wn=6.0, n=20_001, t_max=10.0, x0=1.0, v0=0.5, beta=0.0)
        r = m.integrar_duffing(p)
        err = np.max(np.abs(r.x - analitica(p, r.t)))
        self.assertLess(err, 1e-8)

    def test_energia_no_crece_con_amortiguamiento(self):
        for beta in (0.0, 1.0, 25.0):
            p = m.Parametros(zeta=0.1, wn=5.0, n=40_001, t_max=20.0, x0=1.5, beta=beta)
            r = m.integrar_duffing(p)
            E = m.energia(p, r.x, r.v)
            self.assertLessEqual(np.max(np.diff(E)), 1e-9 * E[0], f"beta={beta}")
            self.assertLess(E[-1], 0.01 * E[0])

    def test_rigidizacion_cambia_la_frecuencia(self):
        """Con beta>0 el sistema oscila mas rapido (cruces por cero antes que el lineal)."""
        base = dict(zeta=0.02, wn=5.0, n=40_001, t_max=4.0, x0=2.0)
        lin = m.integrar_duffing(m.Parametros(beta=0.0, **base))
        dff = m.integrar_duffing(m.Parametros(beta=10.0, **base))
        c_lin = np.flatnonzero(lin.x[:-1] * lin.x[1:] < 0).size
        c_dff = np.flatnonzero(dff.x[:-1] * dff.x[1:] < 0).size
        self.assertGreater(c_dff, c_lin)

    def test_divergencia_se_detecta(self):                # [U3-DEFENSIVA]
        p = m.Parametros(zeta=0.01, wn=5.0, n=200_001, t_max=20.0, x0=10.0, beta=-1.0)
        with self.assertRaisesRegex(m.ErrorNumerico, "paso"):   # abortado en un paso, no "al final"
            m.integrar_duffing(p)

    def test_cancelacion_y_progreso(self):                # [U3-HILO]
        p = m.Parametros(n=50_001, t_max=10.0)
        avances = []
        with self.assertRaises(m.Cancelado):
            m.integrar_duffing(p, progreso=avances.append, cancelar=lambda: len(avances) >= 2)
        self.assertGreaterEqual(len(avances), 2)
        completo = []
        r = m.integrar_duffing(p, progreso=completo.append)
        self.assertEqual(completo[-1], 1.0)
        self.assertEqual(len(r.x), p.n)

    def test_limite_de_n_no_lineal(self):
        with self.assertRaises(m.ParametroInvalido):
            m.integrar_duffing(m.Parametros(n=m.N_MAX_NO_LINEAL + 1))

    def test_se_puede_ejecutar_en_hilo_secundario(self):  # [U3-HILO]
        import threading
        salida = {}
        p = m.Parametros(n=20_001)
        def trabajo():
            try:
                salida["r"] = m.integrar_duffing(p)
            except Exception as e:                           # pragma: no cover
                salida["e"] = e
        h = threading.Thread(target=trabajo); h.start(); h.join(30)
        self.assertNotIn("e", salida)
        self.assertEqual(len(salida["r"].x), p.n)


class TestModeloMVC(unittest.TestCase):
    """[U3-MVC] [U3-OBSERVADOR] [U3-BOVEDA] [U3-TRYCATCH]"""

    def test_modelo_no_depende_de_la_interfaz(self):
        codigo = ("import sys, modelo; "
                  "mal = [k for k in ('tkinter','matplotlib','PIL') if k in sys.modules]; "
                  "sys.exit(1 if mal else 0)")
        r = subprocess.run([sys.executable, "-c", codigo], cwd=os.path.dirname(os.path.abspath(__file__)))
        self.assertEqual(r.returncode, 0, "modelo.py importo Tk/matplotlib: se rompe el desacoplamiento")

    def test_observador_recibe_eventos(self):
        mod = m.OsciladorModelo()
        eventos = []
        baja = mod.suscribir(lambda ev, p: eventos.append((ev, p.zeta)))
        mod.actualizar(zeta=0.3)
        mod.actualizar(zeta=0.3)                            # sin cambio real: no notifica
        mod.simular_lineal()
        self.assertEqual(eventos, [("parametros", 0.3), ("simulacion", 0.3)])
        baja(); mod.actualizar(zeta=0.5)
        self.assertEqual(len(eventos), 2)                   # dado de baja

    def test_observador_roto_no_tumba_al_modelo(self):
        mod = m.OsciladorModelo()
        buenos = []
        mod.suscribir(lambda ev, p: 1 / 0)
        mod.suscribir(lambda ev, p: buenos.append(ev))
        with self.assertLogs(m.log, level="ERROR"):
            mod.actualizar(wn=7.0)
        self.assertEqual(buenos, ["parametros"])
        self.assertEqual(mod.parametros.wn, 7.0)

    def test_motor_desconocido(self):
        with self.assertRaises(m.ParametroInvalido):
            m.OsciladorModelo().simular_lineal("gpu")

    def test_persistencia_ida_y_vuelta(self):
        with tempfile.TemporaryDirectory() as d:
            ruta = os.path.join(d, "estado.json")
            a = m.OsciladorModelo(m.Parametros(zeta=0.33, wn=7.5, n=1234, beta=2.0))
            a.guardar_estado(ruta)
            b = m.OsciladorModelo()
            visto = []
            b.suscribir(lambda ev, p: visto.append(ev))
            b.cargar_estado(ruta)
            self.assertEqual(b.parametros, a.parametros)
            self.assertEqual(visto, ["parametros"])

    def test_estado_corrupto(self):
        mod = m.OsciladorModelo()
        antes = mod.parametros
        with tempfile.TemporaryDirectory() as d:
            casos = {"vacio.json": "", "basura.json": "{no es json", "lista.json": "[1,2,3]",
                     "version.json": json.dumps({"version": 99, "parametros": {}}),
                     "extra.json": json.dumps({"version": 1, "parametros": {"hack": 1}})}
            for nombre, txt in casos.items():
                ruta = os.path.join(d, nombre)
                with open(ruta, "w", encoding="utf-8") as f:
                    f.write(txt)
                with self.assertRaises(m.EstadoCorrupto, msg=nombre):
                    mod.cargar_estado(ruta)
            with self.assertRaises(m.EstadoCorrupto):
                mod.cargar_estado(os.path.join(d, "no_existe.json"))
            malo = os.path.join(d, "dominio.json")
            with open(malo, "w", encoding="utf-8") as f:
                json.dump({"version": 1, "parametros": {"zeta": 5.0}}, f)
            with self.assertRaises(m.ParametroInvalido):    # JSON valido pero fisicamente imposible
                mod.cargar_estado(malo)
        self.assertIs(mod.parametros, antes)                # el estado no se contamino


class TestBenchmark(unittest.TestCase):
    """[U1-CRONO] [U2-BIGO]"""

    def test_benchmark_pequeno(self):
        filas = m.benchmark(ns=(10, 100, 1000))
        self.assertEqual(len(filas), 9)
        for f in filas:
            self.assertGreater(f["tiempo_ms"], 0)
            self.assertGreater(f["memoria_mb"], 0)
            self.assertTrue(f["coincide"], f)               # [U1-ALLCLOSE]
            if f["motor"] == "recursivo":
                self.assertEqual(f["profundidad"], math.ceil(math.log2(f["n"])) + 1)
                self.assertEqual(f["llamadas"], 2 * f["n"] - 1)
            else:
                self.assertIsNone(f["profundidad"])

    def test_omite_motores_lentos_en_n_grande(self):
        filas = m.benchmark(ns=(1000, 20_000), n_max_lento=5000)
        grandes = [f for f in filas if f["n"] == 20_000]
        self.assertEqual([f["motor"] for f in grandes], ["vectorizado"])

    def test_pendiente_loglog(self):
        ns = np.array([1e3, 1e4, 1e5, 1e6])
        self.assertAlmostEqual(m.pendiente_loglog(ns, 3e-6 * ns), 1.0, places=9)
        self.assertAlmostEqual(m.pendiente_loglog(ns, 1e-9 * ns ** 2), 2.0, places=9)
        self.assertAlmostEqual(m.pendiente_loglog(ns, np.full(4, 5.0)), 0.0, places=9)
        with self.assertRaises(m.ParametroInvalido):
            m.pendiente_loglog([1], [1])

    def test_el_tiempo_crece_linealmente(self):
        filas = m.benchmark(motores=("iterativo",), ns=(20_000, 40_000, 80_000, 160_000))
        pend = m.pendiente_loglog([f["n"] for f in filas], [f["tiempo_ms"] for f in filas])
        self.assertAlmostEqual(pend, 1.0, delta=0.35)         # Theta(n)

    def test_tracemalloc_solo_en_la_pasada_de_memoria(self):
        """[U1-CRONO] tracemalloc infla los tiempos: debe estar apagado al cronometrar."""
        from unittest import mock
        visto = []

        def espia(p, t, rastro=None):
            visto.append(tracemalloc.is_tracing())
            return m.y_vectorizado(p, t)
        with mock.patch.dict(m.MOTORES, {"espia": espia}):
            m.benchmark(motores=("espia",), ns=(100,))
        self.assertEqual(visto, [False, True])           # 1.a pasada: tiempo; 2.a pasada: memoria

    def test_cancelar_benchmark(self):
        with self.assertRaises(m.Cancelado):
            m.benchmark(ns=(10, 100), cancelar=lambda: True)


if __name__ == "__main__":
    unittest.main(verbosity=2)

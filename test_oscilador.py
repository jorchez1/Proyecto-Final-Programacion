# -*- coding: utf-8 -*-
"""
test_oscilador.py -- Pruebas unitarias, de estres y de resolucion de rutas (Unidad 4).

Ejecucion:  python -m unittest -v test_oscilador.py
"""
import os
import sys
import tempfile
import unittest

import numpy as np

try:
    import modelo as mod
except ImportError:
    import modelo_2 as mod  # type: ignore

from util_rutas import resolver_ruta


# [U4-PRUEBAS] Suite automatizada de pruebas unitarias, dominio fisico, estres y caja negra
class TestOsciladorSubamortiguado(unittest.TestCase):

    def test_equivalencia_motores_u1_u2(self) -> None:
        p = mod.Parametros(zeta=0.15, wn=8.0, n=1024, t_max=5.0, x0=1.2, v0=-0.5)
        t = mod.eje_tiempo(p)
        y_vec = mod.y_vectorizado(p, t)
        y_ite = mod.y_iterativo(p, t)
        rastro = [0, 0]
        y_rec = mod.y_recursivo(p, t, rastro=rastro)

        self.assertTrue(np.allclose(y_vec, y_ite, rtol=1e-10, atol=1e-12))
        self.assertTrue(np.allclose(y_vec, y_rec, rtol=1e-10, atol=1e-12))
        self.assertEqual(rastro[1], 2 * p.n - 1)
        self.assertLessEqual(rastro[0], 12)

    def test_validacion_defensiva_dominio_y_nyquist(self) -> None:
        with self.assertRaises(mod.ParametroInvalido):
            mod.Parametros(zeta=1.2)
        with self.assertRaises(mod.ParametroInvalido):
            mod.Parametros(wn=float("nan"))
        with self.assertRaises(mod.ErrorMuestreo):
            p_alias = mod.Parametros(wn=100.0, t_max=10.0, n=50)
            mod.verificar_nyquist(p_alias)

    def test_busqueda_binaria_asentamiento_y_decremento(self) -> None:
        p = mod.Parametros(zeta=0.1, wn=10.0, n=20_000, t_max=10.0)
        res = mod.tiempo_asentamiento(p, umbral=0.02)
        self.assertIsNotNone(res)
        self.assertAlmostEqual(res["t_s"], res["analitico"], delta=2 * p.dt)

        y = mod.y_vectorizado(p, mod.eje_tiempo(p))
        zeta_est = mod.estimar_zeta_por_decremento(y)
        self.assertIsNotNone(zeta_est)
        self.assertAlmostEqual(zeta_est, p.zeta, delta=1e-3)

    def test_recursion_lineal_desborda_controladamente(self) -> None:
        info = mod.demostrar_desbordamiento(n=sys.getrecursionlimit() + 500)
        self.assertTrue(info["desbordo"])

    def test_persistencia_json_corrupto(self) -> None:
        m = mod.OsciladorModelo()
        with tempfile.TemporaryDirectory() as tmp:
            ruta = os.path.join(tmp, "estado.json")
            m.actualizar(zeta=0.35, wn=7.5)
            m.guardar_estado(ruta)

            m2 = mod.OsciladorModelo()
            p_cargado = m2.cargar_estado(ruta)
            self.assertEqual(p_cargado.zeta, 0.35)

            ruta_mala = os.path.join(tmp, "corrupto.json")
            with open(ruta_mala, "w", encoding="utf-8") as f:
                f.write("{json_invalido")
            with self.assertRaises(mod.EstadoCorrupto):
                m2.cargar_estado(ruta_mala)

    def test_estres_diez_millones_de_puntos(self) -> None:
        p = mod.Parametros(n=mod.N_MAX)
        t = mod.eje_tiempo(p)
        y = mod.y_vectorizado(p, t)
        self.assertEqual(y.shape, (mod.N_MAX,))
        self.assertTrue(np.isfinite(y).all())

    def test_resolucion_rutas_meipass_simulado(self) -> None:
        setattr(sys, "frozen", True)
        setattr(sys, "_MEIPASS", r"C:\Temp\_MEI_SIMULADO")
        try:
            ruta = resolver_ruta("datos.json")
            self.assertTrue(ruta.endswith(os.path.join("_MEI_SIMULADO", "datos.json")))
        finally:
            delattr(sys, "frozen")
            delattr(sys, "_MEIPASS")


if __name__ == "__main__":
    unittest.main()
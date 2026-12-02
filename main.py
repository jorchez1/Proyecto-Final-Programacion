# -*- coding: utf-8 -*-
"""
main.py -- Punto de entrada de la aplicacion de escritorio del Oscilador Subamortiguado.
"""
import os

try:
    import modelo as mod
except ImportError:
    import modelo_2 as mod  # type: ignore

from controlador import ControladorOscilador
from util_rutas import diagnostico_entorno, resolver_ruta
from vista import VistaOscilador


def main() -> None:
    # [U4-ENTORNO] Verifica entorno aislado y disponibilidad de recursos empaquetados
    info_entorno = diagnostico_entorno()
    modelo = mod.OsciladorModelo()
    vista = VistaOscilador()

    # [U4-RUTAS] Carga opcional de icono usando ruta resuelta compatible con sys._MEIPASS
    ruta_icono = resolver_ruta("icono.ico")
    if os.path.isfile(ruta_icono):
        try:
            vista.iconbitmap(ruta_icono)
        except Exception:
            pass

    _controlador = ControladorOscilador(modelo, vista)
    modo = "EXE Congelado" if info_entorno["congelado"] else f"Python {info_entorno['python']}"
    vista.mostrar_estado(f"Entorno activo: {modo} | Aislado: {info_entorno['aislado']}")

    # [U3-EVENTOS] Ciclo principal de eventos de Tkinter (mantiene viva la GUI)
    vista.mainloop()


if __name__ == "__main__":
    main()
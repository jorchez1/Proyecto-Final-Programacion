# -*- coding: utf-8 -*-
"""
util_rutas.py -- Resolucion dinamica de rutas y verificacion de entorno (Unidad 4).
"""
import os
import sys


# [U4-RUTAS] Resolucion dinamica de rutas compatible con ejecucion normal y PyInstaller (--onefile)
def resolver_ruta(ruta_relativa: str) -> str:
    """Devuelve la ruta absoluta de un recurso tanto en desarrollo como dentro de sys._MEIPASS."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        base = sys._MEIPASS
    else:
        base = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, ruta_relativa)


# [U4-ENTORNO] Verificacion de entorno virtual aislado y manifiestos de dependencias
def diagnostico_entorno() -> dict:
    """Comprueba si la app corre congelada (.exe), en un venv/conda aislado o en Python global."""
    congelado = bool(getattr(sys, "frozen", False))
    en_venv = (sys.prefix != sys.base_prefix) or ("CONDA_PREFIX" in os.environ)
    raiz = os.path.dirname(os.path.abspath(__file__))
    tiene_req = os.path.isfile(os.path.join(raiz, "requirements.txt"))
    tiene_yml = os.path.isfile(os.path.join(raiz, "environment.yml"))
    return {
        "python": sys.version.split()[0],
        "congelado": congelado,
        "aislado": congelado or en_venv,
        "prefijo": sys.prefix,
        "requirements_txt": tiene_req,
        "environment_yml": tiene_yml,
    }
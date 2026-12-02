# -*- coding: utf-8 -*-
"""
indice_etiquetas.py -- Matriz de trazabilidad: lista TODAS las etiquetas [Un-TEMA] del codigo.

Uso:   python indice_etiquetas.py            (tabla en consola, para capturas de pantalla)
       python indice_etiquetas.py --csv      (genera trazabilidad.csv para el reporte)

Cada propiedad vista en clase se marca en el codigo con un comentario  # [U2-SLOTS]  etc.
Este script demuestra, con evidencia, DONDE se cumple cada una y cuales faltan por implementar.
"""
import csv
import glob
import os
import re
import sys

ESPERADAS = {   # etiqueta -> tema de clase que debe quedar cubierto
    "U1-VECT": "Procesamiento vectorial / SIMD / BLAS (NumPy)",
    "U1-ESCALAR": "Procesamiento escalar (bucle for)",
    "U1-CRONO": "Cronometria empirica (perf_counter, antes/despues)",
    "U1-ALLCLOSE": "Verificacion numerica de resultados identicos (allclose)",
    "U2-BIGO": "Notacion asintotica: pendiente log-log vs O(n)",
    "U2-ESPACIAL": "Complejidad espacial (memoria auxiliar, tracemalloc)",
    "U2-NDARRAY": "ndarray contiguo vs lista de PyObject",
    "U2-STRIDES": "Vistas / strides / memoryview sin copiar",
    "U2-MASCARA": "Indexacion logica / mascaras booleanas",
    "U2-SLOTS": "__slots__ (sin __dict__ por instancia)",
    "U2-HASH": "Tabla hash (dict): O(1) promedio a costa de RAM",
    "U2-RECURSION": "Recursividad divide y venceras",
    "U2-CASO-BASE": "Caso base y convergencia",
    "U2-STACK": "Call stack, marcos, Stack Overflow",
    "U2-TCO": "Ausencia de TCO en CPython",
    "U2-MAESTRO": "Teorema Maestro / busqueda binaria O(log n)",
    "U3-MVC": "Patron MVC: Modelo ciego a la interfaz",
    "U3-OBSERVADOR": "Variable observadora / patron observador",
    "U3-BOVEDA": "Boveda de estado (atributos privados, sin globales)",
    "U3-DEFENSIVA": "Validacion defensiva (NaN/Inf, dominio fisico)",
    "U3-TRYCATCH": "Manejo de errores con try/except",
    "U3-NYQUIST": "Criterio de Nyquist-Shannon / aliasing",
    "U3-HILO": "Hilo secundario: la interfaz no se congela",
    "U3-VISTA": "Vista: presenta, no calcula (inmutable)",
    "U3-CONTROLADOR": "Controlador: callbacks y enrutamiento",
    "U3-EVENTOS": "Ciclo de eventos (mainloop)",
    "U3-BIDIR": "Sincronizacion bidireccional (DoubleVar + trace)",
    "U3-GEOMETRIA": "Geometria responsiva (grid / pack con pesos)",
    "U3-MULTIGRAFICA": "Dos graficas simultaneas incrustadas",
    "U4-RUTAS": "Resolucion dinamica de rutas (sys._MEIPASS)",
    "U4-PRUEBAS": "Pruebas unitarias / estres / caja negra",
    "U4-ENTORNO": "Entorno aislado y manifiestos (requirements / environment.yml)",
}
PATRON = re.compile(r"\[(U[1-4]-[A-Z0-9\-]+)\]")


def escanear(carpeta):
    hallazgos = {}
    for ruta in sorted(glob.glob(os.path.join(carpeta, "*.py"))):
        nombre = os.path.basename(ruta)
        if nombre == os.path.basename(__file__):
            continue
        with open(ruta, encoding="utf-8") as f:
            for n, linea in enumerate(f, 1):
                for et in PATRON.findall(linea):
                    hallazgos.setdefault(et, []).append((nombre, n, linea.strip()))
    return hallazgos


def main():
    carpeta = os.path.dirname(os.path.abspath(__file__))
    h = escanear(carpeta)
    print(f"{'ETIQUETA':<18}{'TEMA DE CLASE':<62}{'APARICIONES':>11}  PRIMERA UBICACION")
    print("-" * 125)
    pendientes = []
    for et, tema in ESPERADAS.items():
        ap = h.get(et, [])
        if ap:
            print(f"{et:<18}{tema:<62}{len(ap):>11}  {ap[0][0]}:{ap[0][1]}")
        else:
            pendientes.append(et)
            print(f"{et:<18}{tema:<62}{'--':>11}  (pendiente)")
    desconocidas = sorted(set(h) - set(ESPERADAS))
    print("-" * 125)
    cubiertas = len(ESPERADAS) - len(pendientes)
    print(f"Cubiertas: {cubiertas}/{len(ESPERADAS)}   Pendientes: {pendientes or 'ninguna'}")
    if desconocidas:
        print("Etiquetas usadas pero no declaradas en ESPERADAS:", desconocidas)
    if "--csv" in sys.argv:
        with open(os.path.join(carpeta, "trazabilidad.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["etiqueta", "tema", "archivo", "linea", "comentario"])
            for et, tema in ESPERADAS.items():
                for arch, n, txt in h.get(et, [("", "", "(pendiente)")]):
                    w.writerow([et, tema, arch, n, txt])
        print("Generado trazabilidad.csv")


if __name__ == "__main__":
    main()

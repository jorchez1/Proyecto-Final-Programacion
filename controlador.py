# -*- coding: utf-8 -*-
"""
controlador.py -- CONTROLADOR del Laboratorio del Oscilador Subamortiguado (patron MVC).

# [U3-CONTROLADOR] Coordina eventos de la Vista, actualiza el Modelo y enruta resultados.
"""
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox

try:
    import modelo as mod
except ImportError:
    import modelo_2 as mod  # type: ignore

from vista import VistaOscilador


class ControladorOscilador:
    """Mediador entre OsciladorModelo y VistaOscilador."""

    def __init__(self, modelo: mod.OsciladorModelo, vista: VistaOscilador) -> None:
        self.modelo = modelo
        self.vista = vista

        self._cola: queue.Queue = queue.Queue()
        self._cancelar_ev = threading.Event()
        self._tarea_activa = False
        self._bloqueo_sync = False
        self._id_debounce: str | None = None

        self._sincronizar_vista_desde_modelo(self.modelo.parametros)
        self._conectar_eventos()
        self.modelo.suscribir(self._al_cambiar_modelo)

        # Primera simulacion y arranque del sondeo de cola de eventos
        self.ejecutar_simulacion_lineal()
        self._procesar_cola()

    # ------------------------------------------------------------------
    # Enlazado de eventos y sincronizacion bidireccional  [U3-BIDIR]
    # ------------------------------------------------------------------
    def _conectar_eventos(self) -> None:
        for clave, var in self.vista.vars_param.items():
            # [U3-BIDIR] trace_add detecta cambios desde el Scale o desde codigo
            var.trace_add("write", lambda *_args, c=clave: self._al_cambiar_var(c))
            entry = self.vista.entries_param[clave]
            entry.bind("<Return>", lambda _ev, c=clave: self._confirmar_entry(c))
            entry.bind("<FocusOut>", lambda _ev, c=clave: self._confirmar_entry(c))

        self.vista.var_motor.trace_add("write", lambda *_: self.ejecutar_simulacion_lineal())

        self.vista.btn_simular.configure(command=self.ejecutar_simulacion_lineal)
        self.vista.btn_duffing.configure(command=self.iniciar_duffing_hilo)
        self.vista.btn_benchmark.configure(command=self.iniciar_benchmark_hilo)
        self.vista.btn_stack.configure(command=self.mostrar_demo_stack_y_memoria)
        self.vista.btn_guardar.configure(command=self.guardar_estado_dialogo)
        self.vista.btn_cargar.configure(command=self.cargar_estado_dialogo)
        self.vista.btn_cancelar.configure(command=self.cancelar_tarea_actual)

    def _sincronizar_vista_desde_modelo(self, p: mod.Parametros) -> None:
        self._bloqueo_sync = True
        try:
            for clave in self.vista.vars_param:
                val = getattr(p, clave)
                scale = self.vista.scales_param[clave]
                if val > float(scale.cget("to")):
                    scale.configure(to=val)
                if val < float(scale.cget("from")):
                    scale.configure(from_=val)
                self.vista.vars_param[clave].set(val)
        finally:
            self._bloqueo_sync = False

    def _al_cambiar_var(self, clave: str) -> None:
        if self._bloqueo_sync:
            return
        if self._id_debounce is not None:
            self.vista.after_cancel(self._id_debounce)
        # Debounce de 60 ms para que arrastrar el slider sea fluido
        self._id_debounce = self.vista.after(250, lambda: self._aplicar_parametro(clave))

    def _confirmar_entry(self, clave: str) -> None:
        if self._id_debounce is not None:
            self.vista.after_cancel(self._id_debounce)
            self._id_debounce = None
        self._aplicar_parametro(clave)

    def _aplicar_parametro(self, clave: str) -> None:
        self._id_debounce = None
        # [U3-TRYCATCH] Captura entradas incompletas o fuera del dominio fisico sin tumbar la GUI
        try:
            raw = self.vista.entries_param[clave].get().strip()
            val = int(round(float(raw))) if clave == "n" else float(raw)
            scale = self.vista.scales_param[clave]
            if val > float(scale.cget("to")):
                scale.configure(to=val)
            self.modelo.actualizar(**{clave: val})
            if float(self.modelo.parametros.beta) != 0.0 and clave == "beta":
                self.vista.mostrar_estado(
                    "beta != 0 detectado: pulse 'Duffing RK4 (Hilo)' para integrar el termino cubico."
                )
            else:
                self.ejecutar_simulacion_lineal()
        except tk.TclError:
            self.vista.mostrar_estado(f"Valor numerico incompleto en '{clave}'.", es_error=True)
        except mod.ErrorModelo as err:
            self.vista.mostrar_estado(str(err), es_error=True)
        except ValueError:
            self.vista.mostrar_estado(f"Formato invalido en '{clave}'.", es_error=True)

    def _al_cambiar_modelo(self, evento: str, estado: mod.Parametros) -> None:
        if evento == "parametros":
            self._sincronizar_vista_desde_modelo(estado)

    # ------------------------------------------------------------------
    # Simulacion lineal instantanea
    # ------------------------------------------------------------------
    def ejecutar_simulacion_lineal(self) -> None:
        if self._tarea_activa:
            return
        motor = self.vista.var_motor.get()
        try:
            res = self.modelo.simular_lineal(motor=motor, verificar=True)
            p = res.parametros
            t_vis = mod.decimar(res.t, 4000)
            y_vis = mod.decimar(res.y, 4000)

            idx_picos = mod.picos(res.y)
            t_picos = res.t[idx_picos] if idx_picos.size > 0 else []
            y_picos = res.y[idx_picos] if idx_picos.size > 0 else []

            asent = mod.tiempo_asentamiento(p, umbral=0.02)
            t_s = asent["t_s"] if asent is not None else None
            zeta_est = mod.estimar_zeta_por_decremento(res.y)
            frec, mag, f_pico = mod.espectro_fft(p, res.y)

            self.vista.dibujar_lineal(
                t_vis=t_vis,
                y_vis=y_vis,
                t_picos=t_picos,
                y_picos=y_picos,
                t_asentamiento=t_s,
                frec=frec,
                mag=mag,
                f_pico=f_pico,
                f_nyquist=0.5 * p.fs,
                titulo_sup=f"Respuesta Subamortiguada Lineal ({motor}, n={p.n:,})",
            )

            txt_ts = f"{t_s:.3f} s (prof. binaria={asent['profundidad']})" if asent else "> t_max"
            txt_z = f"{zeta_est:.4f}" if zeta_est is not None else "N/A (<2 picos)"
            aviso_nyq = "" if res.razon_nyquist >= mod.NYQUIST_RECOMENDADO else " [Baja res. visual]"
            self.vista.var_metricas.set(
                f"f_d = {p.f_d:.4f} Hz | f_s = {p.fs:.2f} Hz\n"
                f"Nyquist fs/f_d = {res.razon_nyquist:.1f}x{aviso_nyq}\n"
                f"FFT f_pico = {f_pico:.4f} Hz\n"
                f"t_asentamiento (2%) = {txt_ts}\n"
                f"zeta est. (picos) = {txt_z}\n"
                f"Cache hits/fallos = {self.modelo.cache.aciertos}/{self.modelo.cache.fallos} "
                f"({self.modelo.cache.bytes_usados / 1024:.1f} KB)"
            )
            self.vista.mostrar_estado(f"Simulacion lineal ({motor}) completada correctamente.")
        except mod.ErrorModelo as err:
            self.vista.mostrar_estado(str(err), es_error=True)

    # ------------------------------------------------------------------
    # Ejecucion asincrona en hilo secundario  [U3-HILO] [U3-EVENTOS]
    # ------------------------------------------------------------------
    def _lanzar_en_hilo(self, objetivo) -> None:
        if self._tarea_activa:
            return
        self._tarea_activa = True
        self._cancelar_ev.clear()
        self.vista.habilitar_tarea_larga(True)
        self.vista.actualizar_progreso(0.0)

        hilo = threading.Thread(target=objetivo, daemon=True)
        hilo.start()

    def cancelar_tarea_actual(self) -> None:
        if self._tarea_activa:
            self._cancelar_ev.set()
            self.vista.mostrar_estado("Cancelando tarea en curso...")

    def iniciar_duffing_hilo(self) -> None:
        self.vista.mostrar_estado("Integrando oscilador de Duffing (RK4) en segundo plano...")

        def tarea() -> None:
            try:
                res = self.modelo.simular_duffing(
                    progreso=lambda f: self._cola.put(("progreso", f)),
                    cancelar=self._cancelar_ev.is_set,
                )
                self._cola.put(("duffing_ok", res))
            except mod.ErrorModelo as err:
                self._cola.put(("error", str(err)))

        self._lanzar_en_hilo(tarea)

    def iniciar_benchmark_hilo(self) -> None:
        self.vista.mostrar_estado("Ejecutando benchmark empirico (U1/U2) en segundo plano...")

        def tarea() -> None:
            try:
                ns = (10, 100, 1_000, 10_000, 100_000, 500_000)
                filas = mod.benchmark(
                    motores=("iterativo", "recursivo", "vectorizado"),
                    ns=ns,
                    n_max_lento=100_000,
                    progreso=lambda f: self._cola.put(("progreso", f)),
                    cancelar=self._cancelar_ev.is_set,
                )
                mem_elem = mod.bytes_por_elemento(50_000)
                self._cola.put(("benchmark_ok", (filas, mem_elem)))
            except mod.ErrorModelo as err:
                self._cola.put(("error", str(err)))

        self._lanzar_en_hilo(tarea)

    def _procesar_cola(self) -> None:
        # [U3-EVENTOS] Sondeo periodico con after() en el hilo principal de Tk (mainloop)
        try:
            while True:
                tipo, payload = self._cola.get_nowait()
                if tipo == "progreso":
                    self.vista.actualizar_progreso(payload)
                elif tipo == "duffing_ok":
                    self._finalizar_tarea()
                    res: mod.ResultadoNoLineal = payload
                    p = res.parametros
                    e_ini = float(mod.energia(p, res.x[:1], res.v[:1])[0])
                    e_fin = float(mod.energia(p, res.x[-1:], res.v[-1:])[0])
                    self.vista.dibujar_duffing(
                        t_vis=mod.decimar(res.t, 4000),
                        x_vis=mod.decimar(res.x, 4000),
                        v_vis=mod.decimar(res.v, 4000),
                        beta=p.beta,
                    )
                    self.vista.var_metricas.set(
                        f"Modo: Duffing RK4 (n={p.n:,})\n"
                        f"beta = {p.beta:g} | dt = {p.dt:.5f} s\n"
                        f"Energia inicial E(0) = {e_ini:.4f}\n"
                        f"Energia final E(T)   = {e_fin:.4f}\n"
                        f"Disipacion dE = {e_fin - e_ini:+.4f}"
                    )
                    self.vista.mostrar_estado("Integracion no lineal Duffing RK4 completada.")
                elif tipo == "benchmark_ok":
                    self._finalizar_tarea()
                    filas, mem_elem = payload
                    self._renderizar_benchmark(filas, mem_elem)
                elif tipo == "error":
                    self._finalizar_tarea()
                    self.vista.mostrar_estado(payload, es_error=True)
        except queue.Empty:
            pass
        self.vista.after(50, self._procesar_cola)

    def _finalizar_tarea(self) -> None:
        self._tarea_activa = False
        self.vista.habilitar_tarea_larga(False)
        self.vista.actualizar_progreso(1.0)

    def _renderizar_benchmark(self, filas: list[dict], mem_elem: dict) -> None:
        series_t = {}
        series_m = {}
        prof_max = 0
        todo_coincide = True
        for motor in ("vectorizado", "iterativo", "recursivo"):
            sub = [r for r in filas if r["motor"] == motor]
            if not sub:
                continue
            ns = [r["n"] for r in sub]
            ms = [r["tiempo_ms"] for r in sub]
            mb = [max(r["memoria_mb"], 1e-4) for r in sub]
            pend = mod.pendiente_loglog(ns, ms)
            series_t[motor] = (ns, ms, pend)
            series_m[motor] = (ns, mb)
            if motor == "recursivo":
                prof_max = max((r["profundidad"] or 0) for r in sub)
            if any(r["coincide"] is False for r in sub):
                todo_coincide = False

        self.vista.dibujar_benchmark(series_t, series_m)
        self.vista.var_metricas.set(
            f"Benchmark U1/U2 (allclose={todo_coincide})\n"
            f"Lista PyObject: {mem_elem['lista_B_por_elem']:.1f} B/elem\n"
            f"ndarray contiguo: {mem_elem['ndarray_B_por_elem']:.1f} B/elem "
            f"({mem_elem['razon']:.1f}x menos)\n"
            f"Pila max recursion D&V: {prof_max} marcos\n"
            f"Pendientes log-log ~ 1.0 => O(n)"
        )
        self.vista.mostrar_estado("Benchmark empirico completado.")

    # ------------------------------------------------------------------
    # Demostraciones puntuales y persistencia JSON
    # ------------------------------------------------------------------
    def mostrar_demo_stack_y_memoria(self) -> None:
        res_stack = mod.demostrar_desbordamiento(10_000)
        mem = mod.bytes_por_elemento(50_000)
        msg = (
            f"Recursion lineal f(n)->f(n-1) sin TCO en CPython:\n"
            f"  - Desbordo (RecursionError): {res_stack['desbordo']}\n"
            f"  - Profundidad alcanzada: {res_stack['profundidad']} marcos\n"
            f"  - Limite sys.getrecursionlimit(): {res_stack['limite']}\n\n"
            f"Comparacion espacial (n = {mem['n']:,}):\n"
            f"  - Lista Python: {mem['lista_B_por_elem']:.2f} bytes/elemento\n"
            f"  - NumPy ndarray: {mem['ndarray_B_por_elem']:.2f} bytes/elemento\n"
            f"  - Ahorro espacial: {mem['razon']:.2f}x"
        )
        messagebox.showinfo("Analisis de Pila (U2-STACK/TCO) y Memoria (U2-NDARRAY)", msg)

    def guardar_estado_dialogo(self) -> None:
        ruta = filedialog.asksaveasfilename(
            title="Guardar estado de parametros",
            defaultextension=".json",
            filetypes=[("Archivos JSON", "*.json")],
        )
        if not ruta:
            return
        try:
            self.modelo.guardar_estado(ruta)
            self.vista.mostrar_estado(f"Estado guardado en {ruta}")
        except OSError as err:
            self.vista.mostrar_estado(f"No se pudo guardar: {err}", es_error=True)

    def cargar_estado_dialogo(self) -> None:
        ruta = filedialog.askopenfilename(
            title="Cargar estado de parametros",
            filetypes=[("Archivos JSON", "*.json")],
        )
        if not ruta:
            return
        try:
            self.modelo.cargar_estado(ruta)
            self.ejecutar_simulacion_lineal()
            self.vista.mostrar_estado("Estado cargado y validado correctamente.")
        except mod.ErrorModelo as err:
            self.vista.mostrar_estado(str(err), es_error=True)
# -*- coding: utf-8 -*-
"""
vista.py -- VISTA del Laboratorio del Oscilador Subamortiguado (patron MVC).

# [U3-VISTA] La Vista presenta datos y captura eventos del usuario, pero NO calcula fisica.
"""
import tkinter as tk
from tkinter import ttk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure


class VistaOscilador(tk.Tk):
    """Ventana principal con geometria responsiva, controles bidireccionales y 2 graficas."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Laboratorio del Oscilador Subamortiguado — MVC & Analisis Algoritmico")
        self.geometry("1260x780")
        self.minsize(980, 640)

        # Diccionarios de variables y widgets para sincronizacion bidireccional
        self.vars_param: dict[str, tk.DoubleVar] = {}
        self.scales_param: dict[str, tk.Scale] = {}
        self.entries_param: dict[str, ttk.Entry] = {}
        self.var_motor = tk.StringVar(value="vectorizado")
        self.var_estado_barra = tk.StringVar(value="Listo.")
        self.var_metricas = tk.StringVar(value="Inicializando simulacion...")

        self._configurar_estilos()
        self._construir_layout()

    def _configurar_estilos(self) -> None:
        style = ttk.Style(self)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("Titulo.TLabel", font=("Segoe UI", 11, "bold"))
        style.configure("Metrica.TLabel", font=("Consolas", 9), foreground="#1b365d")
        style.configure("Alerta.TLabel", font=("Segoe UI", 9, "bold"), foreground="#9b1c1c")
        style.configure("Ok.TLabel", font=("Segoe UI", 9), foreground="#14532d")

    def _construir_layout(self) -> None:
        # [U3-GEOMETRIA] Geometria responsiva con grid() y pesos (weight) diferenciados:
        # columna 0 fija para controles; columna 1 y fila 0 expansibles para las graficas.
        self.columnconfigure(0, weight=0, minsize=340)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        self.rowconfigure(1, weight=0)

        # --- Panel izquierdo: controles ---
        panel_ctrl = ttk.Frame(self, padding=10)
        panel_ctrl.grid(row=0, column=0, sticky="nsew")
        panel_ctrl.columnconfigure(0, weight=1)

        ttk.Label(panel_ctrl, text="Parametros Fisicos y Muestreo", style="Titulo.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 6)
        )

        marco_params = ttk.LabelFrame(panel_ctrl, text="Control Bidireccional (Slider <-> Texto)", padding=8)
        marco_params.grid(row=1, column=0, sticky="ew", pady=4)
        marco_params.columnconfigure(1, weight=1)

        especificaciones = [
            ("zeta", "Amortiguamiento zeta", 0.2, 0.01, 0.99, 0.01),
            ("wn", "Frec. natural wn [rad/s]", 5.0, 0.5, 50.0, 0.5),
            ("n", "Muestras n", 2000.0, 20.0, 500000.0, 100.0),
            ("t_max", "Duracion t_max [s]", 10.0, 0.5, 60.0, 0.5),
            ("x0", "Posicion inicial x0", 1.0, -5.0, 5.0, 0.1),
            ("v0", "Velocidad inicial v0", 0.0, -15.0, 15.0, 0.2),
            ("beta", "No linealidad Duffing beta", 0.0, -5.0, 5.0, 0.1),
        ]
        for idx, (clave, etiqueta, ini, vmin, vmax, paso) in enumerate(especificaciones):
            self._agregar_control_bidireccional(marco_params, idx, clave, etiqueta, ini, vmin, vmax, paso)

        # --- Selector de motor (U1 / U2) ---
        marco_motor = ttk.LabelFrame(panel_ctrl, text="Motor de Calculo Lineal (U1/U2)", padding=8)
        marco_motor.grid(row=2, column=0, sticky="ew", pady=4)
        for col, m in enumerate(("vectorizado", "iterativo", "recursivo")):
            ttk.Radiobutton(
                marco_motor, text=m.capitalize(), value=m, variable=self.var_motor
            ).grid(row=0, column=col, padx=4, sticky="w")

        # --- Botones de accion ---
        marco_acciones = ttk.LabelFrame(panel_ctrl, text="Simulacion y Experimentos", padding=8)
        marco_acciones.grid(row=3, column=0, sticky="ew", pady=4)
        marco_acciones.columnconfigure((0, 1), weight=1)

        self.btn_simular = ttk.Button(marco_acciones, text="Simular Lineal")
        self.btn_simular.grid(row=0, column=0, sticky="ew", padx=2, pady=2)

        self.btn_duffing = ttk.Button(marco_acciones, text="Duffing RK4 (Hilo)")
        self.btn_duffing.grid(row=0, column=1, sticky="ew", padx=2, pady=2)

        self.btn_benchmark = ttk.Button(marco_acciones, text="Benchmark O(n) / RAM")
        self.btn_benchmark.grid(row=1, column=0, sticky="ew", padx=2, pady=2)

        self.btn_stack = ttk.Button(marco_acciones, text="Demo Stack / Memoria")
        self.btn_stack.grid(row=1, column=1, sticky="ew", padx=2, pady=2)

        self.btn_guardar = ttk.Button(marco_acciones, text="Guardar JSON")
        self.btn_guardar.grid(row=2, column=0, sticky="ew", padx=2, pady=2)

        self.btn_cargar = ttk.Button(marco_acciones, text="Cargar JSON")
        self.btn_cargar.grid(row=2, column=1, sticky="ew", padx=2, pady=2)

        self.btn_cancelar = ttk.Button(marco_acciones, text="Cancelar Tarea", state="disabled")
        self.btn_cancelar.grid(row=3, column=0, columnspan=2, sticky="ew", padx=2, pady=(4, 0))

        # --- Panel de diagnostico fisico y algoritmico ---
        marco_diag = ttk.LabelFrame(panel_ctrl, text="Diagnostico en Tiempo Real", padding=8)
        marco_diag.grid(row=4, column=0, sticky="nsew", pady=4)
        panel_ctrl.rowconfigure(4, weight=1)
        self.lbl_metricas = ttk.Label(
            marco_diag, textvariable=self.var_metricas, style="Metrica.TLabel", justify="left", wraplength=305
        )
        self.lbl_metricas.grid(row=0, column=0, sticky="nw")

        # --- Panel derecho: dos graficas simultaneas incrustadas ---
        panel_graf = ttk.Frame(self, padding=(0, 8, 10, 4))
        panel_graf.grid(row=0, column=1, sticky="nsew")
        panel_graf.columnconfigure(0, weight=1)
        panel_graf.rowconfigure(0, weight=1)
        panel_graf.rowconfigure(1, weight=0)

        # [U3-MULTIGRAFICA] Dos subgraficas simultaneas incrustadas en Tk mediante FigureCanvasTkAgg
        self.figura = Figure(figsize=(8.5, 6.4), dpi=100, constrained_layout=True)
        self.ax_sup, self.ax_inf = self.figura.subplots(2, 1)

        self.canvas = FigureCanvasTkAgg(self.figura, master=panel_graf)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        toolbar_frame = ttk.Frame(panel_graf)
        toolbar_frame.grid(row=1, column=0, sticky="ew")
        self.toolbar = NavigationToolbar2Tk(self.canvas, toolbar_frame)
        self.toolbar.update()

        # --- Barra inferior de estado y progreso ---
        barra_inf = ttk.Frame(self, padding=(10, 4))
        barra_inf.grid(row=1, column=0, columnspan=2, sticky="ew")
        barra_inf.columnconfigure(0, weight=1)

        self.lbl_estado = ttk.Label(barra_inf, textvariable=self.var_estado_barra, style="Ok.TLabel")
        self.lbl_estado.grid(row=0, column=0, sticky="w")

        self.progreso = ttk.Progressbar(barra_inf, mode="determinate", maximum=100, length=200)
        self.progreso.grid(row=0, column=1, sticky="e")

    def _agregar_control_bidireccional(
        self, padre: ttk.Frame, fila: int, clave: str, etiqueta: str,
        valor_ini: float, vmin: float, vmax: float, paso: float
    ) -> None:
        # [U3-BIDIR] DoubleVar compartida entre Scale (deslizador) y Entry (caja numerica)
        var = tk.DoubleVar(value=valor_ini)
        self.vars_param[clave] = var

        ttk.Label(padre, text=etiqueta).grid(row=fila * 2, column=0, columnspan=2, sticky="w")

        scale = tk.Scale(
            padre, from_=vmin, to=vmax, resolution=paso, orient="horizontal",
            variable=var, showvalue=False, highlightthickness=0, length=210
        )
        scale.grid(row=fila * 2 + 1, column=0, sticky="ew", padx=(0, 6))
        self.scales_param[clave] = scale

        entry = ttk.Entry(padre, textvariable=var, width=11, justify="right")
        entry.grid(row=fila * 2 + 1, column=1, sticky="e")
        self.entries_param[clave] = entry

    # --- Metodos puros de presentacion llamados por el Controlador ---
    def mostrar_estado(self, mensaje: str, es_error: bool = False) -> None:
        self.var_estado_barra.set(mensaje)
        self.lbl_estado.configure(style="Alerta.TLabel" if es_error else "Ok.TLabel")

    def actualizar_progreso(self, fraccion: float) -> None:
        self.progreso["value"] = max(0.0, min(100.0, fraccion * 100.0))

    def habilitar_tarea_larga(self, ejecutando: bool) -> None:
        estado_botones = "disabled" if ejecutando else "normal"
        for btn in (self.btn_simular, self.btn_duffing, self.btn_benchmark, self.btn_cargar):
            btn.configure(state=estado_botones)
        self.btn_cancelar.configure(state="normal" if ejecutando else "disabled")

    def dibujar_lineal(
        self, t_vis, y_vis, t_picos, y_picos, t_asentamiento,
        frec, mag, f_pico, f_nyquist, titulo_sup: str
    ) -> None:
        self.ax_sup.clear()
        self.ax_sup.plot(t_vis, y_vis, color="#1d4ed8", linewidth=1.4, label="x(t)")
        if len(t_picos) > 0:
            self.ax_sup.scatter(t_picos, y_picos, color="#dc2626", s=22, zorder=4, label="Maximos locales")
        if t_asentamiento is not None:
            self.ax_sup.axvline(
                t_asentamiento, color="#059669", linestyle="--", linewidth=1.1,
                label=f"t_s (2%) = {t_asentamiento:.3f} s"
            )
        self.ax_sup.set_title(titulo_sup, fontsize=10, fontweight="bold")
        self.ax_sup.set_xlabel("Tiempo t [s]")
        self.ax_sup.set_ylabel("Desplazamiento x(t)")
        self.ax_sup.grid(True, alpha=0.3)
        self.ax_sup.legend(loc="upper right", fontsize=8)

        self.ax_inf.clear()
        self.ax_inf.plot(frec, mag, color="#7c3aed", linewidth=1.3, label="|X(f)| (rfft)")
        self.ax_inf.axvline(f_pico, color="#d97706", linestyle="--", linewidth=1.1, label=f"f_pico = {f_pico:.3f} Hz")
        self.ax_inf.axvline(f_nyquist, color="#991b1b", linestyle=":", linewidth=1.0, label=f"Nyquist fs/2 = {f_nyquist:.2f} Hz")
        self.ax_inf.set_xlim(0, max(f_nyquist, f_pico * 1.5))
        self.ax_inf.set_title("Espectro de Amplitud Unilateral (FFT)", fontsize=10, fontweight="bold")
        self.ax_inf.set_xlabel("Frecuencia f [Hz]")
        self.ax_inf.set_ylabel("Amplitud")
        self.ax_inf.grid(True, alpha=0.3)
        self.ax_inf.legend(loc="upper right", fontsize=8)

        self.canvas.draw_idle()

    def dibujar_duffing(self, t_vis, x_vis, v_vis, beta: float) -> None:
        self.ax_sup.clear()
        self.ax_sup.plot(t_vis, x_vis, color="#0f766e", linewidth=1.3, label="x(t) RK4")
        self.ax_sup.set_title(f"Oscilador No Lineal de Duffing (beta = {beta:g})", fontsize=10, fontweight="bold")
        self.ax_sup.set_xlabel("Tiempo t [s]")
        self.ax_sup.set_ylabel("Posicion x(t)")
        self.ax_sup.grid(True, alpha=0.3)
        self.ax_sup.legend(loc="upper right", fontsize=8)

        self.ax_inf.clear()
        self.ax_inf.plot(x_vis, v_vis, color="#b45309", linewidth=1.0, alpha=0.85, label="Trayectoria (x, v)")
        self.ax_inf.scatter([x_vis[0]], [v_vis[0]], color="#16a34a", s=35, zorder=5, label="Inicio (x0, v0)")
        self.ax_inf.set_title("Retrato de Fase v(t) vs x(t)", fontsize=10, fontweight="bold")
        self.ax_inf.set_xlabel("Posicion x")
        self.ax_inf.set_ylabel("Velocidad v = dx/dt")
        self.ax_inf.grid(True, alpha=0.3)
        self.ax_inf.legend(loc="upper right", fontsize=8)

        self.canvas.draw_idle()

    def dibujar_benchmark(self, series_tiempo: dict, series_mem: dict) -> None:
        colores = {"vectorizado": "#1d4ed8", "iterativo": "#dc2626", "recursivo": "#059669"}

        self.ax_sup.clear()
        for motor, (ns, ms, pendiente) in series_tiempo.items():
            self.ax_sup.loglog(
                ns, ms, marker="o", linewidth=1.6, color=colores.get(motor, "#334155"),
                label=f"{motor} (pendiente log-log = {pendiente:.2f})"
            )
        self.ax_sup.set_title("Complejidad Temporal Empirica O(n) — Escala Log-Log", fontsize=10, fontweight="bold")
        self.ax_sup.set_xlabel("Tamano de entrada n")
        self.ax_sup.set_ylabel("Tiempo [ms]")
        self.ax_sup.grid(True, which="both", alpha=0.3)
        self.ax_sup.legend(loc="upper left", fontsize=8)

        self.ax_inf.clear()
        for motor, (ns, mb) in series_mem.items():
            self.ax_inf.loglog(
                ns, mb, marker="s", linewidth=1.5, color=colores.get(motor, "#334155"),
                label=f"{motor} (pico tracemalloc)"
            )
        self.ax_inf.set_title("Complejidad Espacial — Memoria Pico [MB]", fontsize=10, fontweight="bold")
        self.ax_inf.set_xlabel("Tamano de entrada n")
        self.ax_inf.set_ylabel("Memoria pico [MB]")
        self.ax_inf.grid(True, which="both", alpha=0.3)
        self.ax_inf.legend(loc="upper left", fontsize=8)

        self.canvas.draw_idle()
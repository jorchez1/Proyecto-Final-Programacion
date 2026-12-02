# Laboratorio del Oscilador Subamortiguado (MVC, Análisis Algorítmico y Despliegue)

Aplicación de escritorio desarrollada en Python bajo el patrón **Modelo-Vista-Controlador (MVC)** para simular, analizar y comparar el rendimiento algorítmico de un oscilador subamortiguado lineal y su extensión no lineal de Duffing.

## Estructura del Proyecto

* `modelo.py`: Lógica matemática, motores vectorizado (NumPy SIMD), iterativo (`memoryview`) y recursivo (divide y vencerás), integrador RK4 para Duffing, FFT, caché hash y métricas de memoria/tiempo. Sin dependencias de interfaz gráfica.
* `vista.py`: Interfaz gráfica en `tkinter` con geometría responsiva (`grid`), controles bidireccionales (`Scale` ↔ `Entry`) y doble gráfica incrustada con `matplotlib`.
* `controlador.py`: Enrutamiento de eventos, validación defensiva y ejecución en hilos secundarios (`threading` + `queue` + `after`).
* `util_rutas.py`: Resolución dinámica de rutas compatible con `sys._MEIPASS` (PyInstaller) y diagnóstico de entorno.
* `main.py`: Punto de entrada y ciclo principal de eventos (`mainloop`).
* `test_modelo.py` / `test_oscilador.py`: Pruebas unitarias, de dominio físico, persistencia JSON y estrés ($n = 10^7$).
* `indice_etiquetas.py` / `trazabilidad.csv`: Auditoría automatizada de las 32 propiedades teóricas y técnicas del curso.

## Ejecución desde Código Fuente

1. Crear y activar el entorno virtual:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
Instalar dependencias exactas:

PowerShell
pip install -r requirements.txt
Ejecutar pruebas y lanzar la aplicación:

PowerShell
python -m unittest discover -v
python main.py
```

```

## Ejecutable y Verificación de Integridad (SHA-256)

El binario independiente para Windows (`Laboratorio_Oscilador.exe`) se encuentra adjunto en la sección **Releases** del repositorio y en la entrega de la plataforma. Para verificar su integridad en PowerShell:

```powershell
Get-FileHash .\Laboratorio_Oscilador.exe -Algorithm SHA256
```

* **Archivo:** `Laboratorio_Oscilador.exe`
* **SHA-256:** `<93AE262EF362861FEA3FB92372739F3DF8F69FD254CDA445B1490EDD602FE907>`

# Ley de Planck: métodos numéricos para hallar raíces

Proyecto 1 del curso Análisis Numérico para Ingeniería, Instituto Tecnológico de Costa Rica. Resuelve ecuaciones basadas en la Ley de radiación de Planck con seis métodos iterativos y compara su precisión y su tiempo de ejecución.

| Carpeta | Método |
|---|---|
| `Biseccion/` | Bisección, con búsqueda automática del intervalo inicial |
| `Newton-Raphson/` | Newton-Raphson con derivada simbólica (SymPy) |
| `Secante/` | Secante |
| `Brent/` | Brent |
| `Interpolacion_Cuadratica_Inv/` | Interpolación cuadrática inversa |
| `Kung/` | Método de Kung |

Cada script define la Ley de Planck con sus constantes físicas, mide el tiempo con `time` y grafica con matplotlib.

## Requisitos

Python 3 con `numpy`, `matplotlib` y `sympy`. Cada método se ejecuta por separado, por ejemplo `python Biseccion/Biseccion.py`.

## Equipo

Randall-BL, Emanuel624, JavsRecTc02 y Maverick161. Randall hizo bisección y Kung, y las pruebas a 1337 K.

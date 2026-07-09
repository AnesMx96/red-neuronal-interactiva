"""
PASO 1: Una sola neurona
=========================
Una neurona recibe entradas, las multiplica por pesos,
suma un sesgo, y aplica una funcion de activacion.

Matematicamente:
  Z = x1*w1 + x2*w2 + ... + b   (suma ponderada)
  salida = activacion(Z)
"""

import numpy as np


# --- DATOS DE EJEMPLO ---
# Imagina que queremos decidir si salir a pasear
# Entrada 1: temperatura (normalizada: 0=frio, 1=caliente)
# Entrada 2: si esta nublado (0=no, 1=si)

x1 = 0.8  # temperatura alta
x2 = 1.0  # esta nublado

# Los PESOS se inicializan al azar (la red los aprende despues)
w1 = 0.5
w2 = -0.3

# El SESGO tambien se inicializa al azar
b = 0.1

# --- SUMA PONDERADA ---
# La neurona multiplica cada entrada por su peso y suma el sesgo
Z = x1 * w1 + x2 * w2 + b
print(f"Suma ponderada: {x1}*{w1} + {x2}*{w2} + {b} = {Z}")

# --- FUNCION DE ACTIVACION (SIGMOID) ---
# Sigmoid comprime cualquier numero entre 0 y 1
# Si el resultado es > 0.5, la neurona "se activa"
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

salida = sigmoid(Z)
print(f"Sigmoid({Z:.4f}) = {salida:.4f}")
print(f"Resultado: {'SI pasear' if salida > 0.5 else 'NO pasear'}")

"""
PASO 2: Una CAPA de neuronas
==============================
Una capa es varias neuronas en paralelo.
Cada una tiene sus propios pesos pero recibe las mismas entradas.

Matematicamente es una MULTIPLICACION DE MATRICES:
  Z = X @ W + b

  X = matriz de entradas (muestras x features)
  W = matriz de pesos (features x neuronas)
  b = vector de sesgos (1 x neuronas)
"""

import numpy as np

# --- EJEMPLO CONCRETO ---
# 3 muestras de entrada, cada una con 2 features
# Queremos una capa con 4 neuronas
X = np.array([
    [0.8, 0.2],   # muestra 1
    [0.1, 0.9],   # muestra 2
    [0.5, 0.5],   # muestra 3
])

print(f"Forma de X (muestras x features): {X.shape}")
print(X)
print()

# Pesos: 2 features -> 4 neuronas, por eso es (2, 4)
# Cada COLUMNA son los pesos de UNA neurona
W = np.array([
    [ 0.5, -0.3,  0.8, 0.1],   # pesos de feature 1 para cada neurona
    [-0.2,  0.7, -0.4, 0.6],   # pesos de feature 2 para cada neurona
])

print(f"Forma de W (features x neuronas): {W.shape}")
print(W)
print()

# Sesgos: uno por neurona
b = np.array([[0.1, -0.2, 0.05, 0.3]])

print(f"Forma de b (1 x neuronas): {b.shape}")
print(b)
print()

# --- SUMA PONDERADA (multiplicacion de matrices) ---
Z = X @ W + b   # El @ es multiplicacion de matrices en Python
print(f"Z = X @ W + b")
print(f"Forma de Z: {Z.shape} (muestras x neuronas)")
print(Z)
print()

# --- ACTIVACION ---
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

activaciones = sigmoid(Z)
print(f"Activaciones (sigmoid):")
print(activaciones)
print()

# Cada fila es una muestra, cada columna es la salida de una neurona
print("Interpretacion:")
for i in range(X.shape[0]):
    print(f"  Muestra {i+1}: neurona1={activaciones[i,0]:.3f}, neurona2={activaciones[i,1]:.3f}, "
          f"neurona3={activaciones[i,2]:.3f}, neurona4={activaciones[i,3]:.3f}")

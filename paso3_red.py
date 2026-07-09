"""
PASO 3: Red Neuronal completa (FORWARD PASS)
==============================================
Apilar capas = Red Neuronal.

Entrada -> [Capa 1] -> [Capa 2] -> [Capa 3] -> Salida

Cada capa hace: Z = entrada @ W + b, luego activacion(Z)
La salida de una capa es la entrada de la siguiente.
"""

import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

def relu(z):
    return np.maximum(0, z)

# --- DEFINIR LA RED ---
# Arquitectura: 2 entradas -> 4 neuronas -> 3 neuronas -> 1 salida
# Esto es como 3 capas conectadas en serie

np.random.seed(42)  # Para que siempre salga lo mismo

# CAPA 1: 2 features -> 4 neuronas
W1 = np.random.randn(2, 4) * 0.5  # randn da numeros al azar con media 0
b1 = np.zeros((1, 4))

# CAPA 2: 4 neuronas -> 3 neuronas
W2 = np.random.randn(4, 3) * 0.5
b2 = np.zeros((1, 3))

# CAPA 3 (salida): 3 neuronas -> 1 salida
W3 = np.random.randn(3, 1) * 0.5
b3 = np.zeros((1, 1))

# Datos de entrada: 5 muestras con 2 features cada una
X = np.array([
    [0.8, 0.2],
    [0.1, 0.9],
    [0.5, 0.5],
    [0.9, 0.1],
    [0.2, 0.8],
])

# --- FORWARD PASS ---
# Los datos fluyen capa por capa, como agua por tuberias
print("=== FORWARD PASS ===")
print(f"Entrada X tiene forma: {X.shape}")
print()

# Capa 1
Z1 = X @ W1 + b1          # suma ponderada
A1 = relu(Z1)              # activacion (relu: si es negativo, se vuelve 0)
print(f"Capa 1: Z1 = X@W1+b1 -> forma {Z1.shape}")
print(f"         A1 = relu(Z1) -> forma {A1.shape}")
print(f"         Ejemplo primera neurona: Z={Z1[0,0]:.4f} -> relu -> A={A1[0,0]:.4f}")
print()

# Capa 2 (la entrada es A1, la salida de la capa anterior)
Z2 = A1 @ W2 + b2
A2 = relu(Z2)
print(f"Capa 2: Z2 = A1@W2+b2 -> forma {Z2.shape}")
print(f"         A2 = relu(Z2) -> forma {A2.shape}")
print()

# Capa 3 (salida)
Z3 = A2 @ W3 + b3
A3 = sigmoid(Z3)           # sigmoid para clasificacion binaria (0 a 1)
print(f"Capa 3: Z3 = A2@W3+b3 -> forma {Z3.shape}")
print(f"         A3 = sigmoid(Z3) -> forma {A3.shape}")
print()

# --- RESULTADO ---
print("=== RESULTADO ===")
for i in range(X.shape[0]):
    print(f"  Muestra {i+1} {X[i]} -> prediccion: {A3[i,0]:.4f} -> clase: {'1 (si)' if A3[i,0]>0.5 else '0 (no)'}")

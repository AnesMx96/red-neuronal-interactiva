"""
PASO 5: BACKPROPAGATION (como aprende la red)
===============================================
La red aprende calculando GRADIENTES:
  "Si subo este peso un poquito, sube o baja el error?"

Gradiente positivo -> bajar el peso reduce el error
Gradiente negativo -> subir el peso reduce el error

La regla de actualizacion es:
  peso_nuevo = peso_viejo - learning_rate * gradiente
"""

import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

def sigmoid_derivada(a):
    """Derivada de sigmoid: s*(1-s). Recibe la salida YA aplicada sigmoid."""
    return a * (1 - a)

# ============================================================
# EJEMPLO PASO A PASO: una neurona con 1 entrada -> 1 salida
# ============================================================

# Datos: queremos que la red aprenda la funcion AND
# entrada1  entrada2  ->  resultado
#    0         0     ->     0
#    0         1     ->     0
#    1         0     ->     0
#    1         1     ->     1

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
Y = np.array([[0], [0], [0], [1]])

# Red: 2 entradas -> 1 neurona (perceptron)
np.random.seed(1)
W = np.random.randn(2, 1) * 0.5
b = np.zeros((1, 1))

learning_rate = 2.0  # tan grande para que se vea rapido

print("=== ENTRENANDO UNA NEURONA AND ===\n")
print("Epoch | Entrada | Real | Pred | Error | Cambio en W")
print("-" * 60)

for epoch in range(11):
    # --- FORWARD ---
    Z = X @ W + b
    A = sigmoid(Z)
    loss = np.mean((Y - A) ** 2)  # MSE simple para entender

    # --- BACKWARD ---
    # Gradiente de la loss respecto a A
    dA = 2 * (A - Y) / X.shape[0]  # derivada de MSE

    # Gradiente de sigmoid
    dZ = dA * sigmoid_derivada(A)

    # Gradientes de W y b
    dW = X.T @ dZ    # X.T @ dZ = multiplicacion para obtener gradiente de pesos
    db = np.mean(dZ, axis=0, keepdims=True)

    # --- MOSTRAR ---
    if epoch % 2 == 0:
        pred_str = ", ".join([f"{a:.2f}" for a in A.flatten()])
        real_str = ", ".join([str(int(y)) for y in Y.flatten()])
        print(f"  {epoch:3d}  | {real_str} | {pred_str} | {loss:.4f} | dW={dW.flatten()}")

    # --- ACTUALIZAR PESOS ---
    W = W - learning_rate * dW
    b = b - learning_rate * db

print()
print("=== PESOS FINALES ===")
print(f"W = {W.flatten()}")
print(f"b = {b.flatten()}")
print()

# Probar la red entrenada
Z_final = X @ W + b
pred_final = sigmoid(Z_final)
print("=== PREDICCIONES FINALES ===")
for i in range(len(X)):
    print(f"  {X[i]} -> {pred_final[i,0]:.4f} -> clase {int(pred_final[i,0]>0.5)} (real: {Y[i,0]})")

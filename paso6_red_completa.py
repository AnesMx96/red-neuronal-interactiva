"""
PASO 6: RED NEURONAL COMPLETA
================================
Juntamos todo lo anterior en una sola clase:

  1. Inicializar pesos (capas)
  2. Forward pass (predecir)
  3. Calcular loss (error)
  4. Backward pass (calcular gradientes)
  5. Actualizar pesos (aprender)
  6. Repetir muchas veces (entrenar)
"""

import numpy as np
import matplotlib.pyplot as plt


class RedNeuronal:

    def __init__(self, capas):
        """
        capas: lista con neuronas por capa
        Ejemplo: [2, 4, 1] = 2 entradas, 4 neuronas ocultas, 1 salida
        """
        self.capas = capas
        self.pesos = []
        self.sesgos = []

        # Crear pesos para cada capa
        for i in range(len(capas) - 1):
            W = np.random.randn(capas[i], capas[i+1]) * np.sqrt(2.0 / capas[i])
            b = np.zeros((1, capas[i+1]))
            self.pesos.append(W)
            self.sesgos.append(b)

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def sigmoid_derivada(self, a):
        return a * (1 - a)

    def forward(self, X):
        """Propagacion hacia adelante: datos entran por la izquierda, salen por la derecha"""
        self.cache = {"A0": X}
        A = X

        for i in range(len(self.pesos)):
            Z = A @ self.pesos[i] + self.sesgos[i]
            self.cache[f"Z{i+1}"] = Z
            A = self.sigmoid(Z)
            self.cache[f"A{i+1}"] = A

        return A

    def backward(self, Y):
        """Retropropagacion: calcula gradientes desde la salida hacia atras"""
        m = Y.shape[0]
        gradientes = {}

        # Delta de la ultima capa (dA * derivada de sigmoid)
        A_final = self.cache[f"A{len(self.capas)-1}"]
        delta = (A_final - Y) * self.sigmoid_derivada(A_final)

        # Calcular gradientes de atras hacia adelante
        for i in range(len(self.pesos) - 1, -1, -1):
            A_anterior = self.cache[f"A{i}"]

            gradientes[f"dW{i}"] = A_anterior.T @ delta / m
            gradientes[f"db{i}"] = np.mean(delta, axis=0, keepdims=True)

            if i > 0:
                delta = (delta @ self.pesos[i].T) * self.sigmoid_derivada(self.cache[f"A{i}"])

        return gradientes

    def actualizar(self, gradientes, lr):
        """Mover los pesos en la direccion que reduce el error"""
        for i in range(len(self.pesos)):
            self.pesos[i] -= lr * gradientes[f"dW{i}"]
            self.sesgos[i] -= lr * gradientes[f"db{i}"]

    def fit(self, X, Y, epochs=5000, lr=1.0):
        """Entrenar la red"""
        self.historial_loss = []

        for epoch in range(epochs):
            # Forward
            A = self.forward(X)
            # Loss
            loss = np.mean((Y - A) ** 2)
            self.historial_loss.append(loss)
            # Backward
            grads = self.backward(Y)
            # Actualizar
            self.actualizar(grads, lr)

            if epoch % 500 == 0:
                print(f"  Epoch {epoch:4d} | Loss: {loss:.6f}")

    def predecir(self, X):
        probs = self.forward(X)
        return (probs > 0.5).astype(int)


# ============================================================
# EJEMPLO: XOR (clasico, IMPOSIBLE para una sola neurona)
# ============================================================
print("=" * 50)
print(" ENTRENANDO RED EN XOR")
print("=" * 50)
print()
print("XOR: la red debe aprender que")
print("  [0,0] -> 0    [0,1] -> 1")
print("  [1,0] -> 1    [1,1] -> 0")
print()

X = np.array([[0,0], [0,1], [1,0], [1,1]])
Y = np.array([[0],   [1],   [1],   [0]])

print("Creando red: 2 -> 4 -> 1")
red = RedNeuronal([2, 4, 1])

print("Entrenando...\n")
red.fit(X, Y, epochs=5000, lr=5.0)

print("\n=== PREDICCIONES ===")
preds = red.predecir(X)
for i in range(len(X)):
    probs = red.forward(X[i:i+1])
    print(f"  {X[i]} -> {probs[0,0]:.4f} -> clase {preds[i,0]} (esperado: {Y[i,0]})")

acc = np.mean(preds == Y) * 100
print(f"\nAccuracy: {acc:.0f}%")

# Graficar curva de loss
plt.figure(figsize=(8, 4))
plt.plot(red.historial_loss, color="#e74c3c", lw=2)
plt.title("Loss durante entrenamiento (XOR)", fontweight="bold")
plt.xlabel("Epoch")
plt.ylabel("Loss (error)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("C:/Users/kacem/neural_network_project/loss_xor.png", dpi=150)
plt.show()
print("\nGrafica guardada en loss_xor.png")
